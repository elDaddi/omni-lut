"""PIM study model (hardware/sim/pim.py): sanity checks."""
from sim.config import load_config
from sim.energy import load_energy_table
from sim.models import get_model
from sim.pim import PimConfig, decode_step, pim_qk
from sim.simulate import simulate_op
from sim.workload import decode_layer_ops

ENERGY = "hardware/configs/energy_pratyush.yaml"
QUANT = {"w_bits": 4, "k_bits": 4, "k_bits_high": 5, "as_bit_frac": 0.25, "v_bits": 4}


def _cfg(B=1, T=8192):
    return load_config({"model": "opt-6.7b", "energy": ENERGY, "quant": QUANT,
                        "hardware": {"fold_pipelining": True, "psum_drain_per_cycle": 4},
                        "workload": {"input_tokens": T, "output_tokens": 1, "batch": B}})


def test_omni_variant_is_plain_simulator():
    cfg, et = _cfg(), load_energy_table(ENERGY)
    m = get_model("opt-6.7b")
    ops = [simulate_op(o, m, cfg, et) for o in decode_layer_ops(m, cfg.quant, cfg.hardware, 8192, 1)]
    gemm = sum(r.latency_cycles for r in ops) / (cfg.hardware.freq_mhz * 1e6) * m.n_layers
    r = decode_step(cfg, et, 8192, "omni")
    assert abs(r["by_op_s"]["linear"] + r["by_op_s"]["qk"] + r["by_op_s"]["av"] - gemm) < 1e-9
    assert r["int_bytes"] == 0


def test_pim_moves_keys_inside_and_returns_scores():
    cfg, et = _cfg(), load_energy_table(ENERGY)
    m = get_model("opt-6.7b")
    s, e, info = pim_qk(m, cfg.quant, cfg.hardware, et, 8192, 1, PimConfig())
    assert info["int_bytes"] == 32 * 8192 * 544 / 8          # 4.25-bit keys, 128 channels (AS-Bit 25%)
    assert info["ext_bytes"] < info["int_bytes"] / 20       # scores + LUTs << keys
    assert e["pe_array"] == 0 and e["pim_logic"] > 0


def test_variant_order():
    cfg, et = _cfg(B=16, T=8192), load_energy_table(ENERGY)
    lat = {v: decode_step(cfg, et, 8192, v)["latency_s"] for v in
           ("omni", "omni+e2", "pim", "pim+e2", "pimfull+e2")}
    assert lat["omni"] > lat["omni+e2"] and lat["omni"] > lat["pim"] > lat["pim+e2"] > lat["pimfull+e2"]


def test_slower_memory_hurts_pim_only():
    cfg, et = _cfg(), load_energy_table(ENERGY)
    fast = decode_step(cfg, et, 8192, "pim", PimConfig(internal_bw_x=8))
    slow = decode_step(cfg, et, 8192, "pim", PimConfig(internal_bw_x=2))
    assert slow["latency_s"] > fast["latency_s"]
    assert decode_step(cfg, et, 8192, "omni", PimConfig(internal_bw_x=2))["latency_s"] == \
        decode_step(cfg, et, 8192, "omni")["latency_s"]


def test_baselines_same_kv_bits_and_order():
    cfg, et = _cfg(B=16, T=8192), load_energy_table(ENERGY)
    r = {v: decode_step(cfg, et, 8192, v) for v in ("pimfull", "pim-int4", "pim-fp16", "pim-int4+e2")}
    # same KV4 bits in the banks; ours reads the per-token value scales on the accelerator side
    assert 0.95 < r["pimfull"]["int_bytes"] / r["pim-int4"]["int_bytes"] <= 1.0
    assert r["pim-fp16"]["int_bytes"] > 3.5 * r["pim-int4"]["int_bytes"]
    assert r["pim-int4"]["ext_bytes"] < r["pimfull"]["ext_bytes"]               # q/p bytes < LUT bytes
    assert r["pim-int4+e2"]["int_bytes"] < r["pim-int4"]["int_bytes"]
