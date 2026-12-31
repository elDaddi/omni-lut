"""Tests for the Track B simulator (hardware/sim/). Run: pytest hardware/tests/test_sim.py"""
import json
import os
import sys
from math import ceil

import pytest

from sim import array, energy
from sim.config import HardwareConfig, QuantConfig, load_config
from sim.energy import load_energy_table
from sim.models import get_model
from sim.simulate import run
from sim.workload import (GemmOp, decode_layer_ops, key_bits_per_vector, key_steps,
                          memory_footprint_bytes, prefill_layer_ops, weight_bytes)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENERGY = os.path.join(ROOT, "configs", "energy_pratyush.yaml")


def cfg(**over):
    d = {"model": "opt-6.7b", "energy": ENERGY,
         "workload": {"input_tokens": 1024, "output_tokens": 8}}
    d.update(over)
    return load_config(d)


# --- peak throughput matches Table I ----------------------------------------

def test_peak_tops_matches_table1():
    hw = HardwareConfig()
    tops = lambda b: 2 * array.peak_macs_per_cycle(hw, b) * hw.freq_mhz * 1e6 / 1e12
    assert tops(4) == pytest.approx(4.1, abs=0.01)    # W4 / KV4
    assert tops(3) == pytest.approx(5.46, abs=0.01)   # KV3 AA-GEMM


# --- B1: op counts ------------------------------------------------------------

def test_prefill_aw_macs_are_linear_in_T():
    m, q, hw = get_model("opt-6.7b"), QuantConfig(), HardwareConfig()
    T = 1024
    aw = sum(op.macs for op in prefill_layer_ops(m, q, hw, T) if op.kind == "AW")
    assert aw == T * sum(K * N for _, K, N in m.linear_layers())


def test_prefill_aa_macs_are_quadratic_in_T():
    m, q = get_model("opt-6.7b"), QuantConfig()
    T = 1000  # not a multiple of the tile, to exercise the partial tile
    hw = HardwareConfig(causal=False)
    aa = sum(op.macs for op in prefill_layer_ops(m, q, hw, T) if op.kind == "AA")
    assert aa == 2 * T * T * m.head_dim * m.n_heads          # QK^T + P.V
    hw = HardwareConfig(causal=True)
    T, t = 2048, hw.flash_tile
    nt = T // t
    aa = sum(op.macs for op in prefill_layer_ops(m, q, hw, T) if op.kind == "AA")
    assert aa == 2 * (nt * (nt + 1) // 2) * t * t * m.head_dim * m.n_heads


def test_key_steps_with_as_bit():
    q = QuantConfig(k_bits=4, as_bit_frac=0.25)               # b_h = 5
    assert key_steps(128, q) == 8 * 5 + 24 * 4                # 32 high channels fill 8 groups
    assert key_bits_per_vector(128, q) == 32 * 5 + 96 * 4
    assert key_steps(128, QuantConfig(k_bits=4, as_bit_frac=0.0)) == 32 * 4
    q_sc = QuantConfig(k_bits=4, as_bit_frac=0.25, as_bit_layout="scattered")
    assert key_steps(128, q_sc) == 32 * 5                     # every group has a high channel


def test_decode_traffic():
    m, q, hw = get_model("opt-6.7b"), QuantConfig(), HardwareConfig(activations_in_dram=False)
    ops = {op.name: op for op in decode_layer_ops(m, q, hw, 100)}
    assert ops["fc1"].dram_read == weight_bytes(4096, 16384, q)
    assert ops["qk"].N == 100 and ops["av"].K == 100
    k_bits = key_bits_per_vector(128, q)
    assert ops["qk"].dram_read == pytest.approx(m.n_kv_heads * (100 * k_bits + 128 * 6 * 16) / 8)


# --- B2: array model ----------------------------------------------------------

def _op(M, K, N, bits=4):
    return GemmOp("t", "AW", "prefill", M, K, N, steps=ceil(K / 4) * bits, n_groups=ceil(K / 4))


def test_ws_is_near_full_utilization_for_large_gemm():
    c = array.ws(_op(8192, 4096, 4096), HardwareConfig())
    assert c.lookups == 8192 * 4096 * 4096                    # one lookup per (token, step, output)
    assert c.utilization > 0.98


def test_osv_fills_the_array_for_gemv_and_os_does_not():
    hw = HardwareConfig()
    gemv = _op(1, 4096, 4096)
    assert array.osv(gemv, hw).utilization > 0.98
    assert array.os_(gemv, hw).utilization < 1 / hw.rows
    assert array.ws(gemv, hw).utilization < 0.05


def test_lgu_one_lut_per_step_and_zero_point_once_per_group():
    hw = HardwareConfig()
    op = _op(1, 4096, 4096, bits=4)
    c = array.osv(op, hw)
    assert c.lut_builds == op.steps                          # one broadcast LUT per step
    assert c.lut_builds_zp == op.n_groups                    # first bit-plane only


def test_kv3_attention_is_cheaper_than_kv4():
    r4 = run(cfg(quant={"k_bits": 4, "v_bits": 4}))
    r3 = run(cfg(quant={"k_bits": 3, "v_bits": 3}))
    cyc = lambda r: sum(x.compute_cycles for x in r.prefill_layer if x.kind == "AA")
    assert cyc(r3) < cyc(r4)
    assert r3.decode.dram_bytes < r4.decode.dram_bytes


def test_bqu_adds_no_cycles():
    r = run(cfg())
    ops = {x.name: x for x in r.prefill_layer}
    assert ops["k_proj"].compute_cycles == ops["q_proj"].compute_cycles   # same shape, k_proj also quantizes


def test_per_row_heads_mapping_speeds_up_decode_attention():
    a = run(cfg())
    b = run(cfg(hardware={"osv_attention_mapping": "per_row_heads"}))
    av = lambda r: [x for x in r.decode_last_layer if x.name == "av"][0].compute_cycles
    assert av(b) < av(a)


# --- B3: energy ----------------------------------------------------------------

def test_energy_scales_with_table():
    e = load_energy_table(ENERGY)
    r1 = run(cfg(), e)
    e2 = load_energy_table(ENERGY)
    e2.values["dram_bit"] *= 2
    r2 = run(cfg(), e2)
    assert r2.total.energy_pj["dram"] == pytest.approx(2 * r1.total.energy_pj["dram"])
    assert r2.total.energy_pj["pe_array"] == pytest.approx(r1.total.energy_pj["pe_array"])


def test_all_zero_table_gives_zero_energy():
    e = load_energy_table(ENERGY)
    for k in list(e.values):
        if isinstance(e.values[k], (int, float)) and not isinstance(e.values[k], bool):
            e.values[k] = 0.0
    assert run(cfg(), e).total.energy_j == 0.0


def test_block_level_keys_replace_primitive_formulas():
    e = load_energy_table(ENERGY)
    r1 = run(cfg(), e)
    look = r1.total.energy_pj["pe_array"]
    e2 = load_energy_table(ENERGY)
    e2.values.update(rac_lookup=e2["lut_read"] + e2["fp16_add"], bqu_vector=0.0)
    r2 = run(cfg(), e2)
    assert r2.total.energy_pj["pe_array"] == pytest.approx(look)    # same price -> same energy
    assert r2.total.energy_pj["bqu"] == 0.0
    e3 = load_energy_table(ENERGY)
    e3.values.update(lgu_lut_build=0.0, lgu_zp_extra=0.0)
    assert run(cfg(), e3).total.energy_pj["lgu"] == 0.0


def test_synth_energy_table_loads():
    path = os.path.join(os.path.dirname(ENERGY), "energy_synth_asap7.yaml")
    if not os.path.exists(path):
        pytest.skip("run hardware/scripts/synth_to_energy.py first")
    e = load_energy_table(path)
    assert not e.is_placeholder and e["rac_lookup"] > 0
    assert run(cfg(), e).total.energy_j > 0


# --- Fig. 10 and the older formulas tuned to it ------------------------------------------------

def test_fold_pipelining_never_slower():
    for op in [_op(8192, 4096, 4096), _op(1, 4096, 4096), _op(256, 128, 256)]:
        for fn in (array.ws, array.os_, array.osv):
            slow = fn(op, HardwareConfig(timing="model", fold_pipelining=False)).cycles
            fast = fn(op, HardwareConfig(timing="model", fold_pipelining=True)).cycles
            assert fast <= slow


def test_slower_psum_drain_only_hurts_output_stationary():
    op = _op(4096, 4096, 4096)
    fast, slow = HardwareConfig(psum_drain_per_cycle=128), HardwareConfig(psum_drain_per_cycle=4)
    assert array.ws(op, slow).cycles == array.ws(op, fast).cycles
    assert array.os_(op, slow).cycles > array.os_(op, fast).cycles


def test_tuned_config_is_close_to_fig10():
    """hardware/configs/omni_opt6.7b_fig10.yaml hardware block vs the paper's Fig. 10 ratios (within 15%)."""
    from sim.simulate import throughput_tops
    import yaml
    with open(os.path.join(ROOT, "configs", "omni_opt6.7b_fig10.yaml")) as f:
        hw_cal = yaml.safe_load(f)["hardware"]
    tput = {}
    for df in ("ws", "os", "osv"):
        c = cfg(workload={"input_tokens": 4096, "output_tokens": 512},
                hardware={**hw_cal, "prefill_dataflow": df, "decode_dataflow": df})
        r = run(c)
        tput[df] = (throughput_tops(r.prefill, c.hardware), throughput_tops(r.decode, c.hardware))
    assert tput["ws"][0] / tput["os"][0] == pytest.approx(1.30, rel=0.15)
    assert tput["osv"][1] / tput["os"][1] == pytest.approx(1.49, rel=0.15)
    assert tput["osv"][1] / tput["ws"][1] == pytest.approx(1.68, rel=0.15)


# --- B4 baselines ---------------------------------------------------------------

def test_fpe_peak_matches_table1():
    hw = HardwareConfig()
    assert 2 * hw.fpe_rows * hw.fpe_cols * hw.freq_mhz * 1e6 / 1e12 == pytest.approx(4.1, abs=0.01)


def test_baselines_keep_kv_cache_in_fp16():
    r = run(cfg(design="figlut"))
    qk = [x for x in r.decode_last_layer if x.name == "qk"][0]
    m = get_model("opt-6.7b")
    T = 1024 + 8
    assert qk.dram_bytes >= m.n_kv_heads * T * m.head_dim * 2      # 16-bit keys
    assert sum(x.energy_pj["bqu"] for x in r.prefill_layer) == 0     # no online KV quantization


def test_figlut_runs_aw_on_luts_and_aa_on_fp_backend():
    from sim.simulate import op_cost
    c = cfg(design="figlut")
    c.quant.kv_fp16 = True
    m, hw = get_model("opt-6.7b"), c.hardware
    ops = {op.name: op for op in prefill_layer_ops(m, c.quant, hw, 1024)}
    aw = op_cost(ops["fc1"], c, "prefill")
    aa = op_cost(ops["qk"], c, "prefill")
    assert aw.lookups > 0 and aw.fp_macs == 0 and aw.lut_builds == 0 and aw.lut_builds_unscaled > 0
    assert aw.post_scale_muls > 0
    assert aa.fp_macs == ops["qk"].macs and aa.lookups == 0


def test_fpe_does_every_gemm_as_fp_macs():
    r = run(cfg(design="fpe"))
    assert all(x.energy_pj["lgu"] == 0 for x in r.prefill_layer)   # no LUTs anywhere
    assert r.total.energy_pj["fp_array"] > 0


def test_omni_beats_baselines_on_long_context():
    hw = {"fold_pipelining": True, "psum_drain_per_cycle": 4}
    wl = {"input_tokens": 8192, "output_tokens": 64}
    e = {d: run(cfg(design=d, workload=wl, hardware=hw)).total.energy_j for d in ("omni", "figlut", "fpe")}
    assert e["omni"] < e["figlut"] and e["omni"] < e["fpe"]


# --- end-to-end additions (Fig. 13-15): AW/AA split, VPU, MoE -----------------

def test_kind_split_adds_up_to_total():
    r = run(cfg())
    t = r.total
    s = r.by_kind["AW"].latency_cycles + r.by_kind["AA"].latency_cycles
    assert s == pytest.approx(t.latency_cycles)
    assert r.by_kind["AW"].energy_j + r.by_kind["AA"].energy_j == pytest.approx(t.energy_j)


def test_vpu_is_extra_and_identical_work_across_designs():
    res = {d: run(cfg(design=d)) for d in ("omni", "figlut", "fpe")}
    for r in res.values():
        assert r.vpu.latency_cycles > 0
        assert r.system_total.latency_cycles == pytest.approx(r.total.latency_cycles + r.vpu.latency_cycles)
        assert r.total.energy_pj["vpu"] == 0          # GEMM-only totals unchanged
    cyc = {d: r.vpu.latency_cycles for d, r in res.items()}
    assert cyc["omni"] == cyc["fpe"] == cyc["figlut"]


def test_vpu_softmax_grows_with_context():
    a = run(cfg(workload={"input_tokens": 1024, "output_tokens": 8})).vpu.latency_cycles
    b = run(cfg(workload={"input_tokens": 4096, "output_tokens": 8})).vpu.latency_cycles
    assert b > 4 * a                                 # prefill softmax is quadratic in T


def test_moe_decode_runs_only_top_k_experts():
    m = get_model("qwen3-30b-a3b")
    hw, q = HardwareConfig(), QuantConfig()
    ops = {o.name: o for o in decode_layer_ops(m, q, hw, 100)}
    up = ops["up_proj"]
    assert (up.count, up.M) == (8, 1)
    assert up.macs == 8 * m.d_model * m.d_ffn
    assert up.dram_read == pytest.approx(8 * weight_bytes(m.d_model, m.d_ffn, q) + 8 * m.d_model * 2)
    assert ops["router"].N == 128


def test_moe_prefill_reads_every_expert_once():
    m = get_model("qwen3-30b-a3b")
    hw, q = HardwareConfig(), QuantConfig()
    up = {o.name: o for o in prefill_layer_ops(m, q, hw, 1024)}["up_proj"]
    assert up.count == 128 and up.M == 1024 * 8 // 128
    assert up.macs == 1024 * 8 * m.d_model * m.d_ffn


def test_partial_sums_between_folds_are_read_and_written():
    """A reduction of F folds reads and writes every FP32 partial sum F - 1 times, on all three designs."""
    from sim import fp_array
    from sim.bqu import BquCost
    hw, q = HardwareConfig(), QuantConfig()
    op = _op(8, 256, 64)                                     # 256 steps = 8 folds of 32 rows
    one = _op(8, 32, 64)                                     # 32 steps = 1 fold
    assert array.ws(op, hw).sram_psum_bits == 8 * 64 * 7 * 32
    assert array.ws(one, hw).sram_psum_bits == 0
    assert array.osv(op, hw).sram_psum_bits == 0             # sums stay in the PEs
    assert fp_array.fp_ws(op, hw, q).sram_psum_bits == 8 * 64 * 3 * 32   # K = 256 on 64 rows: 4 folds
    e = {k: 0.0 for k in energy.REQUIRED}
    e.update(sram_read_bit=1.0, sram_write_bit=10.0)
    c = array.ws(op, hw)
    want = c.sram_act_bits + c.sram_weight_bits + 10 * c.sram_out_bits + 11 * c.sram_psum_bits
    got = energy.op_energy_pj(c, BquCost(), 0, 0, energy.EnergyTable(e), hw)["sram"]
    assert got == pytest.approx(want)


def test_weight_scale_sets():
    """Default: one scale set for all outputs. With one set per 128 outputs: more
    bytes from DRAM, and in OS-V one LGU per row."""
    hw = HardwareConfig()
    q, q1 = QuantConfig(w_scale_group=128), QuantConfig()
    K, N = 4096, 4096
    assert weight_bytes(K, N, q1) == (K * N * 4 + K * 5 * 16) / 8
    assert weight_bytes(K, N, q) == (K * N * 4 + 32 * K * 5 * 16) / 8
    assert weight_bytes(K, N, QuantConfig(kv_fp16=True)) == weight_bytes(K, N, q1)     # baselines
    ops = {o.name: o for o in decode_layer_ops(get_model("opt-6.7b"), q, hw, 100)}
    assert ops["q_proj"].scale_sets == 32 and ops["fc1"].scale_sets == 128
    assert ops["qk"].scale_sets == ops["av"].scale_sets == 1
    op1 = {o.name: o for o in decode_layer_ops(get_model("opt-6.7b"), q1, hw, 100)}["q_proj"]
    many, single = array.osv(ops["q_proj"], hw), array.osv(op1, hw)
    assert many.lut_builds == 32 * single.lut_builds
    assert many.cycles == single.cycles and many.lookups == single.lookups
    assert many.lut_entry_moves == single.lut_entry_moves    # every PE loads one LUT per step either way
    # the activations are read once for all rows, the scales once per row
    extra = 31 * (single.lut_builds + single.lut_builds_zp) * 4 * 16
    assert many.sram_act_bits == single.sram_act_bits + extra


def test_dram_read_write_and_background_keys():
    # equal read and write values and no background = the single dram_bit value
    base = load_energy_table(ENERGY)
    v = dict(base.values, dram_read_bit=base["dram_bit"], dram_write_bit=base["dram_bit"])
    a = run(cfg(), base).total
    assert run(cfg(), energy.EnergyTable(v)).total.energy_pj["dram"] == pytest.approx(a.energy_pj["dram"])
    # background power is charged for the run time, for every design alike
    v["dram_background_mw"] = 100.0
    for design in ("omni", "fpe"):
        c = cfg(design=design)
        t0, t1 = run(c, base).total, run(c, energy.EnergyTable(v)).total
        seconds = t1.latency_cycles / (c.hardware.freq_mhz * 1e6)
        assert (t1.energy_pj["dram"] - t0.energy_pj["dram"]) * 1e-12 == pytest.approx(0.1 * seconds)


def test_dram_capacity():
    """Standby power grows with the memory the weights and KV cache need, in 8 GB steps."""
    m, gib = get_model("opt-6.7b"), 2**30
    kv4, fp16 = QuantConfig(k_bits=4, v_bits=4), QuantConfig(kv_fp16=True)
    small, large = memory_footprint_bytes(m, kv4, 8704), memory_footprint_bytes(m, fp16, 33280)
    assert small < 8 * gib and 16 * gib < large < 24 * gib
    e = energy.EnergyTable({"dram_background_mw": 287.0, "dram_extra_8gb_mw": 138.0}, "test")
    assert energy.with_dram_capacity(e, small) is e
    assert energy.with_dram_capacity(e, 8 * gib) is e
    assert energy.with_dram_capacity(e, large)["dram_background_mw"] == pytest.approx(287 + 2 * 138)


def test_clock_table_charges_idle_pes_and_nothing_twice():
    main, clk = (os.path.join(ROOT, "configs", f"energy_synth_asap7_mem{s}.yaml") for s in ("", "_clk"))
    a, b = load_energy_table(main), load_energy_table(clk)
    # a PE that works every cycle: 32 lookups + one table of 10 entries on average. The recording behind the main
    # table had 128 working cycles of 180, so its value holds the clock of 52 idle cycles as well.
    full = 32 * b["rac_lookup"] + 10 * b["lut_entry_move"] + b["pe_clock"]
    assert full == pytest.approx(32 * a["rac_lookup"] + 10 * a["lut_entry_move"], rel=0.03)
    assert b["fp_mac"] + b["fp_pe_clock"] == pytest.approx(a["fp_mac"], rel=0.02)
    # decode: the FP array is 1/64 used, so the clock costs more than its MACs
    r = {}
    for d in ("fpe", "omni"):
        for t in (main, clk):
            r[d, t] = run(load_config(dict(design=d, energy=t, hardware=dict(fold_pipelining=True, psum_drain_per_cycle=4),
                                           workload=dict(input_tokens=1024, output_tokens=8))))
    e = lambda d, t, p: getattr(r[d, t], p).energy_pj["fp_array" if d == "fpe" else "pe_array"]
    assert e("fpe", clk, "decode") > 3 * e("fpe", main, "decode")
    assert e("fpe", clk, "prefill") == pytest.approx(e("fpe", main, "prefill"), rel=0.12)
    assert r["fpe", clk].total.latency_cycles == r["fpe", main].total.latency_cycles


def test_clock_table_matches_its_script():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import clock_energy
    e = load_energy_table(os.path.join(ROOT, "configs", "energy_synth_asap7_mem_clk.yaml"))
    for k, v in clock_energy.values().items():
        assert e[k] == pytest.approx(v, rel=1e-3), k
    with open(os.path.join(ROOT, "syn", "clock_energy.json")) as f:
        c = json.load(f)
    assert all(abs(x - c["clock_fj_per_flop_cycle"]) < 0.002 for x in c["clock_measured"].values())
