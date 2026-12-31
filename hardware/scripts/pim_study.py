"""PIM study: decode Q.K^T next to the DRAM banks (option 1), with and
without E2 value-row skipping, vs Omni-LUT and Omni-LUT + E2.
See hardware/sim/pim.py for the model and the sources of every parameter.

    python hardware/scripts/pim_study.py --json results/extensions/pim/pim_study.json
    python hardware/scripts/pim_study.py --internal-bw-x 4 --internal-energy-x 0.45   # pessimistic memory

Per (model, context, batch): latency of one decode step (all requests),
tokens/s, energy per generated token, and both relative to Omni-LUT.
Hardware = B2-calibrated array with E4 batched decode (per-kernel dataflow,
256 KB weight buffer) and head-parallel OS-V for P.V, so batch-16 rows are
the best accelerator-only design, not the paper's OS-V.
E2 shares (V rows skipped 33%, key planes read 90%) are the OPT-6.7B
Prajna batch 7 measurement (KV3, tau 8: 33.3% skipped, 3.66 of 4.07
planes), applied to KV4 and to LLaMA2-7B: ASSUMPTION.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.config import load_config  # noqa: E402
from sim.energy import load_energy_table  # noqa: E402
from sim.models import get_model  # noqa: E402
from sim.pim import VARIANTS, PimConfig, decode_step  # noqa: E402
from sim.workload import key_bits_per_vector, value_bits_per_vector, weight_bytes  # noqa: E402

# This study was not adopted. It keeps the older cycle formulas of its recorded results; --rtl-timing uses those of our Verilog.
HW = {"timing": "model", "fold_pipelining": True, "psum_drain_per_cycle": 4, "osv_attention_mapping": "per_row_heads",
      "decode_aw_dataflow": "auto", "weight_buffer_kb": 256.0}
QUANT = {"w_bits": 4, "k_bits": 4, "k_bits_high": 5, "as_bit_frac": 0.25, "v_bits": 4}


def mem_gb(model, T, batch, q, fp16_kv=False):
    m = get_model(model)
    if fp16_kv:
        q = type(q)(**{**q.__dict__, "kv_fp16": True})
    kv = batch * m.n_layers * m.n_kv_heads * T * (key_bits_per_vector(m.head_dim, q)
                                                   + value_bits_per_vector(m.head_dim, q)) / 8
    w = m.n_layers * sum(weight_bytes(K, N, q) for _, K, N in m.linear_layers())
    return kv / 1e9, w / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--energy", default="hardware/configs/energy_pratyush.yaml")
    ap.add_argument("--models", nargs="+", default=["opt-6.7b", "llama2-7b"])
    ap.add_argument("--contexts", nargs="+", type=int, default=[2048, 8192, 32768])
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 16])
    ap.add_argument("--internal-bw-x", type=float, default=8.0)
    ap.add_argument("--internal-energy-x", type=float, default=0.15)
    ap.add_argument("--logic-energy-x", type=float, default=2.0)
    ap.add_argument("--e2-skip", type=float, default=0.33)
    ap.add_argument("--e2-kread", type=float, default=0.90)
    ap.add_argument("--rtl-timing", action="store_true",
                    help="array cycles from the RTL (rtl_timing.py, overlapped WS folds) instead of the calibration")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    et = load_energy_table(a.energy)
    hw = {**HW, **({"timing": "rtl", "rtl_ws_overlap": True} if a.rtl_timing else {})}
    pim = PimConfig(internal_bw_x=a.internal_bw_x, internal_energy_x=a.internal_energy_x,
                    logic_energy_x=a.logic_energy_x)
    print(f"energy: {a.energy}\npim: {pim}\nE2: skip {a.e2_skip}, key planes read {a.e2_kread}")
    hdr = (f"{'model':<10}{'ctx':>6}{'B':>4} {'variant':<12}{'ms/step':>9}{'tok/s':>9}{'x':>6}"
           f"{'mJ/tok':>9}{'x':>6}{'ext MB/tok':>11}{'qk ms':>8}{'av ms':>8}{'lin ms':>8}{'mem GB':>8}")
    print(hdr + "\n" + "-" * len(hdr))
    rows = []
    for m in a.models:
        for T in a.contexts:
            for B in a.batches:
                cfg = load_config({"model": m, "energy": a.energy, "quant": QUANT, "hardware": hw,
                                   "workload": {"input_tokens": T, "output_tokens": 1, "batch": B}})
                base = None
                for v in VARIANTS:
                    kv_gb, w_gb = mem_gb(m, T, B, cfg.quant, fp16_kv=(v == "pim-fp16"))
                    r = decode_step(cfg, et, T, v, pim, (a.e2_skip, a.e2_kread))
                    ej = sum(r["energy_j"].values())
                    x = dict(model=m, ctx=T, batch=B, variant=v, ms_per_step=1e3 * r["latency_s"],
                             tok_per_s=B / r["latency_s"], mj_per_token=1e3 * ej / B,
                             ext_mb_per_token=r["ext_bytes"] / B / 1e6, int_mb_per_token=r["int_bytes"] / B / 1e6,
                             energy_mj_per_token={k: 1e3 * e / B for k, e in r["energy_j"].items()},
                             ms_by_op={k: 1e3 * s for k, s in r["by_op_s"].items()},
                             kv_gb=kv_gb, weights_gb=w_gb, fits_16gb=kv_gb + w_gb <= 16.0)
                    base = base or x
                    x["speedup"] = x["tok_per_s"] / base["tok_per_s"]
                    x["energy_gain"] = base["mj_per_token"] / x["mj_per_token"]
                    rows.append(x)
                    o = x["ms_by_op"]
                    print(f"{m:<10}{T:>6}{B:>4} {v:<12}{x['ms_per_step']:>9.2f}{x['tok_per_s']:>9.1f}"
                          f"{x['speedup']:>6.2f}{x['mj_per_token']:>9.1f}{x['energy_gain']:>6.2f}"
                          f"{x['ext_mb_per_token']:>11.1f}{o.get('qk', 0):>8.2f}{o.get('av', 0):>8.2f}"
                          f"{o.get('linear', 0):>8.2f}{kv_gb + w_gb:>7.1f}{'' if x['fits_16gb'] else '*'}"
                          f"{'':>1}")
                # second pass: everything relative to the INT4 MAC PIM baseline (P3-LLM-style)
                cur = [y for y in rows if y["model"] == m and y["ctx"] == T and y["batch"] == B]
                i4 = next(y for y in cur if y["variant"] == "pim-int4")
                for y in cur:
                    y["speedup_vs_int4"] = y["tok_per_s"] / i4["tok_per_s"]
                    y["energy_gain_vs_int4"] = i4["mj_per_token"] / y["mj_per_token"]
                print("    vs pim-int4 (speed / energy): " + ", ".join(
                    f"{y['variant']} {y['speedup_vs_int4']:.2f}/{y['energy_gain_vs_int4']:.2f}" for y in cur))
                print()
    print("* = KV cache + W4 weights exceed 16 GB of LPDDR5")
    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        with open(a.json, "w") as fh:
            json.dump(dict(args=vars(a), pim=vars(pim), rows=rows), fh, indent=1)


if __name__ == "__main__":
    main()
