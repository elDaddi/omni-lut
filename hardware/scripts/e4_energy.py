"""E4 (extension): feed the integer LUT / RAC synthesis into the simulator.

    python hardware/scripts/e4_energy.py                      # variant eb16_ab32
    python hardware/scripts/e4_energy.py --variant eb16_ab28 --json results/extensions/e4_sim.json

Writes hardware/configs/energy_<base>_e4_<variant>.yaml for both energy tables,
from hardware/syn/results_e4.json (baseline and E4 blocks of the same run):
  energy_synth_asap7: rac_lookup, lgu_lut_build, accum_add scaled by the E4 / FP
      block power ratios; lut_entry_move by the (PE - 32 RAC) power ratio (LUT
      + weight registers); out_convert = fix_to_fp32 power x period; static
      power = summed leakage of the E4 core (BQU and FIFOs unchanged)
  energy_pratyush: the same ratios applied to its primitive formulas
      (rac_lookup = (lut_read + fp16_add) x RAC ratio, lgu_lut_build =
      (4 fp16_mul + 12 fp16_add) x LGU ratio, lgu_zp_extra x LGU ratio,
      accum_add = fp16_add x accumulator ratio, lut_entry_move x EB/16,
      out_convert = fp16_add x fix_to_fp32 / fp16 adder power); static power
      unchanged (Pratyush's 100 mW models clock/idle, not core leakage)
Then simulates, for each table, base vs E4:
  * batch 1, the paper's setting (8192 in / 512 out, OPT-6.7B, KV4 and KV3)
  * batches 4 / 16 / 64 with M5 (per-op dataflow, WS for batched decode,
    256 KB weight buffer; hardware/scripts/e2_m5_batch_dataflow.py), 1K and 8K context
and prints total energy, compute share and the E4 change.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import yaml

HW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # hardware/
ROOT = os.path.dirname(HW)
sys.path.insert(0, HW)
os.chdir(ROOT)   # configs name energy files relative to the repo root

from sim.config import load_config  # noqa: E402
from sim.energy import COMPUTE, load_energy_table  # noqa: E402
from sim.simulate import run  # noqa: E402
from scripts.e2_m5_batch_dataflow import one  # noqa: E402

BASES = ["hardware/configs/energy_synth_asap7.yaml", "hardware/configs/energy_pratyush.yaml"]


def e4_values(base_path, syn, row):
    b = syn["blocks"]
    period_ns = syn["period_ps"] / 1000.0
    pw = lambda n: b[n]["power_w_estimate"]["total"]
    lk = lambda n: b[n]["power_w_estimate"]["leakage"]
    t, lt, ab = row["tag"], f"eb{row['eb']}" + ("_pi" if row["preinv"] else ""), row["ab"]
    r_rac = pw(f"rac_e4_{t}") / pw("rac")
    r_lgu = pw(f"lgu_e4_{lt}") / pw("lgu")
    r_acc = pw(f"acc_bank_e4_ab{ab}") / pw("acc_bank")
    r_reg = (pw(f"pe_e4_{t}") - 32 * pw(f"rac_e4_{t}")) / (pw("pe") - 32 * pw("rac"))
    conv_pj = pw("fix_to_fp32") * period_ns * 1e3
    v = dict(load_energy_table(base_path).values)
    if "synth" in os.path.basename(base_path):
        v["rac_lookup"] = v["rac_lookup"] * r_rac
        v["lgu_lut_build"] = v["lgu_lut_build"] * r_lgu
        v["accum_add"] = v["accum_add"] * r_acc
        v["lut_entry_move"] = v["lut_entry_move"] * r_reg
        v["out_convert"] = conv_pj
        base = json.load(open(os.path.join(HW, "syn", "results.json")))["blocks"]
        fixed = 128 * base["fifo"]["power_w_estimate"]["leakage"] + base["bqu"]["power_w_estimate"]["leakage"]
        v["static_power_mw"] = 1e3 * (128 * lk(f"pe_e4_{t}") + 32 * lk(f"lgu_e4_{lt}") + 4 * lk(f"acc_bank_e4_ab{ab}")
                                      + 128 * lk("fix_to_fp32") + fixed)
        how = (f"rac_lookup x {r_rac:.3f}, lgu_lut_build x {r_lgu:.3f}, accum_add x {r_acc:.3f}, "
               f"lut_entry_move x {r_reg:.3f}, out_convert {conv_pj:.4f} pJ, static = E4 core leakage")
    else:
        fp16_add_syn = None
        sb = json.load(open(os.path.join(HW, "syn", "results.json")))["blocks"]
        fp16_add_syn = sb["fp16_add"]["power_w_estimate"]["total"]
        g = 4
        v["rac_lookup"] = (v["lut_read"] + v["fp16_add"]) * r_rac
        v["lgu_lut_build"] = (g * v["fp16_mul"] + 12 * v["fp16_add"]) * r_lgu
        v["lgu_zp_extra"] = (g * v["fp16_mul"] + (g - 1) * v["fp16_add"] + 8 * v["fp16_add"]) * r_lgu
        v["accum_add"] = v["fp16_add"] * r_acc
        v["lut_entry_move"] = v["lut_entry_move"] * row["eb"] / 16
        v["out_convert"] = v["fp16_add"] * pw("fix_to_fp32") / fp16_add_syn
        how = (f"rac_lookup = (lut_read + fp16_add) x {r_rac:.3f}, lgu x {r_lgu:.3f}, accum_add = fp16_add x {r_acc:.3f}, "
               f"lut_entry_move x {row['eb']}/16, out_convert = fp16_add x {pw('fix_to_fp32') / fp16_add_syn:.3f}")
    return {k: (round(x, 6) if isinstance(x, float) else x) for k, x in v.items()}, how


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=os.path.join(HW, "syn", "results_e4.json"))
    ap.add_argument("--variant", default="eb16_ab32")
    ap.add_argument("--batches", type=int, nargs="+", default=[4, 16, 64])
    ap.add_argument("--inputs", type=int, nargs="+", default=[1024, 8192])
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    syn = json.load(open(args.results))
    row = [r for r in syn["e4"] if r["tag"] == args.variant][0]
    tables = {}
    for base in BASES:
        v, how = e4_values(base, syn, row)
        out = base.replace(".yaml", f"_e4_{args.variant}.yaml")
        with open(out, "w", newline="\n") as f:
            f.write(f"# E4 {args.variant} (extension): copy of {os.path.basename(base)} with\n# {how}.\n"
                    "# Generated by hardware/scripts/e4_energy.py from hardware/syn/results_e4.json.\n")
            yaml.safe_dump(v, f, sort_keys=False)
        tables[base] = out
        print(f"wrote {out}")

    res = []
    print(f"\n{'setting':<44}{'table':<14}{'base J':>10}{'E4 J':>10}{'Δ':>8}{'compute% base':>15}{'compute% E4':>13}")
    for kv in (4, 3):
        for base in BASES:
            d = {"model": "opt-6.7b", "energy": base,
                 "workload": {"input_tokens": 8192, "output_tokens": 512},
                 "quant": {"w_bits": 4, "k_bits": kv, "k_bits_high": kv + 1, "as_bit_frac": 0.25, "v_bits": kv},
                 "hardware": {"prefill_dataflow": "ws", "decode_dataflow": "osv",
                              "fold_pipelining": True, "psum_drain_per_cycle": 4}}
            r0 = run(load_config(d)).total
            cfg1 = load_config({**d, "energy": tables[base]})
            r1 = run(cfg1).total
            c0 = sum(r0.energy_pj[k] for k in COMPUTE) * 1e-12 / r0.energy_j
            c1 = sum(r1.energy_pj[k] for k in COMPUTE) * 1e-12 / r1.energy_j
            name = f"B=1 paper OPT-6.7B 8K/512 KV{kv}"
            tb = os.path.basename(base)[7:-5]
            print(f"{name:<44}{tb:<14}{r0.energy_j:>10.2f}{r1.energy_j:>10.2f}{100 * (r1.energy_j / r0.energy_j - 1):>7.1f}%"
                  f"{100 * c0:>14.1f}%{100 * c1:>12.1f}%")
            res.append(dict(setting=name, table=tb, base_j=r0.energy_j, e4_j=r1.energy_j,
                            compute_share_base=c0, compute_share_e4=c1))
    hw = {"prefill_dataflow": "ws", "decode_dataflow": "osv", "fold_pipelining": True, "psum_drain_per_cycle": 4}
    for t in args.inputs:
        for bsz in args.batches:
            for base in BASES:
                x0 = one("opt-6.7b", t, 512, 4, bsz, "M5", hw, base, 256.0)
                x1 = one("opt-6.7b", t, 512, 4, bsz, "M5", hw, tables[base], 256.0)
                comp = lambda x: sum(x["decode_energy_split"][k] for k in COMPUTE) / sum(x["decode_energy_split"].values())
                name = f"B={bsz} M5 OPT-6.7B {t}/512 KV4 (per req)"
                tb = os.path.basename(base)[7:-5]
                print(f"{name:<44}{tb:<14}{x0['j_per_request']:>10.3f}{x1['j_per_request']:>10.3f}"
                      f"{100 * (x1['j_per_request'] / x0['j_per_request'] - 1):>7.1f}%"
                      f"{100 * comp(x0):>14.1f}%{100 * comp(x1):>12.1f}%")
                res.append(dict(setting=name, table=tb, base_j=x0["j_per_request"], e4_j=x1["j_per_request"],
                                decode_compute_share_base=comp(x0), decode_compute_share_e4=comp(x1),
                                base_decode_mj_tok=x0["mj_per_token"], e4_decode_mj_tok=x1["mj_per_token"]))
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        json.dump(dict(variant=args.variant, rows=res), open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
