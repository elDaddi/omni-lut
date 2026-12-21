"""E3 follow-up: synthesize the LUT entry formats next to the paper datapath and
E3 (row-grid integers), same Yosys + ASAP7 + OpenSTA flow as run_synth_e4.py.

    python hardware/scripts/run_synth_formats.py          # ~20 min

Variants (software/omnilut/lut/lut_formats.py):
  row  EB:AB         E3 integer entries, one grid per row (also the hardware of the
                     "tight", "oracle" and "split" exponent rules: they change only
                     how the row grid is chosen, not the datapath)
  bfp  EB:S:AB       per-table exponent: LGU exponent detect + RAC left shift 0..S
                     (lgu.v / rac.v / pe.v BFP_S, bit-exact checked)
  mf   E:M:AB        mini-float entries, per-entry shift in every RAC
                     (syn/wrappers/rac_mf.v, cost reference only). LGU = paper FP16
                     LGU + 16 FP16 -> mini-float rounders, ESTIMATED as 16 x fp16_to_fix.
Core = 128 PE + 32 LGU + 4 accumulator banks + 128 fix_to_fp32 (integer kinds)
+ BQU + 32 FIFOs from hardware/syn/results.json.
Output: hardware/syn/results_formats.md / .json.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.run_synth import FP, LIB, SYN  # noqa: E402
from scripts.run_synth_e10 import synth  # noqa: E402

FIX = ["fix/fp16_to_fix.v", "fix/fix_to_fp32.v"]
NPE, NLGU, NBANK, NLANE = 128, 32, 4, 128
MFW = ["../syn/wrappers/rac_mf.v"]


def blocks(rows, bfps, mfs):
    b = {"rac": ("rac", FP + ["lut/rac.v"], {}, "RAC, FP16 LUT + FP32 accumulate (paper)"),
         "pe": ("pe", FP + ["lut/rac.v", "lut/pe.v"], dict(NRAC=32), "PE, 32 FP RACs (paper)"),
         "lgu": ("lgu", FP + ["lut/lgu.v"], {}, "LGU, FP16 table (paper)"),
         "acc_bank": ("acc_adders", FP + ["../syn/wrappers/acc_adders.v"], dict(NRAC=32),
                      "accumulator bank, 32 FP32 adders (paper)"),
         "fix_to_fp32": ("fix_to_fp32", FIX, {}, "int32 -> FP32 output converter (one lane)"),
         "fp16_to_fix_eb16": ("fp16_to_fix", FIX, dict(EB=16), "FP16 -> 16-bit fixed converter")}
    abs_ = set()
    for eb, ab in rows:
        t = f"row_eb{eb}_ab{ab}"
        p = dict(INT_LUT=1, EB=eb, AB=ab)
        b[f"rac_{t}"] = ("rac", FP + FIX + ["lut/rac.v"], p, f"E3 RAC, {eb}-bit int entries, {ab}-bit acc")
        b[f"pe_{t}"] = ("pe", FP + FIX + ["lut/rac.v", "lut/pe.v"], dict(NRAC=32, **p), f"E3 PE, LUT reg 16x{eb}")
        b[f"lgu_row_eb{eb}"] = ("lgu", FP + FIX + ["lut/lgu.v"], dict(INT_LUT=1, EB=eb), f"E3 LGU, {eb}-bit")
        abs_.add(ab)
    for eb, s, ab in bfps:
        t = f"bfp_eb{eb}_s{s}_ab{ab}"
        p = dict(INT_LUT=1, EB=eb, AB=ab, BFP_S=s)
        b[f"rac_{t}"] = ("rac", FP + FIX + ["lut/rac.v"], p, f"BFP RAC, {eb}-bit entries, shift 0..{s}, {ab}-bit acc")
        b[f"pe_{t}"] = ("pe", FP + FIX + ["lut/rac.v", "lut/pe.v"], dict(NRAC=32, **p),
                        f"BFP PE, LUT reg 16x{eb} + shift reg")
        b[f"lgu_bfp_eb{eb}_s{s}"] = ("lgu", FP + FIX + ["lut/lgu.v"], dict(INT_LUT=1, EB=eb, BFP_S=s),
                                     f"BFP LGU, exponent detect + {eb}-bit table")
        abs_.add(ab)
    for e, m, ab in mfs:
        t = f"mf_e{e}m{m}_ab{ab}"
        b[f"rac_{t}"] = ("rac_mf", MFW, dict(EW=e, MW=m, AB=ab), f"mini-float RAC e{e}m{m}, per-entry shift, {ab}-bit acc")
        b[f"pe_{t}"] = ("pe_mf", MFW, dict(NRAC=32, EW=e, MW=m, AB=ab), f"mini-float PE, LUT reg 16x{1 + e + m}")
        abs_.add(ab)
    for ab in sorted(abs_):
        b[f"acc_bank_ab{ab}"] = ("acc_adders_int", ["../syn/wrappers/acc_adders_int.v"], dict(NRAC=32, AB=ab),
                                 f"accumulator bank, 32 x {ab}-bit int adders")
    return b


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--row", nargs="+", default=["16:32", "20:32", "24:32"])
    ap.add_argument("--bfp", nargs="+", default=["16:8:32", "16:4:32", "12:8:32"])
    ap.add_argument("--mf", nargs="+", default=["4:3:32", "4:7:32"])
    ap.add_argument("--period", type=float, default=2000)
    ap.add_argument("--activity", type=float, default=0.1)
    args = ap.parse_args()
    if not os.path.exists(LIB):
        sys.exit("run hardware/scripts/get_asap7.py first")
    tup = lambda v: tuple(int(x) for x in v.split(":"))
    rows, bfps, mfs = [tup(v) for v in args.row], [tup(v) for v in args.bfp], [tup(v) for v in args.mf]
    sta = shutil.which("sta")
    res = {}
    for name, spec in blocks(rows, bfps, mfs).items():
        print(f"synth {name} ...", flush=True)
        res[name] = synth(name, *spec, args.period, args.activity, sta)
        r = res[name]
        print(f"  area {r['area_um2']:.1f} um2, {r['cells']} cells, crit {r.get('crit_ps')} ps", flush=True)

    pw = lambda n: (res[n].get("power_w_estimate") or {}).get("total", 0.0) * 1e3   # mW
    base = json.load(open(os.path.join(SYN, "results.json")))
    other = {p["part"]: p for p in base["core"]}
    fixed_mm2 = sum(other[k]["area_mm2"] for k in other if k.startswith(("BQU", "Weight FIFOs")))
    fixed_mw = sum(other[k]["power_mw_estimate"] or 0 for k in other if k.startswith(("BQU", "Weight FIFOs")))

    def core(pe, lgu, acc, conv, lgu_extra=(0.0, 0.0)):
        parts = [("PE array", pe, NPE), ("LGUs", lgu, NLGU), ("accumulator adders", acc, NBANK)]
        if conv:
            parts.append(("output converters", "fix_to_fp32", NLANE))
        a = {k: res[b]["area_um2"] * n / 1e6 for k, b, n in parts}
        p = {k: pw(b) * n for k, b, n in parts}
        a["LGUs"] += lgu_extra[0] * NLGU / 1e6
        p["LGUs"] += lgu_extra[1] * NLGU
        return a, p, sum(a.values()) + fixed_mm2, sum(p.values()) + fixed_mw

    a0, p0, A0, P0 = core("pe", "lgu", "acc_bank", False)
    variants = [("paper FP16 LUT + FP32 RAC", "rac", "pe", "lgu", "acc_bank", False, (0, 0))]
    for eb, ab in rows:
        variants.append((f"E3 row grid EB{eb} AB{ab}", f"rac_row_eb{eb}_ab{ab}", f"pe_row_eb{eb}_ab{ab}",
                         f"lgu_row_eb{eb}", f"acc_bank_ab{ab}", True, (0, 0)))
    for eb, s, ab in bfps:
        t = f"bfp_eb{eb}_s{s}_ab{ab}"
        variants.append((f"BFP per table EB{eb} S{s} AB{ab}", f"rac_{t}", f"pe_{t}", f"lgu_bfp_eb{eb}_s{s}",
                         f"acc_bank_ab{ab}", True, (0, 0)))
    cvt = (16 * res["fp16_to_fix_eb16"]["area_um2"], 16 * pw("fp16_to_fix_eb16"))
    for e, m, ab in mfs:
        t = f"mf_e{e}m{m}_ab{ab}"
        variants.append((f"mini-float e{e}m{m} ({1 + e + m} bit) AB{ab} [LGU est.]", f"rac_{t}", f"pe_{t}", "lgu",
                         f"acc_bank_ab{ab}", True, cvt))
    out_rows = []
    for label, rac, pe, lgu, acc, conv, extra in variants:
        a, p, A, P = core(pe, lgu, acc, conv, extra)
        out_rows.append(dict(label=label, rac=rac, rac_area=res[rac]["area_um2"], rac_power_mw=pw(rac),
                             rac_crit_ps=res[rac].get("crit_ps"), pe_area=res[pe]["area_um2"],
                             lgu_area=res[lgu]["area_um2"] + extra[0], parts_area_mm2=a, parts_power_mw=p,
                             core_area_mm2=A, core_power_mw=P, core_area_rel=A / A0 - 1, core_power_rel=P / P0 - 1))
    json.dump(dict(period_ps=args.period, activity=args.activity, blocks=res, variants=out_rows),
              open(os.path.join(SYN, "results_formats.json"), "w"), indent=1)
    ref = next(r for r in out_rows if r["label"].startswith("E3 row grid EB24"))
    L = ["# LUT entry formats: synthesis (Yosys + ASAP7 RVT TT, hardware/scripts/run_synth_formats.py)", "",
         f"Clock {1e6 / args.period:.0f} MHz. Area = sum of cell areas. Power = ESTIMATE (OpenSTA, input activity "
         f"{args.activity}). Crit = arrival time of the worst path (unsized, no wires).", "",
         "## Blocks", "", "| Block | What | Area (um²) | Cells | Crit (ps) | Power est. (mW) |", "|---|---|---:|---:|---:|---:|"]
    for n, r in res.items():
        L.append(f"| {n} | {r['desc']} | {r['area_um2']:.1f} | {r['cells']} | {r.get('crit_ps', '')} | {pw(n):.4f} |")
    L += ["", "## 32×4 core", "",
          "| Variant | RAC µm² | RAC crit ps | PE µm² | LGU µm² | Core mm² | vs paper | vs E3 EB24 | Core mW | vs paper | vs E3 EB24 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in out_rows:
        L.append(f"| {r['label']} | {r['rac_area']:.1f} | {r['rac_crit_ps'] or 0:.0f} | {r['pe_area']:.0f} | "
                 f"{r['lgu_area']:.0f} | {r['core_area_mm2']:.4f} | {r['core_area_rel']:+.1%} | "
                 f"{r['core_area_mm2'] / ref['core_area_mm2'] - 1:+.1%} | {r['core_power_mw']:.1f} | "
                 f"{r['core_power_rel']:+.1%} | {r['core_power_mw'] / ref['core_power_mw'] - 1:+.1%} |")
    open(os.path.join(SYN, "results_formats.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[-len(out_rows) - 3:]))


if __name__ == "__main__":
    main()
