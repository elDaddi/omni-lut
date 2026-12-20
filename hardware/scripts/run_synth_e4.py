"""E4 (extension): synthesize the integer LUT / RAC option next to the
baseline with the same Yosys + ASAP7 + OpenSTA flow as hardware/scripts/run_synth.py,
and report area / power / timing deltas per block and for the 32x4 core.

    python hardware/scripts/run_synth_e4.py                       # default variants, ~15 min
    python hardware/scripts/run_synth_e4.py --variants 16:32:0 24:32:0

A variant is EB:AB:PREINV (LUT entry bits, accumulator bits, pre-inverted
index). Blocks per variant (hardware/syn/build/<name>/): rac_e4_*, pe_e4_* (LUT
register 16 x EB bits + 32 integer RACs + weight register), lgu_e4_* (FP16
multipliers, 8 FP16 -> fix converters, integer table / z / fold adders) and
acc_bank_e4_ab<AB> (32 AB-bit integer adders); plus fix_to_fp32 (one per
output lane, 4 x 32 in the core) and fp16_to_fix. The FP baseline blocks
(rac, pe, lgu, acc_bank) are re-synthesized in the same run.
Core = 128 PE + 32 LGU + 4 accumulator banks (+ 128 fix_to_fp32 for E4)
+ BQU + 32 FIFOs from hardware/syn/results.json (unchanged by E4).
Output: hardware/syn/results_e4.md / .json (hardware/syn/results.* not touched).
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


def blocks(variants):
    b = {"rac": ("rac", FP + ["lut/rac.v"], {}, "RAC, FP16 LUT + FP32 accumulate (baseline)"),
         "pe": ("pe", FP + ["lut/rac.v", "lut/pe.v"], dict(NRAC=32), "PE, 32 FP RACs (baseline)"),
         "lgu": ("lgu", FP + ["lut/lgu.v"], {}, "LGU, FP16 table (baseline)"),
         "acc_bank": ("acc_adders", FP + ["../syn/wrappers/acc_adders.v"], dict(NRAC=32),
                      "accumulator bank, 32 FP32 adders (baseline)"),
         "fix_to_fp32": ("fix_to_fp32", FIX, {}, "E4: int32 -> FP32 output converter (one lane)"),
         "fp16_to_fix_eb16": ("fp16_to_fix", FIX, dict(EB=16), "E4: FP16 -> 16-bit fixed converter")}
    for eb, ab, pi in variants:
        t = f"eb{eb}_ab{ab}" + ("_pi" if pi else "")
        p = dict(INT_LUT=1, EB=eb, AB=ab, PREINV=pi)
        b[f"rac_e4_{t}"] = ("rac", FP + FIX + ["lut/rac.v"], p, f"E4 RAC, {eb}-bit entries, {ab}-bit int acc"
                            + (", pre-inverted index" if pi else ""))
        b[f"pe_e4_{t}"] = ("pe", FP + FIX + ["lut/rac.v", "lut/pe.v"], dict(NRAC=32, **p),
                           f"E4 PE, LUT reg 16x{eb} bit, 32 int RACs")
        lt = f"eb{eb}" + ("_pi" if pi else "")
        if f"lgu_e4_{lt}" not in b:
            b[f"lgu_e4_{lt}"] = ("lgu", FP + FIX + ["lut/lgu.v"], dict(INT_LUT=1, EB=eb, PREINV=pi),
                                 f"E4 LGU, 8 converters + {eb}-bit integer table/fold")
        if f"acc_bank_e4_ab{ab}" not in b:
            b[f"acc_bank_e4_ab{ab}"] = ("acc_adders_int", ["../syn/wrappers/acc_adders_int.v"],
                                        dict(NRAC=32, AB=ab), f"E4 accumulator bank, 32 x {ab}-bit int adders")
    return b


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variants", nargs="+", default=["16:32:0", "16:24:0", "20:32:0", "24:32:0", "16:32:1"])
    ap.add_argument("--period", type=float, default=2000)
    ap.add_argument("--activity", type=float, default=0.1)
    args = ap.parse_args()
    if not os.path.exists(LIB):
        sys.exit("run hardware/scripts/get_asap7.py first")
    variants = [tuple(int(x) for x in v.split(":")) for v in args.variants]
    sta = shutil.which("sta")
    res = {}
    for name, spec in blocks(variants).items():
        print(f"synth {name} ...", flush=True)
        res[name] = synth(name, *spec, args.period, args.activity, sta)
        r = res[name]
        print(f"  area {r['area_um2']:.1f} um2, {r['cells']} cells, WNS {r.get('wns_ps')} ps", flush=True)

    pw = lambda n: (res[n].get("power_w_estimate") or {}).get("total", 0.0) * 1e3   # mW
    base = json.load(open(os.path.join(SYN, "results.json")))
    other = {p["part"]: p for p in base["core"]}
    fixed_mm2 = sum(other[k]["area_mm2"] for k in other if k.startswith(("BQU", "Weight FIFOs")))
    fixed_mw = sum(other[k]["power_mw_estimate"] or 0 for k in other if k.startswith(("BQU", "Weight FIFOs")))

    def core(pe, lgu, acc, conv):
        parts = [("PE array", pe, NPE), ("LGUs", lgu, NLGU), ("accumulator adders", acc, NBANK)]
        if conv:
            parts.append(("output converters", "fix_to_fp32", NLANE))
        a = {k: res[b]["area_um2"] * n / 1e6 for k, b, n in parts}
        p = {k: pw(b) * n for k, b, n in parts}
        return a, p, sum(a.values()) + fixed_mm2, sum(p.values()) + fixed_mw

    a0, p0, A0, P0 = core("pe", "lgu", "acc_bank", False)
    rows = []
    for eb, ab, pi in variants:
        t = f"eb{eb}_ab{ab}" + ("_pi" if pi else "")
        lt = f"eb{eb}" + ("_pi" if pi else "")
        a, p, A, P = core(f"pe_e4_{t}", f"lgu_e4_{lt}", f"acc_bank_e4_ab{ab}", True)
        rows.append(dict(eb=eb, ab=ab, preinv=pi, tag=t,
                         rac_area=res[f"rac_e4_{t}"]["area_um2"], rac_power_mw=pw(f"rac_e4_{t}"),
                         rac_area_rel=res[f"rac_e4_{t}"]["area_um2"] / res["rac"]["area_um2"] - 1,
                         rac_power_rel=pw(f"rac_e4_{t}") / pw("rac") - 1,
                         pe_power_rel=pw(f"pe_e4_{t}") / pw("pe") - 1,
                         lgu_power_rel=pw(f"lgu_e4_{lt}") / pw("lgu") - 1,
                         acc_power_rel=pw(f"acc_bank_e4_ab{ab}") / pw("acc_bank") - 1,
                         conv_power_mw=pw("fix_to_fp32"),
                         parts_area_mm2=a, parts_power_mw=p, core_area_mm2=A, core_power_mw=P,
                         core_area_rel=A / A0 - 1, core_power_rel=P / P0 - 1,
                         rac_crit_ps=res[f"rac_e4_{t}"].get("crit_ps"),
                         lgu_crit_ps=res[f"lgu_e4_{lt}"].get("crit_ps")))
    out = dict(period_ps=args.period, activity=args.activity, blocks=res, e4=rows,
               baseline=dict(parts_area_mm2=a0, parts_power_mw=p0, core_area_mm2=A0, core_power_mw=P0,
                             bqu_fifo_area_mm2=fixed_mm2, bqu_fifo_power_mw=fixed_mw))
    json.dump(out, open(os.path.join(SYN, "results_e4.json"), "w"), indent=1)

    L = ["# E4 synthesis (Yosys + ASAP7 RVT TT, hardware/scripts/run_synth_e4.py)", "",
         f"Clock {1e6 / args.period:.0f} MHz. Area = sum of cell areas. Power = ESTIMATE (OpenSTA, "
         f"input activity {args.activity}). Crit = arrival time of the worst path (unsized, no wires).", "",
         "## Blocks", "", "| Block | What | Area (um²) | Cells | Crit (ps) | Power est. (mW) |",
         "|---|---|---:|---:|---:|---:|"]
    for n, r in res.items():
        L.append(f"| {n} | {r['desc']} | {r['area_um2']:.1f} | {r['cells']} | {r.get('crit_ps', '')} | {pw(n):.4f} |")
    L += ["", "## 32×4 core (PE array + LGUs + accumulator adders [+ output converters]; BQU + FIFOs unchanged)", "",
          "| Variant | RAC area | RAC power | PE array mm² | LGUs mm² | Acc+conv mm² | Core mm² | Core Δarea | Core power mW | Core Δpower |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    L.append(f"| FP16 LUT + FP32 RAC (paper) | {res['rac']['area_um2']:.1f} um² | {pw('rac'):.4f} mW | "
             f"{a0['PE array']:.4f} | {a0['LGUs']:.4f} | {a0['accumulator adders']:.4f} | {A0:.4f} | | {P0:.1f} | |")
    for r in rows:
        a = r["parts_area_mm2"]
        L.append(f"| E4 EB={r['eb']} AB={r['ab']}{' preinv' if r['preinv'] else ''} | {r['rac_area']:.1f} um² "
                 f"({r['rac_area_rel']:+.0%}) | {r['rac_power_mw']:.4f} mW ({r['rac_power_rel']:+.0%}) | "
                 f"{a['PE array']:.4f} | {a['LGUs']:.4f} | {a['accumulator adders'] + a['output converters']:.4f} | "
                 f"{r['core_area_mm2']:.4f} | {r['core_area_rel']:+.1%} | {r['core_power_mw']:.1f} | {r['core_power_rel']:+.1%} |")
    open(os.path.join(SYN, "results_e4.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[-len(rows) - 3:]))


if __name__ == "__main__":
    main()
