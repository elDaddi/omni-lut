"""E3 follow-up: cost of the two formats suggested by the LUT entry statistics,
magnitude-class row grids (LutFormat "pclass") and the exponent-add row bound
(rule "expb"); same flow as run_synth_formats.py (run that first: it supplies the
other blocks).

    python hardware/scripts/run_synth_pclass.py --pc 16:2 16:4 20:2 20:3    # ~10 min
    python hardware/scripts/run_synth_pclass.py --reuse                     # table only

pc EB:NC   RAC with NC AB-bit accumulators picked by a per-table class tag
           (syn/wrappers/rac_pc.v, cost reference only). Core = 128 PE + 32 LGU (E3
           row LGU of that EB; the class tag = an exponent compare per group, not
           counted) + 4 int accumulator banks + 128 fix_to_fp32 + 128 FP32 adders
           (one per output lane, to add the NC drained classes) + BQU + FIFOs.
expb EB   row grid EB + one lsb_expb unit per LGU (syn/wrappers/lsb_expb.v: 5-bit
           exponent adds + running max, cost reference only).
Output: hardware/syn/results_pclass.md / .json.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.run_synth import LIB, SYN  # noqa: E402
from scripts.run_synth_e10 import synth  # noqa: E402

NPE, NLGU, NBANK, NLANE = 128, 32, 4, 128
PCW = ["../syn/wrappers/rac_pc.v"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pc", nargs="+", default=["16:2", "16:4", "20:2", "20:3"])
    ap.add_argument("--expb", type=int, nargs="+", default=[16, 20])
    ap.add_argument("--reuse", action="store_true", help="reuse blocks from results_pclass.json")
    ap.add_argument("--ab", type=int, default=32)
    ap.add_argument("--period", type=float, default=2000)
    ap.add_argument("--activity", type=float, default=0.1)
    args = ap.parse_args()
    if not os.path.exists(LIB):
        sys.exit("run hardware/scripts/get_asap7.py first")
    fm = json.load(open(os.path.join(SYN, "results_formats.json")))
    blk = dict(fm["blocks"])
    sta = shutil.which("sta")
    pcs = [tuple(int(x) for x in v.split(":")) for v in args.pc]
    old = os.path.join(SYN, "results_pclass.json")
    res = json.load(open(old))["blocks"] if args.reuse and os.path.exists(old) else {}
    for eb in args.expb:
        name = f"lsb_expb_eb{eb}"
        if name not in res:
            print(f"synth {name} ...", flush=True)
            res[name] = synth(name, "lsb_expb", ["../syn/wrappers/lsb_expb.v"], dict(EB=eb, NP=4),
                              f"exponent-add row bound unit, EB{eb}", args.period, args.activity, sta)
    for eb, nc in pcs:
        for top, n in (("rac_pc", 1), ("pe_pc", 32)):
            name = f"{top}_eb{eb}_c{nc}"
            if name in res:
                continue
            p = dict(EB=eb, AB=args.ab, NC=nc, **({"NRAC": n} if top == "pe_pc" else {}))
            print(f"synth {name} ...", flush=True)
            res[name] = synth(name, top, PCW, p, f"{top} EB{eb}, {nc} class accumulators", args.period,
                              args.activity, sta)
            print(f"  area {res[name]['area_um2']:.1f} um2, crit {res[name].get('crit_ps')} ps", flush=True)
    blk.update(res)
    pw = lambda n: (blk[n].get("power_w_estimate") or {}).get("total", 0.0) * 1e3
    base = json.load(open(os.path.join(SYN, "results.json")))
    other = {p["part"]: p for p in base["core"]}
    fixed_mm2 = sum(other[k]["area_mm2"] for k in other if k.startswith(("BQU", "Weight FIFOs")))
    fixed_mw = sum(other[k]["power_mw_estimate"] or 0 for k in other if k.startswith(("BQU", "Weight FIFOs")))
    fpadd_a = blk["acc_bank"]["area_um2"] / 32          # one FP32 adder
    fpadd_p = pw("acc_bank") / 32

    def core(pe, lgu, extra_add, unit=None):
        parts = [(pe, NPE), (lgu, NLGU), (f"acc_bank_ab{args.ab}", NBANK), ("fix_to_fp32", NLANE)]
        A = sum(blk[b]["area_um2"] * n for b, n in parts) / 1e6 + fixed_mm2
        P = sum(pw(b) * n for b, n in parts) + fixed_mw
        if extra_add:
            A += NLANE * fpadd_a / 1e6
            P += NLANE * fpadd_p
        if unit:
            A += NLGU * blk[unit]["area_um2"] / 1e6
            P += NLGU * pw(unit)
        return A, P

    ref = core(f"pe_row_eb24_ab{args.ab}", "lgu_row_eb24", False)
    rows = [("E3 row grid EB24 (current)", "rac_row_eb24_ab32", f"pe_row_eb24_ab{args.ab}", "lgu_row_eb24", False, None)]
    for eb in sorted({eb for eb, _ in pcs} | set(args.expb)):
        rows.append((f"E3 row grid EB{eb}", f"rac_row_eb{eb}_ab32", f"pe_row_eb{eb}_ab{args.ab}", f"lgu_row_eb{eb}",
                     False, None))
    for eb in args.expb:
        rows.append((f"E3 row grid EB{eb} + expb units (32)", f"rac_row_eb{eb}_ab32", f"pe_row_eb{eb}_ab{args.ab}",
                     f"lgu_row_eb{eb}", False, f"lsb_expb_eb{eb}"))
    for eb, nc in pcs:
        rows.append((f"pclass EB{eb}, {nc} classes", f"rac_pc_eb{eb}_c{nc}", f"pe_pc_eb{eb}_c{nc}", f"lgu_row_eb{eb}",
                     True, None))
    out = []
    L = ["# Magnitude-class row grids: synthesis (hardware/scripts/run_synth_pclass.py)", "",
         f"Clock {1e6 / args.period:.0f} MHz, power = OpenSTA estimate (activity {args.activity}). "
         "pclass rows add 128 FP32 adders (one per output lane) to sum the drained classes; "
         "expb rows add one lsb_expb unit per LGU.", "",
         "| Variant | RAC µm² | RAC crit ps | PE µm² | Core mm² | vs EB24 | Core mW | vs EB24 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, rac, pe, lgu, add, unit in rows:
        A, P = core(pe, lgu, add, unit)
        out.append(dict(label=label, rac_area=blk[rac]["area_um2"], pe_area=blk[pe]["area_um2"], core_area_mm2=A,
                        core_power_mw=P, area_rel=A / ref[0] - 1, power_rel=P / ref[1] - 1))
        L.append(f"| {label} | {blk[rac]['area_um2']:.1f} | {blk[rac].get('crit_ps') or 0:.0f} | "
                 f"{blk[pe]['area_um2']:.0f} | {A:.4f} | {A / ref[0] - 1:+.1%} | {P:.1f} | {P / ref[1] - 1:+.1%} |")
    L += ["", "| Block | Area (µm²) | Crit (ps) | Power est. (mW) |", "|---|---:|---:|---:|"]
    L += [f"| {n} | {r['area_um2']:.1f} | {r.get('crit_ps') or 0:.0f} | {pw(n):.4f} |" for n, r in res.items()]
    json.dump(dict(blocks=res, variants=out), open(os.path.join(SYN, "results_pclass.json"), "w"), indent=1)
    open(os.path.join(SYN, "results_pclass.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
