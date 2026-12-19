"""E10 (extension): synthesize the mantissa-limited scale path next to the
baseline with the same Yosys + ASAP7 + OpenSTA flow as hardware/scripts/run_synth.py,
and report area / power / timing deltas per LGU and for the 32x4 core.

    python hardware/scripts/run_synth_e10.py                 # m = 3 and 2, ~3 min
    python hardware/scripts/run_synth_e10.py --mant 3

Blocks (hardware/syn/build/<name>/): fp16_mul (full) vs fp16_mul_m<m> (fp_mul BW=m),
lgu (ALPHA_MB = 10, off) vs lgu_e10_m<m>. The baseline blocks are
re-synthesized here so both sides come from the same run.
Core = hardware/syn/results.json core (hardware/scripts/run_synth.py) with its 32 LGUs swapped
for E10 LGUs; nothing else in the core changes (the PE/RAC never sees the
scales: they are applied in the LGU). Output: hardware/syn/results_e10.md / .json
(hardware/syn/results.* are not touched).
"""
from __future__ import annotations

import argparse
import json
import re
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.run_synth import (FP, LIB, SYN, parse_area, parse_cells, parse_power, parse_slack,
                               run, sdc, sta_script, yosys_script)


def blocks(mants):
    b = {"fp16_mul": ("fp_mul", FP, dict(EW=5, MW=10), "FP16 multiplier, full 11x11 significands"),
         "lgu": ("lgu", FP + ["lut/lgu.v"], {}, "LGU, full FP16 scale multipliers (baseline)")}
    for m in mants:
        b[f"fp16_mul_m{m}"] = ("fp_mul", FP, dict(EW=5, MW=10, BW=m),
                               f"FP16 x (FP16 with {m} mantissa bits): 11x{m + 1} shift-add")
        b[f"lgu_e10_m{m}"] = ("lgu", FP + ["lut/lgu.v"], dict(ALPHA_MB=m),
                              f"LGU, E10 scale multipliers with {m} mantissa bits")
    return b


def synth(name, top, files, params, desc, period, activity, sta):
    d = os.path.join(SYN, "build", name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "synth.ys"), "w") as f:
        f.write(yosys_script(name, top, files, params, int(period)))
    with open(os.path.join(d, f"{name}.sdc"), "w") as f:
        f.write(sdc(int(period)))
    if run(["yosys", "-q", "-s", "synth.ys"], d, os.path.join(d, "yosys.log")) != 0:
        sys.exit(f"yosys failed, see {d}/yosys.log")
    st = open(os.path.join(d, "stat.txt")).read()
    r = dict(desc=desc, top=top, params=params, area_um2=parse_area(st), cells=parse_cells(st))
    if sta:
        with open(os.path.join(d, "sta.tcl"), "w") as f:
            f.write(sta_script(name, top, period, activity))
        run([sta, "-no_init", "-exit", "sta.tcl"], d, os.path.join(d, "sta.log"))
        r["wns_ps"] = parse_slack(open(os.path.join(d, "timing.txt")).read())
        r["power_w_estimate"] = parse_power(open(os.path.join(d, "power.txt")).read())
        # critical path delay: arrival time of the worst path
        m = re.search(r"([\d.]+)\s+data arrival time", open(os.path.join(d, "timing.txt")).read())
        r["crit_ps"] = float(m.group(1)) if m else None
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mant", type=int, nargs="+", default=[3, 2])
    ap.add_argument("--period", type=float, default=2000)
    ap.add_argument("--activity", type=float, default=0.1)
    args = ap.parse_args()
    if not os.path.exists(LIB):
        sys.exit("run hardware/scripts/get_asap7.py first")
    sta = shutil.which("sta")
    res = {}
    for name, spec in blocks(args.mant).items():
        print(f"synth {name} ...", flush=True)
        res[name] = synth(name, *spec, args.period, args.activity, sta)
        r = res[name]
        print(f"  area {r['area_um2']:.1f} um2, {r['cells']} cells, WNS {r.get('wns_ps')} ps", flush=True)

    pw = lambda n: (res[n].get("power_w_estimate") or {}).get("total", 0.0) * 1e3   # mW
    base = json.load(open(os.path.join(SYN, "results.json")))
    core_mm2 = base["core_total_mm2"]
    core_mw = sum(p["power_mw_estimate"] or 0 for p in base["core"])
    n_lgu = 32
    rows = []
    for m in args.mant:
        lg, mu = f"lgu_e10_m{m}", f"fp16_mul_m{m}"
        d_area = res[lg]["area_um2"] - res["lgu"]["area_um2"]
        d_pw = pw(lg) - pw("lgu")
        rows.append(dict(
            mant=m,
            mul_area_um2=res[mu]["area_um2"], mul_area_rel=res[mu]["area_um2"] / res["fp16_mul"]["area_um2"] - 1,
            mul_power_mw=pw(mu), mul_power_rel=pw(mu) / pw("fp16_mul") - 1,
            mul_crit_ps=res[mu].get("crit_ps"),
            lgu_area_um2=res[lg]["area_um2"], lgu_d_area_um2=d_area,
            lgu_area_rel=d_area / res["lgu"]["area_um2"],
            lgu_power_mw=pw(lg), lgu_d_power_mw=d_pw, lgu_power_rel=d_pw / pw("lgu"),
            lgu_wns_ps=res[lg].get("wns_ps"),
            core_d_area_mm2=n_lgu * d_area / 1e6, core_area_rel=n_lgu * d_area / 1e6 / core_mm2,
            core_d_power_mw=n_lgu * d_pw, core_power_rel=n_lgu * d_pw / core_mw))
    out = dict(period_ps=args.period, activity=args.activity, blocks=res, e10=rows,
               core_ref=dict(area_mm2=core_mm2, power_mw_estimate=core_mw,
                             lgu_area_um2_in_results_json=base["blocks"]["lgu"]["area_um2"]))
    json.dump(out, open(os.path.join(SYN, "results_e10.json"), "w"), indent=1)

    L = ["# E10 synthesis (Yosys + ASAP7 RVT TT, hardware/scripts/run_synth_e10.py)", "",
         f"Clock {1e6 / args.period:.0f} MHz. Area = sum of cell areas. Power = ESTIMATE (OpenSTA, "
         f"input activity {args.activity}). Crit = arrival time of the worst path (unsized netlist, no wires: optimistic).", "",
         "## Blocks", "", "| Block | What | Area (um²) | Cells | WNS (ps) | Power est. (mW) |",
         "|---|---|---:|---:|---:|---:|"]
    for n, r in res.items():
        L.append(f"| {n} | {r['desc']} | {r['area_um2']:.1f} | {r['cells']} | {r.get('wns_ps', '')} | {pw(n):.3f} |")
    L += ["", "## Deltas vs baseline", "",
          "| m | Scale mul area | mul power | mul crit (ps) | LGU area (um²) | LGU Δarea | LGU Δpower | "
          "32×4 core Δarea | core Δpower |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    L.append(f"| full | {res['fp16_mul']['area_um2']:.1f} um² | {pw('fp16_mul'):.3f} mW | "
             f"{res['fp16_mul'].get('crit_ps')} | {res['lgu']['area_um2']:.1f} | | | "
             f"{core_mm2:.4f} mm² | {core_mw:.1f} mW |")
    for r in rows:
        L.append(f"| {r['mant']} | {r['mul_area_um2']:.1f} um² ({r['mul_area_rel']:+.0%}) | "
                 f"{r['mul_power_mw']:.3f} mW ({r['mul_power_rel']:+.0%}) | {r['mul_crit_ps']} | "
                 f"{r['lgu_area_um2']:.1f} | {r['lgu_d_area_um2']:+.1f} um² ({r['lgu_area_rel']:+.1%}) | "
                 f"{r['lgu_d_power_mw']:+.3f} mW ({r['lgu_power_rel']:+.1%}) | "
                 f"{r['core_d_area_mm2']:+.4f} mm² ({r['core_area_rel']:+.2%}) | "
                 f"{r['core_d_power_mw']:+.1f} mW ({r['core_power_rel']:+.2%}) |")
    L += ["", "Core reference = hardware/syn/results.json (32 LGUs there: "
          f"{base['blocks']['lgu']['area_um2']:.1f} um² each; the baseline LGU re-synthesized here: "
          f"{res['lgu']['area_um2']:.1f} um²)."]
    open(os.path.join(SYN, "results_e10.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[-len(rows) - 5:]))


if __name__ == "__main__":
    main()
