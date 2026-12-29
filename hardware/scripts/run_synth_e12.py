"""E1 / E2 (extensions): synthesize the logic that the elastic bit-plane decode
and value-row skipping add, with the same Yosys + ASAP7 + OpenSTA flow as
hardware/scripts/run_synth.py, and report it against the 32x4 core.

    python hardware/scripts/run_synth_e12.py              # ~30 min (the 9-plane BQU is most of it)
    python hardware/scripts/run_synth_e12.py --skip-bqu   # without the BQU, a few minutes
    python hardware/scripts/run_synth_e12.py --only-final # only e2_final, the rest from results_e12.json

Blocks (hardware/syn/build/<name>/), what they stand for and how many the core has:
  fifo / fifo_e12      OS-V Weight FIFO of one PE without / with the 6-bit lane count (x128)
  e1_lane_gate         what LANE_EN adds to one PE: count -> one read enable per RAC (x128)
  e1_lane_count        the controller's lane count for every PE of one step (x1)
  fp16_exp_shift       value ladder: last native alpha halved k times (x4, LGU 0's alphas)
  sideband_fifo        12-bit, 8 deep: plane / tier / signs of a step for the bound unit (x1)
  e2_bound             E2 bound unit: |LUT entry| per (tier, plane), suffix sums (x1)
  e2_skip_1slot        one lane of the E2 skip unit holding one slot's configuration (x LANES)
  e2_skip              the same with the 8-slot table; the table (e2_skip - e2_skip_1slot) is
                       counted once: tokens reach the skip unit in lane order, which is tier
                       order, so the lanes of one cycle share a slot whose configuration the
                       table broadcasts (one lane in the RTL; this is the sizing estimate)
  e12_walk             tier comparators + list walker (keep bits in a 16-entry stand-in:
                       the real keep bits are one bit per token in the score buffer SRAM)
  e2_final             NOT in the totals: the tested alternative to the bound and skip units, all
                       LANES lanes (drops a token when its final score is tau below the best);
                       e2_final_extmax is the same with the maximum taken from the VPU
  bqu_e12              BQU with 9 encoder stages and VEXT (D = 128): E1 writes the sink's keys with
                       8 planes + AS-Bit; it replaces the 5-plane BQU of results.json. This is the
                       earlier version: E1 now uses bqu_loop.v (see results_dc.md)
LANES: the skip unit reads every token twice (max pass, keep pass); with LANES lanes it
takes 2T/LANES cycles per head, hidden behind the VPU softmax (5T/64 cycles) when
LANES >= 26, so 32.
Buffers (step_e, step_seg, row_planes: 8 bits per step / row) are SRAM, not counted,
like the core's other buffers. Output: hardware/syn/results_e12.md / .json.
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

LANES = 32
W = "../syn/wrappers/"
BLOCKS = {
    "fifo": ("fifo", ["array/fifo.v"], dict(W=128, DEPTH=8), "OS-V Weight FIFO of one PE (baseline)", 128),
    "fifo_e12": ("fifo", ["array/fifo.v"], dict(W=134, DEPTH=8), "OS-V Weight FIFO + 6-bit lane count", 128),
    "e1_lane_gate": ("e1_lane_gate", [W + "e1_lane_gate.v"], dict(NRAC=32), "LANE_EN: lane count -> read enables, one PE", 128),
    "e1_lane_count": ("e1_lane_count", [W + "e1_lane_count.v"], dict(NPE=128, NRAC=32), "lane counts of one step, all PEs", 1),
    "fp16_exp_shift": ("fp16_exp_shift", ["fp/fp16_exp_shift.v"], {}, "FP16 a * 2^-k, RNE", 4),
    "sideband_fifo": ("fifo", ["array/fifo.v"], dict(W=12, DEPTH=8), "bound side band FIFO", 1),
    "e2_bound": ("e2_bound", FP + ["e12/e2_bound.v"], dict(NT=4, PMAX=10), "E2 bound unit", 1),
    "e2_skip": ("e2_skip", FP + ["e12/e2_skip.v"], dict(J=4, NSEG=5, NSLOT=8), "E2 skip unit, one lane, 8-slot table", 1),
    "e2_skip_1slot": ("e2_skip", FP + ["e12/e2_skip.v"], dict(J=4, NSEG=5, NSLOT=1), "E2 skip unit, one lane, 1 slot", LANES),
    "e12_walk": ("e12_walk", ["e12/e12_walk.v"], dict(TMAX=16), "E1/E2 address generator", 1),
    "bqu_e12": ("bqu", FP + ["bqu/bqu.v"], dict(D=128, BMAX=9, VEXT=1), "BQU, D = 128, 9 planes, VEXT", 1),
}
ALT = {   # alternative E2 rule, reported next to the design, not part of it
    "e2_final": ("e2_final", FP + ["e12/e2_final.v"], dict(LANES=LANES, OWN_MAX=1),
                 "E2 skip unit, final-score rule, all 32 lanes", 1),
    "e2_final_extmax": ("e2_final", FP + ["e12/e2_final.v"], dict(LANES=LANES, OWN_MAX=0),
                        "the same, maximum from the VPU", 1),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--period", type=float, default=2000)
    ap.add_argument("--activity", type=float, default=0.1)
    ap.add_argument("--skip-bqu", action="store_true", help="reuse bqu_e12 from results_e12.json")
    ap.add_argument("--only-final", action="store_true", help="reuse every block but e2_final*")
    args = ap.parse_args()
    if not os.path.exists(LIB):
        sys.exit("run hardware/scripts/get_asap7.py first")
    sta = shutil.which("sta")
    out_json = os.path.join(SYN, "results_e12.json")
    old = json.load(open(out_json))["blocks"] if os.path.exists(out_json) else {}
    res = {}
    for name, (top, files, params, desc, _) in {**BLOCKS, **ALT}.items():
        if args.only_final and name not in ALT or name == "bqu_e12" and args.skip_bqu:
            if name not in old:
                sys.exit(f"no {name} in results_e12.json yet: run without --skip-bqu / --only-final")
            res[name] = old[name]
            continue
        print(f"synth {name} ...", flush=True)
        res[name] = synth(name, top, files, params, desc, args.period, args.activity, sta)
        r = res[name]
        print(f"  area {r['area_um2']:.1f} um2, {r['cells']} cells, WNS {r.get('wns_ps')} ps", flush=True)

    pw = lambda n: (res[n].get("power_w_estimate") or {}).get("total", 0.0) * 1e3   # mW
    base = json.load(open(os.path.join(SYN, "results.json")))
    core_mm2 = base["core_total_mm2"]
    core_mw = sum(p["power_mw_estimate"] or 0 for p in base["core"])
    bqu0 = base["blocks"]["bqu"]
    bqu0_mw = bqu0["power_w_estimate"]["total"] * 1e3
    parts = []
    for name, (_, _, _, desc, n) in BLOCKS.items():
        if name == "fifo":
            continue
        a, p = res[name]["area_um2"], pw(name)
        if name == "e2_skip":
            a, p = a - res["e2_skip_1slot"]["area_um2"], p - pw("e2_skip_1slot")
            desc = "E2 skip unit: shared 8-slot configuration table"
        if name == "fifo_e12":
            a, p, desc = a - res["fifo"]["area_um2"], p - pw("fifo"), "Weight FIFOs: + 6-bit lane count"
        if name == "bqu_e12":
            a, p, desc = a - bqu0["area_um2"], p - bqu0_mw, "BQU: 9 planes + VEXT instead of 5"
        parts.append(dict(part=desc, block=name, count=n, area_mm2=n * a / 1e6, power_mw_estimate=n * p))
    tot_a = sum(p["area_mm2"] for p in parts)
    tot_p = sum(p["power_mw_estimate"] for p in parts)
    nobqu_a = sum(p["area_mm2"] for p in parts if p["block"] != "bqu_e12")
    nobqu_p = sum(p["power_mw_estimate"] for p in parts if p["block"] != "bqu_e12")
    alt = [dict(part=desc, block=n, count=1, area_mm2=res[n]["area_um2"] / 1e6, power_mw_estimate=pw(n))
           for n, (_, _, _, desc, _) in ALT.items()]
    e2 = [p for p in parts if p["block"] in ("e2_bound", "sideband_fifo", "e2_skip", "e2_skip_1slot")]
    out = dict(period_ps=args.period, activity=args.activity, lanes=LANES, blocks=res, parts=parts, alternative=alt,
               total=dict(area_mm2=tot_a, area_rel=tot_a / core_mm2, power_mw_estimate=tot_p,
                          power_rel=tot_p / core_mw),
               without_bqu=dict(area_mm2=nobqu_a, area_rel=nobqu_a / core_mm2, power_mw_estimate=nobqu_p,
                                power_rel=nobqu_p / core_mw),
               core_ref=dict(area_mm2=core_mm2, power_mw_estimate=core_mw))
    json.dump(out, open(out_json, "w"), indent=1)

    L = ["# E1 / E2 synthesis (Yosys + ASAP7 RVT TT, hardware/scripts/run_synth_e12.py)", "",
         f"Clock {1e6 / args.period:.0f} MHz. Area = sum of cell areas. Power = ESTIMATE (OpenSTA, input "
         f"activity {args.activity}, every block busy every cycle: an upper bound for blocks that work only "
         "in decode attention).", "",
         "## Blocks", "", "| Block | What | Area (um²) | Cells | WNS (ps) | Power est. (mW) |",
         "|---|---|---:|---:|---:|---:|"]
    for n, r in res.items():
        L.append(f"| {n} | {r['desc']} | {r['area_um2']:.1f} | {r['cells']} | {r.get('wns_ps', '')} | {pw(n):.3f} |")
    L += ["", f"## Added to the 32×4 core ({core_mm2:.3f} mm², {core_mw:.0f} mW estimate)", "",
          "| Part | Count | Area (mm²) | Power est. (mW) |", "|---|---:|---:|---:|"]
    for p in parts:
        L.append(f"| {p['part']} | {p['count']} | {p['area_mm2']:.4f} | {p['power_mw_estimate']:.2f} |")
    L.append(f"| **Total** | | **{tot_a:.4f} ({tot_a / core_mm2:+.1%})** | **{tot_p:.1f} ({tot_p / core_mw:+.1%})** |")
    L.append(f"| Total without the BQU change | | {nobqu_a:.4f} ({nobqu_a / core_mm2:+.1%}) | "
             f"{nobqu_p:.1f} ({nobqu_p / core_mw:+.1%}) |")
    e2_a, e2_p = sum(p["area_mm2"] for p in e2), sum(p["power_mw_estimate"] for p in e2)
    L += ["", "## Alternative E2 rule (tested, not used)", "",
          "Drop a token when its final score is more than tau below the best score "
          "(`rtl/e12/e2_final.v`). It replaces the bound unit, its side band FIFO and the skip unit.", "",
          "| E2 decision logic | Area (mm²) | Power est. (mW) |", "|---|---:|---:|",
          f"| Bound rule (used) | {e2_a:.4f} ({e2_a / core_mm2:+.1%}) | {e2_p:.1f} |"]
    for p in alt:
        L.append(f"| {p['part']} | {p['area_mm2']:.4f} ({p['area_mm2'] / core_mm2:+.1%}) | {p['power_mw_estimate']:.1f} |")
    f_a = tot_a - e2_a + alt[0]["area_mm2"]
    L.append(f"\nE1 + E2 with the final-score rule: {f_a:.4f} mm² ({f_a / core_mm2:+.1%}) instead of "
             f"{tot_a:.4f} mm² ({tot_a / core_mm2:+.1%}).")
    L += ["", f"Skip unit: {LANES} lanes with one slot's configuration each, plus one shared 8-slot table "
          "(the RTL has one lane). The lane counts are combinational here (WNS above); "
          "they can be registered, they go into the FIFO. Buffers (SRAM) are not counted, like in results.json.",
          "", "Timing: the bound and skip units are pipelined to at most one FP32 add per stage. Their remaining "
          "negative slack is that add plus unbuffered fan-out of the stage's select bits, the same as the "
          "array's own PE and RAC in results.md (this flow does no gate sizing or buffering; DC is needed "
          "to close 500 MHz)."]
    open(os.path.join(SYN, "results_e12.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[-len(parts) - 6:]))


if __name__ == "__main__":
    main()
