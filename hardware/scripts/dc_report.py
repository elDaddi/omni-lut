"""Write hardware/syn/results_dc.md from hardware/syn/results_dc.json (Design Compiler + PrimeTime).

    python hardware/scripts/dc_report.py

results_dc.json holds what the tools reported for every block. This script only formats it; the text
around the tables is below. After new runs: edit the JSON, run this script, then synth_to_energy.py.
"""
import json
import os

SYN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "syn")
PAPER = {"PE array": 0.459, "LGUs": 0.017, "BQU": 0.014, "Weight FIFOs": 0.030}
NAMES = {"base": "32×4 core (sum of blocks)", "e3": "32×4 core with E3 (24-bit integer LUT entries)"}


def main():
    r = json.load(open(os.path.join(SYN, "results_dc.json"), encoding="utf-8"))
    b = r["blocks"]
    out = ["# Design Compiler and PrimeTime results", "",
           "Written by `hardware/scripts/dc_report.py` from `results_dc.json`. These are the area, timing, power and energy",
           "values the repository uses. The older open-source flow ([results.md](results.md)) is kept as a cross-check.", "",
           f"Clock {1e6 / r['period_ps']:.0f} MHz, {r['library']}. Area = sum of cell areas, no wires, no SRAM.", "",
           "## Blocks", "",
           "| Block | What | Area (µm²) | Slack (ns) | Power (mW) | Power without gate delays (mW) | Energy per operation |",
           "|---|---|---:|---:|---:|---:|---|"]
    for n, x in b.items():
        p = " | ".join(f"{x[k]:.4f}" if k in x else "–" for k in ("power_mw", "power_mw_no_delays"))
        e = f"{x['pj_per_op']:.3g} pJ ({x['ops']} {x['op']} in {x['cycles']} cycles)" if "pj_per_op" in x else "–"
        out.append(f"| {n} | {x['desc']} | {x['area_um2']:.1f} | {x['slack_ns']:+.3f} | {p} | {e} |")
    out += ["", "–: no recorded inputs for this block, so no power, or not measured without gate delays."]
    base = r["core"]["base"]
    for k, c in r["core"].items():
        ref = k == "base"
        out += ["", f"## {NAMES[k]}", "",
                "| Part | Area (mm²) | " + ("Paper (mm², Table VII) | " if ref else "") + "Power (mW) |",
                "|---|---:|" + ("---:|" if ref else "") + "---:|"]
        for q in c["parts"]:
            pp = next((v for s, v in PAPER.items() if q["part"].startswith(s)), None)
            out.append(f"| {q['part']} | {q['area_mm2']:.4f} | " + (f"{pp or '–'} | " if ref else "") + f"{q['power_mw']:.1f} |")
        out.append(f"| Total | {c['area_mm2']:.4f} | " + ("0.532 (incl. control) | " if ref else "") + f"{c['power_mw']:.1f} |")
        if ref:
            out += ["", f"The area is {c['area_mm2'] / 0.532:.1f}× the paper's (open-source flow: 1.8×)."]
        else:
            out += ["", f"Against the base core: area {100 * (c['area_mm2'] / base['area_mm2'] - 1):.0f} %, "
                    f"power {100 * (c['power_mw'] / base['power_mw'] - 1):.0f} %.".replace("-", "−")]
    if "e12" in r:
        t = r["e12"]
        out += ["", "## Logic added by E1 and E2", "",
                "| Part | Block | Count | Area (mm²) | Power while working (mW) |", "|---|---|---:|---:|---:|"]
        for q in t["parts"]:
            out.append(f"| {q['part']} | {q['block']} | {q['count']} | {q['area_mm2']:.5f} | {q['power_mw']:.2f}{' ¹' if q.get('estimate') else ''}{' ²' if q['block'] == 'kv_writer_e1' else ''} |")
        out += [f"| Total | | | {t['area_mm2']:.4f} | {t['power_mw']:.1f} |", "",
                f"Area +{100 * t['area_mm2'] / base['area_mm2']:.1f} % of the base core. With the E2 simple version (`e2_final`, "
                f"{b['e2_final']['area_um2'] / 1e6:.4f} mm²) in place of the bound unit, the side FIFO and the skip units: "
                f"+{t['area_mm2_simple']:.4f} mm² (+{100 * t['area_mm2_simple'] / base['area_mm2']:.1f} %).", "",
                "¹ No recorded inputs for this small block: power estimate of the open-source flow (results_e12.json).", "",
                "² Area: `kvw_e1` - `kvw_base` + `bqu_feed`. Both writers were built with one Key group instead of 33, because the Key",
                "permutation is the same in both. Power: clock energy of the added registers. The writer itself is not in the core area.", "",
                "The area of the E1 quantizer is that of `bqu_loop_e1`. Its power was recorded with `bqu_loop` (JOIN = 1), which has more",
                "registers. `bqu_loop_2r` is the same block as `bqu_loop`. `bqu_e12` is the earlier E1 quantizer with 9 stages and is not in the sum.",
                "PrimeTime gives `bqu_loop` and `bqu_loop_e1` a slack of -0.003 ns on the way back from the last stage to the first one.", "",
                "The FIFO and BQU rows are differences to the base blocks. A negative FIFO power means the recordings differ: the E1",
                "FIFO was recorded with more idle cycles (184 entries in 360 cycles, base 128 in 180). The simulator uses energy per entry."]
    out += ["", "## Verilog change for VCS", "",
            "VCS rejects a part-select with a variable index in a net assignment, so `rac.v` reads the LUT through an array of",
            "16 entries. The behaviour is the same (bit-exact tests, formal equivalence), but Yosys maps it to fewer gates. The",
            "open-source results (`results.md`) use the earlier Verilog. With the current one Yosys gives 0.925 mm² for the core",
            "instead of 0.963 mm², a RAC of 158.7 µm² instead of 167.9 µm² and a PE of 5493.9 µm² instead of 5795.8 µm²."]
    out += ["", "## Method", "",
            f"* Tools: {r['tools']}. Library Compiler converts the official ASAP7 Liberty files to `.db`.",
            "* Synthesis: `compile_ultra`, 2 ns clock, zero input and output delay. Every block meets the clock. `compile_ultra` of",
            "  Design Compiler T-2022.03-SP5 stopped with an internal error on the RAC, so the older version is used.",
            "* Inputs: recorded from the bit-exact RTL testbenches (one decode pass for the PE, LGU and FIFO; one prefill pass for the",
            "  accumulator; the baselines and FP16 units get operands from the same activations and scales).",
            "* Simulation: VCS runs the netlist with the gate delays PrimeTime calculates (SDF) and compares every output bit with the",
            "  RTL. The simulation clock is 1.3 times slower so that every path settles; the dynamic power is scaled back to 2 ns.",
            "* Power: PrimeTime PX, averaged over the whole recording including its idle cycles.",
            "* Energy per operation = power × recorded time / operations. `synth_to_energy.py` writes these values into",
            "  `hardware/configs/energy_synth_asap7.yaml`.", "",
            "## Limits", "",
            "* Without gate delays the power is up to 3.7 times lower, because glitches inside the adders are missed. The FP32 adders",
            "  have the most. Very short glitches count as full swings, which probably overstates the power of deep logic somewhat.",
            "* No wires, clock tree, SRAM or control logic. These would raise area and power.",
            "* Half and full adder cells use one delay per input and output instead of delays that depend on the other inputs.",
            "* The recorded PE, LGU and FIFO passes work in 128 of 180 cycles. The clock energy of the idle cycles is counted, which",
            "  slightly overstates the energy per operation.", ""]
    with open(os.path.join(SYN, "results_dc.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))
    print("wrote hardware/syn/results_dc.md")


if __name__ == "__main__":
    main()
