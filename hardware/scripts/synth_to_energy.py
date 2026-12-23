"""Derive a simulator energy table from the synthesis results (hardware/syn/results.json).

    python hardware/scripts/synth_to_energy.py                      # writes hardware/configs/energy_synth_asap7.yaml
    python hardware/scripts/synth_to_energy.py --out other.yaml

How: energy of one event = estimated block power x clock period (2 ns at
500 MHz), i.e. the block is assumed to do one operation per cycle at the
synthesis activity (OpenSTA default input activity 0.1). The power is an
ESTIMATE (no simulation activity, ideal clock, no gate sizing), so these
energies are too.

Values synthesis does not cover (SRAM, DRAM, BQU compare, weight register)
are copied from the reference table (--ref, default energy_pratyush.yaml),
so a comparison between the two tables only changes the logic blocks.
static_power_mw = summed cell leakage of the 32x4 core (no SRAM, no clock tree).
The script refuses to overwrite an existing --out file.
"""
import argparse
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(ROOT, "hardware/syn/results.json"))
    ap.add_argument("--ref", default=os.path.join(ROOT, "hardware/configs/energy_pratyush.yaml"))
    ap.add_argument("--out", default=os.path.join(ROOT, "hardware/configs/energy_synth_asap7.yaml"))
    ap.add_argument("--lut-entries", type=int, default=10,
                    help="entries per delivered LUT in the sim, averaged over the 4 bit-planes of a group: (16 + 3 x 8) / 4")
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--pes", type=int, default=128)
    ap.add_argument("--cols", type=int, default=4)
    args = ap.parse_args()
    if os.path.exists(args.out):
        sys.exit(f"{args.out} exists; not overwriting (pass another --out)")

    with open(args.results) as f:
        syn = json.load(f)
    with open(args.ref) as f:
        ref = yaml.safe_load(f)
    b = syn["blocks"]
    period_ns = syn["period_ps"] / 1000.0

    def pj(name):                    # W x ns = nJ -> x1000 = pJ
        return b[name]["power_w_estimate"]["total"] * period_ns * 1e3

    def leak_mw(name):
        return b[name]["power_w_estimate"]["leakage"] * 1e3

    nrac = b["pe"]["params"].get("NRAC", 32)
    pe_overhead = pj("pe") - nrac * pj("rac")             # LUT register + weight register of one PE, per cycle
    fifo_width = b["fifo"]["params"]["W"]
    acc_n = b["acc_bank"]["params"].get("NRAC", 32)
    leak = (args.pes * leak_mw("pe") + args.rows * leak_mw("lgu") + args.pes * leak_mw("fifo")
            + args.cols * leak_mw("acc_bank") + leak_mw("bqu"))

    v = {
        "fp16_add": pj("fp16_add"),
        "fp16_mul": pj("fp16_mul"),
        "rac_lookup": pj("rac"),
        "lut_entry_move": pe_overhead / args.lut_entries,
        "lgu_lut_build": pj("lgu"),
        "lgu_zp_extra": 0.0,
        "fifo_bit": pj("fifo") / fifo_width,
        "accum_add": pj("acc_bank") / acc_n,
        "bqu_vector": pj("bqu"),
        "static_power_mw": leak,
    }
    if "fpe_pe" in b:                                    # baselines, if synthesized
        v["fp_mac"] = pj("fpe_pe")
    if "figlut_lgu" in b:
        v["figlut_lut_build"] = pj("figlut_lgu")
    notes = {
        "fp16_add": "FP16 adder block. Used by the baselines' FP16 array (FPE, FIGLUT backend) and FIGLUT's LUT generator.",
        "fp16_mul": "FP16 multiplier block. Same users as fp16_add (+ FIGLUT post-lookup scaling).",
        "rac_lookup": "one RAC (LUT read + sign flip + FP32 accumulate) per cycle. Replaces lut_read + fp16_add.",
        "lut_entry_move": f"(PE - {nrac} x RAC) per cycle = LUT + weight registers of one PE, spread over the {args.lut_entries} entries of an average LUT (16 on the first of 4 bit-planes, else 8).",
        "lgu_lut_build": "one LGU (3 stages, z folded in) per cycle = one LUT built. Replaces 4 mul + 12 add.",
        "lgu_zp_extra": "0: the z-fold adders are inside the LGU block estimate above (activity 0.1 on all inputs).",
        "fifo_bit": f"the Weight FIFO of one PE per cycle / {fifo_width} bits. Mostly clock (internal) power of its flops.",
        "accum_add": f"accumulator bank of one column per cycle / {acc_n} FP32 adders.",
        "bqu_vector": "BQU (D = 128, 5 planes, pipelined) per cycle = one key or value head vector. Replaces compare/add/mul counts.",
        "fp_mac": "baseline FPE PE (FP16 mul + FP32 accumulate + registers) per cycle = one MAC. FPE and FIGLUT's FP backend.",
        "figlut_lut_build": "baseline FIGLUT LUT generator (14 FP16 adds, 3 stages) per cycle = one LUT.",
        "static_power_mw": "summed cell leakage of the core: 128 PE + 32 LGU + 128 FIFO + 4 acc banks + BQU. No SRAM, no clock tree.",
    }
    copied = ["compare", "lut_read", "weight_reg_bit", "sram_read_bit", "sram_write_bit", "dram_bit"]
    lines = [
        "# Per-event energies derived from synthesis (Yosys + ASAP7 7 nm RVT TT, 500 MHz),",
        "# by hardware/scripts/synth_to_energy.py from hardware/syn/results.json. Units: pJ per event (static: mW).",
        "#",
        "# ESTIMATE: block power from OpenSTA with default input activity 0.1, ideal clock,",
        "# no gate sizing, no simulation activity. Energy per event = power x 2 ns (one",
        "# operation per cycle). Rerun the script after a new synthesis run (or DC/PrimeTime).",
        "#",
        f"# Not from synthesis: {', '.join(copied)} (copied from {os.path.basename(args.ref)}).",
        "# lut_read and compare are unused here (rac_lookup and bqu_vector replace them).",
        "placeholder: false",
        "",
        "# --- From synthesis ---",
    ]
    for k, val in v.items():
        if k == "fp_mac":
            lines += ["", "# --- Baselines from synthesis (same flow) ---"]
        lines.append(f"{k}: {val:.4g}")
        lines.append(f"# ^ {notes[k]}")
    lines += ["", f"# --- Copied from {os.path.basename(args.ref)} (not synthesized) ---"]
    for k in copied:
        lines.append(f"{k}: {ref[k]}")
    with open(args.out, "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {args.out}")
    for k, val in v.items():
        print(f"  {k:<16}{val:.4g}")


if __name__ == "__main__":
    main()
