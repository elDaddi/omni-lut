"""Energy tables that also charge PEs without work (hardware/syn/clock_energy.md).

    python hardware/scripts/clock_energy.py

Registers draw clock power in every cycle, also when their PE has nothing to do. The tables
energy_synth_asap7*_mem*.yaml contain only the energy of operations, so an array that is 1.6 % used
(FP16 array, decode) costs almost nothing there. This script splits each block's Synopsys energy into
  clock      flops x energy per flop and cycle, charged for every cycle the array runs an operation
  operation  the rest: (power x recorded time - clock) / operations
and adds the energy of weights that shift down the rows. It writes <table>_clk.yaml.

Both PEs get a second weight register, which overlapped folds (fold_pipelining, the simulator's timing)
need. Charged while they work: PEs, LGUs in use (all 32 in WS, one in OS-V, Sec. IV-D), the FIFOs in OS-V,
the BQU while keys or values are written. Not charged: any clock while the array waits for DRAM.

energy_synth_asap7_mem_clk_noglitch.yaml is a check, not a main table: the same with the power that Synopsys
gives for a simulation without gate delays, so without glitches (hardware/syn/README.md).
"""
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG = os.path.join(ROOT, "hardware", "configs")
SYN = os.path.join(ROOT, "hardware", "syn")
NRAC, ENTRIES, FIFO_BITS = 32, 10, 128


def values(e3=False, power="power_mw"):
    with open(os.path.join(SYN, "results_dc.json")) as f:
        r = json.load(f)
    with open(os.path.join(SYN, "clock_energy.json")) as f:
        c = json.load(f)
    b, n, ns = r["blocks"], c["flops"], r["period_ps"] / 1000
    clk = {k: v * c["clock_fj_per_flop_cycle"] * 1e-3 for k, v in n.items()}   # pJ per cycle

    def op(block):                                    # pJ per operation without the clock
        x = b[block]
        return (x[power] * ns - clk[block]) * x["cycles"] / x["ops"]

    s = "_e3" if e3 else ""
    # the split of a PE between lookups and table register is the one of the base tables
    rac = b["rac"][power] * NRAC / b["pe"][power]
    v = {
        "rac_lookup": op("pe" + s) * rac / NRAC,
        "lut_entry_move": op("pe" + s) * (1 - rac) / ENTRIES,
        "lgu_lut_build": op("lgu" + s),
        "fifo_bit": op("fifo") / FIFO_BITS,
        "bqu_vector": op("bqu"),
        "fp_mac": op("fpe_pe"),
        "figlut_lut_build": op("figlut_lgu"),
        "pe_clock": clk[f"pe{s}_overlap"],
        "fp_pe_clock": clk["fpe_pe_overlap"],
        "lgu_clock": clk["lgu" + s],
        "figlut_lgu_clock": clk["figlut_lgu"],
        "fifo_clock": clk["fifo"],
        "bqu_clock": clk["bqu"],
        "weight_hop_bit": max(c["weight_hop_fj_per_bit"].values()) * 1e-3,
    }
    if power != "power_mw":                           # blocks whose clock is not split off
        v.update(fp16_add=b["fp16_add"][power] * ns, fp16_mul=b["fp16_mul"][power] * ns,
                 accum_add=b["acc_bank"][power] * ns / NRAC)
    return v


def write(base, glitches=True):
    v = values(e3="_e4_" in base, power="power_mw" if glitches else "power_mw_no_delays")
    with open(os.path.join(CFG, base + ".yaml")) as f:
        lines = f.read().splitlines()
    # comments that explain a replaced value go with it
    out, skip = [], False
    for x in lines:
        m = re.match(r"(\w+):", x)
        if m:
            skip = m.group(1) in v
        elif not x.startswith("# ^"):
            skip = False
        if not skip:
            out.append(x)
    body = "\n".join(out).split("\n", 2)[2] if out[0].startswith("#") else "\n".join(out)
    body = re.sub(r"\n{3,}", "\n\n", body).strip("\n")
    head = [f"# {base}.yaml with clock and weight-shift energy (hardware/syn/clock_energy.md).",
            "# Written by hardware/scripts/clock_energy.py. pJ per event, static and background in mW.", ""]
    if not glitches:
        head.insert(2, "# CHECK, not a main table: logic power simulated without gate delays, so without glitches.")
    tail = ["", "# --- Operations without clock energy, and the clock per cycle ---"] + [f"{k}: {x:.4g}" for k, x in v.items()]
    name = base + ("_clk.yaml" if glitches else "_clk_noglitch.yaml")
    with open(os.path.join(CFG, name), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(head) + body + "\n" + "\n".join(tail) + "\n")
    print("wrote", name)


if __name__ == "__main__":
    for t in ("energy_synth_asap7_mem", "energy_synth_asap7_mem_sram7", "energy_synth_asap7_e4_eb24_ab32_mem",
              "energy_synth_asap7_e4_eb24_ab32_mem_sram7"):
        if os.path.exists(os.path.join(CFG, t + ".yaml")):          # the e4 tables are on the extensions branch only
            write(t)
    write("energy_synth_asap7_mem", glitches=False)
