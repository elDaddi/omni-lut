"""DRAM and SRAM energies from named sources, and the simulator tables that use them.

    python hardware/scripts/mem_energy.py --drampower <DRAMPower build>/bin/cli   # rerun DRAMPower
    python hardware/scripts/mem_energy.py                                         # tables from results.json

DRAM: DRAMPower (github.com/tukl-msd/DRAMPower) with the currents of a Micron
LPDDR5-6400 datasheet (hardware/memory/lpddr5_6400_micron_y31m.json), one x16 die at a
time. Three command traces of about 1 ms: reads at full bandwidth, writes at full
bandwidth, and no accesses; all with refresh. Then

    read  pJ/bit = (E_read_trace  - P_idle x time) / bits + I/O energy
    write pJ/bit = (E_write_trace - P_idle x time) / bits
    background   = P_idle of the active rank + the second rank in power-down;
                   more memory (steps of 8 GB) adds two ranks in power-down

The traces open whole 2 KB pages, so the activate energy is that of streaming accesses.
DRAMPower's core energy has no I/O part; the read I/O is the datasheet's VDDQ current
(IDD4RQ). Writes are driven by the SoC, whose PHY is not counted, for reads or writes.

SRAM: "cacti" = CACTI 7.0, 32 KB, 64-bit port, 22 nm low-operating-power devices, not
scaled. "tpu" = the 7 nm value of Jouppi et al., ISCA 2021, Table 2: 8.5 pJ per 64-bit
access of a 32 KB SRAM, used for reads and writes.
"""
import argparse
import json
import os
import re
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MEM = os.path.join(ROOT, "hardware", "memory")
CFG = os.path.join(ROOT, "hardware", "configs")
SPEC = os.path.join(MEM, "lpddr5_6400_micron_y31m.json")
CACTI = os.path.join(MEM, "sram_cacti7_22nm.json")
RESULTS = os.path.join(MEM, "results.json")

DIES_PER_RANK, RANKS = 4, 2         # 64-bit package, 8 GB: 4 dies x16 = 51.2 GB/s, two ranks
IDDQ_READ, IDDQ_STANDBY = 0.106, 0.00075   # A at VDDQ (IDD4RQ typical, all other states)
TPU_PJ_PER_64B = 8.5
BASES = ("energy_synth_asap7", "energy_synth_asap7_e4_eb24_ab32")
REPLACED = ("sram_read_bit", "sram_write_bit", "dram_bit")


def trace(kind, spec, n_refresh=256):
    """Command trace of one die in bank-group mode; returns (csv text, bits moved, clock cycles)."""
    t = spec["memtimingspec"]
    out, bits, now = [], 0, 0
    bl = 2                                      # clocks of one BL16 burst (32 bytes)
    per_page = 64                               # bursts in a 2 KB page
    row = 0

    def cmd(at, name, bg=0, bank=0, col=0):
        out.append((at, name, 0, bg, bank, row, col))

    for _ in range(n_refresh):
        end = now + t["REFI"]
        cmd(now, "REFA")
        now += t["RFCab"]
        if kind == "idle":
            cmd(now, "ACT")                     # active standby: one bank stays open
            cmd(end - t["RPab"], "PREA")
        elif kind == "power_down":
            cmd(now, "PDEP")
            cmd(end - 20, "PDXP")
        else:
            op = "RD" if kind == "read" else "WR"
            tail = t["RBTP"] + bl if kind == "read" else t["WL"] + bl + 1 + t["WR"]
            pair = 0                            # two banks of different bank groups, interleaved bursts
            cmd(now, "ACT", 0, 0)
            cmd(now + 2, "ACT", 1, 0)
            now += t["RCD"] + 2
            while True:
                last = now + 2 * per_page * bl
                full = last + tail + t["RPab"] <= end
                n = 2 * per_page if full else max(0, (end - t["RPab"] - tail - now) // bl)
                for i in range(n):
                    cmd(now + i * bl, op, 2 * (pair % 2) + i % 2, pair // 2 % 4, i // 2 * 16)
                bits += n * 256
                if not full:
                    break
                nxt = pair + 1                  # open the next two pages early, close these after the last burst
                for g in (0, 1):
                    cmd(last - t["RCD"] - 2 + 2 * g, "ACT", 2 * (nxt % 2) + g, nxt // 2 % 4)
                    cmd(last + tail + g, "PRE", 2 * (pair % 2) + g, pair // 2 % 4)
                pair, now, row = nxt, last, row + 1
            cmd(end - t["RPab"], "PREA")
        now = end
    cmd(now, "END")
    rank = {"PRE": 0, "PREA": 0, "PDXP": 0}
    out.sort(key=lambda c: (c[0], rank.get(c[1], 1)))
    data = "," + "0" * 64
    text = "\n".join(",".join(map(str, c)) + (data if c[1] in ("RD", "WR") else "") for c in out)
    return text + "\n", bits, now


def run_drampower(cli, spec):
    res = {}
    with tempfile.TemporaryDirectory() as d:
        cfg = os.path.join(d, "cfg.json")
        with open(cfg, "w") as f:
            # toggle rates are required but unused: the spec's interface energies are zero
            json.dump({"useToggleRate": True, "simconfig": {"toggleRateDefinition": {
                "togglingRateRead": 0.5, "togglingRateWrite": 0.5, "dutyCycleRead": 0.5, "dutyCycleWrite": 0.5,
                "idlePatternRead": "L", "idlePatternWrite": "L"}}}, f)
        for kind in ("read", "write", "idle", "power_down"):
            text, bits, cycles = trace(kind, spec)
            csv, js = os.path.join(d, kind + ".csv"), os.path.join(d, kind + ".json")
            with open(csv, "w") as f:
                f.write(text)
            open(js, "w").close()
            subprocess.run([cli, "-m", SPEC, "-c", cfg, "-t", csv, "-j", js], check=True, stdout=subprocess.DEVNULL)
            with open(js) as f:
                e = json.load(f)
            s = cycles * spec["memtimingspec"]["tCK"]
            res[kind] = dict(core_energy_j=e["TotalEnergy"], bits=bits, seconds=s,
                             bandwidth_share=round(bits / s / 102.4e9, 4))
    return res


def closed_form(spec):
    """Check on the DRAMPower runs: (IDD4 - IDD3N) x V / bit rate, IDD3N x V."""
    p = spec["mempowerspec"]
    dom = (("1", p["vdd1"]), ("2h", p["vdd2h"]), ("2l", p["vdd2l"]))
    pw = lambda k: sum(p[k + d] * v for d, v in dom)
    return dict(read_core_pj_bit=(pw("idd4r") - pw("idd3n")) / 102.4e9 * 1e12,
                write_core_pj_bit=(pw("idd4w") - pw("idd3n")) / 102.4e9 * 1e12,
                standby_mw_per_die=pw("idd3n") * 1e3, power_down_mw_per_die=pw("idd2p") * 1e3)


def derive(runs, spec):
    vq = spec["mempowerspec"]["vddq"]
    p_idle = runs["idle"]["core_energy_j"] / runs["idle"]["seconds"]
    p_down = runs["power_down"]["core_energy_j"] / runs["power_down"]["seconds"]
    core = {k: (runs[k]["core_energy_j"] - p_idle * runs[k]["seconds"]) / runs[k]["bits"] * 1e12
            for k in ("read", "write")}
    io = (IDDQ_READ - IDDQ_STANDBY) * vq / 102.4e9 * 1e12
    q = IDDQ_STANDBY * vq
    bg = DIES_PER_RANK * (p_idle + q) + (RANKS - 1) * DIES_PER_RANK * (p_down + q)
    return dict(read_core_pj_bit=core["read"], read_io_pj_bit=io, write_core_pj_bit=core["write"],
                dram_read_bit=core["read"] + io, dram_write_bit=core["write"],
                dram_background_mw=bg * 1e3,
                dram_extra_8gb_mw=RANKS * DIES_PER_RANK * (p_down + q) * 1e3, active_die_mw=(p_idle + q) * 1e3, power_down_die_mw=(p_down + q) * 1e3)


def sram_values():
    with open(CACTI) as f:
        rows = json.load(f)["rows"]
    r = next(r for r in rows if (r["bytes"], r["port_bits"], r["devices"]) == (32768, 64, "itrs-lop"))
    tpu = TPU_PJ_PER_64B / 64
    return {"cacti": (r["read_pj"] / 64, r["write_pj"] / 64), "tpu": (tpu, tpu)}


def write_table(base, suffix, sram, sram_note, dram):
    with open(os.path.join(CFG, base + ".yaml")) as f:
        lines = [x for x in f.read().splitlines() if not re.match(r"(%s):" % "|".join(REPLACED), x)]
    logic = [x for x in lines if not x.startswith("#") or x.startswith("# ^")]
    # keep the part between the header comment and the copied block as it is
    head = [f"# {base}.yaml with the memory energies of hardware/memory/README.md.",
            "# Written by hardware/scripts/mem_energy.py; logic values unchanged. pJ per event, static and background in mW."]
    tail = ["", "# --- Memory ---",
            f"sram_read_bit: {sram[0]:.4g}", f"sram_write_bit: {sram[1]:.4g}", f"# ^ {sram_note}",
            f"dram_read_bit: {dram['dram_read_bit']:.4g}", f"dram_write_bit: {dram['dram_write_bit']:.4g}",
            f"dram_background_mw: {dram['dram_background_mw']:.4g}",
            f"dram_extra_8gb_mw: {dram['dram_extra_8gb_mw']:.4g}",
            "# ^ DRAMPower with Micron LPDDR5-6400 currents; background = standby and refresh of 8 GB, charged for the whole run,",
            "#   and of every further 8 GB in power-down when the weights and KV cache need it.",
            f"dram_bit: {dram['dram_read_bit']:.4g}",
            "# ^ only for code that does not split reads and writes (hardware/sim/pim.py)."]
    path = os.path.join(CFG, base + suffix + ".yaml")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(head + logic + tail) + "\n")
    print("wrote", os.path.relpath(path, ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drampower", help="DRAMPower's command line program; without it the saved runs are used")
    a = ap.parse_args()
    with open(SPEC) as f:
        spec = json.load(f)["memspec"]
    if a.drampower:
        runs = run_drampower(os.path.abspath(a.drampower), spec)
    else:
        with open(RESULTS) as f:
            runs = json.load(f)["drampower_runs_one_die"]
    dram, sram = derive(runs, spec), sram_values()
    res = dict(drampower_runs_one_die=runs, closed_form_check=closed_form(spec), dram=dram,
               sram_pj_bit={k: dict(read=v[0], write=v[1]) for k, v in sram.items()})
    with open(RESULTS, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)
        f.write("\n")
    for part in ("closed_form_check", "dram", "sram_pj_bit"):
        print(part, json.dumps(res[part], indent=1))
    for base in BASES:
        write_table(base, "_mem", sram["cacti"], "CACTI 7.0, 32 KB, 64-bit port, 22 nm, not scaled.", dram)
        write_table(base, "_mem_sram7", sram["tpu"], "7 nm, 32 KB, 64-bit access: Jouppi et al., ISCA 2021, Table 2.", dram)


if __name__ == "__main__":
    main()
