"""Energy table and whole-run comparison of the option ZP_END (zero point added at the end, hardware/syn/zp_end.md).

    python hardware/scripts/zp_end_energy.py              writes energy_synth_asap7_mem_clk_zp_end.yaml, prints OPT-6.7B 8K/512

Both designs were synthesized with the open-source tools and simulated on the same recorded inputs. Their
energy ratios (hardware/syn/zp_end.json) scale the Synopsys values of the default design, so the new
table is an ESTIMATE until the new blocks have been through Synopsys.
"""
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "hardware"))
from sim.config import load_config        # noqa: E402
from sim.simulate import run              # noqa: E402

CFG = os.path.join(ROOT, "hardware", "configs")
BASE = "energy_synth_asap7_mem_clk.yaml"
NEW = "energy_synth_asap7_mem_clk_zp_end.yaml"


def table():
    with open(os.path.join(CFG, BASE)) as f:
        t = yaml.safe_load(f)
    with open(os.path.join(ROOT, "hardware", "syn", "zp_end.json")) as f:
        m = json.load(f)
    # the whole PE scales with one ratio: lookups, clock and the table load per cycle (10 -> 8 entries on average)
    p = m["pe_energy_ratio"]
    t["rac_lookup"] *= p
    t["pe_clock"] *= p
    t["lut_entry_move"] *= p * 10 / 8
    t["lgu_lut_build"] *= m["lgu_energy_ratio"]
    t["lgu_clock"] *= m["lgu_energy_ratio"]
    # z term: product a . zp and its addition to the running sum
    t["lgu_zp_extra"] = m["z_term_ratio"] * (t_base("lgu_lut_build") + t_base("lgu_clock"))
    return {k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in t.items()}


def t_base(key):
    with open(os.path.join(CFG, BASE)) as f:
        return yaml.safe_load(f)[key]


def main():
    path = os.path.join(CFG, NEW)
    with open(path, "w") as f:
        f.write(f"# {BASE} for the option zp_end. ESTIMATE: Synopsys values x energy ratios of the open-source flow.\n"
                "# Written by hardware/scripts/zp_end_energy.py. pJ per event, static and background in mW.\n")
        yaml.safe_dump(table(), f, sort_keys=False)
    rows = []
    for zp_end, e in ((False, BASE), (True, NEW)):
        c = load_config(os.path.join(CFG, "omni_opt6.7b.yaml"))
        c.hardware.zp_end = zp_end
        c.energy = os.path.join(CFG, e)
        r = run(c)
        rows.append((r.prefill, r.decode))
    print(f"{'':10}{'cycles':>28}{'energy J':>20}{'saved':>8}")
    tot = [0.0, 0.0]
    for i, phase in enumerate(("prefill", "decode")):
        a, b = rows[0][i], rows[1][i]
        for k in a.energy_pj:
            x, y = a.energy_pj[k] * 1e-12, b.energy_pj[k] * 1e-12
            if x or y:
                print(f"  {k:12}{'':26}{x:10.2f}{y:10.2f}{x - y:8.2f}")
        x, y = a.energy_j, b.energy_j
        tot[0] += x
        tot[1] += y
        print(f"{phase:10}{a.latency_cycles:14.0f}{b.latency_cycles:14.0f}{x:10.2f}{y:10.2f}{1 - y / x:8.1%}")
    print(f"{'total':38}{tot[0]:10.2f}{tot[1]:10.2f}{1 - tot[1] / tot[0]:8.1%}")


if __name__ == "__main__":
    main()
