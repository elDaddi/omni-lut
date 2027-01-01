"""Energy of a whole run with the option ZP_END (zero point added at the end, hardware/syn/zp_end.md).

    python hardware/scripts/zp_end_energy.py              OPT-6.7B, 8,192 input and 512 output tokens
    python hardware/scripts/zp_end_energy.py --no-delays  the same without glitches (check)

Old and new blocks were measured with Synopsys on the same recorded inputs (hardware/syn/zp_end.json). The
energy table of the default design comes from other recordings, so its PE and LGU values are multiplied by
new / old. The ratio depends on the operation: weights and Q.K^T in prefill, P.V in prefill, decode.
The z term (dot product and running sum) is charged to every table, also where it is left out (Q.K^T)
or reused (later column tiles), so the saving is slightly too small.

Also writes energy_synth_asap7_mem_clk_zp_end.yaml for other scripts: one table with the mean prefill ratios.
"""
import argparse
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "hardware"))
from sim import simulate                  # noqa: E402
from sim.config import load_config        # noqa: E402
from sim.energy import EnergyTable        # noqa: E402

CFG = os.path.join(ROOT, "hardware", "configs")
NEW = "energy_synth_asap7_mem_clk_zp_end.yaml"


def ratios(no_delays=False):
    """recording -> (PE new / old, LGU with z adder new / old)"""
    with open(os.path.join(ROOT, "hardware", "syn", "zp_end.json")) as f:
        m = json.load(f)["pj_per_table" + ("_no_delays" if no_delays else "")]
    return {k: (v["pe_zp_end"] / v["pe"], (v["lgu_zp_end"] + v["zp_chain"]) / v["lgu"])
            for k, v in m.items() if "pe_zp_end" in v}


def scaled(base, pe, lgu):
    t = dict(base)
    # the whole PE scales with one ratio; a table load is 8 entries instead of 10 on average
    for k, r in (("rac_lookup", pe), ("pe_clock", pe), ("lut_entry_move", pe * 10 / 8),
                 ("lgu_lut_build", lgu), ("lgu_clock", lgu)):
        t[k] = float(f"{t[k] * r:.4g}")
    t["lgu_zp_extra"] = 0                     # inside lgu_lut_build
    return t


def run_pair(no_delays=False, config="omni_opt6.7b.yaml"):
    """(default, zp_end) simulator results"""
    name = "energy_synth_asap7_mem_clk%s.yaml" % ("_noglitch" if no_delays else "")
    with open(os.path.join(CFG, name)) as f:
        base = yaml.safe_load(f)
    tables = {k: EnergyTable(scaled(base, *r), f"{name} x {k}") for k, r in ratios(no_delays).items()}
    original = simulate._simulate_op

    def per_op(op, model, cfg, etable, dataflow):
        key = "decode_w" if op.phase == "decode" else "prefill_pv" if op.name.startswith("av") else "prefill_w"
        t = tables[key]
        bg = etable.get("dram_background_mw")         # may have been raised for large runs
        return original(op, model, cfg, EnergyTable(dict(t.values, dram_background_mw=bg), t.source), dataflow)

    out = []
    for zp_end in (False, True):
        c = load_config(os.path.join(CFG, config))
        c.hardware.zp_end, c.energy = zp_end, os.path.join(CFG, name)
        simulate._simulate_op = per_op if zp_end else original
        try:
            out.append(simulate.run(c))
        finally:
            simulate._simulate_op = original
    return base, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-delays", action="store_true")
    a = ap.parse_args()
    base, (old, new) = run_pair(a.no_delays)
    if not a.no_delays:
        r = ratios()
        mean = [(r["prefill_w"][i] + r["prefill_pv"][i]) / 2 for i in (0, 1)]
        with open(os.path.join(CFG, NEW), "w") as f:
            f.write("# energy_synth_asap7_mem_clk.yaml for the option zp_end: PE and LGU x the mean Synopsys ratios of prefill.\n"
                    "# Written by hardware/scripts/zp_end_energy.py, which itself uses a ratio per operation.\n")
            yaml.safe_dump(scaled(base, *mean), f, sort_keys=False)
    print(f"{'':10}{'cycles':>28}{'energy J':>20}{'saved':>8}")
    tot = [0.0, 0.0]
    for phase in ("prefill", "decode"):
        p, q = getattr(old, phase), getattr(new, phase)
        for k in p.energy_pj:
            x, y = p.energy_pj[k] * 1e-12, q.energy_pj[k] * 1e-12
            if x or y:
                print(f"  {k:12}{'':26}{x:10.2f}{y:10.2f}{x - y:8.2f}")
        x, y = p.energy_j, q.energy_j
        tot[0] += x
        tot[1] += y
        print(f"{phase:10}{p.latency_cycles:14.0f}{q.latency_cycles:14.0f}{x:10.2f}{y:10.2f}{1 - y / x:8.1%}")
    print(f"{'total':38}{tot[0]:10.2f}{tot[1]:10.2f}{1 - tot[1] / tot[0]:8.1%}")


if __name__ == "__main__":
    main()
