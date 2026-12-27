"""E2's skip rule against the simpler rule of the E2 simple version (not the default).

    python hardware/scripts/sim_e2_rules.py --json results/extensions/e2_rules.json

  bound  (used)   drop a token when its score so far plus the most its unread key
                  planes can add is still tau below the best guaranteed score
  final           read every key plane, drop a token when score < best score - tau

Same design, workloads and energy tables as sim_combinations.py (OPT-6.7B, W4,
512 output tokens, one request), relative to the paper's design with KV4. The
hardware reads every key plane with both rules. Skip shares are read from
results/extensions/hpc18_e1e2e3_prajna.log: OPT-6.7B, full WikiText-2 test set in
windows of 2,048 tokens, tau = 8, applied to every context length. The rows of the
bound rule match sim_combinations.py.
"""
import argparse
import json
import os

from sim_combinations import CONTEXTS, ENERGY, ROOT, decode_kv_bytes, e12, load_config, make_config, run

LOG = os.path.join(ROOT, "results", "extensions", "hpc18_e1e2e3_prajna.log")
SETTINGS = {"KV4+E2": ("2", "bound"), "KV4+E2 final": ("2", "final"),
            "E1+E2": ("12", "bound"), "E1+E2 final": ("12", "final")}


def measured_shares(model="opt-6.7b"):
    """Share of value rows skipped per (extensions, rule): the log's rows without table arithmetic."""
    share = {}
    for line in open(LOG, encoding="utf-8"):
        if line.startswith("RESULT ppl"):
            _, name, setting, tables, skipped = [x.strip() for x in line.split("|")][:5]
            if name == model and tables == "-" and setting in SETTINGS:
                share[SETTINGS[setting]] = float(skipped)
    return share


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", help="also write all rows to this file")
    a = ap.parse_args()
    a.json = a.json and os.path.abspath(a.json)
    os.chdir(ROOT)
    share = measured_shares()

    def simulate(combo, context, energy, rule=None):
        c = make_config(combo, context, energy, 1)
        if rule:
            c["quant"].update(e3_v_skip=share[combo, rule], e2_rule=rule)
        cfg = load_config(c)
        r = run(cfg)
        return dict(dec=r.decode.latency_cycles, tot=r.total.latency_cycles, j=r.total.energy_j,
                    kv=decode_kv_bytes(r), mm2=e12.added_mm2(cfg.quant) if rule else 0.0)

    rows = []
    print(f"{'input':>6} {'':8} {'rule':6} {'rows skipped':>12} {'decode':>8} {'whole run':>10} "
          f"{'energy, assumed':>16} {'energy, synth.':>15} {'KV bytes':>9} {'logic mm2':>10}")
    for t in CONTEXTS:
        base = {e: simulate("", t, e) for e in ENERGY}
        for combo in ("2", "12"):
            for rule in ("bound", "final"):
                r = {e: simulate(combo, t, e, rule) for e in ENERGY}
                x, b = r["assumed"], base["assumed"]
                row = dict(context=t, extensions=[f"E{c}" for c in combo], rule=rule,
                           v_rows_skipped=share[combo, rule], decode_speedup=round(b["dec"] / x["dec"], 4),
                           total_speedup=round(b["tot"] / x["tot"], 4), kv_bytes_rel=round(x["kv"] / b["kv"], 4),
                           added_mm2=round(x["mm2"], 4),
                           **{f"energy_change_{e}": round(r[e]["j"] / base[e]["j"] - 1, 4) for e in ENERGY})
                rows.append(row)
                print(f"{t:>6} {' + '.join(row['extensions']):8} {rule:6} {row['v_rows_skipped']:>12.1%} "
                      f"{row['decode_speedup']:>7.2f}x {row['total_speedup']:>9.2f}x "
                      f"{row['energy_change_assumed']:>16.1%} {row['energy_change_synthesis']:>15.1%} "
                      f"{row['kv_bytes_rel']:>8.2f}x {row['added_mm2']:>10.4f}")
    if a.json:
        with open(a.json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(rows, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
