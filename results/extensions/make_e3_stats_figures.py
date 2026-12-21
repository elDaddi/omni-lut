"""E3 follow-up: plot the LUT entry statistics of software/scripts/e3_lut_stats.py.

    python results/extensions/make_e3_stats_figures.py [results/extensions/e3_lut_stats_opt1.3b.json]
-> results/extensions/figures/fig_e3_lut_stats.png
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
COL = {"QK": "#257de0", "PV": "#f47230", "AW": "#00b894"}
NAME = {"QK": "Q·Kᵀ", "PV": "P·V", "AW": "act × weight"}
PANELS = [("entry_rel_row", "entry / largest entry of its row", "a"),
          ("table_rel_row", "largest entry of a table / of its row", "b"),
          ("entry_rel_table", "entry / largest entry of its table", "c"),
          ("bound_slack", "E3 bound-rule bound / true row maximum", "d")]


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "e3_lut_stats_opt1.3b.json")
    d = json.load(open(path))
    b = d["bins"]
    x = np.arange(b["lo"], b["hi"], b["step"]) + b["step"] / 2
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.2))
    for ax, (key, title, tag) in zip(axs.flat, PANELS):
        for kind in ("QK", "PV", "AW"):
            h = np.array(d["hist"].get(f"{kind}|{key}", []), float)
            if h.size == 0 or h.sum() == 0:
                continue
            ax.plot(x, h / h.sum() / b["step"], color=COL[kind], lw=2, label=NAME[kind])
        ax.set_title(f"({tag}) {title}", fontsize=10, loc="left")
        ax.set_xlabel("log2" if key != "bound_slack" else "log2 (bits wasted)")
        ax.set_ylabel("density per binade")
        ax.grid(alpha=0.25, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        lo = -26 if key != "bound_slack" else -0.5
        hi = 1 if key != "bound_slack" else 10
        if key == "entry_rel_table":
            lo = -12
        ax.set_xlim(lo, hi)
    axs[0, 0].legend(frameon=False)
    s = d["summary"]
    fig.suptitle("OPT-1.3B LUT entries (KV4 BCQ AS25, W4; 6 layers): nonzero entries only. "
                 f"AW: {100 * s['AW']['frac_tables_below_2^-16']:.0f}% of tables are all zero (fc2 after ReLU)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = os.path.join(HERE, "figures", "fig_e3_lut_stats.png")
    fig.savefig(out, dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
