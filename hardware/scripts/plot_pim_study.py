"""Figure for the PIM study: speedup and energy gain per decode token vs
Omni-LUT, for batch 1 and 16, at 2K / 8K / 32K context.

    python hardware/scripts/plot_pim_study.py results/extensions/pim/pim_study.json \
        --model opt-6.7b --out results/extensions/pim/fig_pim_opt-6.7b.png
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SHOW = [("omni+e2", "Omni-LUT + E2", "#257de0"),
        ("pim", "Option 1: Q·Kᵀ in banks", "#f47230"),
        ("pim+e2", "Option 1 + E2 in banks", "#00b894"),
        ("pimfull+e2", "Q·Kᵀ and P·V in banks + E2", "#f2a600")]
SHOW_BASELINES = [("pim-fp16", "PIM FP16 KV, MACs (AttAcc-style)", "#257de0"),
                  ("pim-int4", "PIM 4-bit KV, MACs (P3-LLM-style)", "#f47230"),
                  ("pim-int4+e2", "PIM 4-bit KV, MACs + E2", "#00b894"),
                  ("pimfull+e2", "Ours: bit-plane LUTs in banks + E2", "#f2a600")]
INK, INK2, GRID = "#1f1f1f", "#5f5f5f", "#e6e6e6"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("--model", default="opt-6.7b")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default=None)
    ap.add_argument("--baselines", action="store_true", help="compare with the PIM baselines")
    a = ap.parse_args()
    rows = [r for r in json.load(open(a.json))["rows"] if r["model"] == a.model]
    ctxs = sorted({r["ctx"] for r in rows})
    batches = sorted({r["batch"] for r in rows})
    fig, axes = plt.subplots(2, len(batches), figsize=(5.2 * len(batches), 7.2), sharey="row")
    show = SHOW_BASELINES if a.baselines else SHOW
    w = 0.8 / len(show)
    for ci, B in enumerate(batches):
        for ri, (key, ylab) in enumerate([("speedup", "Decode tokens/s vs Omni-LUT"),
                                          ("energy_gain", "Energy per token, Omni-LUT / this")]):
            ax = axes[ri][ci]
            for vi, (v, lab, col) in enumerate(show):
                xs, ys, fits = [], [], []
                for i, T in enumerate(ctxs):
                    r = next(x for x in rows if x["batch"] == B and x["ctx"] == T and x["variant"] == v)
                    xs.append(i - 0.4 + w * (vi + 0.5))
                    ys.append(r[key])
                    fits.append(r["fits_16gb"])
                bars = ax.bar(xs, [y - 1 for y in ys], bottom=1, width=w - 0.02, color=col, label=lab,
                              edgecolor="white", linewidth=1)
                for b, y, ok in zip(bars, ys, fits):
                    if not ok:
                        b.set_hatch("///")
                        b.set_edgecolor("white")
                    ax.text(b.get_x() + b.get_width() / 2, y + 0.03, f"{y:.2f}", ha="center", va="bottom",
                            fontsize=7.5, color=INK)
            ax.axhline(1, color=INK2, lw=1)
            ax.set_xticks(range(len(ctxs)))
            ax.set_xticklabels([f"{T // 1024}K" for T in ctxs], color=INK)
            ax.set_xlabel("Context length", color=INK2)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(GRID)
            ax.tick_params(colors=INK2)
            if ci == 0:
                ax.set_ylabel(ylab, color=INK)
            if ri == 0:
                ax.set_title(f"Batch {B}", color=INK, fontsize=11)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=2, frameon=False, fontsize=9)
    fig.text(0.5, 0.005, "1.00 = Omni-LUT (KV4, E4 batched decode). Hatched: KV cache + weights exceed 16 GB LPDDR5.",
             ha="center", fontsize=8, color=INK2)
    fig.suptitle(a.title or f"{a.model}: decode attention next to the DRAM banks (first-order)", y=0.995,
                 color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.02, 1, 0.9))
    fig.savefig(a.out, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
