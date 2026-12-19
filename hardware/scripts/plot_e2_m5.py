"""Figure for the E2 + M5 study: decode throughput and decode energy per token,
relative to the paper's batch-1 Omni-LUT, for batch 1/4/16/64.

    python hardware/scripts/plot_e2_m5.py results/extensions/e2_m5_pratyush.json \
        --model opt-6.7b --kv 4 --out results/extensions/fig_e2_m5_opt6.7b

Bars whose KV cache + W4 weights exceed --dram-gb are hatched (would not fit
an edge LPDDR5 part of that size).
"""
import argparse
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = [("paper-batched", "Paper dataflow (OS-V decode)", "#257de0"),
          ("M5", "M5: per-kernel WS/OS-V switch", "#f47230"),
          ("E2+M5", "E2 + M5 (head-parallel OS-V)", "#00b894")]
WEIGHTS_GB = {"opt-6.7b": 3.5, "llama2-7b": 3.5}    # W4 BCQ weights incl. scales, approx.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("--model", default="opt-6.7b")
    ap.add_argument("--kv", type=int, default=4)
    ap.add_argument("--dram-gb", type=float, default=16.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = [r for r in json.load(open(a.json)) if r["model"] == a.model and r["kv"] == a.kv]
    for r in rows:
        if r["batch"] == 1 and r["variant"] == "paper":
            r2 = dict(r, variant="paper-batched")
            rows.append(r2)
    ctxs = sorted({r["t_in"] for r in rows})
    batches = sorted({r["batch"] for r in rows})
    get = {(r["t_in"], r["batch"], r["variant"]): r for r in rows}

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, axes = plt.subplots(2, len(ctxs), figsize=(4.2 * len(ctxs), 6.2), squeeze=False)
    metrics = [("speedup_tok_s", "Decode throughput vs paper, batch 1 (x)"),
               ("energy_x_per_tok", "Decode energy per token, reduction (x)")]
    w = 0.26
    out_rows = []
    for i, (key, ylab) in enumerate(metrics):
        for j, t in enumerate(ctxs):
            ax = axes[i][j]
            for k, (v, lab, col) in enumerate(SERIES):
                for bi, b in enumerate(batches):
                    r = get.get((t, b, v))
                    if r is None:
                        continue
                    x = bi + (k - 1) * w
                    too_big = r["kv_cache_gb"] + WEIGHTS_GB.get(a.model, 3.5) > a.dram_gb
                    ax.bar(x, r[key], w - 0.03, color=col, edgecolor="white", linewidth=0.8,
                           hatch="////" if too_big else None, label=lab if bi == 0 else None)
                    ax.text(x, r[key], f"{r[key]:.1f}", ha="center", va="bottom", fontsize=7, color="#191919")
                    if i == 0:
                        out_rows.append(dict(model=a.model, kv=a.kv, t_in=t, batch=b, variant=v,
                                             speedup_tok_s=round(r["speedup_tok_s"], 3),
                                             energy_x_per_tok=round(r["energy_x_per_tok"], 3),
                                             energy_x_per_req=round(r["energy_x_per_req"], 3),
                                             tok_per_s=round(r["tok_per_s"], 2),
                                             mj_per_token=round(r["mj_per_token"], 2),
                                             ms_per_step=round(r["ms_per_token"], 2),
                                             kv_cache_gb=round(r["kv_cache_gb"], 2), fits_dram=not too_big))
            ax.axhline(1.0, color="#999999", linewidth=0.8, zorder=0)
            ax.set_xticks(range(len(batches)))
            ax.set_xticklabels([f"B={b}" for b in batches])
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
            ax.set_axisbelow(True)
            if j == 0:
                ax.set_ylabel(ylab)
            ax.set_title(f"{a.model.upper()}, KV{a.kv}, {t} in / {rows[0]['t_out']} out", fontsize=9)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.text(0.5, 0.005, f"Hatched: KV cache + weights > {a.dram_gb:g} GB DRAM. "
             "Baseline = paper Omni-LUT at batch 1 (broadcast OS-V decode).",
             ha="center", fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(a.out + ".png", dpi=200)
    with open(a.out + ".csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        wr.writeheader()
        wr.writerows(out_rows)
    print("wrote", a.out + ".png")


if __name__ == "__main__":
    main()
