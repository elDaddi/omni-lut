"""Figures for the extension studies (extensions branch).

    python results/extensions/make_ext_figures.py     # -> results/extensions/figures/

Inputs are the result rows in results/extensions/ (V-row skipping, batched decode)
and, for the elastic bit-plane and synthesis figures, the measured numbers quoted in
the README (they come from several logs: e1_e7, s3_*, s4_e1, hpc7-9, hpc13, hpc14, e4_*).
"""
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.labelcolor": "#333",
                     "xtick.color": "#444", "ytick.color": "#444"})
ACC = "#c4581a"   # ours
DARK = "#12355b"
G1, G2, G3 = "#6b6b6b", "#a3a3a3", "#cfcfcf"


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", os.path.relpath(path, os.path.dirname(os.path.dirname(HERE))))


# ------------------------------------------------------------ E1: elastic bit-planes (hand-set and auto-tuned policy)
def fig_e1():
    """Perplexity vs average K/V bits: elastic planes (hand-set and auto-tuned) vs static policies."""
    data = {
        "OPT-1.3B": dict(kv3=15.27, kv4=14.73,
                         e1=[(3.16, 14.980), (3.25, 14.917), (3.38, 14.829)],
                         tuned=[(3.152, 14.914), (3.198, 14.869)],
                         layer=[(3.167, 15.148), (3.25, 15.075), (3.375, 14.983)],
                         head=[(3.167, 15.156), (3.25, 15.046)],
                         asbit=[(3.25, 15.036)]),
        "OPT-6.7B": dict(kv3=11.304, kv4=10.920,
                         # first point E1 alone (hpc14), the other two with E2 on top (hpc7)
                         e1=[(3.16, 11.039), (3.25, 11.020), (3.38, 10.954)],
                         layer=[(3.156, 11.304), (3.25, 11.266), (3.375, 11.196)],
                         head=[(3.156, 11.284), (3.25, 11.206)]),
        "LLaMA2-7B": dict(kv3=5.874, kv4=5.628,
                          e1=[(3.16, 5.681), (3.25, 5.674), (3.38, 5.624)],
                          tuned=[(3.151, 5.620), (3.205, 5.606)],
                          layer=[(3.25, 5.838)],
                          head=[(3.156, 5.855), (3.25, 5.826)],
                          asbit=[(3.25, 5.865)]),
    }
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, (name, d) in zip(axs, data.items()):
        for k in ("kv3", "kv4"):
            ax.axhline(d[k], color=G2, lw=1, ls="--")
            low = (name, k) == ("LLaMA2-7B", "kv4")      # there the E1 line crosses the KV4 line
            ax.text(3.345 if low else 3.395, d[k], f"uniform {k.upper()} {d[k]:.2f}", ha="right",
                    va="top" if low else "bottom",
                    fontsize=8.5, color=G1)

        def pl(key, label, **kw):
            if key in d:
                x, y = zip(*d[key])
                ax.plot(x, y, label=label, **kw)
        pl("layer", "static, per layer", color=G1, marker="s", ms=5, lw=1.2)
        pl("head", "static, per head", color=G2, marker="^", ms=6, lw=1.2)
        pl("asbit", "static, per channel (AS-Bit 50%)", color=G1, marker="D", ms=5, lw=0, mfc="white")
        pl("e1", "E1, hand-set policy", color=ACC, marker="o", ms=6, lw=1.6, ls="--", mfc="white", alpha=0.85)
        pl("tuned", "E1, auto-tuned policy", color=ACC, marker="*", ms=13, lw=2.4)
        if "tuned" in d:
            # arrow from each hand-set point to the auto-tuned pick of the same bit budget
            for (xh, yh), (xt, yt) in zip(d["e1"], d["tuned"]):
                ax.annotate("", xy=(xt, yt), xytext=(xh, yh),
                            arrowprops=dict(arrowstyle="->", color=ACC, lw=1.1, shrinkA=4, shrinkB=6))
                mx, my = (xh + xt) / 2, (yh + yt) / 2
                ax.text(mx + 0.004, my, f"{yt - yh:+.2f}".replace("-", "\u2212"), fontsize=9,
                        color=ACC, va="top", ha="left", fontweight="bold")
        else:
            ax.text(0.03, 0.12, "no auto-tuned policy for this model", transform=ax.transAxes,
                    fontsize=8, color=G1)
        ax.set_title(name + ", WikiText-2", fontsize=10.5, color="#222")
        ax.set_xlabel("average K/V bits per element (2K cache)")
        ax.set_xlim(3.13, 3.40)
        ax.grid(axis="y", color="#eee")
    axs[0].set_ylabel("perplexity (lower is better)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    save(fig, "fig_e1_elastic_planes.png")


# ------------------------------------------------------------ E2: value-row skipping
def fig_e2():
    """Share of P·V value rows skipped per threshold tau, with the resulting perplexity."""
    rows = [json.loads(line) for line in open(os.path.join(HERE, "e3_vskip_asbit50_opt1.3b.jsonl"))
            if line.strip()]
    base = {4: 14.73, 3: 15.27}
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, b in zip(axs, (4, 3)):
        rr = [r for r in rows if r["k_bits"] == b and r.get("e3_tau")]
        rr.sort(key=lambda r: (r.get("e3_mass_cap") is not None, r["e3_tau"]))
        labels = ["no skipping"] + [f"τ = {r['e3_tau']}" + ("\ncap 1%" if r.get("e3_mass_cap") else "")
                                    for r in rr]
        skip = [0.0] + [100 * r["e3_v_rows_skipped"] for r in rr]
        ppl = [base[b]] + [r["ppl"] for r in rr]
        x = np.arange(len(labels))
        ax.bar(x, skip, 0.55, color=[G3] + [ACC] * len(rr))
        for xi, s_, p_ in zip(x, skip, ppl):
            ax.text(xi, s_ + 1.5, f"{s_:.0f}% skipped\nPPL {p_:.2f}", ha="center", fontsize=8.5)
        ax.set_xticks(x, labels, fontsize=8.5)
        ax.set_ylim(0, 72)
        ax.set_title(f"OPT-1.3B KV{b}, WikiText-2 (no-skip PPL {base[b]:.2f})", fontsize=10.5, color="#222")
        ax.grid(axis="y", color="#eee")
    axs[0].set_ylabel("value rows skipped in P·V (%)")
    fig.tight_layout()
    save(fig, "fig_e2_value_skip.png")


def fig_e2_bound():
    """Illustration of the bound: a token whose upper bound is below m - tau leaves the softmax."""
    s1 = np.array([6.0, 1.5, -2.0, 4.8, 0.5, -4.0, 3.0, -1.0, 5.5, -3.0])
    s2 = s1 + np.array([0.4, -0.6, 0.3, -0.2, 0.5, -0.3, 0.2, -0.4, 0.1, 0.3])
    tau = 2.0
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.5), sharey=True)
    for ax, (s, U, title) in zip(axs, [(s1, 3.0, "after key plane 1 (U = 3.0)"),
                                       (s2, 1.2, "after key plane 2 (U = 1.2)")]):
        m = np.max(s - U)
        thr = m - tau
        for i, v in enumerate(s):
            dead = (v + U < thr) or (U < 3 and s1[i] + 3.0 < np.max(s1 - 3.0) - tau)
            c = G2 if dead else DARK
            ax.plot([i, i], [v - U, v + U], color=c, lw=6, alpha=0.35 if dead else 0.55, solid_capstyle="butt")
            ax.plot(i, v, "o", color=G2 if dead else ACC, ms=5)
            if dead:
                ax.text(i, v - U - 0.75, "skip", ha="center", fontsize=8.5, color="#555")
        ax.axhline(m, color=DARK, lw=1, ls="--")
        ax.text(9.75, m, "m", ha="left", va="center", clip_on=False, fontsize=8.5, color=DARK)
        ax.axhline(thr, color=ACC, lw=1.3)
        ax.text(9.75, thr, "m − τ", ha="left", va="center", clip_on=False, fontsize=8.5, color=ACC)
        ax.set_title(title, fontsize=10.5)
        ax.set_xticks(range(10), [f"t{i}" for i in range(10)], fontsize=8.5)
        ax.set_xlim(-0.6, 9.6)
    axs[0].set_ylabel("score (partial sum ± U)")
    fig.tight_layout()
    save(fig, "fig_e2_bound.png")


# ------------------------------------------------------------ E1 + E2 energy (simulator)
def fig_energy():
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    ctx = ["2K", "8K", "32K"]
    ours = [0.97, 0.92, 0.83]       # as the RTL builds it (e12_hw: logic, leakage, every key plane read)
    x = np.arange(3)
    w = 0.36
    ax.bar(x - w / 2, [1, 1, 1], w, color=G3, label="uniform KV4 (paper)")
    ax.bar(x + w / 2, ours, w, color=ACC, label="KV3 + E1 elastic + E2 value skipping (RTL)")
    for xi, v in zip(x, ours):
        ax.text(xi + w / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x, [c + " context" for c in ctx])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("total energy vs KV4")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.16))
    ax.grid(axis="y", color="#eee")
    fig.tight_layout()
    save(fig, "fig_e1e2_energy.png")


# ------------------------------------------------------------ E3: integer LUT datapath
def fig_e4():
    """ASAP7 synthesis and simulator, integer LUT (EB 24 / AB 32) relative to the FP16-LUT datapath."""
    items = [("RAC area\n167.9 → 66.4 µm²", 66.4 / 167.9),
             ("32×4 core area\n0.963 → 0.504 mm²", 0.504 / 0.963),
             ("core power", 0.48),
             ("RAC critical path\n4.7 → 1.1 ns", 1.1 / 4.7),
             ("total energy, OPT-6.7B\n8K in / 512 out, batch 1", 0.86)]
    fig, ax = plt.subplots(figsize=(8.4, 3.0))
    x = np.arange(len(items))
    w = 0.36
    ax.bar(x - w / 2, [1] * len(items), w, color=G3, label="FP16 LUT entries + FP32 RAC (paper)")
    ax.bar(x + w / 2, [v for _, v in items], w, color=ACC, label="E3 integer entries + integer RAC")
    for xi, (_, v) in zip(x, items):
        ax.text(xi + w / 2, v + 0.02, f"{v:.2f}×", ha="center", fontsize=9)
    ax.set_xticks(x, [k for k, _ in items], fontsize=8.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("relative to paper datapath")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.15))
    ax.grid(axis="y", color="#eee")
    fig.tight_layout()
    save(fig, "fig_e3_integer_lut.png")


# ------------------------------------------------------------ E4: batched decode
def fig_e5():
    rows = list(csv.DictReader(open(os.path.join(HERE, "fig_e2_m5_opt-6.7b.csv"))))
    lab = {"paper-batched": "paper dataflow (OS-V decode)", "M5": "E4 per-kernel WS/OS/OS-V switch",
           "E2+M5": "+ head-parallel P·V"}
    col = {"paper-batched": G3, "M5": G1, "E2+M5": ACC}
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
    for ax, t in zip(axs, ["1024", "8192"]):
        for i, v in enumerate(["paper-batched", "M5", "E2+M5"]):
            rr = sorted((r for r in rows if r["t_in"] == t and r["variant"] == v), key=lambda r: int(r["batch"]))
            xs = np.arange(len(rr)) + (i - 1) * 0.27
            for xx, r in zip(xs, rr):
                fits = r["fits_dram"] == "True"
                sp = float(r["speedup_tok_s"])
                ax.bar(xx, sp, 0.27, color=col[v], hatch=None if fits else "////", edgecolor="white",
                       label=lab[v] if r["batch"] == "1" else None)
                ax.text(xx, sp + 0.08, f"{sp:.1f}", ha="center", fontsize=7.5)
        ax.set_xticks(np.arange(4), ["B=1", "B=4", "B=16", "B=64"])
        ax.set_title(f"OPT-6.7B, KV4, {t} in / 512 out", fontsize=10)
        ax.grid(axis="y", color="#eee")
    axs[0].set_ylabel("decode tokens/s vs paper, B=1")
    h, lab_ = axs[0].get_legend_handles_labels()
    fig.legend(h, lab_, loc="upper center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "fig_e4_batched_decode.png")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (fig_e1, fig_e2, fig_e2_bound, fig_energy, fig_e4, fig_e5):
        f()
