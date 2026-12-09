"""Result figures: our reproduction next to the Omni-LUT paper's numbers.

    python scripts/make_figures.py                      # all five figures -> figures/
    python scripts/make_figures.py --only ppl area      # a subset
    python scripts/make_figures.py --zeroshot-log job.out   # add zero-shot rows from a log

Figures (PNG, 16:9, 200 dpi) and a CSV of the numbers behind each one:
  fig1_ppl_opt1.3b.png       WikiText-2 PPL, OPT-1.3B: KV4/KV3/W4KV4 x BCQ/BC-UQ keys
  fig2_zeroshot_opt6.7b.png  PIQA / WinoGrande / HellaSwag, OPT-6.7B
  fig3_area.png              32x4 core area: Yosys + ASAP7 vs paper Table VII
  fig4_energy.png            energy and TOPS/W vs FPE and FIGLUT (Table VI, Fig. 11b, Fig. 12)
  fig5_llama2-7b.png         LLaMA2-7B: WikiText-2 PPL and zero-shot average (Tables II, III)

Where our numbers come from (re-run this script after any of them changes):
  fig1  results/a1_naive_uniform.jsonl (FP16), results/a3_omni_opt1.3b.jsonl,
        results/a6_w4g64_opt1.3b.jsonl, results/bcq_gap_opt1.3b.jsonl. "Ours" = the
        current defaults (calibration keep_first 1, BCQ key offset at the BC-UQ
        midpoint, label "-zpmid"); rows with other settings are not plotted.
  fig2  results/a6_zeroshot_opt6.7b.jsonl, plus any --zeroshot-log file (the JSON or
        "RESULT ... | <config>" lines that scripts/zeroshot.py prints), plus the
        ZEROSHOT_SEEN rows below for configs found nowhere else
  fig3  syn/results.json (scripts/run_synth.py)
  fig4  the simulator, run live through scripts/sim_compare.py, once with the energy
        table in configs/sim/omni_opt6.7b.yaml and once with
        configs/sim/energy_synth_asap7.yaml (Yosys power estimates)
  fig5  results/hpc2_llama2-7b_prajna.log (FP16 and KV-only rows) and
        results/hpc4_llama2-7b_prajna.log + hpc3 (W4 rows, w_bcq_init uniform)
Only the default (paper-faithful) settings are plotted: AS-Bit 25 %, greedy encoder,
BC-UQ values in groups of 64, no sink-token fix, W4 = BCQ in groups of 64,
calibration keeps the first token of each window, BCQ key offset = BC-UQ midpoint.
Needs matplotlib and pyyaml.
"""
import argparse
import csv
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

# ---------------------------------------------------------------- paper numbers
# Table II / III, OPT-1.3B WikiText-2 perplexity (AS-Bit 25 %, bh = b + 1).
PAPER_PPL = {
    "FP16": 14.62,
    ("KV4", "bcq"): 14.74, ("KV4", "bcuq"): 14.81,
    ("KV3", "bcq"): 15.22, ("KV3", "bcuq"): 15.45,
    ("W4KV4", "bcq"): 15.19, ("W4KV4", "bcuq"): 15.23,
}
# Table II / III, OPT-6.7B zero-shot (PIQA acc_norm, WinoGrande acc, HellaSwag acc_norm).
TASKS = [("piqa", "PIQA"), ("winogrande", "WinoGrande"), ("hellaswag", "HellaSwag")]
PAPER_ZS = {
    "FP16": (76.50, 65.35, 67.18),
    "KV4 BCQ": (76.28, 64.96, 66.35), "KV4 BC-UQ": (76.71, 64.56, 66.87),
    "KV3 BCQ": (76.33, 64.09, 64.64), "KV3 BC-UQ": (76.12, 64.64, 66.09),
    "W4KV4 BCQ": (76.39, 63.62, 65.07), "W4KV4 BC-UQ": (76.06, 65.04, 65.97),
}
ZS_ORDER = ["FP16", "KV4 BCQ", "KV4 BC-UQ", "KV3 BCQ", "KV3 BC-UQ", "W4", "W4KV4 BCQ", "W4KV4 BC-UQ"]
# Rows from a hand-copied job log go in results/*.log (read by default, see
# ZEROSHOT_LOGS). Kept for configs that no results file or log has.
ZEROSHOT_SEEN = {}
# Table VII, area of the core in mm^2 (the paper's total includes control).
PAPER_AREA = {"PE array": 0.459, "LGU": 0.017, "Weight FIFO": 0.030, "BQU": 0.014}
PAPER_AREA_TOTAL = 0.532
# Table VI and Fig. 11(b)/12, OPT-6.7B, 8192 in / 512 out.
PAPER_ENERGY = {
    "saving_vs": {"FPE": 50.0, "FIGLUT": 38.0},          # total energy, Omni-KV4, %
    "compute_ratio": {"FPE": 163.3 / 64.0, "FIGLUT": 93.4 / 64.0},  # baseline / Omni-KV4
}
PAPER_FIG12_RANGE = (1.25, 1.91)  # TOPS/W, Omni-KV4 / FIGLUT, across models
# Tables II / III, LLaMA2-7B: WikiText-2 perplexity and zero-shot (PIQA, WinoGrande, HellaSwag).
PAPER_LLAMA_PPL = {
    "FP16": 5.47, "KV4 BCQ": 5.70, "KV4 BC-UQ": 5.51, "KV3 BCQ": 6.11, "KV3 BC-UQ": 5.68,
    "W4KV4 BCQ": 5.83, "W4KV4 BC-UQ": 5.63,
}
PAPER_LLAMA_ZS = {
    "FP16": (79.05, 69.14, 75.99),
    "KV4 BCQ": (79.00, 70.17, 75.23), "KV4 BC-UQ": (78.51, 68.11, 75.99),
    "KV3 BCQ": (78.78, 69.61, 73.67), "KV3 BC-UQ": (77.97, 67.17, 74.36),
    "W4KV4 BCQ": (78.24, 69.22, 73.77), "W4KV4 BC-UQ": (77.75, 68.51, 74.38),
}
# On LLaMA2-7B the W4 rows start BCQ from the BC-UQ solution (w_bcq_init: uniform).
LLAMA_LOGS = ["results/hpc2_llama2-7b_prajna.log", "results/hpc3_llama2-7b_prajna.log",
              "results/hpc4_llama2-7b_prajna.log"]
LLAMA_W4 = "W4-bcq-g64-inituniform"

# ---------------------------------------------------------------- style
SURFACE, INK, INK2 = "#ffffff", "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
PAPER_C = "#8a8a8a"           # the paper: neutral reference
OURS_C = "#257de0"            # ours (categorical slot 1)
SYNTH_C = "#f47230"           # ours, synthesis energies (slot 2)
PART_C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#b5b5b5"]  # area parts, fixed order

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "legend.frameon": False, "savefig.dpi": 200,
})
SIZE = (12, 6.75)  # 16:9


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def _title(fig, title, note):
    fig.suptitle(title, x=0.02, y=0.975, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.02, 0.915, note, ha="left", fontsize=10.5, color=INK2)


def _save(fig, out_dir, name, rows, header):
    png = os.path.join(out_dir, name + ".png")
    fig.savefig(png)
    plt.close(fig)
    with open(os.path.join(out_dir, name + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", png)


# ---------------------------------------------------------------- reading results
DEFAULT_KV = re.compile(r"^K(\d)V\1-k(bcq|bcuq)-greedy(-zpmid)?-as25-vbcuqg64$")


def classify(label, w4="W4-bcq-g64"):
    """Config label from ppl.py / zeroshot.py -> (weights, kv, kquant), or None for
    rows that are not the paper-faithful defaults (sink fix, other groups, ...)."""
    w = "W16"
    if label.startswith("W"):
        wpart, _, label = label.partition("_")
        if wpart != w4:
            return None
        w = "W4"
    if label in ("none", "identity"):
        return (w, None, None)
    m = DEFAULT_KV.match(label)
    if not m:
        return None
    return (w, f"KV{m.group(1)}", m.group(2))


def read_jsonl(path):
    rows = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("{"):
                    rows.append(json.loads(line))
    return rows


def zs_name(c):
    w, kv, kq = c
    if kv is None:
        return "FP16" if w == "W16" else "W4"
    q = "BCQ" if kq == "bcq" else "BC-UQ"
    return f"{'W4' if w == 'W4' else ''}{kv} {q}"


# ---------------------------------------------------------------- figure 1
def fig_ppl(out_dir):
    ours = {}
    for r in read_jsonl(os.path.join(ROOT, "results/a1_naive_uniform.jsonl")):
        if r["model"].endswith("opt-1.3b") and r["config"] == "none":
            ours["FP16"] = r["ppl"]
    for fn in ["results/a3_omni_opt1.3b.jsonl", "results/a6_w4g64_opt1.3b.jsonl",
               "results/bcq_gap_opt1.3b.jsonl"]:
        for r in read_jsonl(os.path.join(ROOT, fn)):
            if not r["model"].endswith("opt-1.3b") or r.get("fp_first_tokens", 0) != 0:
                continue
            c = classify(r["config"])
            if not (c and c[1]):
                continue
            key = (("W4" if c[0] == "W4" else "") + c[1], c[2])
            kf = (r.get("calib") or {}).get("keep_first", 0)
            mid = "-zpmid" in r["config"]
            if kf == 1 and (c[2] == "bcuq" or mid):
                ours[key] = r["ppl"]  # current defaults; last row wins (re-runs)
    fp = ours.get("FP16", PAPER_PPL["FP16"])

    cats = [("KV4", "bcuq"), ("KV4", "bcq"), ("KV3", "bcuq"), ("KV3", "bcq"),
            ("W4KV4", "bcuq"), ("W4KV4", "bcq")]
    name = {"bcq": "BCQ keys", "bcuq": "BC-UQ keys"}
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(left=0.18, right=0.70, top=0.8, bottom=0.12)
    ys = list(range(len(cats)))[::-1]
    rows = []
    xmax = 0
    for y, c in zip(ys, cats):
        p, o = PAPER_PPL[c], ours.get(c)
        rows.append([f"{c[0]} {name[c[1]]}", p, "" if o is None else round(o, 2),
                     "" if o is None else round(o - p, 2)])
        if o is not None:
            ax.plot([p, o], [y, y], color=AXIS, linewidth=2, zorder=1)
            ax.scatter([o], [y], s=70, color=OURS_C, zorder=5)
            xmax = max(xmax, o)
        ax.scatter([p], [y], s=190, facecolor="none", edgecolor=PAPER_C, linewidth=2.2, zorder=4)
        xmax = max(xmax, p)
    ax.axvline(fp, color=INK2, linewidth=1, linestyle=(0, (4, 3)), zorder=0)
    ax.text(fp, len(cats) - 0.45, f"FP16 {fp:.2f}", ha="center", va="bottom", fontsize=10, color=INK2)
    right = xmax + 0.15
    ax.set_xlim(fp - 0.25, right + (right - fp) * 0.02)
    for y, c in zip(ys, cats):
        p, o = PAPER_PPL[c], ours.get(c)
        txt = f"paper {p:.2f}   ours " + ("pending" if o is None else f"{o:.2f}  ({o - p:+.2f})")
        ax.annotate(txt, (1.01, y), xycoords=("axes fraction", "data"), va="center", fontsize=10.5,
                    color=INK, linespacing=1.3)
    ax.set_yticks(ys, [f"{c[0]}  ·  {name[c[1]]}" for c in cats], fontsize=11.5, color=INK)
    ax.set_ylim(-0.6, len(cats) - 0.2)
    ax.set_xlabel("WikiText-2 perplexity (lower is better)")
    _grid(ax, "x")
    for y in (1.5, 3.5):
        ax.axhline(y, color=GRID, linewidth=0.8)
    h1 = ax.scatter([], [], s=90, facecolor=SURFACE, edgecolor=PAPER_C, linewidth=2.2, label="Paper (Tables II, III)")
    h2 = ax.scatter([], [], s=90, color=OURS_C, label="Ours")
    ax.legend(handles=[h1, h2], loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, fontsize=10.5)
    _title(fig, "OPT-1.3B perplexity: BC-UQ and BCQ keys both match the paper",
           "WikiText-2, seq 2048, AS-Bit 25 %, W4 = BCQ group 64. Calibration keeps each "
           "window's first token; BCQ key offset = BC-UQ midpoint.")
    _save(fig, out_dir, "fig1_ppl_opt1.3b", rows,
          ["config", "paper_ppl", "ours_ppl", "ours_minus_paper"])


# ---------------------------------------------------------------- figure 2
ZEROSHOT_LOGS = ["results/a6_zeroshot_opt6.7b_prajna.log"]  # Prajna job 427229
RESULT_LINE = re.compile(r"RESULT\s+piqa\s+([\d.]+)\s+winogrande\s+([\d.]+)\s+hellaswag\s+([\d.]+)\s*\|\s*(\S+)")


def read_zeroshot(logs):
    ours = {}
    src = ([os.path.join(ROOT, "results/a6_zeroshot_opt6.7b.jsonl")]
           + [os.path.join(ROOT, p) for p in ZEROSHOT_LOGS] + list(logs or []))
    for path in src:
        if not os.path.exists(path):
            if path in (logs or []):
                print("not found:", path)
            continue
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if line.startswith("{") and '"piqa"' in line:
                    r = json.loads(line)
                    if not r.get("model", "").endswith("opt-6.7b") or r.get("limit") or r.get("fp_first_tokens"):
                        continue
                    c = classify(r["config"])
                    if c:
                        ours[zs_name(c)] = tuple(100 * r[t]["headline"] if r[t]["headline"] <= 1 else r[t]["headline"]
                                                 for t, _ in TASKS)
                m = RESULT_LINE.search(line)
                if m:
                    c = classify(m.group(4))
                    if c:
                        ours[zs_name(c)] = tuple(float(m.group(i)) for i in (1, 2, 3))
    for k, v in ZEROSHOT_SEEN.items():
        ours.setdefault(k, v)
    return ours


def fig_zeroshot(out_dir, logs):
    ours = read_zeroshot(logs)
    fig, axes = plt.subplots(1, 3, figsize=SIZE, sharey=True)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.78, bottom=0.12, wspace=0.12)
    ys = list(range(len(ZS_ORDER)))[::-1]
    rows = []
    for ti, (ax, (task, tname)) in enumerate(zip(axes, TASKS)):
        vals = []
        for y, k in zip(ys, ZS_ORDER):
            p = PAPER_ZS.get(k, (None,) * 3)[ti]
            o = ours.get(k, (None,) * 3)[ti]
            if p is not None and o is not None:
                ax.plot([p, o], [y, y], color=AXIS, linewidth=2, zorder=1)
            if o is not None:
                ax.scatter([o], [y], s=60, color=OURS_C, zorder=5)
                vals.append(o)
            if p is not None:
                ax.scatter([p], [y], s=160, facecolor="none", edgecolor=PAPER_C, linewidth=2, zorder=4)
                vals.append(p)
            rows.append([k, tname, "" if p is None else p, "" if o is None else round(o, 2)])
        lo, hi = min(vals), max(vals)
        pad = max(0.6, (hi - lo) * 0.12)
        ax.set_xlim(lo - pad, hi + pad)
        for y, k in zip(ys, ZS_ORDER):
            if ours.get(k) is None:
                ax.text(hi + pad * 0.9, y, "pending", ha="right", va="center", fontsize=9.5, color=INK2,
                        style="italic")
        ax.set_title(tname + (" (acc)" if task == "winogrande" else " (acc_norm)"), loc="left")
        ax.set_xlabel("accuracy %")
        _grid(ax, "x")
        for y in (1.5, 2.5, 6.5):
            ax.axhline(y, color=GRID, linewidth=0.8)
    axes[0].set_yticks(ys, ZS_ORDER, fontsize=11, color=INK)
    axes[0].set_ylim(-0.6, len(ZS_ORDER) - 0.4)
    h1 = axes[0].scatter([], [], s=80, facecolor=SURFACE, edgecolor=PAPER_C, linewidth=2, label="Paper (Tables II, III)")
    h2 = axes[0].scatter([], [], s=80, color=OURS_C, label="Ours")
    fig.legend(handles=[h1, h2], loc="upper right", bbox_to_anchor=(0.98, 0.93), ncol=2, fontsize=10.5)
    n = sum(1 for k in ZS_ORDER if k in ours)
    _title(fig, "OPT-6.7B zero-shot accuracy, ours vs paper (higher is better)",
           (f"lm-eval 0.4.13, full test sets. {n} of {len(ZS_ORDER)} configs in so far." if n < len(ZS_ORDER)
            else "lm-eval 0.4.13, full test sets, FP16 on one L40S. The paper has no W4-only row."))
    _save(fig, out_dir, "fig2_zeroshot_opt6.7b", rows, ["config", "task", "paper", "ours"])


# ---------------------------------------------------------------- figure 3
def fig_area(out_dir):
    with open(os.path.join(ROOT, "syn/results.json"), encoding="utf-8") as f:
        syn = json.load(f)
    core = {p["part"]: p["area_mm2"] for p in syn["core"]}

    def pick(prefix):
        return sum(v for k, v in core.items() if k.startswith(prefix))

    parts = ["PE array", "LGU", "Weight FIFO", "BQU"]
    ours = [pick("PE array"), pick("LGU"), pick("Weight FIFO"), pick("BQU")]
    ours_other = syn["core_total_mm2"] - sum(ours)          # accumulator adders
    paper = [PAPER_AREA[p] for p in parts]
    paper_other = PAPER_AREA_TOTAL - sum(paper)             # control
    labels = parts + ["Other"]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=SIZE, gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.15, right=0.97, top=0.74, bottom=0.12, wspace=0.3)
    bars = [("Paper\n(Table VII, 7 nm)", paper + [paper_other]),
            ("Ours\n(Yosys + ASAP7)", ours + [ours_other])]
    for yi, (bname, vals) in enumerate(bars):
        y = 1 - yi
        left = 0.0
        for i, v in enumerate(vals):
            a1.barh(y, v, left=left, height=0.5, color=PART_C[i], edgecolor=SURFACE, linewidth=2)
            if v / max(sum(vals), 1e-9) > 0.12:
                a1.text(left + v / 2, y, f"{v:.3f}", ha="center", va="center", color="#ffffff",
                        fontsize=10.5, fontweight="bold")
            left += v
        a1.text(left + 0.012, y, f"{left:.3f} mm²", va="center", fontsize=11.5, fontweight="bold")
    a1.set_yticks([1, 0], [b for b, _ in bars], fontsize=11, color=INK)
    a1.set_xlim(0, max(PAPER_AREA_TOTAL, syn["core_total_mm2"]) * 1.2)
    a1.set_ylim(-0.6, 1.6)
    a1.set_xlabel("area (mm²)")
    a1.set_title("Core area by block", loc="left")
    _grid(a1, "x")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in PART_C]
    a1.legend(handles, ["PE array", "LGU", "Weight FIFO", "BQU", "Other (ours: acc adders; paper: control)"],
              loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3, fontsize=9.5, handlelength=1.2)

    ratio = [o / p for o, p in zip(ours, paper)]
    ys = list(range(len(parts)))[::-1]
    for y, r, c in zip(ys, ratio, PART_C):
        a2.barh(y, r, height=0.55, color=c)
        a2.text(r + 0.08, y, f"{r:.1f}×", va="center", fontsize=11, fontweight="bold")
    a2.axvline(1, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    a2.set_yticks(ys, parts, fontsize=11, color=INK)
    a2.set_xlim(0, max(ratio) * 1.2)
    a2.set_xlabel("ours ÷ paper")
    a2.set_title("Ours relative to the paper", loc="left")
    _grid(a2, "x")
    _title(fig, f"32×4 core area: {syn['core_total_mm2']:.2f} mm² vs the paper's {PAPER_AREA_TOTAL} mm²",
           "Sum of synthesized blocks (cell area, no wires, no SRAM), z-point folded into the LGU. "
           "Different nodes and tools: read as a rough check.")
    rows = [[l, p, round(o, 4), round(o / p, 2) if p else ""] for l, p, o in
            zip(labels, paper + [paper_other], ours + [ours_other])]
    rows.append(["Total", PAPER_AREA_TOTAL, round(syn["core_total_mm2"], 4), round(syn["core_total_mm2"] / PAPER_AREA_TOTAL, 2)])
    _save(fig, out_dir, "fig3_area", rows, ["part", "paper_mm2", "ours_mm2", "ratio"])


# ---------------------------------------------------------------- figure 4
def fig_energy(out_dir, config, synth_energy):
    from sim_compare import DESIGNS, Runner, summary

    sources = [("Paper", None), ("Ours, assumed energies", None), ("Ours, synthesis energies*", synth_energy)]
    runners = {sources[1][0]: Runner(config), sources[2][0]: Runner(config, synth_energy)}
    saving, ratio, fig12 = {"Paper": PAPER_ENERGY["saving_vs"]}, {"Paper": PAPER_ENERGY["compute_ratio"]}, {}
    points = [(m, t) for m in ["opt-1.3b", "opt-6.7b", "opt-30b", "llama3-8b"] for t in [128, 1024, 8192]]
    for name, rn in runners.items():
        s = {n: summary(rn.run(d, b, tin=8192, tout=512)) for n, d, b in DESIGNS}
        o = s["Omni-KV4"]
        saving[name] = {b: 100 * (1 - o["total_j"] / s[b]["total_j"]) for b in ("FPE", "FIGLUT")}
        ratio[name] = {b: s[b]["compute_j"] / o["compute_j"] for b in ("FPE", "FIGLUT")}
        fig12[name] = []
        for m, t in points:
            r = {n: summary(rn.run(d, b, model=m, tin=t, tout=512)) for n, d, b in DESIGNS if n in ("FIGLUT", "Omni-KV4")}
            fig12[name].append(r["Omni-KV4"]["tops_per_w"] / r["FIGLUT"]["tops_per_w"])

    fig = plt.figure(figsize=SIZE)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.9], left=0.06, right=0.98, top=0.72, bottom=0.17, wspace=0.32)
    colors = [PAPER_C, OURS_C, SYNTH_C]
    rows = []
    for gi, (data, title, fmt, ylabel) in enumerate([
            (saving, "Total energy saved\nby Omni-KV4", "{:.0f}%", "% less energy than the baseline"),
            (ratio, "GEMM compute energy,\nbaseline ÷ Omni-KV4", "{:.2f}×", "× Omni-KV4 compute energy")]):
        ax = fig.add_subplot(gs[gi])
        w = 0.26
        for bi, base in enumerate(["FPE", "FIGLUT"]):
            for si, (sname, _) in enumerate(sources):
                v = data[sname][base]
                x = bi + (si - 1) * w
                ax.bar(x, v, width=w - 0.03, color=colors[si])
                ax.text(x, v, fmt.format(v), ha="center", va="bottom", fontsize=8.5)
                rows.append([title.replace("\n", " "), f"vs {base}", sname, round(v, 3)])
        if gi == 1:
            ax.axhline(1, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_xticks([0, 1], ["vs FPE", "vs FIGLUT"], fontsize=11, color=INK)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(max(d.values()) for d in data.values()) * 1.18)
        ax.set_title(title, loc="left", fontsize=11)
        _grid(ax, "y")

    ax = fig.add_subplot(gs[2])
    lo, hi = PAPER_FIG12_RANGE
    ax.axhspan(lo, hi, color="#efefef", zorder=0)
    ax.text(len(points) - 0.5, hi, f"paper range {lo}–{hi}×", ha="right", va="bottom", fontsize=9.5, color=INK2)
    ax.axhline(1, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    for si, (sname, _) in enumerate(sources[1:], start=1):
        xs = [i + (si - 1.5) * 0.22 for i in range(len(points))]
        ax.scatter(xs, fig12[sname], s=60, color=colors[si], zorder=3, edgecolor=SURFACE, linewidth=1.5)
        for (m, t), v in zip(points, fig12[sname]):
            rows.append(["Fig. 12 TOPS/W Omni-KV4 / FIGLUT", f"{m} in {t}", sname, round(v, 3)])
    ax.set_xticks(range(len(points)), [f"{t // 1024}K" if t >= 1024 else str(t) for _, t in points], fontsize=9.5)
    for i, m in enumerate(["OPT-1.3B", "OPT-6.7B", "OPT-30B", "LLaMA3-8B"]):
        ax.text(3 * i + 1, -0.13, m, transform=ax.get_xaxis_transform(), ha="center", fontsize=10, color=INK)
        if i:
            ax.axvline(3 * i - 0.5, color=GRID, linewidth=0.8)
    ax.set_xlim(-0.6, len(points) - 0.4)
    allv = fig12[sources[1][0]] + fig12[sources[2][0]]
    ax.set_ylim(min(0.9, min(allv) - 0.1), max(hi, max(allv)) + 0.25)
    ax.set_ylabel("TOPS/W, Omni-KV4 ÷ FIGLUT")
    ax.set_title("TOPS/W gain over FIGLUT\n(Fig. 12 setting: total energy, 512 out)", loc="left", fontsize=11)
    _grid(ax, "y")

    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
    fig.legend(handles, [s for s, _ in sources], loc="upper left", bbox_to_anchor=(0.06, 0.86), ncol=3,
               fontsize=10.5, handlelength=1.2)
    _title(fig, "Energy vs FPE and FIGLUT: simulator with two energy tables, next to the paper",
           "OPT-6.7B, 8192 in / 512 out unless noted. *Synthesis energies use Yosys + OpenSTA power ESTIMATES "
           "(activity 0.1), not simulated activity.")
    _save(fig, out_dir, "fig4_energy", rows, ["panel", "point", "source", "value"])


# ---------------------------------------------------------------- figure 5
LLAMA_PPL_LINE = re.compile(r'(?:PPL\s+([\d.]+)\s*\|\s*(\S+))|(?:"config":\s*"([^"]+)"\s*"ppl":\s*([\d.]+))')


def read_llama():
    ppl, zs = {}, {}
    for rel in LLAMA_LOGS:
        path = os.path.join(ROOT, rel)
        if not os.path.exists(path):
            print("not found:", path)
            continue
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                m = LLAMA_PPL_LINE.search(line)
                if m:
                    val, label = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(3))
                    c = classify(label, LLAMA_W4)
                    if c:
                        ppl[zs_name(c)] = float(val)
                m = RESULT_LINE.search(line)
                if m:
                    c = classify(m.group(4), LLAMA_W4)
                    if c:
                        zs[zs_name(c)] = tuple(float(m.group(i)) for i in (1, 2, 3))
    return ppl, zs


def fig_llama(out_dir):
    ppl, zs = read_llama()
    zs_avg = {k: sum(v) / 3 for k, v in zs.items()}
    paper_avg = {k: sum(v) / 3 for k, v in PAPER_LLAMA_ZS.items()}
    fig, axes = plt.subplots(1, 2, figsize=SIZE, sharey=True)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.78, bottom=0.12, wspace=0.1)
    ys = list(range(len(ZS_ORDER)))[::-1]
    rows = []
    panels = [(axes[0], ppl, PAPER_LLAMA_PPL, "WikiText-2 perplexity (lower is better)", "{:.2f}"),
              (axes[1], zs_avg, paper_avg, "Zero-shot average of 3 tasks (%, higher is better)",
               "{:.2f}")]
    for ax, ours, paper, title, fmt in panels:
        vals = [v for v in list(ours.values()) + list(paper.values())]
        lo, hi = min(vals), max(vals)
        pad = (hi - lo) * 0.08
        right = hi + (hi - lo) * 0.42
        for y, k in zip(ys, ZS_ORDER):
            p, o = paper.get(k), ours.get(k)
            if p is not None and o is not None:
                ax.plot([p, o], [y, y], color=AXIS, linewidth=2, zorder=1)
            if p is not None:
                ax.scatter([p], [y], s=170, facecolor="none", edgecolor=PAPER_C, linewidth=2.2, zorder=4)
            if o is not None:
                ax.scatter([o], [y], s=65, color=OURS_C, zorder=5)
            txt = ("pending" if o is None else fmt.format(o)) + ("" if p is None else f"  ({fmt.format(p)})")
            ax.text(right, y, txt, ha="right", va="center", fontsize=10, color=INK)
            rows.append([k, title.split(" (")[0], "" if p is None else round(p, 2), "" if o is None else round(o, 2)])
        ax.set_xlim(lo - pad, right + pad * 0.2)
        ax.set_title(title, loc="left", fontsize=11)
        _grid(ax, "x")
        for y in (1.5, 2.5, 6.5):
            ax.axhline(y, color=GRID, linewidth=0.8)
    axes[0].set_yticks(ys, ZS_ORDER, fontsize=11, color=INK)
    axes[0].set_ylim(-0.6, len(ZS_ORDER) - 0.4)
    h1 = axes[0].scatter([], [], s=80, facecolor=SURFACE, edgecolor=PAPER_C, linewidth=2, label="Paper (Tables II, III)")
    h2 = axes[0].scatter([], [], s=80, color=OURS_C, label="Ours (paper in brackets)")
    fig.legend(handles=[h1, h2], loc="upper right", bbox_to_anchor=(0.98, 0.93), ncol=2, fontsize=10.5)
    _title(fig, "LLaMA2-7B, ours vs paper: perplexity and zero-shot accuracy",
           "Zero-shot = mean of PIQA, WinoGrande, HellaSwag. FP16 on one L40S; keys before RoPE; "
           "W4 = BCQ g64 started from BC-UQ.")
    _save(fig, out_dir, "fig5_llama2-7b", rows, ["config", "metric", "paper", "ours"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "figures"))
    ap.add_argument("--only", nargs="+", choices=["ppl", "zeroshot", "area", "energy", "llama"])
    ap.add_argument("--zeroshot-log", nargs="*", default=[], help="logs with zeroshot.py RESULT / JSON lines")
    ap.add_argument("--sim-config", default="configs/sim/omni_opt6.7b.yaml")
    ap.add_argument("--synth-energy", default="configs/sim/energy_synth_asap7.yaml")
    args = ap.parse_args()
    os.chdir(ROOT)  # the simulator configs use repo-relative paths
    os.makedirs(args.out, exist_ok=True)
    todo = args.only or ["ppl", "zeroshot", "area", "energy", "llama"]
    if "ppl" in todo:
        fig_ppl(args.out)
    if "zeroshot" in todo:
        fig_zeroshot(args.out, args.zeroshot_log)
    if "area" in todo:
        fig_area(args.out)
    if "energy" in todo:
        fig_energy(args.out, args.sim_config, args.synth_energy)
    if "llama" in todo:
        fig_llama(args.out)


if __name__ == "__main__":
    main()
