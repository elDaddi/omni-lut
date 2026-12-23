#!/usr/bin/env python
"""Where does attention go? Attention share by token position (full-precision model).

E1 gives the first (sink) token and recent tokens more bit-planes than old
ones. This measures whether attention really behaves that way. The model is
not quantized or changed; only its attention weights are read.

For every layer, head and query position t >= --q-min (default 1024, so every
band below is full), the cached tokens are split into bands by age = t - s:

  first   position 0 of the window (left out of every other band)
  self    age 0 (the query's own token)
  1-16, 17-64, 65-512, 513+   older and older tokens

and two numbers are reported per band: the TOTAL share of attention it gets,
and the share PER TOKEN (total / number of tokens in the band). The old band
holds far more tokens, so only the per-token share says how much one token
matters. Uniform attention would give every token about 1/(t+1).

    python software/scripts/attention_by_position.py                  # OPT-1.3B
    python software/scripts/attention_by_position.py --model facebook/opt-6.7b
    python software/scripts/attention_by_position.py --plot-only      # redraw from the JSON
    python software/scripts/attention_by_position.py --compare a.json b.json   # one figure, all models

Text: WikiText-2 test split, the same 2048-token windows as the perplexity
runs (20 by default). OPT and the Llama family (keys and queries after RoPE).
The attention weights are recomputed from q_proj / k_proj; the first window
checks the recomputed block output against the model's own.
Writes results/extensions/attention/attention_<model>.json and a figure next to it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

SOFTWARE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SOFTWARE)
OUT = os.path.join(os.path.dirname(SOFTWARE), "results", "extensions", "attention")

BANDS = ["first", "self", "1-16", "17-64", "65-512", "513+"]
EDGES = [(1, 16), (17, 64), (65, 512), (513, None)]
TOP_OLD = 10
N_POS = 16


def band_labels(T, q_min, device):
    """(Q, T) band index of key s for query t = q_min..T-1; -1 = future."""
    import torch
    t = torch.arange(q_min, T, device=device)[:, None]
    s = torch.arange(T, device=device)[None]
    age = t - s
    lab = torch.full_like(age, -1)
    lab[age == 0] = 1
    for i, (lo, hi) in enumerate(EDGES):
        lab[(age >= lo) & (age <= (hi or T))] = 2 + i
    lab[:, 0] = 0
    return lab, age


def heads_of(m):
    n = getattr(m, "num_heads", None)
    return n if n is not None else m.config.num_attention_heads


class Meter:
    """Forward hooks that read each attention block's weights."""

    def __init__(self, model, T, q_min, head_chunk=8):
        import torch
        self.torch, self.T, self.q_min, self.hc = torch, T, q_min, head_chunk
        self.device = next(model.parameters()).device
        self.lab, self.age = band_labels(T, q_min, self.device)
        self.count = torch.stack([(self.lab == b).sum() for b in range(len(BANDS))]).double()
        ok = self.lab > 0                               # causal, position 0 left out
        self.age_flat = torch.where(ok, self.age, torch.full_like(self.age, T)).reshape(-1)
        self.age_n = torch.bincount(self.age_flat, minlength=T + 1)[:T].double()
        self.blocks = [(n, m) for n, m in model.named_modules()
                       if all(hasattr(m, p) for p in ("q_proj", "k_proj", "v_proj"))]
        if not self.blocks:
            raise SystemExit("no attention blocks with q_proj / k_proj / v_proj found")
        self.check, self.max_err = True, 0.0
        self.new_window()
        self.handles = [m.register_forward_hook(self._hook(i), with_kwargs=True)
                        for i, (_n, m) in enumerate(self.blocks)]

    def new_window(self):
        self.rows = [None] * len(self.blocks)

    def _hook(self, li):
        torch = self.torch

        @torch.no_grad()
        def hook(m, args, kwargs, output):
            h = kwargs.get("hidden_states", args[0] if args else None)
            T = h.shape[1]
            H, D, q0 = heads_of(m), m.head_dim, self.q_min

            def split(x):                                                     # (H, T, D)
                x = x[0].float().view(T, -1, D).transpose(0, 1)
                return x.repeat_interleave(H // x.shape[0], 0)                # grouped K/V heads
            q, k = split(m.q_proj(h)), split(m.k_proj(h))
            rope = kwargs.get("position_embeddings")
            if rope is not None:                                              # Llama family
                apply = sys.modules[type(m).__module__].apply_rotary_pos_emb
                q, k = (x[0] for x in apply(q[None], k[None], rope[0].float(), rope[1].float()))
            q = q[:, q0:] * D ** -0.5
            v = split(m.v_proj(h)) if self.check else None
            fut, old = self.lab < 0, self.lab == len(BANDS) - 1
            band = torch.zeros(H, len(BANDS), dtype=torch.float64, device=h.device)
            age = torch.zeros(T + 1, dtype=torch.float64, device=h.device)
            pos = torch.zeros(N_POS, dtype=torch.float64, device=h.device)
            top, outs = 0.0, []
            for a in range(0, H, self.hc):
                s = q[a:a + self.hc] @ k[a:a + self.hc].transpose(1, 2)
                p = s.masked_fill_(fut, float("-inf")).softmax(-1)            # (h, Q, T)
                for b in range(len(BANDS)):
                    band[a:a + self.hc, b] = (p * (self.lab == b)).sum(-1).mean(-1).double()
                ps = p.sum(0).double()
                age.scatter_add_(0, self.age_flat, ps.reshape(-1))
                pos += ps[:, :N_POS].mean(0)
                po = p * old
                top += (po.topk(TOP_OLD, -1).values.sum(-1)
                        / po.sum(-1).clamp_min(1e-12)).mean(-1).sum().item()
                if self.check:
                    outs.append(p @ v[a:a + self.hc])
            if self.check:
                o = torch.cat(outs).transpose(0, 1).reshape(-1, H * D).to(h.dtype)
                ref = (output[0] if isinstance(output, tuple) else output)[0, q0:].float()
                proj = m.out_proj if hasattr(m, "out_proj") else m.o_proj
                err = (proj(o).float() - ref).norm() / ref.norm()
                self.max_err = max(self.max_err, err.item()) if err == err else float("nan")
            self.rows[li] = dict(band=band.cpu(), age=(age[:T] / H / self.age_n.clamp_min(1)).cpu(),
                                 pos=(pos / H).cpu(), top=top / H)
        return hook

    def close(self):
        for h in self.handles:
            h.remove()


def measure(a):
    import torch
    from omnilut.eval.perplexity import load_wikitext2_test
    from omnilut.runner import default_device_dtype, load_model
    device, dtype = default_device_dtype(a.device, a.dtype)
    print(f"{a.model} on {device} ({dtype})", flush=True)
    model, tok = load_model(a.model, dtype, device)
    ids = tok(load_wikitext2_test(a.data_file), return_tensors="pt").input_ids
    T = a.seqlen
    n = min(a.chunks, ids.shape[1] // T)
    meter = Meter(model, T, a.q_min)
    wins, t0 = [], time.time()
    with torch.no_grad():
        for i in range(n):
            meter.new_window()
            model(ids[:, i * T:(i + 1) * T].to(device), use_cache=False)
            wins.append({k: torch.stack([torch.as_tensor(r[k]) for r in meter.rows])
                         for k in ("band", "age", "pos", "top")})
            if i == 0:
                print(f"self-check: recomputed vs model block output, worst relative error "
                      f"{meter.max_err:.1e} (fp16 rounding: about 1e-2 or less)", flush=True)
                meter.check = False
            print(f"  window {i + 1}/{n}  ({time.time() - t0:.0f}s)", flush=True)
    meter.close()
    st = {k: torch.stack([w[k] for w in wins]) for k in wins[0]}     # (window, layer, ...)
    tokens = (meter.count / (T - a.q_min)).cpu()
    return dict(model=a.model, windows=n, seqlen=T, q_min=a.q_min, bands=BANDS,
                self_check_rel_err=meter.max_err, tokens_per_band=tokens.tolist(),
                uniform_per_token=float((1 / torch.arange(a.q_min + 1, T + 1).double()).mean()),
                band_by_window=st["band"].mean((1, 2)).tolist(),
                band_by_layer=st["band"].mean((0, 2)).tolist(),
                band_by_layer_head=st["band"].mean(0).tolist(),
                per_token_by_age=st["age"].mean((0, 1)).tolist(),
                age_queries=meter.age_n.cpu().tolist(),
                share_by_position=st["pos"].mean((0, 1)).tolist(),
                top10_share_of_old_by_layer=st["top"].double().mean(0).tolist())


def head_counts(r):
    """How many heads follow the pattern, from the per-head band shares."""
    import numpy as np
    tk, hd = np.array(r["tokens_per_band"]), np.array(r["band_by_layer_head"])
    recent = hd[..., 2:4].sum(-1) / tk[2:4].sum()
    return dict(heads=int(hd[..., 0].size),
                first_above_uniform=int((hd[..., 0] > r["uniform_per_token"]).sum()),
                recent_above_old=int((recent > hd[..., 5] / tk[5]).sum()))


def protected(r, window):
    """Share of attention on the first token plus ages 0 .. window-1."""
    return sum(x[0] for x in r["band_by_layer"]) / len(r["band_by_layer"]) \
        + sum(r["per_token_by_age"][:window])


def report(r):
    import numpy as np
    tk, w = np.array(r["tokens_per_band"]), np.array(r["band_by_window"])
    lay = np.array(r["band_by_layer"])
    tot, sd, uni = w.mean(0), w.std(0), r["uniform_per_token"]
    print(f"\n=== attention by token position: {r['model']}, {r['windows']} windows x "
          f"{r['seqlen']}, queries at position >= {r['q_min']} ===")
    print("RESULT band     tokens  total share (sd over windows)  per token   vs uniform")
    for i, b in enumerate(r["bands"]):
        print(f"RESULT {b:7s} {tk[i]:7.0f}  {tot[i]:8.2%} (sd {sd[i]:6.2%})           "
              f"{tot[i] / tk[i]:9.4%}  {tot[i] / tk[i] / uni:8.2f}x")
    pt, L = lay / tk, len(lay)
    hc = r.get("head_counts") or head_counts(r)
    print(f"RESULT layers where first token > 1-16 per token: {(pt[:, 0] > pt[:, 2]).sum()}/{L}; "
          f"1-16 > 17-64 > 65-512 > 513+: "
          f"{((pt[:, 2] > pt[:, 3]) & (pt[:, 3] > pt[:, 4]) & (pt[:, 4] > pt[:, 5])).sum()}/{L}")
    print(f"RESULT heads where first token > uniform: {hc['first_above_uniform']}/{hc['heads']}; "
          f"1-64 > 513+ per token: {hc['recent_above_old']}/{hc['heads']}")
    print("RESULT share of positions 0-7: "
          + " ".join(f"{x:.2%}" for x in r["share_by_position"][:8]))
    print(f"RESULT top {TOP_OLD} old tokens hold "
          f"{np.mean(r['top10_share_of_old_by_layer']):.1%} of the 513+ attention (mean)")
    for w in (64, 256):                   # what E1's hand-set schedules protect
        print(f"RESULT first token + newest {w} tokens: {protected(r, w):.1%} of all attention")
    print("\nper layer, total share\nlayer " + " ".join(f"{b:>8s}" for b in r["bands"]))
    for i, x in enumerate(lay):
        print(f"{i:5d} " + " ".join(f"{v:8.2%}" for v in x))


INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 11,
                         "axes.titleweight": "bold", "axes.titlelocation": "left"})
    return plt


def nice(model):
    n = model.split("/")[-1]
    return "LLaMA2-7B" if n.lower().startswith("llama-2-7b") else n.upper()


def plot(r, path):
    import numpy as np
    plt = style()
    # first token, then recent -> old as one hue going lighter; self is neutral
    COL = ["#f47230", "#8a8a8a", "#0f3f78", "#257de0", "#6fabee", "#a9cbf3"]
    NAMES = ["First token", "Itself", "1–16 back", "17–64 back", "65–512 back", "513+ back"]
    tk, uni = np.array(r["tokens_per_band"]), 100 * r["uniform_per_token"]
    lay = 100 * np.array(r["band_by_layer"])
    tot = lay.mean(0)
    per = tot / tk
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8))
    y = np.arange(len(NAMES))[::-1]
    pct = lambda v: f"{v:.1f}%" if v >= 1 else f"{v:.2g}%"

    ax = axs[0, 0]
    ax.barh(y, tot, color=COL, height=0.62)
    for yi, v, n in zip(y, tot, tk):
        ax.text(v + tot.max() * 0.015, yi, f"{pct(v)}  ({n:,.0f} token{'s' if n > 1 else ''})",
                va="center", fontsize=9)
    ax.set(title="A  Total attention per group", xlabel="share of attention (%)",
           xlim=(0, tot.max() * 1.35))
    ax.set_yticks(y, NAMES)

    ax = axs[0, 1]
    ax.set_xscale("log")
    ax.axvline(uni, color=INK2, lw=1, ls="--")
    ax.text(uni, len(y) - 0.42, "equal share", fontsize=8.5, color=INK2, ha="center")
    ax.hlines(y, per.min() / 3, per, color=GRID, lw=2, zorder=1)
    ax.scatter(per, y, c=COL, s=80, zorder=3, edgecolor="white", linewidth=1.5)
    for yi, v in zip(y, per):
        ax.text(v * 1.3, yi, pct(v), va="center", fontsize=9, zorder=4,
                bbox=dict(fc="white", ec="none", pad=1.2))
    ax.set(title="B  Attention per single token", xlabel="share per token (%, log scale)",
           xlim=(per.min() / 3, per.max() * 5), ylim=(-0.6, len(y) - 0.2))
    ax.set_yticks(y, NAMES)

    ax = axs[1, 0]
    q_min = r["q_min"]
    age = np.arange(1, q_min)                       # every query has these ages
    c = 100 * np.array(r["per_token_by_age"])[1:q_min]
    ax.loglog(age, c, color="#257de0", lw=2)
    ax.axhline(uni, color=INK2, lw=1, ls="--")
    ax.text(1, uni * 0.72, "equal share", fontsize=8.5, color=INK2, va="top")
    ax.axhline(per[0], color="#f47230", lw=2)
    ax.text(q_min, per[0] * 0.8, "first token (mean)", fontsize=9, ha="right", va="top")
    for w in (16, 64, 512):
        ax.axvline(w, color=GRID, lw=1, zorder=0)
    ax.set_xticks([1, 4, 16, 64, 256, q_min], ["1", "4", "16", "64", "256", str(q_min)])
    ax.minorticks_off()
    ax.set(title="C  Attention per token vs distance",
           xlabel="how many tokens back (log scale)", ylabel="share per token (%, log scale)")

    ax = axs[1, 1]
    x = np.arange(len(lay))
    for b in (0, 2, 3, 4, 5):
        ax.semilogy(x, lay[:, b] / tk[b], color=COL[b], lw=2, label=NAMES[b])
    ax.axhline(uni, color=INK2, lw=1, ls="--")
    ax.set(title="D  Attention per token, layer by layer", xlabel="layer",
           ylabel="share per token (%, log scale)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    plain = plt.FuncFormatter(lambda v, _: f"{v:g}%")
    axs[0, 1].xaxis.set_major_formatter(plain)
    for ax in axs[1]:
        ax.yaxis.set_major_formatter(plain)
    for ax in axs.flat:
        ax.minorticks_off()
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    fig.suptitle(f"Where attention goes in full-precision {nice(r['model'])}",
                 x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, 0.94, f"WikiText-2 test, {r['windows']} windows of {r['seqlen']} tokens, "
             f"queries from position {q_min} on, mean over all layers and heads",
             fontsize=9.5, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=2)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=200)
    print("wrote", path)


def compare(rs, path):
    """The same measurement for several models (at most three colours)."""
    import numpy as np
    plt = style()
    col = ["#257de0", "#f47230", "#00b894"]
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.2))
    names = ["First\ntoken", "Itself", "1–16\nback", "17–64\nback", "65–512\nback", "513+\nback"]
    w = 0.8 / len(rs)
    for i, r in enumerate(rs):
        lay, c = 100 * np.array(r["band_by_layer"]), col[i]
        x = np.arange(len(names)) + (i - (len(rs) - 1) / 2) * w
        axs[0].bar(x, lay.mean(0), w * 0.92, color=c, label=nice(r["model"]))
        for xi, v in zip(x, lay.mean(0)):
            axs[0].text(xi, v + 0.6, f"{v:.0f}", ha="center", fontsize=8, color=INK2)
        q_min = r["q_min"]
        axs[1].loglog(np.arange(1, q_min), 100 * np.array(r["per_token_by_age"])[1:q_min],
                      color=c, lw=2)
        axs[2].plot(np.linspace(0, 1, len(lay)), lay[:, 0], color=c, lw=2)
    axs[0].set_xticks(range(len(names)), names)
    axs[0].set(title="A  Total attention per group", ylabel="share of attention (%)")
    axs[0].legend(frameon=False, fontsize=9)
    axs[1].axhline(100 * rs[0]["uniform_per_token"], color=INK2, lw=1, ls="--")
    axs[1].text(1, 72 * rs[0]["uniform_per_token"], "equal share", fontsize=8.5, color=INK2, va="top")
    axs[1].set_xticks([1, 4, 16, 64, 256, 1024], ["1", "4", "16", "64", "256", "1024"])
    axs[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}%"))
    axs[1].set(title="B  Attention per token vs distance", xlabel="how many tokens back (log scale)",
               ylabel="share per token (%, log scale)")
    axs[2].set_xticks([0, 0.5, 1], ["first layer", "middle", "last layer"])
    axs[2].set(title="C  First token's share by layer", ylabel="share of attention (%)", ylim=(0, None))
    for ax in axs:
        ax.minorticks_off()
        ax.tick_params(length=0)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(path, dpi=200)
    print("wrote", path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/opt-1.3b")
    p.add_argument("--chunks", type=int, default=20, help="WikiText-2 test windows")
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--q-min", type=int, default=1024)
    p.add_argument("--data-file", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default=None, choices=["fp16", "bf16", "fp32"])
    p.add_argument("--out", default=None, help="JSON path (default: results/extensions/attention/)")
    p.add_argument("--fig", default=None, help="figure path (default: next to the JSON)")
    p.add_argument("--plot-only", action="store_true", help="redraw from the saved JSON")
    p.add_argument("--compare", nargs="+", metavar="JSON", help="one figure from 2-3 saved runs")
    a = p.parse_args()
    if a.compare:
        rs = []
        for path in a.compare[:3]:
            with open(path, encoding="utf-8") as f:
                rs.append(json.load(f))
            report(rs[-1])
        compare(rs, a.fig or os.path.join(OUT, "fig_attention_models.png"))
        return
    name = a.model.split("/")[-1].lower()
    a.out = a.out or os.path.join(OUT, f"attention_{name}.json")
    a.fig = a.fig or os.path.join(os.path.dirname(a.out), f"fig_attention_{name}.png")
    if not 512 < a.q_min < a.seqlen:
        p.error("--q-min must be above 512 (so every band has tokens) and below --seqlen")
    if a.plot_only:
        with open(a.out, encoding="utf-8") as f:
            r = json.load(f)
    else:
        r = measure(a)
        r["head_counts"] = head_counts(r)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(r, f)
        print("wrote", a.out)
    report(r)
    try:
        plot(r, a.fig)
    except ImportError:
        print("matplotlib is missing, so no figure was drawn; the JSON has everything")


if __name__ == "__main__":
    main()
