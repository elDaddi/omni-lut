#!/usr/bin/env python
"""Query / Key / Value magnitudes of one layer as 3-D surfaces (paper Fig. 3).

The paper plots |Q|, |K|, |V| of LLaMA2-7B layer 4 over 2048 tokens x all
channels: keys have a few large outlier channels that stay large on every
token (-> per-channel key quantization), values have no channel structure
(-> per-token value quantization), and the query shares the key's stable
channel pattern (-> AS-Bit weights key channels by E[Q^2]).

    python software/scripts/fig_qkv.py                                   # OPT-1.3B, layer 4
    python software/scripts/fig_qkv.py --model facebook/opt-6.7b --layer 4
    python software/scripts/fig_qkv.py --model meta-llama/Llama-2-7b-hf  # needs ~14 GB GPU

Reads the first --tokens tokens of the WikiText-2 test split, captures the
q_proj / k_proj / v_proj outputs of decoder layer --layer (0-based, as in
the Hugging Face module names; for LLaMA these are before RoPE), and writes
results/figures/fig6_qkv_<model>_layer<N>.png plus a small CSV of per-channel stats.
Prints one summary line per tensor; paste those back.
Needs torch, transformers, datasets, matplotlib.
"""
import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "results"))  # make_figures: plot style

import torch  # noqa: E402

from make_figures import INK2, SIZE, plt, _title  # noqa: E402  (style + Agg backend)
from omnilut.runner import default_device_dtype, load_model  # noqa: E402


def attention_blocks(model):
    for name, mod in model.named_modules():
        if all(hasattr(mod, p) for p in ("q_proj", "k_proj", "v_proj")):
            yield name, mod


@torch.no_grad()
def capture(model, ids, layer):
    blocks = list(attention_blocks(model))
    if not 0 <= layer < len(blocks):
        raise SystemExit(f"--layer must be in 0..{len(blocks) - 1}")
    name, attn = blocks[layer]
    got, handles = {}, []
    for key in ("q_proj", "k_proj", "v_proj"):
        def hook(_m, _i, out, key=key):
            got[key] = out[0].float().abs().cpu()       # (T, C)
        handles.append(getattr(attn, key).register_forward_hook(hook))
    try:
        model(ids)
    finally:
        for h in handles:
            h.remove()
    return name, got


def surface(ax, a, title, max_tokens=256, max_channels=512):
    T, C = a.shape
    st, sc = max(1, T // max_tokens), max(1, C // max_channels)
    # tokens: plain sub-sampling (pooling over tokens would turn every channel into
    # its peak and hide the token structure); channels: max-pool so thin outlier
    # channels survive the down-sampling
    a = a[::st]
    a = torch.nn.functional.max_pool1d(a[None], sc)[0]
    t = torch.arange(a.shape[0]) * st
    c = torch.arange(a.shape[1]) * sc
    X, Y = torch.meshgrid(t, c, indexing="ij")
    ax.plot_surface(X.numpy(), Y.numpy(), a.numpy(), cmap="viridis", linewidth=0,
                    antialiased=False, rcount=a.shape[0], ccount=a.shape[1])
    ax.set_box_aspect((1.1, 1.0, 0.65), zoom=0.88)
    ax.set_title(title, fontsize=11.5, pad=0)
    ax.set_xlabel("Token", fontsize=9, color=INK2, labelpad=2)
    ax.set_ylabel("Channel", fontsize=9, color=INK2, labelpad=2)
    ax.set_zlabel("|value|", fontsize=9, color=INK2, labelpad=4)
    ax.tick_params(labelsize=7.5, pad=0)
    ax.view_init(elev=30, azim=-55)


def stats_line(key, a):
    """Share of the variance of |x| explained by the channel index and by the
    token index (between-group variance / total variance). Per-channel
    structure (keys) shows as a high channel share; values should be low on
    both (no channel that is large on every token)."""
    ch, tok = a.mean(0), a.mean(1)
    var = a.var(unbiased=False)
    top = ch.topk(max(1, a.shape[1] // 100)).values.mean() / ch.median()
    return (f"{key[0].upper()}: max {a.max():.2f}  top1%-channel/median {top:.1f}x  "
            f"variance explained by channel {ch.var(unbiased=False) / var:.2f}  "
            f"by token {tok.var(unbiased=False) / var:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="facebook/opt-1.3b")
    ap.add_argument("--layer", type=int, default=4, help="decoder layer, 0-based")
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--data-file", default=None, help="local wiki.test.raw instead of HF datasets")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None, choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--out", default=os.path.join(os.path.dirname(ROOT), "results", "figures"))
    args = ap.parse_args()

    from omnilut.eval.perplexity import load_wikitext2_test
    device, dtype = default_device_dtype(args.device, args.dtype)
    model, tok = load_model(args.model, dtype, device)
    ids = tok(load_wikitext2_test(args.data_file), return_tensors="pt").input_ids[:, :args.tokens].to(device)
    name, got = capture(model, ids, args.layer)

    short = args.model.split("/")[-1]
    fig = plt.figure(figsize=SIZE)
    for i, (key, label) in enumerate([("q_proj", "Query"), ("k_proj", "Key"), ("v_proj", "Value")]):
        ax = fig.add_axes([0.01 + i * 0.33, 0.04, 0.32, 0.8], projection="3d")
        surface(ax, got[key], f"{label}")
    _title(fig, f"Query, Key and Value magnitudes, {short} layer {args.layer} (cf. paper Fig. 3)",
           f"|q_proj|, |k_proj|, |v_proj| outputs over the first {ids.shape[1]} WikiText-2 test tokens "
           f"({name}); channels max-pooled, tokens sub-sampled for plotting. Paper: LLaMA2-7B layer 4.")
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, f"fig6_qkv_{short}_layer{args.layer}")
    fig.savefig(stem + ".png")
    with open(stem + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["channel", "q_mean_abs", "k_mean_abs", "v_mean_abs"])
        q, k, v = (got[x].mean(0) for x in ("q_proj", "k_proj", "v_proj"))
        for c in range(q.numel()):
            w.writerow([c, round(q[c].item(), 4), round(k[c].item(), 4), round(v[c].item(), 4)])
    print("wrote", stem + ".png")
    for key in ("q_proj", "k_proj", "v_proj"):
        print("QKV", short, f"layer{args.layer}", stats_line(key, got[key]))


if __name__ == "__main__":
    main()
