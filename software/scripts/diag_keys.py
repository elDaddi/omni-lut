#!/usr/bin/env python
"""Diagnose calibrated key quantizers on real keys (no perplexity pass).

For each layer it fits the key quantizers on the calibration keys and then
measures, on keys and queries from the first WikiText-2 *test* chunks:

  mse_cal    key MSE on the calibration keys (what the fit minimises)
  mse_test   key MSE on the test keys            (generalisation)
  clip       fraction of test keys outside the outermost calibrated level
  mse_pos0   key MSE at position 0 of each chunk (attention-sink token)
  logit      relative error of the attention logits Q K^T per head,
             ||Q (K - K_hat)^T||^2 / ||Q K^T||^2, causal part only
  logit_p0   the same, restricted to the column of position 0

Everything is relative to A1's dynamic uniform (min/max over each chunk),
reported as its own row. Run:

  python software/scripts/diag_keys.py --model facebook/opt-125m --bits 3 4

Key-quantizer variants are given with --variants as specs
  name                       uniform-dyn | bcuq | bcq | bcq_range
  name:opt=val,opt=val       options for bcq: init (greedy|uniform|best),
                             offset (mid (default)|joint|mean), rounds (int),
                             enc (greedy|optimal)
e.g.  --variants bcuq bcq bcq:offset=mid bcq:init=uniform,rounds=2
The default list is the earlier fixed set plus the paper-faithful
candidates for the BCQ gap. Calibration sampling is set with the
--calib-* flags (one sampling per run; each gets its own cache file).
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from omnilut.eval.perplexity import load_wikitext2_test  # noqa: E402
from omnilut.calib.collect import CalibConfig  # noqa: E402
from omnilut.patch_attention import find_kv_projections  # noqa: E402
from omnilut.quant.key_channel import calibrate_key_quantizer  # noqa: E402
from omnilut.quant.uniform import fake_quant_asym  # noqa: E402

from omnilut.runner import get_calib_stats, load_model  # noqa: E402


@torch.no_grad()
def test_qk(model, ids, n_chunks, seqlen):
    """Per layer: keys (n_chunks, T, C) and queries (n_chunks, T, C)."""
    ks, qs, hs = {}, {}, []
    mods = dict(model.named_modules())
    for name, k, _ in find_kv_projections(model):
        hs.append(k.register_forward_hook(
            lambda m, i, o, n=name: ks.setdefault(n, []).append(o[0].float().cpu())))
        hs.append(mods[name].q_proj.register_forward_hook(
            lambda m, i, o, n=name: qs.setdefault(n, []).append(o[0].float().cpu())))
    dev = next(model.parameters()).device
    for c in range(n_chunks):
        model(ids[:, c * seqlen:(c + 1) * seqlen].to(dev), use_cache=False)
    for h in hs:
        h.remove()
    return ({n: torch.stack(v) for n, v in ks.items()},
            {n: torch.stack(v) for n, v in qs.items()})


def logit_err(q, k, kh, n_heads):
    """Relative causal logit error per head, averaged; and for column 0."""
    N, T, C = k.shape
    d = C // n_heads
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=k.device))
    num = den = num0 = den0 = 0.0
    for h in range(n_heads):
        sl = slice(h * d, (h + 1) * d)
        qh = q[..., sl]
        ref = qh @ k[..., sl].transpose(1, 2)
        err = qh @ (k[..., sl] - kh[..., sl]).transpose(1, 2)
        num += err.pow(2)[:, mask].sum().item()
        den += ref.pow(2)[:, mask].sum().item()
        num0 += err[:, :, 0].pow(2).sum().item()
        den0 += ref[:, :, 0].pow(2).sum().item()
    return num / den, num0 / den0


DEFAULT_VARIANTS = [
    "uniform-dyn", "bcuq", "bcq", "bcq:enc=optimal", "bcq:init=best", "bcq_range",
    # other Algorithm 1 readings (bcq alone = greedy init, offset fixed at mid)
    "bcq:offset=joint", "bcq:offset=mean", "bcq:init=uniform",
    "bcq:init=uniform,rounds=1", "bcq:init=uniform,rounds=3", "bcq:rounds=1", "bcq:rounds=3",
    "bcq:init=uniform,offset=joint",
]


def parse_variant(spec: str):
    """'bcq:init=uniform,rounds=2' -> (label, method, encoder, kwargs)."""
    name, _, opts = spec.partition(":")
    if name not in ("uniform-dyn", "bcuq", "bcq", "bcq_range"):
        raise ValueError(f"unknown variant {name!r}")
    kw = dict(kv.split("=", 1) for kv in opts.split(",") if kv)
    enc = kw.pop("enc", "greedy")
    unknown = set(kw) - {"init", "offset", "rounds"}
    if unknown:
        raise ValueError(f"unknown options {sorted(unknown)} in {spec!r}")
    fit = dict(bcq_init=kw.get("init", "greedy"), bcq_offset=kw.get("offset", "mid"),
               rounds=int(kw.get("rounds", 20)))
    return spec, (None if name == "uniform-dyn" else name), enc, fit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/opt-125m")
    p.add_argument("--bits", type=int, nargs="+", default=[3, 4])
    p.add_argument("--test-chunks", type=int, default=2)
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--calib-tokens-per-sample", type=int, default=256)
    p.add_argument("--calib-nsamples", type=int, default=16)
    p.add_argument("--calib-cache", default="results/calib_cache")
    p.add_argument("--data-file", default=None, help="local wiki.test.raw")
    p.add_argument("--calib-data-file", default=None, help="local wiki.train.raw")
    p.add_argument("--per-layer", action="store_true", help="print every layer")
    p.add_argument("--layers", default=None, help="comma list of layer indices (default all)")
    p.add_argument("--calib-keep-first", type=int, default=1)
    p.add_argument("--calib-window-start", default="random", choices=["random", "doc"])
    p.add_argument("--calib-seed", type=int, default=0)
    p.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="fp32", choices=["fp16", "bf16", "fp32"])
    a = p.parse_args()

    methods = [parse_variant(v) for v in a.variants]
    model, tok = load_model(a.model, a.dtype, a.device)
    n_heads = model.config.num_attention_heads
    calib = CalibConfig(nsamples=a.calib_nsamples, tokens_per_sample=a.calib_tokens_per_sample,
                        seqlen=a.seqlen, data_file=a.calib_data_file, seed=a.calib_seed,
                        keep_first=a.calib_keep_first, window_start=a.calib_window_start)
    stats = get_calib_stats(model, tok, a.model, calib, a.device, a.calib_cache)
    ids = tok(load_wikitext2_test(a.data_file), return_tensors="pt").input_ids
    K, Q = test_qk(model, ids, a.test_chunks, a.seqlen)
    names = list(K)
    if a.layers:
        names = [names[int(i)] for i in a.layers.split(",")]

    cols = ["mse_cal", "mse_test", "clip", "mse_pos0", "logit", "logit_p0"]
    for b in a.bits:
        print(f"\n=== {b} bits ===", flush=True)
        agg = {m[0]: torch.zeros(len(cols)) for m in methods}
        for li, name in enumerate(names):
            # Fits and metrics run on --device (the keys are cached on the CPU).
            k_cal = stats.keys[name].to(a.device).float()
            k, q = K[name].to(a.device), Q[name].to(a.device)
            if a.per_layer:
                print(f"-- layer {li} {name}  (calib tokens {k_cal.shape[0]}, "
                  f"test |k| max {k.abs().max():.2f}, calib |k| max {k_cal.abs().max():.2f})")
            for label, meth, enc, fit in methods:
                if meth is None:
                    kh = fake_quant_asym(k, b, dim=1)
                    mse_cal = float("nan")
                    clip = 0.0
                else:
                    qz = calibrate_key_quantizer(k_cal, b, meth, encoder=enc, **fit)
                    kh = qz(k)
                    mse_cal = (qz(k_cal) - k_cal).pow(2).mean().item()
                    top = qz.zp + qz.alpha.sum(-1)
                    bot = qz.zp - qz.alpha.sum(-1)
                    clip = ((k > top) | (k < bot)).float().mean().item()
                mse_test = (kh - k).pow(2).mean().item()
                mse_p0 = (kh[:, 0] - k[:, 0]).pow(2).mean().item()
                le, le0 = logit_err(q, k, kh, n_heads)
                row = torch.tensor([mse_cal, mse_test, clip, mse_p0, le, le0])
                agg[label] += row / len(names)
                if a.per_layer:
                    print(f"   {label:30s} " + "  ".join(f"{c}={v:.4g}" for c, v in zip(cols, row.tolist())))
        print(f"\n=== {b} bits, mean over {len(names)} layers ===")
        for label, row in agg.items():
            print(f"   {label:30s} " + "  ".join(f"{c}={v:.4g}" for c, v in zip(cols, row.tolist())))


if __name__ == "__main__":
    main()
