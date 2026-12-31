#!/usr/bin/env python
"""Does the starting point of Algorithm 1 matter for the keys? Errors of the key fits, no perplexity.

Fits every key channel with BC-UQ and with BCQ from the greedy start (the paper's), from the
BC-UQ scales, and with the better of the two per channel, exactly as ppl.py does (offset at the
midpoint, no AS-Bit). Then measures, encoding with the hardware's greedy encoder (BEA):

  cal, test    key error / key variance, summed over channels, mean over layers, on the
               calibration keys and on keys of WikiText-2 test windows
  worse_cal, worse_test   share of channels where the fit is worse than BC-UQ
  score        test error weighted by the query energy E[q^2] of each channel (as in AS-Bit):
               the expected error of the attention scores
  first        relative error of the first token's keys (the attention sink)
  clip         share of test keys beyond the outermost level
  near_cal, near_worse_cal   cal and worse_cal with the nearest level instead of the greedy
               encoder. Algorithm 1 only lowers this error, so near_worse_cal is 0 for the BC-UQ
               start; worse_cal can be larger because the encoder does not always pick the
               nearest level

  python software/scripts/key_start_stats.py --model models/Meta-Llama-3-8B --key-rope post --dtype bf16
  python software/scripts/key_start_stats.py --keys-file CACHE.pt     # no model: fit on the first
                                                                      # 3/4 of the windows, test on the rest
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from omnilut.calib.collect import CalibConfig, CalibStats, collect_calibration  # noqa: E402
from omnilut.quant.binary_coding import decode, greedy_encode, optimal_encode  # noqa: E402
from omnilut.quant.key_channel import fit_channel_params  # noqa: E402

FITS = {"bcuq": ("bcuq", "greedy"), "bcq greedy start": ("bcq", "greedy"),
        "bcq uniform start": ("bcq", "uniform"), "bcq best of both": ("bcq", "best_bea")}


def sq_err(k, zp, alpha, encoder="greedy", chunk=512):
    """Squared error (N, C) of quantize-dequantize on k (N, C), channels in chunks."""
    out = []
    for c in range(0, k.shape[1], chunk):
        x, z, a = k[:, c:c + chunk].T.contiguous(), zp[c:c + chunk], alpha[c:c + chunk]
        s = (greedy_encode(x, z[:, None], a[:, None, :]) if encoder == "greedy"
             else optimal_encode(x, z, a))
        out.append((decode(s, z[:, None], a[:, None, :]) - x).pow(2).T)
    return torch.cat(out, 1)


def layer_stats(cal, test, first, q_energy, bits):
    """cal, test: keys (N, C); first: rows of `test` that are a window's first token."""
    rows, ref = {}, None
    var_c, var_t = cal.var(0, unbiased=False).sum(), test.var(0, unbiased=False)
    for name, (method, init) in FITS.items():
        zp, alpha = fit_channel_params(cal, bits, method, 20, init, "mid")
        e_cal, e_near = sq_err(cal, zp, alpha).mean(0), sq_err(cal, zp, alpha, "optimal").mean(0)
        e = sq_err(test, zp, alpha)
        e_test = e.mean(0)
        ref = ref or (e_cal, e_test, e_near)
        reach = alpha.sum(-1)
        rows[name] = dict(
            cal=e_cal.sum() / var_c, test=e_test.sum() / var_t.sum(),
            worse_cal=(e_cal > ref[0] * 1.0001).float().mean(),
            worse_test=(e_test > ref[1] * 1.0001).float().mean(),
            score=(q_energy * e_test).sum() / (q_energy * var_t).sum(),
            first=e[first].sum() / test[first].pow(2).sum(),
            clip=((test - zp).abs() > reach * 1.0001).float().mean(),
            near_cal=e_near.sum() / var_c,
            near_worse_cal=(e_near > ref[2] * 1.0001).float().mean())
    return {n: {k: v.item() for k, v in r.items()} for n, r in rows.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--keys-file", help="a calibration cache of ppl.py; no model is loaded")
    p.add_argument("--key-rope", default="pre", choices=["pre", "post"])
    p.add_argument("--bits", type=int, nargs="+", default=[3, 4])
    p.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--calib-cache", default=None)
    p.add_argument("--test-windows", type=int, default=8)
    p.add_argument("--layers", type=int, default=None, help="only this many layers, evenly spaced")
    p.add_argument("--out", default=None)
    a = p.parse_args()

    if a.keys_file:
        dev, st = a.device or "cpu", CalibStats.load(a.keys_file)
        per, cut = st.config["tokens_per_sample"], st.config["nsamples"] * 3 // 4
        cal = {n: k[:cut * per] for n, k in st.keys.items()}
        test = {n: k[cut * per:] for n, k in st.keys.items()}
    else:
        from omnilut.eval.perplexity import load_wikitext2_test, tokenize_corpus
        from omnilut.runner import default_device_dtype, get_calib_stats, load_model
        dev, dtype = default_device_dtype(a.device, a.dtype)
        model, tok = load_model(a.model, dtype, dev)
        cfg = CalibConfig(key_rope=a.key_rope)
        per = cfg.tokens_per_sample
        st = get_calib_stats(model, tok, a.model, cfg, dev, a.calib_cache)
        ids = tokenize_corpus(tok, load_wikitext2_test())
        cal = st.keys
        test = collect_calibration(model, tok, CalibConfig(nsamples=a.test_windows, seed=1,
                                                           key_rope=a.key_rope), dev, ids=ids).keys
        del model
    names = list(cal)
    if a.layers:
        names = [names[i * len(names) // a.layers] for i in range(a.layers)]
    for bits in a.bits:
        per_layer = {}
        for n in names:
            c, t = cal[n].to(dev).float(), test[n].to(dev).float()
            first = torch.arange(0, t.shape[0], per, device=dev)
            per_layer[n] = layer_stats(c, t, first, st.q_energy[n].to(dev).float(), bits)
        for f in FITS:
            mean = {k: round(sum(per_layer[n][f][k] for n in names) / len(names), 5)
                    for k in per_layer[names[0]][f]}
            worst = max(names, key=lambda n: per_layer[n][f]["score"])
            row = dict(stats=f, model=a.model or a.keys_file, bits=bits, **mean,
                       worst_layer=names.index(worst), worst_score=round(per_layer[worst][f]["score"], 5))
            print("KEYSTAT " + json.dumps(row), flush=True)
            if a.out:
                with open(a.out, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
