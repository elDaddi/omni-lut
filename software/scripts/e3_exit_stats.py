#!/usr/bin/env python
"""E3 go/no-go: how many tokens could stop after key planes 1-2 (statistics only).

Runs the FP model on WikiText-2 test chunks. In every attention block it takes
the block's queries (scaled to logits) and keys, codes the keys with the
calibrated Omni-LUT key quantizer (default: BCQ, offset mid, AS-Bit 25%,
greedy BEA, the same as the PPL rows), and applies the certified exit rule of
omnilut.early_exit per head, for each tau. Nothing is changed in the model.

Go criterion (extensions doc, Sec. 9): at tau = 8, at least 40% of tokens exit
by plane 2 in most layers at 2K context. Also printed: average key planes read
per token, share of value rows skipped, attention mass dropped (vs the full
quantized scores; certified small), and how loose U_j is (mean of
|remainder| / U_j; 1 = tight, small = loose).

  python software/scripts/e3_exit_stats.py --model facebook/opt-1.3b --bits 4 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from omnilut.eval.perplexity import load_wikitext2_test  # noqa: E402
from omnilut.calib.collect import CalibConfig  # noqa: E402
from omnilut.calib.keys import build_key_quantizers  # noqa: E402
from omnilut.early_exit import exit_stats, merge, summarize  # noqa: E402
from omnilut.patch_attention import KVQuantConfig, find_kv_projections  # noqa: E402
from omnilut.runner import default_device_dtype, get_calib_stats, load_model  # noqa: E402


def attach(model, kqs, taus, q_mins, acc):
    """Forward hooks that accumulate exit statistics per layer (output unchanged)."""
    mods = dict(model.named_modules())
    handles = []
    for li, (name, _k, _v) in enumerate(find_kv_projections(model)):
        mod = mods[name]

        @torch.no_grad()
        def hook(m, args, kwargs, output, name=name, li=li):
            h = kwargs.get("hidden_states", args[0] if args else None)
            B, T, _ = h.shape
            H, D = m.num_heads, m.head_dim
            q = (m.q_proj(h).float() * getattr(m, "scaling", D ** -0.5))[0]   # (T, C)
            k = m.k_proj(h).float()[0]
            for b, kq in kqs.items():
                signs = kq[name].encode(k)                                   # (T, C, P)
                alpha = kq[name].alpha.to(k.device)
                for hh in range(H):
                    sl = slice(hh * D, (hh + 1) * D)
                    st = exit_stats(q[:, sl], signs[:, sl], alpha[sl], taus, q_mins)
                    for qm in q_mins:
                        key = (b, qm, li)
                        acc[key] = merge(acc.get(key), st[qm])
            return output
        handles.append(mod.register_forward_hook(hook, with_kwargs=True))
    return handles


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/opt-1.3b")
    p.add_argument("--bits", type=int, nargs="+", default=[4, 3])
    p.add_argument("--k-quant", default="bcq", choices=["bcq", "bcuq"])
    p.add_argument("--as-bit-frac", type=float, default=0.25)
    p.add_argument("--tau", type=float, nargs="+", default=[4, 6, 8, 10])
    p.add_argument("--go-tau", type=float, default=8)
    p.add_argument("--go-share", type=float, default=0.40)
    p.add_argument("--chunks", type=int, default=2, help="WikiText-2 test chunks")
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--q-min", type=int, default=1024,
                   help="second statistic over queries at position >= q-min only")
    p.add_argument("--calib-cache", default="results/calib_cache")
    p.add_argument("--calib-keep-first", type=int, default=1)
    p.add_argument("--data-file", default=None)
    p.add_argument("--calib-data-file", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default=None, choices=["fp16", "bf16", "fp32"])
    p.add_argument("--out", default="results/extensions/e3_exit_stats.jsonl")
    a = p.parse_args()

    device, dtype = default_device_dtype(a.device, a.dtype)
    model, tok = load_model(a.model, dtype, device)
    calib = CalibConfig(seqlen=a.seqlen, keep_first=a.calib_keep_first,
                        data_file=a.calib_data_file)
    stats = get_calib_stats(model, tok, a.model, calib, device, a.calib_cache or None)
    kqs = {}
    for b in a.bits:
        cfg = KVQuantConfig("omni", b, b, k_quant=a.k_quant, v_quant="bcuq",
                            as_bit_frac=a.as_bit_frac)
        kqs[b] = {n: q.to(device) for n, q in build_key_quantizers(stats, cfg).items()}
    ids = tok(load_wikitext2_test(a.data_file), return_tensors="pt").input_ids
    taus = sorted(set(a.tau) | {a.go_tau})
    q_mins = [0, a.q_min]
    acc = {}
    handles = attach(model, kqs, taus, q_mins, acc)
    t0 = time.time()
    try:
        with torch.no_grad():
            for c in range(a.chunks):
                model(ids[:, c * a.seqlen:(c + 1) * a.seqlen].to(device), use_cache=False)
                print(f"chunk {c+1}/{a.chunks} ({time.time()-t0:.0f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()

    n_layers = 1 + max(k[2] for k in acc)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    lines = []
    for b in a.bits:
        for qm in q_mins:
            per = [summarize(acc[(b, qm, li)]) for li in range(n_layers)]
            P = per[0]["planes"]
            head = (f"\n=== E3 {a.k_quant.upper()} K{b} AS{round(a.as_bit_frac*100)} "
                    f"(planes {P}), queries at position >= {qm}, {a.chunks} x {a.seqlen} ===")
            print(head)
            print("layer  " + "  ".join(f"exit<=2@{t:g}" for t in taus)
                  + "   avgKplanes@go  Vskip@go  mass_mean@go  mass_max@go  rem/U1  rem/U2")
            for li, s in enumerate(per):
                g = s[a.go_tau]
                e2 = [s[t].get("exit_by_plane2", s[t].get("exit_by_plane1", 0)) for t in taus]
                print(f"{li:5d}  " + "  ".join(f"{x:10.3f}" for x in e2)
                      + f"   {g['avg_k_planes']:13.2f}  {g['v_rows_skipped']:8.3f}"
                      f"  {g['dropped_mass_mean']:12.2e}  {g['dropped_mass_max']:11.2e}"
                      f"  {s.get('remainder_over_U1', float('nan')):6.3f}"
                      f"  {s.get('remainder_over_U2', float('nan')):6.3f}")
            for t in taus:
                e2 = [s[t].get("exit_by_plane2", 0) for s in per]
                go_layers = sum(x >= a.go_share for x in e2)
                r = dict(model=a.model, k_quant=a.k_quant, k_bits=b, as_bit_frac=a.as_bit_frac,
                         tau=t, q_min=qm, chunks=a.chunks, seqlen=a.seqlen,
                         mean_exit_by_plane1=sum(s[t]["exit_by_plane1"] for s in per) / n_layers,
                         mean_exit_by_plane2=sum(e2) / n_layers,
                         layers_ge_go_share=go_layers, n_layers=n_layers,
                         mean_avg_k_planes=sum(s[t]["avg_k_planes"] for s in per) / n_layers,
                         mean_v_rows_skipped=sum(s[t]["v_rows_skipped"] for s in per) / n_layers,
                         max_dropped_mass=max(s[t]["dropped_mass_max"] for s in per),
                         bound_violations=sum(s.get("bound_violations_1", 0) for s in per),
                         per_layer_exit_by_plane2=[round(x, 4) for x in e2])
                lines.append(r)
                verdict = ""
                if t == a.go_tau:
                    verdict = ("  -> GO" if go_layers > n_layers / 2 else "  -> NO-GO")
                print(f"RESULT E3 K{b} q>={qm} tau={t:g}: exit by plane 1 "
                      f"{r['mean_exit_by_plane1']:.3f}, by plane 2 {r['mean_exit_by_plane2']:.3f}, "
                      f"layers >= {a.go_share:.0%}: {go_layers}/{n_layers}, avg K planes "
                      f"{r['mean_avg_k_planes']:.2f}/{P}, V rows skipped "
                      f"{r['mean_v_rows_skipped']:.3f}, max dropped mass "
                      f"{r['max_dropped_mass']:.1e}{verdict}", flush=True)
    with open(a.out, "a", encoding="utf-8") as f:
        for r in lines:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
