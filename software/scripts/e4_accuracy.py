#!/usr/bin/env python
"""E4 go/no-go, accuracy half: fixed-point LUT entries + integer RAC on real tensors.

Runs the FP model on WikiText-2 test chunks and, in sampled layers and heads,
feeds the real operands through the bit-exact golden model
(software/omnilut/lut/fixed.py) in three numerics:
    fp64   exact sums of the same quantized operands (the reference)
    fp16   the paper's datapath: FP16 LUT entries, FP32 RAC (golden.lut_gemm)
    e4     integer LUT entries of EB bits, integer RAC, one FP32 rounding
for the three GEMM kinds of Omni-LUT:
    QK   queries (scaled to logits) x calibrated Omni-LUT keys (BCQ or BC-UQ,
         AS-Bit as the PPL rows), causal: each sampled query against its prefix
    PV   softmax probabilities (from the quantized scores) x per-token BC-UQ values
    AW   layer inputs x W4 BCQ weights in the LGU layout (w_scale_dir in,
         128-column blocks), for q_proj and the MLP (fc1 / fc2, or up / down) of the sampled layers
Nothing in the model is changed. Printed per GEMM kind and EB: relative
error vs fp64 (mean over samples), the same for fp16, and for QK the mean
total-variation distance between the softmax of exact and E4 scores; also the
quantization error of the KV / weights themselves (vs unquantized operands) to
put the numbers in scale, the entry bits the bound actually used and the
accumulator bits the outputs needed.

Go rule (accuracy): E4 at EB is safe when its error is at most the FP16-LUT
datapath's (which the paper uses and is far below the quantization error);
then no PPL run is needed. If it is above fp16 but well below the
quantization error, a PPL check decides.

  python software/scripts/e4_accuracy.py --model facebook/opt-1.3b
  python software/scripts/e4_accuracy.py --model Qwen/Qwen3-8B --key-rope post --k-quant bcuq --eb 24
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from omnilut.lut.fixed import FP16, FixedPoint, bits_needed, lut_gemm_fixed  # noqa: E402
from omnilut.lut.golden_model import BitPlaneMatrix, key_quantizer_head, lut_gemm  # noqa: E402
from omnilut.quant.bcq import bcq_fit  # noqa: E402
from omnilut.quant.binary_coding import decode, optimal_encode  # noqa: E402

EBS = [8, 10, 12, 14, 16, 20, 24]


def rel(x, ref):
    return float((x.double() - ref).norm() / ref.norm().clamp(min=1e-30))


class Acc:
    """Running sums per (kind, numerics)."""

    def __init__(self):
        self.d = {}

    def add(self, key, **vals):
        e = self.d.setdefault(key, {"n": 0})
        e["n"] += 1
        for k, v in vals.items():
            if k.startswith("max_"):
                e[k] = max(e.get(k, 0), v)
            else:
                e[k] = e.get(k, 0.0) + v

    def mean(self, key, k):
        e = self.d.get(key)
        return None if not e or k not in e else (e[k] if k.startswith("max_") else e[k] / e["n"])


def measure(kind, a, W, ref_unq, acc: Acc, ebs, rules, probs_of=None):
    """One GEMM sample: a (M, K) float, W BitPlaneMatrix (K, N). ref_unq: a @ W_unquantized
    (fp64) or None. probs_of: scores -> probabilities (QK only)."""
    ref = a.double() @ W.dequant()
    o16, _ = lut_gemm(a, W, FP16)
    v = dict(err=rel(o16, ref))
    if ref_unq is not None:
        v["quant_err"] = rel(ref, ref_unq)
    if probs_of is not None:
        p_ref = probs_of(ref)
        v["tv"] = float(0.5 * (probs_of(o16.double()) - p_ref).abs().sum(-1).mean())
    acc.add((kind, "fp16"), **v)
    for eb in ebs:
        for rule in rules:
            out, ai, st = lut_gemm_fixed(a, W, FixedPoint(eb, 64, lsb_rule=rule))
            v = dict(err=rel(out, ref), max_entry_bits=bits_needed(st.max_entry),
                     max_out_bits=bits_needed(int(ai.abs().max())), overflow=st.entry_overflow)
            if probs_of is not None:
                v["tv"] = float(0.5 * (probs_of(out.double()) - p_ref).abs().sum(-1).mean())
            acc.add((kind, f"e4-{rule}-{eb}"), **v)


def weight_bitplanes(w_in_out: torch.Tensor, bits=4, cols=128, col0=0):
    """W4 BCQ of a (K=in, N=cols) block, one (zp, alpha) set per input channel
    (row-wise, the LGU layout: weights.py w_scale_dir "in", group 128)."""
    x = w_in_out[:, col0:col0 + cols].float()
    fit = bcq_fit(x, bits, rounds=20)
    s = optimal_encode(x, fit["zp"], fit["alpha"])                     # (K, N, b) ±1
    return BitPlaneMatrix.from_pm1(s, fit["alpha"], fit["zp"]), x


def build_parser(description=None):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model", default="facebook/opt-1.3b")
    p.add_argument("--bits", type=int, default=4, help="KV bits")
    p.add_argument("--k-quant", default="bcq", choices=["bcq", "bcuq"])
    p.add_argument("--as-bit-frac", type=float, default=0.25)
    p.add_argument("--eb", type=int, nargs="+", default=EBS)
    p.add_argument("--rules", nargs="+", default=["bound", "oracle"])
    p.add_argument("--chunks", type=int, default=1)
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--layers", type=int, nargs="*", default=None, help="default: every 4th layer")
    p.add_argument("--heads", type=int, default=4, help="heads sampled per layer")
    p.add_argument("--queries", type=int, default=8, help="query positions sampled per head")
    p.add_argument("--aw-tokens", type=int, default=8)
    p.add_argument("--no-aw", action="store_true")
    p.add_argument("--key-rope", default="pre", choices=["pre", "post"],
                   help="post: keys after RoPE, as the cache of a Llama-family model holds them")
    p.add_argument("--calib-cache", default="results/calib_cache")
    p.add_argument("--calib-keep-first", type=int, default=1)
    p.add_argument("--data-file", default=None)
    p.add_argument("--calib-data-file", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--dtype", default=None, choices=["fp16", "bf16", "fp32"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/extensions/e4_accuracy.jsonl")
    return p


def collect(a, meas):
    """Run the FP model with hooks; meas(kind, x, W, ref_unq, acc, probs_of=None) is called
    on every sampled GEMM. Returns (acc, layers)."""
    from omnilut.calib.collect import CalibConfig
    from omnilut.calib.keys import build_key_quantizers
    from omnilut.elastic import check_block, heads_of, kv_heads_of, project_qkv
    from omnilut.eval.perplexity import load_wikitext2_test
    from omnilut.patch_attention import KVQuantConfig, find_kv_projections
    from omnilut.runner import default_device_dtype, get_calib_stats, load_model

    torch.manual_seed(a.seed)
    device, dtype = default_device_dtype(a.device, a.dtype)
    model, tok = load_model(a.model, dtype, device)
    calib = CalibConfig(seqlen=a.seqlen, keep_first=a.calib_keep_first, data_file=a.calib_data_file,
                        key_rope=a.key_rope)
    stats = get_calib_stats(model, tok, a.model, calib, device, a.calib_cache or None)
    cfg = KVQuantConfig("omni", a.bits, a.bits, k_quant=a.k_quant, v_quant="bcuq", as_bit_frac=a.as_bit_frac,
                        key_rope=a.key_rope)
    kqs = {n: q.to("cpu") for n, q in build_key_quantizers(stats, cfg).items()}
    projs = list(find_kv_projections(model))
    layers = a.layers if a.layers is not None else list(range(0, len(projs), 4))
    mods = dict(model.named_modules())
    acc = Acc()
    handles = []
    t0 = time.time()

    for li in layers:
        name = projs[li][0]
        mod = mods[name]
        check_block(name, mod, a.key_rope)

        @torch.no_grad()
        def hook(m, args, kwargs, output, name=name, li=li):
            h = kwargs.get("hidden_states", args[0] if args else None)
            T = h.shape[1]
            D = m.head_dim
            H, share = heads_of(m), heads_of(m) // kv_heads_of(m)    # query heads per K/V head
            q, k, v = project_qkv(m, h, kwargs)
            q = q.transpose(1, 2).reshape(1, T, H * D)
            q, k, v = (x[0].float().cpu() for x in (q, k, v))
            for hh in torch.randperm(H)[:a.heads].tolist():
                sl = slice(hh * D, (hh + 1) * D)
                kv = slice(hh // share * D, (hh // share + 1) * D)
                kq = key_quantizer_head(kqs[name], hh // share, D)
                for t in sorted(torch.randint(T // 4, T, (a.queries,)).tolist()):
                    Wk = BitPlaneMatrix.from_keys(k[:t + 1, kv], kq)
                    qi = q[t:t + 1, sl]
                    meas("QK", qi, Wk, qi.double() @ k[:t + 1, kv].double().T, acc,
                         probs_of=lambda s: torch.softmax(s, -1))
                    pr = torch.softmax(qi.double() @ Wk.dequant(), -1).float()
                    Wv = BitPlaneMatrix.from_values_bcuq(v[:t + 1, kv], a.bits)
                    meas("PV", pr, Wv, pr.double() @ v[:t + 1, kv].double(), acc)
            if not a.no_aw:
                rows = torch.randint(0, T, (a.aw_tokens,))
                x_attn = h[0, rows].float().cpu()
                Wq, wf = weight_bitplanes(m.q_proj.weight.detach().float().cpu().T.contiguous())
                meas("AW", x_attn, Wq, x_attn.double() @ wf.double(), acc)
            print(f"layer {li} done ({time.time() - t0:.0f}s)", flush=True)
            return output

        handles.append(mod.register_forward_hook(hook, with_kwargs=True))
        if not a.no_aw:   # MLP inputs: fc1 (after the final LN) and fc2 (after the activation)
            lin = [(n, mm) for n, mm in mods.items() if n.startswith(name.rsplit(".", 1)[0] + ".")
                   and n.rsplit(".", 1)[-1] in ("fc1", "fc2", "up_proj", "down_proj")
                   and isinstance(mm, torch.nn.Linear)]
            for ln, lm in lin:
                @torch.no_grad()
                def fhook(m, args, output, ln=ln):
                    x = args[0].reshape(-1, args[0].shape[-1])
                    rows = torch.randint(0, x.shape[0], (a.aw_tokens,))
                    xr = x[rows].float().cpu()
                    W, wf = weight_bitplanes(m.weight.detach().float().cpu().T.contiguous())
                    meas("AW", xr, W, xr.double() @ wf.double(), acc)
                    return output
                handles.append(lm.register_forward_hook(fhook))

    ids = tok(load_wikitext2_test(a.data_file), return_tensors="pt").input_ids
    try:
        with torch.no_grad():
            for c in range(a.chunks):
                model(ids[:, c * a.seqlen:(c + 1) * a.seqlen].to(device), use_cache=False)
    finally:
        for hd in handles:
            hd.remove()
    return acc, layers


def main():
    a = build_parser().parse_args()
    acc, layers = collect(a, lambda kind, x, W, ref_unq, acc, probs_of=None:
                          measure(kind, x, W, ref_unq, acc, a.eb, a.rules, probs_of))
    report(acc, a, layers)


def report(acc: Acc, a, layers):
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    lines = []
    print(f"\n=== E4 accuracy, {a.model}, KV{a.bits} {a.k_quant.upper()} AS{round(a.as_bit_frac * 100)}, "
          f"layers {layers}, {a.chunks} x {a.seqlen} ===")
    for kind in ("QK", "PV", "AW"):
        f = acc.mean((kind, "fp16"), "err")
        if f is None:
            continue
        qe = acc.mean((kind, "fp16"), "quant_err")
        tv16 = acc.mean((kind, "fp16"), "tv")
        print(f"\n{kind}: quantization error {qe:.2e}; FP16-LUT datapath error {f:.2e}"
              + (f", softmax TV {tv16:.2e}" if tv16 is not None else "")
              + f"  ({acc.d[(kind, 'fp16')]['n']} samples)")
        print("  rule    EB   rel.err  x fp16   " + ("softmax TV  " if tv16 is not None else "")
              + "entry bits used  out bits needed  overflows")
        for rule in a.rules:
            for eb in a.eb:
                key = (kind, f"e4-{rule}-{eb}")
                e = acc.mean(key, "err")
                tv = acc.mean(key, "tv")
                r = dict(model=a.model, kv_bits=a.bits, k_quant=a.k_quant, as_bit_frac=a.as_bit_frac,
                         kind=kind, rule=rule, eb=eb, rel_err=e, rel_err_fp16=f, quant_err=qe,
                         tv=tv, tv_fp16=tv16, entry_bits_used=acc.mean(key, "max_entry_bits"),
                         out_bits_needed=acc.mean(key, "max_out_bits"),
                         overflows=acc.d[key].get("overflow", 0), samples=acc.d[key]["n"])
                lines.append(r)
                print(f"  {rule:7s} {eb:3d}  {e:8.2e}  {e / f:6.2f}   "
                      + (f"{tv:10.2e}  " if tv is not None else "")
                      + f"{r['entry_bits_used']:15d}  {r['out_bits_needed']:15d}  {int(r['overflows']):9d}")
        safe = [eb for eb in a.eb if acc.mean((kind, f"e4-bound-{eb}"), "err") is not None
                and acc.mean((kind, f"e4-bound-{eb}"), "err") <= f * 1.05]
        print(f"RESULT E4 {kind}: smallest EB with error <= FP16-LUT (bound rule): "
              f"{min(safe) if safe else 'none in sweep'}", flush=True)
    with open(a.out, "a", encoding="utf-8") as fo:
        for r in lines:
            fo.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
