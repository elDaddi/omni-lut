#!/usr/bin/env python
"""E3 follow-up: which number format for the LUT entries? Accuracy on real tensors.

Same harness as e4_accuracy.py (WikiText-2, sampled layers / heads / queries of the
FP model; QK = queries x calibrated Omni-LUT keys, PV = probabilities x per-token
BC-UQ values, AW = layer inputs x W4 BCQ weights), but each GEMM is run with every
LUT entry format of software/omnilut/lut/lut_formats.py:

  fp16                 paper: FP16 entries, FP32 RAC
  row:<rule>:<EB>      E3: EB-bit ints, one grid per activation row (rule bound | tight | oracle | expb)
  pclass:<rule>:<EB>:<C>:<D>  row grids per magnitude class of groups (C classes of D binades)
  split:<rule>:<EB>    row grids for two classes of groups: the sink token's group / the rest
                       (P·V only; on QK and AW it is the same as row)
  bfp:<share>:<EB>:<S> block floating point: one exponent per table | group | block<n> of groups,
                       chosen by the LGU, RAC shifts the entry by 0..S
  mf:<E>:<M>           mini-float entries (sign, E exponent, M mantissa bits), e.g. 4:3 = FP8 e4m3,
                       5:0 = power-of-two (log) entries

Printed per GEMM kind: error relative to the exact sum of the same quantized operands,
the same as a multiple of the FP16-LUT datapath's error, softmax TV (QK), stored entry
bits, accumulator bits needed, overflows, and for bfp the largest shift used. Lines
starting with RESULT are the summary to paste.

  python software/scripts/e3_lut_formats.py --model facebook/opt-1.3b       # laptop, ~20-30 min CPU
  python software/scripts/e3_lut_formats.py --synthetic                      # no model, 1 min
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from e4_accuracy import Acc, build_parser, collect, rel, weight_bitplanes  # noqa: E402
from omnilut.lut.golden_model import BitPlaneMatrix  # noqa: E402
from omnilut.lut.lut_formats import LutFormat, lut_gemm_format, parse_format  # noqa: E402

FORMATS = [
    "fp16",
    "row:bound:16", "row:bound:20", "row:bound:24",
    "row:tight:16", "row:tight:20",
    "row:oracle:16", "row:oracle:20",
    "row:expb:16", "row:expb:20",
    "pclass:bound:16:2:8", "pclass:bound:16:4:4", "pclass:tight:16:4:4",
    "pclass:bound:20:2:6", "pclass:bound:20:3:4",
    "split:bound:16", "split:bound:20", "split:tight:16", "split:tight:20",
    "bfp:table:12:8", "bfp:table:16:4", "bfp:table:16:8", "bfp:table:16:12",
    "bfp:group:16:8", "bfp:block8:16:8",
    "mf:4:3", "mf:5:2", "mf:4:7", "mf:5:6", "mf:5:10", "mf:5:0",
]


def make_meas(fmts):
    def meas(kind, x, W, ref_unq, acc: Acc, probs_of=None):
        ref = x.double() @ W.dequant()
        p_ref = probs_of(ref) if probs_of is not None else None
        for f in fmts:
            g = f
            if f.kind == "split" and kind != "PV":
                g = LutFormat("row", eb=f.eb, rule=f.rule)
            out, st = lut_gemm_format(x, W, g)
            v = dict(err=rel(out, ref), max_entry_bits=st.entry_bits, max_out_bits=st.out_bits,
                     overflow=st.entry_overflow, max_shift=st.max_shift, shift=st.mean_shift)
            if f.kind == "fp16" and ref_unq is not None:
                v["quant_err"] = rel(ref, ref_unq)
            if p_ref is not None:
                v["tv"] = float(0.5 * (probs_of(out.double()) - p_ref).abs().sum(-1).mean())
            acc.add((kind, f.label()), **v)
    return meas


def synthetic(meas, acc, n=24, seed=0):
    """Attention-like operands without a model: keys with outlier channels (per-channel
    BC-UQ), a sink token (huge logit, small value), per-token BC-UQ values, AW inputs
    with outlier channels and W4 BCQ weights."""
    g = torch.Generator().manual_seed(seed)
    D = 64
    for s in range(n):
        T = int(torch.randint(256, 2048, (1,), generator=g))
        k = torch.randn(T, D, generator=g)
        k[:, :4] *= 6
        q = torch.randn(1, D, generator=g) * 0.4
        q[0, 0] += 3.0                                                       # sink direction
        k_sink = k.clone()
        k_sink[0, 0] = 40.0
        Wk = BitPlaneMatrix.from_values_bcuq(k_sink.T.contiguous(), 4)       # rows = channels
        meas("QK", q, Wk, q.double() @ k_sink.double().T, acc, probs_of=lambda z: torch.softmax(z, -1))
        pr = torch.softmax(q.double() @ Wk.dequant(), -1).float()
        v = torch.randn(T, D, generator=g)
        v[0] *= 0.05
        Wv = BitPlaneMatrix.from_values_bcuq(v, 4)
        meas("PV", pr, Wv, pr.double() @ v.double(), acc)
        if s % 4 == 0:
            x = torch.randn(4, 512, generator=g)
            x[:, :6] *= 30
            Ww, wf = weight_bitplanes(torch.randn(512, 128, generator=g) * 0.02)
            meas("AW", x, Ww, x.double() @ wf.double(), acc)


def report(acc: Acc, a, fmts, where):
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    print(f"\n=== E3 LUT entry formats, {where} ===")
    lines, summ = [], {f.label(): {} for f in fmts}
    for kind in ("QK", "PV", "AW"):
        f16 = acc.mean((kind, "fp16-lut/fp32-rac"), "err")
        if f16 is None:
            continue
        qe = acc.mean((kind, "fp16-lut/fp32-rac"), "quant_err")
        n = acc.d[(kind, "fp16-lut/fp32-rac")]["n"]
        print(f"\n{kind}: quantization error {qe if qe is None else f'{qe:.2e}'}; FP16-LUT error {f16:.2e} ({n} samples)")
        print(f"  {'format':24s} bits  rel.err   x fp16  {'softmax TV' if kind == 'QK' else '':10s}  "
              "entry  out  ovf  max shift")
        for f in fmts:
            key = (kind, f.label())
            e = acc.mean(key, "err")
            tv = acc.mean(key, "tv")
            r = dict(model=a.model, kind=kind, format=f.label(), stored_bits=f.stored_bits, rel_err=e,
                     x_fp16=e / f16, rel_err_fp16=f16, quant_err=qe, tv=tv,
                     entry_bits=acc.mean(key, "max_entry_bits"), out_bits=acc.mean(key, "max_out_bits"),
                     overflows=int(acc.d[key].get("overflow", 0)), max_shift=acc.mean(key, "max_shift"),
                     samples=acc.d[key]["n"])
            lines.append(r)
            summ[f.label()][kind] = e / f16
            print(f"  {f.label():24s} {f.stored_bits:4d}  {e:8.2e} {e / f16:8.2f}  "
                  + (f"{tv:10.2e}" if tv is not None else " " * 10)
                  + f"  {r['entry_bits']:5d} {r['out_bits']:4d} {r['overflows']:4d}"
                  + (f"  {r['max_shift']:9d}" if f.kind == "bfp" else ""))
    print()
    for f in fmts:
        s = summ[f.label()]
        print(f"RESULT {f.label():24s} " + "  ".join(f"{k} {v:8.2f}x" for k, v in s.items())
              + ("   <= fp16 everywhere" if s and max(s.values()) <= 1.05 else ""), flush=True)
    with open(a.out, "a", encoding="utf-8") as fo:
        for r in lines:
            fo.write(json.dumps(r) + "\n")


def main():
    p = build_parser(__doc__.split("\n")[0])
    p.add_argument("--formats", nargs="+", default=FORMATS)
    p.add_argument("--synthetic", action="store_true", help="no model: attention-like random operands")
    p.add_argument("--samples", type=int, default=24, help="--synthetic: QK/PV samples")
    p.set_defaults(out="results/extensions/e3_lut_formats.jsonl")
    a = p.parse_args()
    fmts = [parse_format(s) for s in a.formats]
    meas = make_meas(fmts)
    t0 = time.time()
    if a.synthetic:
        a.model = "synthetic"
        acc = Acc()
        synthetic(meas, acc, a.samples, a.seed)
        where = f"synthetic ({a.samples} samples)"
    else:
        acc, layers = collect(a, meas)
        where = (f"{a.model}, KV{a.bits} {a.k_quant.upper()} AS{round(a.as_bit_frac * 100)}, "
                 f"layers {layers}, {a.chunks} x {a.seqlen}")
    report(acc, a, fmts, where)
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
