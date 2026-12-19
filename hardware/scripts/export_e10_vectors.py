"""E10 (extension): golden-model test vectors with mantissa-limited scales,
for the RTL option lgu #(.ALPHA_MB(m)) (hardware/rtl/lut/lgu.v, fp_mul BW).

    python hardware/scripts/export_e10_vectors.py --mant 3      # -> results/test_vectors/e10_m3/<case>/
    python hardware/scripts/export_e10_vectors.py --mant 3 2

Same format as hardware/scripts/export_test_vectors.py (same golden model, FP16 LUT,
FP32 accumulate); only the scales differ: every alpha is on the m-bit
mantissa grid, made the way the E10 fake-quant makes it
(software/omnilut/quant/outliers.py):
    keys    calibrate_key_quantizer(..., alpha_mant=m)  (constrain_alpha; BCQ refits)
    values  per-token BC-UQ with the step delta = round_mantissa(range / L, m),
            zp = range midpoint (fake_quant_bcuq_ext), alpha_i = delta * 2^(b-2-i)
    weights alpha = round_mantissa(alpha, m) (E10 for the AW-GEMM scales; the
            same LGU serves the linear layers, so they need the grid too)
The script also counts scales whose FP16 pattern has non-zero low 10-m
fraction bits (off the hardware grid: only FP16 subnormals can be); the
RTL drops those bits, so they must be 0 for bit-exactness.
"""
from __future__ import annotations

import argparse
import os
import sys

HW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # hardware/
sys.path[:0] = [HW, os.path.join(os.path.dirname(HW), "software")]  # sim, scripts, omnilut

import torch

from omnilut.lut.golden_model import BitPlaneMatrix
from omnilut.lut.numerics import Numerics
from omnilut.quant.key_channel import calibrate_key_quantizer
from omnilut.quant.outliers import round_mantissa, fake_quant_bcuq_ext
from scripts.export_test_vectors import export_case, synth_keys


def values_bcuq_e10(v: torch.Tensor, bits: int, mant: int) -> BitPlaneMatrix:
    """W = V for one head, per-token BC-UQ with an E10 step (fake_quant_bcuq_ext)."""
    v = v.float()
    L = 2 ** bits - 1
    lo, hi = v.amin(-1, keepdim=True), v.amax(-1, keepdim=True)
    delta = round_mantissa((hi - lo).clamp(min=1e-8) / L, mant)
    zp = (hi + lo) / 2
    c = torch.round((v - zp) / delta + L / 2).clamp(0, L).long()           # (T, d)
    planes = torch.stack([(c >> (bits - 1 - i)) & 1 for i in range(bits)], -1)
    s = planes * 2 - 1                                                     # (T, d, b), plane 0 = MSB
    alpha = delta * 2.0 ** (bits - 2 - torch.arange(bits, dtype=torch.float32))  # (T, b)
    W = BitPlaneMatrix.from_pm1(s, alpha, zp.squeeze(-1))
    # same values as the E10 fake-quant
    ref = fake_quant_bcuq_ext(v, bits, mant=mant)
    assert torch.allclose(W.dequant().double(), ref.double(), atol=1e-5), "E10 value encoding != fake-quant"
    return W


def make_cases(seed: int, mant: int):
    g = torch.Generator().manual_seed(seed)
    d = 64
    cases = {}
    K, N, b = 16, 8, 4
    s = torch.randint(0, 2, (K, N, b), generator=g) * 2 - 1
    alpha = round_mantissa(torch.rand(K, b, generator=g) * 2.0 ** -torch.arange(b), mant)
    cases["unit_k16_n8_b4"] = (torch.randn(4, K, generator=g),
                               BitPlaneMatrix.from_pm1(s, alpha, torch.randn(K, generator=g)),
                               f"random bit-planes, alphas on the {mant}-bit mantissa grid")

    keys_cal = synth_keys(1024, d, g)
    q_cal = torch.randn(512, d, generator=g)
    keys = synth_keys(64, d, g)
    for name, bits, method, frac, M in [("qk_bcuq_k4_decode", 4, "bcuq", 0.0, 1),
                                        ("qk_bcq_k3_as25_decode", 3, "bcq", 0.25, 1),
                                        ("qk_bcq_k3_as25_prefill", 3, "bcq", 0.25, 8)]:
        kq = calibrate_key_quantizer(keys_cal, bits, method, rounds=10, as_bit_frac=frac,
                                     q_energy=q_cal.pow(2).mean(0), alpha_mant=mant)
        q = torch.randn(M, d, generator=g)
        cases[name] = (q, BitPlaneMatrix.from_keys(keys, kq),
                       f"Q·Kᵀ, keys {method} {bits}-bit, AS-Bit {frac:.0%}, E10 alphas m={mant}")

    T = 64
    v = torch.randn(T, d, generator=g) * torch.rand(T, 1, generator=g) * 3
    for name, bits, M in [("pv_bcuq_v4_decode", 4, 1), ("pv_bcuq_v3_prefill", 3, 8)]:
        p = torch.softmax(torch.randn(M, T, generator=g) * 3, -1)
        cases[name] = (p, values_bcuq_e10(v, bits, mant),
                       f"P·V, values per-token BC-UQ {bits}-bit, E10 step m={mant}")

    for name, M, K, N in [("aw_w4_decode", 1, 128, 128), ("aw_w4_prefill", 8, 64, 128)]:
        s = torch.randint(0, 2, (K, N, 4), generator=g) * 2 - 1
        row_scale = 2.0 ** torch.randint(-10, 6, (K, 1), generator=g)
        # wide scale range on purpose: some alphas fall below 2^-14 (FP16
        # subnormal), where the hardware grid is hw_grid's
        alpha = hw_grid(torch.rand(K, 4, generator=g) * row_scale * 2.0 ** -torch.arange(4), mant)
        W = BitPlaneMatrix.from_pm1(s, alpha, torch.randn(K, generator=g) * 0.01)
        cases[name] = (torch.randn(M, K, generator=g), W, f"AW-GEMM, W4 bit-planes, alphas m={mant}")
    return cases


def hw_grid(alpha: torch.Tensor, mant: int) -> torch.Tensor:
    """round_mantissa(alpha, m), then values below the FP16 normal range
    (|x| < 2^-14) rounded to the hardware grid: FP16 subnormal patterns with
    the low 10-m fraction bits zero (steps of 2^(-24+10-m)). Equal to
    round_mantissa for every normal scale."""
    a = round_mantissa(alpha.float(), mant)
    step = 2.0 ** (-24 + 10 - mant)
    return torch.where(a.abs() < 2.0 ** -14, torch.round(a / step) * step, a)


def off_grid(alpha: torch.Tensor, mant: int) -> int:
    h = alpha.half().view(torch.int16).int() & 0x3FF
    return int(((h & ((1 << (10 - mant)) - 1)) != 0).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mant", type=int, nargs="+", default=[3, 2])
    ap.add_argument("--out", default="results/test_vectors")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    num = Numerics.make("fp16", "fp32")
    for m in args.mant:
        out = os.path.join(args.out, f"e10_m{m}")
        bad_total = 0
        for name, (a, W, desc) in make_cases(args.seed, m).items():
            bad = off_grid(W.alpha, m)
            bad_total += bad
            meta = export_case(out, name, a, W, desc, num, True, (32, 4))
            print(f"m={m} {name:26s} M={meta['M']:2d} K={meta['K']:3d} N={meta['N']:3d} "
                  f"b={meta['b_max']} steps={meta['stats']['lut_steps']:3d} "
                  f"rel.err={meta['rel_error_vs_float64']:.2e} off-grid alphas={bad}")
        print(f"m={m}: written to {os.path.abspath(out)}; off-grid FP16 alphas: {bad_total}")


if __name__ == "__main__":
    main()
