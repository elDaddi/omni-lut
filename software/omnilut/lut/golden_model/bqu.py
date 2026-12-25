"""Bit-exact golden model of the Binary-coding Quantization Unit (BQU), paper Sec. IV-B.

The BQU turns one full-precision Key or Value head vector x (D channels,
FP16) into b bit-planes s_i in {-1, +1}^D, so that

    x ~ zp + sum_i s_i * alpha_i

Two hardware blocks:

TSE (Token-Scale Estimator), Value path only. A comparison tree finds x_min
and x_max of the token, then
    zp    = (x_max + x_min) * 0.5                          (paper Eq. 6)
    delta = (x_max - x_min) * fp16(1 / (2^b - 1))          (paper Eq. 6)
    alpha_i = delta * 2^(b-2-i),  i = 0..b-1               (power-of-two basis)
The Key path skips the TSE: zp_c and alpha_{i,c} per channel come from
offline calibration (A3/A4), with alpha = 0 on the planes a channel does not
have (AS-Bit).

BEA (BCQ Encoder Array). Per channel, greedy residual (paper Eq. 8-9):
    r = x - zp;  for i in 0..b-1:  s_i = sign(r) (sign(+-0) = +1);  r = r - s_i alpha_i

Every operation is one FP16 IEEE operation (round to nearest even), in the
order written, which is what the RTL (hardware/rtl/bqu) does. Choices the paper does
not state (see hardware/rtl/README.md): FP16 arithmetic; the division by 2^b - 1 is a
multiply by the rounded reciprocal; min/max ties keep the left operand of a
balanced pairwise tree; a constant token gives delta = 0, so alpha = 0 and
x_hat = zp (the software quantizer clamps delta to 1e-8 instead).

The software quantizers (omnilut.quant: bcuq_encode, greedy_encode) work in
FP32 and, for values, decide the bits exactly by comparing with the level
centres. So the FP16 BQU can disagree with them on values that sit very close
to a decision boundary; software/tests/test_bqu.py measures how often.
"""
from __future__ import annotations

import torch

F16 = torch.float16


def recip_const(bits: int) -> torch.Tensor:
    """fp16(1 / (2^b - 1)), the TSE's constant."""
    return torch.tensor(1.0 / (2 ** bits - 1), dtype=F16)


def _tree_reduce(x: torch.Tensor, pick_left) -> torch.Tensor:
    """Balanced pairwise tree over the last axis (size a power of two)."""
    while x.shape[-1] > 1:
        a, b = x[..., 0::2], x[..., 1::2]
        x = torch.where(pick_left(a, b), a, b)
    return x[..., 0]


def tse(x: torch.Tensor, bits: int, b_max: int | None = None, planes: int | None = None):
    """Token-Scale Estimator. x: (T, D) FP16, D a power of two.
    Returns zp (T,), delta (T,), alpha (T, b_max) in FP16 (alpha = 0 for i >= planes).
    planes (default bits) > bits is extension E1: the token is written with
    extra planes, alpha_i = delta * 2^(bits-2-i) continues halving."""
    x = x.to(F16)
    b_max = b_max or bits
    xmin = _tree_reduce(x, lambda a, b: ~(b < a))      # keep a unless b < a
    xmax = _tree_reduce(x, lambda a, b: ~(b > a))      # keep a unless b > a
    zp = (xmax + xmin) * torch.tensor(0.5, dtype=F16)
    delta = (xmax - xmin) * recip_const(bits)
    alpha = torch.zeros(x.shape[0], b_max, dtype=F16)
    for i in range(planes or bits):
        alpha[:, i] = delta * torch.tensor(2.0 ** (bits - 2 - i), dtype=F16)
    return zp, delta, alpha


def bea(x: torch.Tensor, zp: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Greedy BCQ Encoder Array. x: (T, D); zp and alpha broadcast against
    (T, D) and (T, D, b). Returns signs (T, D, b) as bool (True = +1)."""
    x = x.to(F16)
    r = x - zp.to(F16)
    alpha = alpha.to(F16)
    out = []
    for i in range(alpha.shape[-1]):
        s = r >= 0                                       # sign(+-0) = +1
        a = alpha[..., i]
        r = r - torch.where(s, a, -a)
        out.append(s)
    return torch.stack(out, dim=-1)


def bqu_value(x: torch.Tensor, bits: int, b_max: int | None = None, planes: int | None = None):
    """Value path: per-token TSE + BEA. Returns (signs (T, D, b_max) bool, zp (T,), alpha (T, b_max))."""
    zp, _, alpha = tse(x, bits, b_max, planes)
    return bea(x, zp[:, None], alpha[:, None, :]), zp, alpha


def bqu_key(x: torch.Tensor, zp: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Key path: per-channel calibrated zp (D,) and alpha (D, b_max), FP16."""
    return bea(x, zp.to(F16)[None, :], alpha.to(F16)[None, :, :])
