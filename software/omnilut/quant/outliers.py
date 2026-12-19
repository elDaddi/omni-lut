"""E9 dense-and-sparse KV and E10 constrained-mantissa scales (extension
studies, not in the paper; all off by default in KVQuantConfig).

E9. Per token, m elements of each group ("slots") leave the dense code. Each
slot stores an FP16 residual r = x - x_hat and the element's index; the LGU
multiplies q[idx] * r (keys) or p * r (values) and the RAC adds it into the
FP32 accumulator, so the correction is exact: the outlier element is
reproduced as x. The dense code is fitted over the range without the slots.
  values: online per token. The BQU picks the m elements whose removal
          shrinks the group's min/max range the most (m from the two ends of
          the sorted group), then BC-UQ encodes the rest over that range.
  keys:   offline per channel. Calibration drops each token's m largest
          per-channel z-scores (|k - median| / std) per group from the fit;
          at runtime the m elements per group with the largest
          quantization error (the BQU's greedy residual) take the slots.
Cost: one FP16 residual + a log2(group)-bit index per slot and group.

E10. A scale multiply q * alpha needs no full multiplier when alpha has only
a few mantissa bits (sign, exponent, n bits; n = 0 is a power of two).
  keys:   the calibrated alphas are rounded offline; BCQ alternates
          "round alpha" with re-encoding and least squares (keeps the best).
          BC-UQ alphas are delta times powers of two, so rounding each alpha
          is rounding delta.
  values: the BQU rounds each token's step delta before encoding, so the
          codes are fitted to the rounded scale; zp stays FP16.
"""
from __future__ import annotations

import math

import torch

from .bcq import least_squares_alpha
from .binary_coding import decode, normalize_alpha, optimal_encode
from .uniform import _reshape_groups


# ------------------------------------------------------------------ E10

def round_mantissa(x: torch.Tensor, bits: int | None) -> torch.Tensor:
    """Round to `bits` explicit mantissa bits (1.m x 2^e), nearest.
    bits = 0 gives powers of two; None returns x unchanged."""
    if bits is None:
        return x
    if bits < 0:
        raise ValueError(f"mantissa bits must be >= 0, got {bits}")
    m, e = torch.frexp(x.float())              # |m| in [0.5, 1)
    s = 2.0 ** (bits + 1)
    return torch.ldexp(torch.round(m * s) / s, e).to(x.dtype)


def constrain_alpha(k: torch.Tensor, zp: torch.Tensor, alpha: torch.Tensor,
                    mant: int, refit: bool, rounds: int = 10,
                    weights: torch.Tensor | None = None) -> torch.Tensor:
    """E10 keys: alphas (C, b) on the n-bit mantissa grid.

    k (N, C) calibration keys, zp (C,). With refit (BCQ), alternate
    encode -> least squares -> round, keeping per channel the rounded alpha
    with the lowest (weighted) MSE. weights (N, C) as in the E9 fit."""
    a, _ = normalize_alpha(round_mantissa(alpha.float(), mant))
    if not refit:
        return a
    kr = k.T.contiguous().float()                       # (C, N)
    wr = None if weights is None else weights.T.contiguous().float()

    def err(al):
        y = decode(optimal_encode(kr, zp, al), zp[:, None], al[:, None, :])
        d = (kr - y).pow(2)
        return d.mean(1) if wr is None else (d * wr).sum(1) / wr.sum(1).clamp(min=1e-30)

    best, best_e = a, err(a)
    for _ in range(rounds):
        s = optimal_encode(kr, zp, a)
        a_ls, _ = normalize_alpha(least_squares_alpha(kr - zp[:, None], s, weights=wr))
        a, _ = normalize_alpha(round_mantissa(a_ls, mant))
        e = err(a)
        better = e < best_e
        if not better.any():
            break
        best = torch.where(better[:, None], a, best)
        best_e = torch.minimum(e, best_e)
    return best


# ------------------------------------------------------------------ E9 values

def fake_quant_bcuq_ext(x: torch.Tensor, bits: int, group_size: int | None = None,
                        slots: int = 0, mant: int | None = None) -> torch.Tensor:
    """Per-token BC-UQ along the last axis with E9 slots and/or an E10 step.

    Levels are zp + (c - (2^b - 1)/2) * delta, c in [0, 2^b - 1] (the BC-UQ
    grid, zp = range midpoint). Without slots and mant it equals
    fake_quant_bcuq up to float rounding."""
    xg, restore = _reshape_groups(x.float(), -1, group_size)
    n = xg.shape[-1]
    if slots >= n:
        raise ValueError(f"{slots} slots for groups of {n}")
    mask = None
    if slots:
        srt, order = xg.sort(-1)
        # a slots from the bottom, slots - a from the top: keep the smallest range
        rng = torch.stack([srt[..., n - 1 - (slots - a)] - srt[..., a]
                           for a in range(slots + 1)], -1)
        a = rng.argmin(-1, keepdim=True)                       # (..., 1)
        lo = srt.gather(-1, a)
        hi = srt.gather(-1, n - 1 - slots + a)
        rank = torch.empty_like(order).scatter_(
            -1, order, torch.arange(n, device=x.device).expand_as(order))
        mask = (rank < a) | (rank > n - 1 - slots + a)
    else:
        lo = xg.amin(-1, keepdim=True)
        hi = xg.amax(-1, keepdim=True)
    L = 2 ** bits - 1
    delta = round_mantissa((hi - lo).clamp(min=1e-8) / L, mant)
    zp = (hi + lo) / 2
    c = torch.round((xg - zp) / delta + L / 2).clamp(0, L)
    y = zp + (c - L / 2) * delta
    if mask is not None:
        y = torch.where(mask, xg, y)                           # exact correction
    return restore(y).to(x.dtype).contiguous()


# ------------------------------------------------------------------ E9 keys

def _topk_mask(score: torch.Tensor, slots: int, group: int) -> torch.Tensor:
    """score (..., C) -> bool mask with the top `slots` per group of channels."""
    *lead, C = score.shape
    if C % group:
        raise ValueError(f"{C} channels not divisible by E9 group {group}")
    s = score.reshape(*lead, C // group, group)
    idx = s.topk(slots, -1).indices
    m = torch.zeros_like(s, dtype=torch.bool).scatter_(-1, idx, True)
    return m.reshape(*lead, C)


def key_calib_outliers(k: torch.Tensor, slots: int, group: int):
    """E9 key calibration: (k_fit, weights, mask) for calibration keys k (N, C).

    The `slots` largest per-channel z-scores of each token and group are
    dropped from the fit: weight 0, and the value replaced by the channel's
    mid-range of the kept keys so it moves neither min/max nor the fixed
    BCQ offset."""
    k = k.float()
    z = (k - k.median(0).values).abs() / k.std(0).clamp(min=1e-8)
    mask = _topk_mask(z, slots, group)
    lo = torch.where(mask, torch.full_like(k, math.inf), k).amin(0)
    hi = torch.where(mask, torch.full_like(k, -math.inf), k).amax(0)
    k_fit = torch.where(mask, ((lo + hi) / 2).expand_as(k), k)
    return k_fit, (~mask).float(), mask


def with_key_outliers(kq, slots: int, group: int):
    """Runtime E9 keys: kq(x) with the `slots` largest-error elements of each
    token and group of channels exact. x: (B, T, C)."""
    def f(x):
        y = kq(x)
        m = _topk_mask((x.float() - y.float()).abs(), slots, group)
        return torch.where(m, x, y)
    return f


def e9_bits_per_elem(slots: int, group: int, residual_bits: int = 16) -> float:
    """Storage per element for E9 slots: FP16 residual + index per slot."""
    return slots * (residual_bits + math.ceil(math.log2(group))) / group
