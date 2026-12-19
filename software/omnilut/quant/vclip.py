"""E7 part 3 (go/no-go): clipped BC-UQ values.

The Token-Scale Estimator normally sets the value step from the token's
min/max. With a clip factor gamma (< 1) the range shrinks around the same
midpoint zp = (max + min) / 2:

    delta = gamma * (max - min) / (2^b - 1),   x_min' = zp - gamma * (max - min) / 2

Elements outside the shrunk range saturate at the end levels (the greedy BEA
saturates by itself, so the encoder is unchanged). In hardware this is one
constant multiply (or shift) in the TSE.

Two forms for the check:
  * a fixed gamma (one constant for the whole model): what the hardware does
    if one global constant is enough;
  * "mse": per token and group, the gamma from GAMMA_GRID with the lowest
    value MSE. This needs an online search, so it is not the proposed
    hardware; it is the ceiling of what any clip rule (per head, fitted
    offline) can reach on value error.
"""
from __future__ import annotations

import torch

from .uniform import _reshape_groups

GAMMA_GRID = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)


def _quant(xg, xmin, xmax, gamma, bits):
    levels = 2 ** bits - 1
    mid = (xmax + xmin) / 2
    half = gamma * (xmax - xmin) / 2
    lo = mid - half
    delta = (2 * half).clamp(min=1e-8) / levels
    code = torch.clamp(torch.round((xg - lo) / delta), 0, levels)
    return code * delta + lo


def fake_quant_bcuq_clip(x: torch.Tensor, bits: int, group_size: int | None,
                         gamma: float | str) -> torch.Tensor:
    """Per-token BC-UQ (dim -1, groups of group_size channels) with clip gamma."""
    xg, restore = _reshape_groups(x.float(), -1, group_size)
    xmin = xg.amin(dim=-1, keepdim=True)
    xmax = xg.amax(dim=-1, keepdim=True)
    if gamma == "mse":
        best = best_err = None
        for g in GAMMA_GRID:
            q = _quant(xg, xmin, xmax, g, bits)
            err = (q - xg).pow(2).sum(dim=-1, keepdim=True)
            if best is None:
                best, best_err = q, err
            else:
                take = err < best_err
                best = torch.where(take, q, best)
                best_err = torch.minimum(err, best_err)
        out = best
    else:
        out = _quant(xg, xmin, xmax, float(gamma), bits)
    return restore(out).to(x.dtype).contiguous()
