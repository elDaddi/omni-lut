"""Naive asymmetric uniform (min/max) quantization, used as the A1 baseline.

All functions are "fake quant": they return a tensor in the input dtype whose
values lie on the quantization grid, so the rest of the model runs unchanged.
"""
from __future__ import annotations

import torch


def _reshape_groups(x: torch.Tensor, dim: int, group_size: int | None):
    """Move `dim` to the end and split it into groups of `group_size`.

    Returns (x_grouped, restore_fn). Statistics are later taken over the last
    axis of x_grouped, so each group gets its own scale and zero point.
    """
    x = x.movedim(dim, -1)
    shape = x.shape
    n = shape[-1]
    if group_size is None or group_size >= n:
        g = n
    else:
        g = group_size
    pad = (-n) % g
    if pad:
        # Pad with the last value so padding never widens the min/max range.
        x = torch.cat([x, x[..., -1:].expand(*shape[:-1], pad)], dim=-1)
    xg = x.reshape(*shape[:-1], -1, g)

    def restore(y: torch.Tensor) -> torch.Tensor:
        y = y.reshape(*shape[:-1], n + pad)[..., :n]
        return y.movedim(-1, dim)

    return xg, restore


def quant_asym_codes(x: torch.Tensor, bits: int, dim: int = -1,
                     group_size: int | None = None):
    """Asymmetric uniform quantization of `x` along `dim`.

    Min and max are taken over `dim` (in groups of `group_size` elements along
    it, or over all of it when group_size is None). Returns integer codes in
    [0, 2^bits - 1], plus the scale and zero point needed to dequantize, all
    in the grouped layout, and a function that puts a dequantized tensor back
    in the original layout.
    """
    if not 1 <= bits <= 16:
        raise ValueError(f"bits must be in [1, 16], got {bits}")
    qmax = 2 ** bits - 1
    xg, restore = _reshape_groups(x.float(), dim, group_size)
    xmin = xg.amin(dim=-1, keepdim=True)
    xmax = xg.amax(dim=-1, keepdim=True)
    scale = (xmax - xmin).clamp(min=1e-8) / qmax
    # Zero point is the group minimum, kept in floating point (KIVI-style),
    # so min and max are both exactly on the grid: x_hat = code*scale + min.
    zero = xmin
    codes = torch.clamp(torch.round((xg - zero) / scale), 0, qmax)
    return codes, scale, zero, restore


def fake_quant_asym(x: torch.Tensor, bits: int, dim: int = -1,
                    group_size: int | None = None) -> torch.Tensor:
    """Quantize then dequantize `x` (see quant_asym_codes)."""
    codes, scale, zero, restore = quant_asym_codes(x, bits, dim, group_size)
    return restore(codes * scale + zero).to(x.dtype)
