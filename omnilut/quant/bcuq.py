"""BC-UQ: uniform quantization written in binary-coding form (paper Sec. III-B, IV-B).

Online per-token version (Value path, Token-Scale Estimator + BEA):

    zp    = (x_max + x_min) / 2                    (paper Eq. 8)
    delta = (x_max - x_min) / (2^b - 1)           (paper Eq. 9)
    alpha = delta * [2^(b-2), ..., 2^0, 2^-1]      (largest first)
    x_hat = zp + sum_i s_i alpha_i,  s from the BEA's greedy encoder

Relation to plain uniform quantization x_hat = delta * (q - z_u), q in
[0, 2^b - 1]: write q = sum_i bit_i 2^(i-1) with bit_i = (s_i + 1) / 2, then
q = sum_i s_i 2^(i-2) + (2^b - 1)/2, so the binary-coded zero point is
z_bcq = z_u - (2^b - 1)/2 (paper Eq. 2) and the grid is identical. In
real units, -delta * z_bcq = x_min + delta*(2^b-1)/2 = (x_max + x_min)/2 = zp.

So BC-UQ must reproduce the A1 uniform quantizer (KIVI-style, zero = x_min)
level for level; tests/test_bcuq.py checks that.
"""
from __future__ import annotations

import torch

from .binary_coding import decode, greedy_encode, signs_to_codes
from .uniform import _reshape_groups


def pow2_basis(bits: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """[2^(b-2), ..., 2^0, 2^-1]: alpha / delta, largest first."""
    e = torch.arange(bits - 2, -2, -1, device=device, dtype=dtype)
    return torch.pow(2.0, e)


def bcuq_params(xmin: torch.Tensor, xmax: torch.Tensor, bits: int):
    """(zp, alpha) from a range. alpha has an extra trailing axis of size bits."""
    delta = (xmax - xmin).clamp(min=1e-8) / (2 ** bits - 1)
    zp = (xmax + xmin) / 2
    alpha = delta.unsqueeze(-1) * pow2_basis(bits, xmin.device, xmin.dtype)
    return zp, alpha


def bcuq_encode(x: torch.Tensor, bits: int, dim: int = -1, group_size: int | None = None):
    """Online BC-UQ along `dim` (per token for values: dim=-1).

    Returns signs (grouped layout, trailing bit axis), zp, alpha and the
    restore function, mirroring uniform.quant_asym_codes.
    """
    if not 1 <= bits <= 16:
        raise ValueError(f"bits must be in [1, 16], got {bits}")
    xg, restore = _reshape_groups(x.float(), dim, group_size)
    xmin = xg.amin(dim=-1, keepdim=True)
    xmax = xg.amax(dim=-1, keepdim=True)
    zp, alpha = bcuq_params(xmin, xmax, bits)            # zp (...,1), alpha (...,1,b)
    signs = greedy_encode(xg, zp, alpha)
    return signs, zp, alpha, restore


def fake_quant_bcuq(x: torch.Tensor, bits: int, dim: int = -1,
                    group_size: int | None = None) -> torch.Tensor:
    signs, zp, alpha, restore = bcuq_encode(x, bits, dim, group_size)
    return restore(decode(signs, zp, alpha)).to(x.dtype)


def bcuq_codes(x: torch.Tensor, bits: int, dim: int = -1, group_size: int | None = None):
    """Unsigned integer codes of the BC-UQ encoding (for comparison with uniform)."""
    signs, *_ = bcuq_encode(x, bits, dim, group_size)
    return signs_to_codes(signs)
