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
level for level; software/tests/test_bcuq.py checks that.
"""
from __future__ import annotations

import torch

from .binary_coding import decode, signs_to_codes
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


def _greedy_normalized(u: torch.Tensor, bits: int) -> torch.Tensor:
    """Greedy BEA on u = (x - x_min) / delta, i.e. in units of the step.

    In these units zp = (2^b - 1)/2 and alpha = [2^(b-2), ..., 2^-1]. The
    greedy residual after the first i planes is r_i = u - c_i, where c_i is
    the centre of the code interval chosen so far, so s_i = sign(u - c_i).
    We compare u with c_i directly instead of carrying r: c_i is an exact
    half-integer and a float comparison is exact, so no residual rounding can
    flip a bit, and the result is exactly nearest-level rounding.

    Exact ties (u == c_i) follow round-half-to-even, the rule torch.round uses
    in the A1 uniform quantizer: a tie on any but the last plane picks +1
    (code ...1000, even), on the last plane -1. The hardware's sign(0) = +1
    differs only at those exact ties.
    """
    c = torch.full_like(u, (2 ** bits - 1) / 2)
    basis = pow2_basis(bits, u.device, u.dtype)
    signs = []
    for i in range(bits):
        tie_sign = -1.0 if i == bits - 1 else 1.0
        s = torch.where(u > c, 1.0, torch.where(u < c, -1.0, tie_sign)).to(u.dtype)
        c = c + s * basis[i]      # half-integers / integers: exact in float
        signs.append(s)
    return torch.stack(signs, dim=-1)


def bcuq_encode(x: torch.Tensor, bits: int, dim: int = -1, group_size: int | None = None):
    """Online BC-UQ along `dim` (per token for values: dim=-1).

    Returns signs (grouped layout, trailing bit axis), zp and alpha in real
    units (x ~ zp + sum_i s_i alpha_i), the step delta and x_min, and the
    restore function.
    """
    if not 1 <= bits <= 16:
        raise ValueError(f"bits must be in [1, 16], got {bits}")
    xg, restore = _reshape_groups(x.float(), dim, group_size)
    xmin = xg.amin(dim=-1, keepdim=True)
    xmax = xg.amax(dim=-1, keepdim=True)
    # Same float ops as uniform.quant_asym_codes, so the encoding is bit-exact.
    delta = (xmax - xmin).clamp(min=1e-8) / (2 ** bits - 1)
    signs = _greedy_normalized((xg - xmin) / delta, bits)
    zp, alpha = bcuq_params(xmin, xmax, bits)            # zp (...,1), alpha (...,1,b)
    return signs, zp, alpha, delta, xmin, restore


def fake_quant_bcuq(x: torch.Tensor, bits: int, dim: int = -1,
                    group_size: int | None = None) -> torch.Tensor:
    """BC-UQ quantize-dequantize.

    The value is zp + sum_i s_i alpha_i = x_min + code * delta (identical
    grid); it is evaluated in the second form so that it is bit-exact with
    the A1 uniform quantizer. software/tests/test_bcuq.py checks the two forms agree.
    """
    signs, zp, alpha, delta, xmin, restore = bcuq_encode(x, bits, dim, group_size)
    codes = signs_to_codes(signs).to(delta.dtype)
    # contiguous(): the A1 uniform output is contiguous, and attention matmuls
    # on a differently strided K give different float rounding.
    return restore(codes * delta + xmin).to(x.dtype).contiguous()


def fake_quant_bcuq_bitplane(x: torch.Tensor, bits: int, dim: int = -1,
                             group_size: int | None = None) -> torch.Tensor:
    """Same quantizer, dequantized literally as zp + sum_i s_i alpha_i (the
    LUT datapath). Differs from fake_quant_bcuq only by float rounding."""
    signs, zp, alpha, _, _, restore = bcuq_encode(x, bits, dim, group_size)
    return restore(decode(signs, zp, alpha)).to(x.dtype).contiguous()


def bcuq_codes(x: torch.Tensor, bits: int, dim: int = -1, group_size: int | None = None):
    """Unsigned integer codes of the BC-UQ encoding (for comparison with uniform)."""
    signs, *_ = bcuq_encode(x, bits, dim, group_size)
    return signs_to_codes(signs)
