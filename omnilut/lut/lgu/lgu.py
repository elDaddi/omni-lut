"""Scale-aware LUT Generation Unit (LGU), paper Sec. IV-C, Fig. 8.

One LUT serves one 4-element group of the reduction axis and one bit-plane.
Inputs, for that group and plane:
    a[0..3]      the activations (a query's channels for Q·Kᵀ, a row of
                 attention probabilities for P·V, an input row for AW-GEMM)
    alpha[0..3]  the scaling factor of bit-plane i for each of the 4 rows of
                 the quantized matrix ("row-wise" = per Key channel / per
                 Value token / per weight row)
    zp[0..3]     the zero points of the 4 rows (first bit-plane only)

Stage 1, scaling:   c_j = a_j * alpha_j                  (4 FP multipliers)
Stage 2, table:     the 8 entries with the sign of c_0 fixed to +1
                    e[k] = c_0 ± c_1 ± c_2 ± c_3,
                    built as (c_0 ± c_1) ± (c_2 ± c_3): 6 adders + 6
                    subtractors, exactly the count the paper gives.
Zero point:         z = (a_0 zp_0 + a_1 zp_1) + (a_2 zp_2 + a_3 zp_3),
                    produced with the first bit-plane's LUT and added to
                    every entry it reads (see pe_rac for where it is added).

Half-LUT index k (3 bits) of entry e[k]: bit 2 = sign of c_1, bit 1 = sign
of c_2, bit 0 = sign of c_3 (1 means +). The other 8 entries of the full
16-entry table are -e[~k & 7] (sign symmetry, paper ref. [67]).

All functions are vectorized over leading axes; the last axis has size 4 for
inputs and 8 for tables. Every op rounds to numerics.lut_dtype.
"""
from __future__ import annotations

import torch

from ..numerics import HW, Numerics


def scale_stage(a: torch.Tensor, alpha: torch.Tensor, num: Numerics = HW) -> torch.Tensor:
    """c_j = a_j * alpha_j, rounded to lut_dtype. a, alpha: (..., 4)."""
    dt = num.lut_dtype
    return a.to(dt) * alpha.to(dt)


def table_stage(c: torch.Tensor, num: Numerics = HW) -> torch.Tensor:
    """Half-LUT e (..., 8) from scaled activations c (..., 4)."""
    dt = num.lut_dtype
    c = c.to(dt)
    c0, c1, c2, c3 = c.unbind(-1)
    p, m = c0 + c1, c0 - c1          # sign of c_1: + / -
    P, Q = c2 + c3, c2 - c3          # (c_2, c_3) = (+,+) / (+,-)
    # k = (s1 << 2) | (s2 << 1) | s3
    e = [m - P,   # 000: c0 - c1 - c2 - c3
         m - Q,   # 001: c0 - c1 - c2 + c3
         m + Q,   # 010: c0 - c1 + c2 - c3
         m + P,   # 011: c0 - c1 + c2 + c3
         p - P,   # 100
         p - Q,   # 101
         p + Q,   # 110
         p + P]   # 111
    return torch.stack(e, dim=-1)


def zero_point_term(a: torch.Tensor, zp: torch.Tensor, num: Numerics = HW) -> torch.Tensor:
    """z = (a_0 zp_0 + a_1 zp_1) + (a_2 zp_2 + a_3 zp_3). a, zp: (..., 4)."""
    dt = num.lut_dtype
    t = a.to(dt) * zp.to(dt)
    t0, t1, t2, t3 = t.unbind(-1)
    return (t0 + t1) + (t2 + t3)


def full_table(e: torch.Tensor) -> torch.Tensor:
    """The 16-entry table implied by a half-LUT, indexed by the 4-bit pattern
    (s0 s1 s2 s3), s0 the MSB. For checking only: hardware stores e."""
    k = torch.arange(8, device=e.device)
    neg = -e[..., (~k) & 7]                    # s0 = 0 rows
    return torch.cat([neg, e], dim=-1)


def generate_lut(a: torch.Tensor, alpha: torch.Tensor, zp: torch.Tensor | None = None,
                 num: Numerics = HW):
    """One LGU pass: (half_lut (..., 8), z (...) or None)."""
    e = table_stage(scale_stage(a, alpha, num), num)
    z = None if zp is None else zero_point_term(a, zp, num)
    return e, z
