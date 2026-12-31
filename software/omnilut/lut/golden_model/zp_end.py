"""Option ZP_END: the zero point is added once at the end (hardware/rtl/lut/lgu.v, ZP_END = 1).

    sum_k a_k W[k,n] = Z + sum over groups and planes of LUT[pattern],   Z = sum_k a_k zp_k

Z does not depend on the output n: it is one number per activation row (and per
scale set). The default design adds each group's part of Z to all 16 entries of the
group's plane-0 table. Here every table has the 8 entries of the half-LUT, and Z is
added up on the side (FP16 z per group, FP32 sums) and added once per output.

Bit-exact contract of the Verilog:
  * Steps are plane-major: all groups on plane 0, then all groups on plane 1, ...
  * OS-V: sums run over the steps from +0, Z runs over the groups from +0,
    out = Z + sum.
  * WS: Z is added up in the same folds as the sums (a fold's part from +0, then the
    folds in order). The last fold's partial sum starts at Z instead of +0. If plane 0
    reaches into the last fold, one more fold without steps carries Z.
  * use_zp = False: Z is left out. For Q·Kᵀ this changes every score of a query by the
    same amount, which softmax ignores (all keys of a head share the zero points).
"""
from __future__ import annotations

import torch

from ..lgu import generate_lut
from ..numerics import HW, Numerics
from ..pe_rac import lut_read_hw, pattern_bits, rac_accumulate
from .bitplanes import BitPlaneMatrix
from .golden import GROUP, prepare


def plane_major_steps(W: BitPlaneMatrix) -> list:
    """[(group, plane)] of a prepared matrix, plane by plane, unused planes left out."""
    gb = W.bits.view(-1, GROUP).amax(1).tolist()
    return [(g, i) for i in range(W.b_max) for g in range(len(gb)) if gb[g] > i]


def _step(a, W, g, i, use_zp, num):
    r = slice(g * GROUP, (g + 1) * GROUP)
    M = a.shape[0]
    zp = W.zp[r].expand(M, GROUP) if i == 0 and use_zp else None
    e, z = generate_lut(a[:, r], W.alpha[r, i].expand(M, GROUP), zp, num)
    return lut_read_hw(e, pattern_bits(W.signs[r, :, i].T), False), z      # half-LUT on every plane


def lut_gemm_zp_end(a: torch.Tensor, W: BitPlaneMatrix, num: Numerics = HW, rows: int | None = None,
                    use_zp: bool = True, overlap: bool = False, pack_as_bit: bool = True) -> torch.Tensor:
    """a (M, K) @ W (K, N). rows: None = OS-V order, else WS folds of that many steps.
    overlap: overlapped folds; few tokens (M < rows + 8) then leave no time between the
    last fold with plane 0 and the next one, so one more fold must lie in between."""
    a, W, _ = prepare(a, W, pack_as_bit)
    M, N = a.shape[0], W.shape[1]
    steps = plane_major_steps(W)
    zero = lambda *s: torch.zeros(*s, dtype=num.acc_dtype)
    if rows is None:
        acc, Z = zero(M, N), zero(M)
        for g, i in steps:
            v, z = _step(a, W, g, i, use_zp, num)
            acc = rac_accumulate(acc, v, num)
            if z is not None:
                Z = rac_accumulate(Z, z, num)
        return Z[:, None] + acc
    folds = [steps[f:f + rows] for f in range(0, len(steps), rows)]
    fz = max((f for f, fold in enumerate(folds) if any(i == 0 for _, i in fold)), default=0) + 1
    if use_zp:
        folds += [[]] * (fz + 1 + (overlap and M < rows + 8) - len(folds))
    total, Z = zero(M, N), zero(M)
    for f, fold in enumerate(folds):
        psum, zs = zero(M, N), zero(M)
        if use_zp and f == len(folds) - 1:
            psum = psum + Z[:, None]
        for g, i in fold:
            v, z = _step(a, W, g, i, use_zp, num)
            psum = rac_accumulate(psum, v, num)
            if z is not None:
                zs = rac_accumulate(zs, z, num)
        total, Z = total + psum, Z + zs
    return total


def lut_gemm_zp_end_sets(a: torch.Tensor, sets: list, num: Numerics = HW, rows: int | None = None,
                         overlap: bool = False) -> torch.Tensor:
    """Output blocks with their own scales (golden.lut_gemm_sets): one Z per block."""
    return torch.cat([lut_gemm_zp_end(a, W, num, rows, overlap=overlap) for W in sets], 1)
