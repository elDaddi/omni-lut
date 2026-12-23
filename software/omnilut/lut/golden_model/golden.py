"""Bit-exact golden model of the Omni-LUT LUT GEMM: LGU + PE/RAC.

    out[m, n] = sum_k a[m, k] * W[k, n],  W given as bit-planes (bitplanes.py)

Algebra (per group g of 4 rows of W, k in g):

    sum_k a_k W[k,n] = sum_k a_k zp_k                       <- z, plane 0 only
                     + sum_i sum_k (a_k alpha_{k,i}) s_i[k,n]  <- LUT_i[pattern]

so for every (group, plane) the LGU builds one table from the 4 scaled
activations a_k * alpha_{k,i}, and every output column n reads it with its
own 4 sign bits. The scaling lives inside the table, which is why each of the
4 rows may have its own scale ("row-wise", paper Fig. 7(b)).

Order of operations (this is the contract the RTL must follow):
  * K is padded to a multiple of 4 with a = 0, alpha = 0, zp = 0.
  * With pack_as_bit, rows are first sorted by bit count (stable, most bits
    first) so AS-Bit high-bit rows share groups; a (group, plane) step whose
    4 rows all lack that plane is skipped. Without it, every group runs
    b_max planes (missing planes have alpha = 0 and add ±0).
  * Steps run group by group (in order), and within a group plane 0 first.
  * acc starts at +0 and every step does acc = acc + v in acc_dtype.
This sequential order is what one RAC does on its own, i.e. the OS-V
(decode) dataflow of the array. The WS (prefill) dataflow splits the step
list into folds of `rows` steps (one step per PE row); inside a fold the
partial sum runs down the column starting from +0, and the output
accumulator adds the folds in order: see lut_gemm_folded. Neither order is
given in the paper; both are what the RTL (hardware/rtl/array) does.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ..lgu import generate_lut, hw_table
from ..numerics import HW, Numerics
from ..pe_rac import lut_read_hw, pattern_bits, rac_accumulate
from .bitplanes import BitPlaneMatrix

GROUP = 4


@dataclass
class LutStats:
    groups: int = 0
    lut_steps: int = 0          # (group, plane) LUTs generated per activation row
    skipped_steps: int = 0      # AS-Bit steps with no row using the plane
    lookups: int = 0            # RAC reads in total (M * N per step)
    trace: list = field(default_factory=list)


def prepare(a: torch.Tensor, W: BitPlaneMatrix, pack_as_bit: bool = True):
    """Pad K to a multiple of 4 and (optionally) pack AS-Bit rows.
    Returns (a (M, Kp), W' with Kp rows, row order (Kp,) into the padded K)."""
    M, K = a.shape
    assert W.shape[0] == K, f"a has K={K}, W has {W.shape[0]} rows"
    pad = (-K) % GROUP
    signs, alpha, zp, bits = W.signs, W.alpha, W.zp, W.bits
    if pad:
        N, b = W.shape[1], W.b_max
        a = torch.cat([a, a.new_zeros(M, pad)], 1)
        signs = torch.cat([signs, signs.new_ones(pad, N, b)], 0)
        alpha = torch.cat([alpha, alpha.new_zeros(pad, b)], 0)
        zp = torch.cat([zp, zp.new_zeros(pad)], 0)
        bits = torch.cat([bits, bits.new_zeros(pad)], 0)
    order = torch.arange(K + pad)
    if pack_as_bit:
        order = torch.sort(-bits, stable=True).indices
        a, signs, alpha, zp, bits = a[:, order], signs[order], alpha[order], zp[order], bits[order]
    return a, BitPlaneMatrix(signs, alpha, zp, bits), order


def lut_gemm(a: torch.Tensor, W: BitPlaneMatrix, num: Numerics = HW,
             pack_as_bit: bool = True, trace: bool = False):
    """Golden LUT GEMM. a: (M, K). Returns (out (M, N) in acc_dtype, LutStats).

    trace=True records every step's inputs and outputs (for test vectors).
    """
    a, W, _ = prepare(a, W, pack_as_bit)
    M, Kp = a.shape
    N, b = W.shape[1], W.b_max
    acc = torch.zeros(M, N, dtype=num.acc_dtype)
    st = LutStats(groups=Kp // GROUP)
    for g in range(Kp // GROUP):
        r = slice(g * GROUP, (g + 1) * GROUP)
        ag = a[:, r]                                         # (M, 4)
        for i in range(b):
            if int(W.bits[r].max()) <= i:
                st.skipped_steps += 1
                continue
            alpha = W.alpha[r, i].expand(M, GROUP)
            zp = W.zp[r].expand(M, GROUP) if i == 0 else None
            e, z = generate_lut(ag, alpha, zp, num)          # (M, 8), (M,)
            table = hw_table(e, z, num)                      # (M, 16) LGU output
            pat = pattern_bits(W.signs[r, :, i].T)           # (N,)
            v = lut_read_hw(table, pat, i == 0)              # (M, N)
            acc = rac_accumulate(acc, v, num)
            st.lut_steps += 1
            st.lookups += M * N
            if trace:
                st.trace.append(dict(group=g, plane=i, lut=e.clone(), table=table.clone(),
                                     z=None if z is None else z.clone(),
                                     pattern=pat.clone(), acc=acc.clone()))
    return acc, st


def lut_gemm_scalar(a: torch.Tensor, W: BitPlaneMatrix, num: Numerics = HW,
                    pack_as_bit: bool = True) -> torch.Tensor:
    """The same computation written one scalar at a time, the way an RTL
    engineer would read it. It never forms a half-LUT: each read value is
    built directly as ((s0 c0 + s1 c1) + (s2 c2 + s3 c3)) [+ z]. Slow: for
    small test cases only. Must equal lut_gemm bit for bit."""
    a, W, _ = prepare(a, W, pack_as_bit)
    M, Kp = a.shape
    N, b = W.shape[1], W.b_max
    L, A = num.lut_dtype, num.acc_dtype
    out = torch.zeros(M, N, dtype=A)
    for m in range(M):
        for n in range(N):
            acc = torch.zeros((), dtype=A)
            for g in range(Kp // GROUP):
                ks = range(g * GROUP, (g + 1) * GROUP)
                for i in range(b):
                    if max(int(W.bits[k]) for k in ks) <= i:
                        continue
                    t = []
                    for k in ks:
                        c = a[m, k].to(L) * W.alpha[k, i].to(L)
                        t.append(c if W.signs[k, n, i] else -c)
                    v = (t[0] + t[1]) + (t[2] + t[3])
                    if i == 0:
                        zs = [a[m, k].to(L) * W.zp[k].to(L) for k in ks]
                        v = v + ((zs[0] + zs[1]) + (zs[2] + zs[3]))
                    acc = acc + v.to(A)
            out[m, n] = acc
    return out


def lut_gemm_folded(a: torch.Tensor, W: BitPlaneMatrix, rows: int, num: Numerics = HW,
                    pack_as_bit: bool = True) -> torch.Tensor:
    """Golden LUT GEMM in the reduction order of the WS dataflow (hardware/rtl/array):

        steps = the same step list as lut_gemm (packed, skipped steps omitted)
        for each fold of `rows` consecutive steps:
            psum = +0; psum = psum + v for each step of the fold (acc_dtype)
            total = total + psum                       (total starts at +0)

    Equal to lut_gemm when the whole step list fits in one fold."""
    a, W, _ = prepare(a, W, pack_as_bit)
    M, Kp = a.shape
    N, b = W.shape[1], W.b_max
    steps = [(g, i) for g in range(Kp // GROUP) for i in range(b)
             if int(W.bits[g * GROUP:(g + 1) * GROUP].max()) > i]
    total = torch.zeros(M, N, dtype=num.acc_dtype)
    for f in range(0, len(steps), rows):
        psum = torch.zeros(M, N, dtype=num.acc_dtype)
        for g, i in steps[f:f + rows]:
            r = slice(g * GROUP, (g + 1) * GROUP)
            alpha = W.alpha[r, i].expand(M, GROUP)
            zp = W.zp[r].expand(M, GROUP) if i == 0 else None
            e, z = generate_lut(a[:, r], alpha, zp, num)
            v = lut_read_hw(hw_table(e, z, num), pattern_bits(W.signs[r, :, i].T), i == 0)
            psum = rac_accumulate(psum, v, num)
        total = rac_accumulate(total, psum, num)
    return total


def lut_gemm_sets(a: torch.Tensor, sets: list, num: Numerics = HW, rows: int | None = None) -> torch.Tensor:
    """LUT GEMM whose output columns are split into blocks with their own scales.

    sets: one BitPlaneMatrix per block of consecutive outputs, each with its own
    alpha and zp per input row (4-bit weights: one block = 128 outputs, the
    columns of one PE row). The LUT holds a * alpha, so every block needs its
    own LUTs and is a LUT GEMM of its own: OS-V gives each PE row its own LGU,
    WS runs the blocks as separate column tiles.
    rows: None = sequential order (OS-V), else the folded WS order with that
    many PE rows."""
    if rows is None:
        return torch.cat([lut_gemm(a, W, num)[0] for W in sets], 1)
    return torch.cat([lut_gemm_folded(a, W, rows, num) for W in sets], 1)
