"""PE with Read-and-Accumulate (RAC) units, paper Sec. IV-D, Fig. 9.

A PE holds one LUT (from its row's LGU, or broadcast in OS-V mode). Each of
its RAC units owns one output column n: it takes that column's 4 sign bits
for the current group and bit-plane (the "binary weight", from the PE's
weight register in WS mode or the row FIFO in OS-V mode), reads the table,
and adds the entry to its partial sum. The paper shares one table among 32
RACs; the golden model simply vectorizes over all columns.

Read with a half-LUT (index bits as in lgu.lgu):
    s0 = 1:  v = e[k]
    s0 = 0:  v = -e[~k & 7]                         (exact: negation)
    first bit-plane only:  v = v + z                (rounded to lut_dtype)
Accumulate:
    acc = acc + v                                   (rounded to acc_dtype)

Because FP negation is exact and round-to-nearest is sign-symmetric, the
read value is bit-identical to reading a full 16-entry LUT whose entries
already contain z, which is how the paper describes the zero-point fold.
The RTL does that (lut_read_hw): on the first bit-plane the LGU sends the
full table with z (lgu.hw_table) and the RAC reads entry p directly; on the
other planes it reads the half-LUT as above. No adder in the RAC read.
"""
from __future__ import annotations

import torch

from ..numerics import HW, Numerics


def pattern_bits(signs4: torch.Tensor) -> torch.Tensor:
    """±1 or bool signs (..., 4) -> 4-bit pattern (s0 s1 s2 s3), s0 = MSB."""
    b = (signs4 > 0).long()
    return (b[..., 0] << 3) | (b[..., 1] << 2) | (b[..., 2] << 1) | b[..., 3]


def lut_read(e: torch.Tensor, pattern: torch.Tensor, z: torch.Tensor | None = None,
             num: Numerics = HW) -> torch.Tensor:
    """Read the half-LUT.

    e: (M, 8) one table per activation row m; pattern: (N,) 4-bit codes, one
    per output column; z: (M,) or None. Returns (M, N) in lut_dtype.
    """
    s0 = (pattern >> 3) & 1
    k = pattern & 7
    idx = torch.where(s0 == 1, k, (~k) & 7)                      # (N,)
    v = e.index_select(-1, idx)                                  # (M, N)
    v = torch.where((s0 == 1)[None, :], v, -v)
    if z is not None:
        v = v + z.to(num.lut_dtype)[:, None]
    return v


def lut_read_hw(table: torch.Tensor, pattern: torch.Tensor, first: bool) -> torch.Tensor:
    """Read the LGU's output word (lgu.hw_table), as the RTL RAC does.

    table: (M, 16); pattern: (N,); first: plane 0 (table holds the full
    16-entry LUT with z) or not (half-LUT in entries 0..7). Returns (M, N).
    """
    if first:
        return table.index_select(-1, pattern)
    s0 = (pattern >> 3) & 1
    k = pattern & 7
    idx = torch.where(s0 == 1, k, (~k) & 7)
    v = table.index_select(-1, idx)
    return torch.where((s0 == 1)[None, :], v, -v)


def rac_accumulate(acc: torch.Tensor, v: torch.Tensor, num: Numerics = HW) -> torch.Tensor:
    """acc + v, rounded to acc_dtype (v is converted exactly first)."""
    return acc.to(num.acc_dtype) + v.to(num.acc_dtype)
