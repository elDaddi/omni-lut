"""Q·Kᵀ and P·V of one attention head on the LUT datapath, with the
fake-quant references they must match.

    golden     omnilut.lut LGU + PE/RAC, numerics as given
    reference  the A2-A4 fake-quant path: dequantize K/V with omnilut.quant,
               then an ordinary matmul (what the perplexity runs compute)

The 1/sqrt(d) score scale and the softmax are outside the LUT array and
not modelled here.
"""
from __future__ import annotations

import torch

from omnilut.quant.bcuq import fake_quant_bcuq
from omnilut.quant.key_channel import ChannelBCQuant

from ..numerics import HW, Numerics
from .bitplanes import BitPlaneMatrix
from .golden import lut_gemm


def qk_golden(q: torch.Tensor, keys: torch.Tensor, kq: ChannelBCQuant,
              num: Numerics = HW, pack_as_bit: bool = True):
    """Scores (M, T) for queries q (M, d) against keys (T, d)."""
    return lut_gemm(q, BitPlaneMatrix.from_keys(keys, kq), num, pack_as_bit)


def qk_reference(q: torch.Tensor, keys: torch.Tensor, kq: ChannelBCQuant,
                 dtype=torch.float64) -> torch.Tensor:
    return q.to(dtype) @ kq(keys.float()).to(dtype).T


def pv_golden(p: torch.Tensor, values: torch.Tensor, bits: int, num: Numerics = HW):
    """Outputs (M, d) for attention probs p (M, T) and values (T, d)."""
    return lut_gemm(p, BitPlaneMatrix.from_values_bcuq(values, bits), num)


def pv_reference(p: torch.Tensor, values: torch.Tensor, bits: int,
                 dtype=torch.float64) -> torch.Tensor:
    return p.to(dtype) @ fake_quant_bcuq(values.float(), bits, dim=-1).to(dtype)
