"""The quantized operand of a LUT GEMM, as ±1 bit-planes.

The LUT datapath computes out = a @ W with a (M, K) in floating point and
W (K, N) stored as

    W[k, n] = zp[k] + sum_i s_i[k, n] * alpha[k, i],   s in {-1, +1}

i.e. one zero point and one set of scaling factors per ROW k of W (the
reduction axis). That is the paper's "row-wise" direction, and it covers
every case Omni-LUT needs:

    Q·Kᵀ  a = queries (M, d), W = Kᵀ (d, T): rows are Key channels, so the
          per-channel Key parameters (BC-UQ or BCQ, AS-Bit) are row-wise.
    P·V   a = attention probs (M, T), W = V (T, d): rows are tokens, so the
          per-token Value parameters (online BC-UQ) are row-wise.

A row that uses fewer bit-planes than b_max (AS-Bit) has alpha = 0 on the
missing planes, as in omnilut.quant.key_channel.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from omnilut.quant.bcuq import bcuq_encode
from omnilut.quant.key_channel import ChannelBCQuant


@dataclass
class BitPlaneMatrix:
    signs: torch.Tensor   # (K, N, b) bool, True = +1; plane 0 = largest alpha
    alpha: torch.Tensor   # (K, b) float, 0 on planes a row does not use
    zp: torch.Tensor      # (K,) float
    bits: torch.Tensor    # (K,) long, bit-planes used by each row

    @property
    def shape(self):
        return tuple(self.signs.shape[:2])

    @property
    def b_max(self) -> int:
        return self.signs.shape[-1]

    def dequant(self, dtype=torch.float64) -> torch.Tensor:
        """W (K, N) = zp + sum_i s_i alpha_i, computed in `dtype`."""
        s = torch.where(self.signs, 1.0, -1.0).to(dtype)
        return self.zp.to(dtype)[:, None] + (s * self.alpha.to(dtype)[:, None, :]).sum(-1)

    @classmethod
    def from_pm1(cls, signs: torch.Tensor, alpha: torch.Tensor, zp: torch.Tensor,
                 bits: torch.Tensor | None = None) -> "BitPlaneMatrix":
        """From ±1 signs (K, N, b)."""
        K, _, b = signs.shape
        if bits is None:
            bits = torch.full((K,), b, dtype=torch.long)
        return cls(signs > 0, alpha.float(), zp.float(), bits.long())

    @classmethod
    def from_keys(cls, keys: torch.Tensor, kq: ChannelBCQuant) -> "BitPlaneMatrix":
        """W = Kᵀ for one head. keys: (T, C) with C = head_dim channels;
        kq: that head's slice of the per-channel Key quantizer. The bit-planes
        are those of the BQU Key path (kq.encode, greedy BEA by default)."""
        s = kq.encode(keys)                         # (T, C, b)
        return cls.from_pm1(s.permute(1, 0, 2).contiguous(), kq.alpha, kq.zp, kq.bits)

    @classmethod
    def from_values_bcuq(cls, values: torch.Tensor, bits: int) -> "BitPlaneMatrix":
        """W = V for one head. values: (T, d). Online per-token BC-UQ over
        the head vector (the BQU is one head vector wide: paper Sec. IV-B),
        i.e. v_group_size = head_dim in the perplexity runs."""
        s, zp, alpha, *_ = bcuq_encode(values, bits, dim=-1)   # (T,1,d,b), (T,1,1), (T,1,1,b)
        T, d = values.shape
        return cls.from_pm1(s.reshape(T, d, bits), alpha.reshape(T, bits), zp.reshape(T))

    def head(self, rows: slice) -> "BitPlaneMatrix":
        return BitPlaneMatrix(self.signs[rows], self.alpha[rows], self.zp[rows], self.bits[rows])


def key_quantizer_head(kq: ChannelBCQuant, head: int, head_dim: int) -> ChannelBCQuant:
    """Slice a layer's (hidden,)-channel Key quantizer to one attention head."""
    sl = slice(head * head_dim, (head + 1) * head_dim)
    return ChannelBCQuant(kq.zp[sl], kq.alpha[sl], kq.bits[sl], kq.encoder, kq.method)
