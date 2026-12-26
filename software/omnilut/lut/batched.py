"""LUT arithmetic for whole models: the golden datapath, fast enough for perplexity.

golden.lut_gemm and fixed.lut_gemm_fixed follow the hardware one table at a time.
This module gives the same numbers as matrix products, so a GPU can run every
lookup of a perplexity run. Per bit-plane, for out = a @ W (bitplanes.py):

  "int"    E3 (code E4): integer entries of `bits` bits, integer accumulator.
           An entry is an exact sum of the four rounded integers
           C_k = fix(a_k alpha_k), so what one plane adds to an output is
           sum_k s_k C_k, one matrix product, whatever the grouping. C is cut
           into a high and a low part so every partial sum stays below 2^24 and
           FP32 products are exact. Same bits as lut_gemm_fixed.
  "fp16"   the paper's tables: FP16 entries built by FP16 adders, so the entries
           themselves are needed. The table is multiplied by a 0 / ±1 matrix
           that selects one entry per group. The selected entries are the golden
           ones; only the order of the FP32 additions differs.
  "exact"  no rounding inside the datapath (FP32 matmul): what the ordinary
           fake-quant runs compute.

Shapes: a (..., M, K), signs (..., K, N) of ±1, alpha and zp (..., K).
"""
from __future__ import annotations

import torch

from .fixed import ceil_log2

GROUP = 4
KINDS = ("exact", "fp16", "int")
SPLIT = 4096.0          # C = hi * SPLIT + lo
MAX_ROWS = 8192         # rows per FP32 product, so that its partial sums stay below 2^24


def fp16(x: torch.Tensor) -> torch.Tensor:
    """x rounded to FP16, held in FP32. One FP32 add or multiply of FP16
    numbers followed by this is the correctly rounded FP16 operation."""
    return x.half().float()


def scale(a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """The LGU's FP16 multipliers: a (..., M, K) times s (..., K)."""
    return fp16(fp16(a) * fp16(s)[..., None, :])


def group_bound(alpha: torch.Tensor, zp: torch.Tensor, order=None) -> torch.Tensor:
    """fixed.weight_bound over leading axes: the largest table entry per unit of
    max|a|. alpha (..., K, b), zp (..., K) -> (...), float64."""
    al = alpha.double().abs().clone()
    al[..., 0] += zp.double().abs()
    if order is not None:
        al = al[..., order, :]
    return _pad(al.transpose(-1, -2)).unflatten(-1, (-1, GROUP)).sum(-1).amax((-1, -2))


def running_group_bound(alpha: torch.Tensor, zp: torch.Tensor) -> torch.Tensor:
    """group_bound of every prefix of the rows (the running max the KV writer
    keeps for values). alpha (..., T, b) with plane 0 the largest, zp (..., T)
    -> (..., T): entry t covers rows 0..t."""
    x = alpha[..., 0].double().abs() + zp.double().abs()
    T = x.shape[-1]
    return _pad(x).unflatten(-1, (-1, GROUP)).cumsum(-1).flatten(-2)[..., :T].cummax(-1).values


def _pad(x: torch.Tensor, value: float = 0.0) -> torch.Tensor:
    n = -x.shape[-1] % GROUP
    return torch.nn.functional.pad(x, (0, n), value=value) if n else x


def _half_table(c: torch.Tensor) -> torch.Tensor:
    """lgu.table_stage in FP32-held FP16: c (..., 4) -> (..., 8)."""
    c0, c1, c2, c3 = c.unbind(-1)
    p, m, P, Q = fp16(c0 + c1), fp16(c0 - c1), fp16(c2 + c3), fp16(c2 - c3)
    return fp16(torch.stack([m - P, m - Q, m + Q, m + P, p - P, p - Q, p + Q, p + P], -1))


class LutMath:
    """One datapath. Per GEMM: lsb = grid(...), then add up plane(...) over the
    bit-planes (first=True on plane 0, with zp), then finish(sum, lsb)."""

    def __init__(self, kind: str = "int", bits: int = 24, acc_bits: int = 32):
        if kind not in KINDS:
            raise ValueError(f"unknown LUT arithmetic {kind!r}")
        if not 8 <= bits <= 24:
            raise ValueError("integer entries must have 8 to 24 bits")
        self.kind, self.bits, self.acc_bits = kind, bits, acc_bits
        self.max_acc = 0              # largest |output| in grid units, before wrapping

    def label(self) -> str:
        return f"lut{self.kind}" + (str(self.bits) if self.kind == "int" else "")

    def grid(self, amax: torch.Tensor, bound) -> torch.Tensor | None:
        """fixed.choose_lsb, rule "bound": amax = max|a| per activation row."""
        if self.kind != "int":
            return None
        b = amax.double() * bound
        return ceil_log2(torch.where(b > 0, b, torch.ones_like(b))) - (self.bits - 2)

    def _fix(self, x, lsb):
        # x is an FP16 value and the scale a power of two: exact in FP32
        return torch.round(torch.ldexp(x, -lsb[..., None]))

    def plane(self, a, alpha, signs, lsb=None, zp=None, order=None):
        """What one bit-plane adds to the accumulators, (..., M, N).
        order: row order in which groups of four are formed (AS-Bit packing);
        it matters for "fp16" only."""
        if self.kind == "exact":
            out = (a * alpha[..., None, :]) @ signs
            return out if zp is None else out + (a * zp[..., None, :]).sum(-1, keepdim=True)
        c = scale(a, alpha)
        t = None if zp is None else scale(a, zp)
        if self.kind == "int":
            c = self._fix(c, lsb)
            hi = torch.round(c / SPLIT)
            lo = c - hi * SPLIT
            out = 0
            for r in range(0, c.shape[-1], MAX_ROWS):
                rows = slice(r, r + MAX_ROWS)
                out = out + (hi[..., rows] @ signs[..., rows, :]).long() * int(SPLIT) \
                    + (lo[..., rows] @ signs[..., rows, :]).long()
            return out if t is None else out + self._fix(t, lsb).long().sum(-1, keepdim=True)
        s = signs.transpose(-1, -2)
        if order is not None:
            c, s, t = c[..., order], s[..., order], None if t is None else t[..., order]
        e = _half_table(_pad(c).unflatten(-1, (-1, GROUP)))              # (..., M, G, 8)
        s = (_pad(s, 1.0).unflatten(-1, (-1, GROUP)) > 0).long()         # (..., N, G, 4)
        k = 4 * s[..., 1] + 2 * s[..., 2] + s[..., 3]
        if t is None:
            idx, val, tab = torch.where(s[..., 0] == 1, k, 7 - k), 2.0 * s[..., 0] - 1, e
        else:
            t0, t1, t2, t3 = _pad(t).unflatten(-1, (-1, GROUP)).unbind(-1)
            z = fp16(fp16(t0 + t1) + fp16(t2 + t3))
            tab = fp16(torch.cat([-e.flip(-1), e], -1) + z[..., None])
            idx, val = 8 * s[..., 0] + k, torch.ones_like(k, dtype=torch.float32)
        pick = torch.zeros(*idx.shape, tab.shape[-1], device=a.device)
        pick.scatter_(-1, idx[..., None], val[..., None])
        return tab.flatten(-2) @ pick.flatten(-2).transpose(-1, -2)

    def finish(self, acc, lsb=None):
        """Accumulator -> FP32 output (int: wrapped to acc_bits, rounded once)."""
        if self.kind != "int":
            return acc
        self.max_acc = torch.maximum(acc.abs().amax(), torch.as_tensor(self.max_acc, device=acc.device))
        half = 1 << (self.acc_bits - 1)
        wrapped = torch.remainder(acc + half, 2 * half) - half
        return torch.ldexp(wrapped.int().float() if self.acc_bits <= 32 else wrapped.double(),
                           lsb[..., None]).float()

    def summary(self) -> dict:
        d = dict(lut=self.label())
        if self.kind == "int":
            m = int(self.max_acc)
            d.update(lut_acc_bits_needed=m.bit_length() + 1, lut_acc_overflow=m >= 1 << (self.acc_bits - 1))
        return d


class LutLinears:
    """Runs every linear that carries lut_scales (weights.py: one (zp, alpha) set
    per input channel) through the LUT arithmetic: the weight layers (AW)."""

    def __init__(self, model, lut: LutMath):
        from omnilut.quant.weights import target_linears
        self.lut, self.mods = lut, [m for _n, m in target_linears(model) if hasattr(m, "lut_scales")]
        self.bypass = False           # True while an output is recomputed anyway

    @staticmethod
    @torch.no_grad()
    def prepare(mod):
        """Bit-planes of the stored weight, packed one code per weight."""
        from omnilut.quant.binary_coding import optimal_encode
        zp, alpha = (x.to(mod.weight.device).float() for x in mod.lut_scales)
        code = torch.empty(mod.weight.T.shape, dtype=torch.uint8, device=mod.weight.device)
        for i in range(0, len(zp), 256):
            s = optimal_encode(mod.weight.T[i:i + 256].float().contiguous(), zp[i:i + 256], alpha[i:i + 256])
            code[i:i + 256] = sum((s[..., j] > 0).to(torch.uint8) << j for j in range(s.shape[-1]))
        return zp, alpha, code, group_bound(alpha, zp)

    def forward_fn(self, mod):
        zp, alpha, code, bound = self.prepare(mod)
        plain = mod.forward

        def forward(x):
            if self.bypass:
                return plain(x)
            a = x.reshape(-1, x.shape[-1]).float()
            lsb = self.lut.grid(a.abs().amax(-1), bound)
            acc = 0
            for j in range(alpha.shape[1]):
                signs = ((code >> j) & 1).float().mul_(2).sub_(1)
                acc = acc + self.lut.plane(a, alpha[:, j], signs, lsb, zp if j == 0 else None)
            y = self.lut.finish(acc, lsb)
            if mod.bias is not None:
                y = y + mod.bias.float()
            return y.to(x.dtype).reshape(*x.shape[:-1], -1)
        return forward

    def __enter__(self):
        for m in self.mods:
            m.forward = self.forward_fn(m)
        return self

    def close(self):
        for m in self.mods:
            m.__dict__.pop("forward", None)

    def __exit__(self, *exc):
        self.close()
        return False
