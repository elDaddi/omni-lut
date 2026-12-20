"""E4 (extension, off by default): fixed-point LUT entries and integer RACs.

The paper's LGU writes FP16 LUT entries and every RAC accumulates in FP32
(lgu.py / pe_rac.py). E4 keeps the LGU's four FP16 scale multipliers (and the
four zero-point multipliers of plane 0) and moves everything after them to
integers on a per-activation-row grid 2^lsb:

    LGU stage 1  c_j = a_j * alpha_j,  t_j = a_j * zp_j       FP16, as before
    LGU stage 2  ci_j = fix(c_j), ti_j = fix(t_j)             8 FP16 -> int converters
                 e[k] = ci_0 ± ci_1 ± ci_2 ± ci_3             integer adders (exact)
                 z    = (ti_0 + ti_1) + (ti_2 + ti_3)
    LGU stage 3  plane 0: f[p] = t[p] + z  (16 integer adders), else e
    RAC          acc = acc + v      v = f[p] or ±e[k]; -e = ~e + 1 on the carry-in
    output       out = acc * 2^lsb, rounded once to FP32 (int -> FP32 converter)

    fix(x) = round_half_even(x / 2^lsb), as a signed integer.

Entries are EB-bit two's complement integers (EB = `entry_bits`), the RAC
accumulator is AB bits (`acc_bits`) and wraps modulo 2^AB like the hardware
adder. Integer addition is exact and associative, so the OS-V order and the
WS fold order give the same bits (unlike FP32, golden.lut_gemm_folded).

The grid exponent lsb is chosen per activation row m before the GEMV, from a
bound on the table entries (choose_lsb):
    lsb = ceil_log2(bound) - (EB - 2)
so every exact entry is at most 2^(EB-2) units and, with at most 8 rounded
terms (4 c + 4 t on plane 0) adding at most 4 units of rounding, every stored
entry fits in EB bits with no saturation logic. Bounds:
    "bound"   max|a_m| * B_W, B_W = max over (group, plane) of
              sum_j alpha_{j,i} + [i == 0] sum_j |zp_j|.  B_W is offline for
              weights and keys (static alphas), a running max kept by the
              KV writer for values; max|a_m| is one max tree where the
              activation row is written (query, probabilities, layer input).
    "oracle"  the largest |exact entry| of row m (needs a pass over the
              tables: for measuring how much the cheap bound wastes).
convert="entries" is a variant for comparison only (not in the RTL): the FP16
LGU as before, and each of the 16 FP16 entries converted (16 converters, FP
adders kept).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .golden_model.bitplanes import BitPlaneMatrix
from .golden_model.golden import GROUP, prepare
from .lgu import generate_lut, hw_table, scale_stage, zero_point_term
from .numerics import Numerics
from .pe_rac import pattern_bits

FP16 = Numerics.make("fp16", "fp32")


@dataclass(frozen=True)
class FixedPoint:
    entry_bits: int = 16          # EB: LUT entry width (hardware)
    acc_bits: int = 32            # AB: RAC / accumulator width (wraps)
    convert: str = "products"     # "products" (RTL) | "entries" (comparison only)
    lsb_rule: str = "bound"       # "bound" | "oracle"
    rule_bits: int | None = None  # width the lsb rule targets (None = entry_bits);
                                  # < entry_bits = narrow entries in a wide datapath (dual width)

    def label(self) -> str:
        n = "" if self.rule_bits in (None, self.entry_bits) else f"n{self.rule_bits}"
        return f"e4-eb{self.entry_bits}{n}-ab{self.acc_bits}-{self.convert[:4]}-{self.lsb_rule}"


def ceil_log2(x: torch.Tensor) -> torch.Tensor:
    """Smallest integer E with x <= 2^E (x > 0), exactly (frexp, no float log)."""
    m, e = torch.frexp(x.double())
    return torch.where(m == 0.5, e - 1, e).long()


def weight_bound(W: BitPlaneMatrix, pack_as_bit: bool = True) -> float:
    """B_W = max over (group, plane) of sum_j alpha_{j,i} + [i == 0] sum_j |zp_j|
    (the groups of the padded, packed row order the array uses)."""
    _, Wp, _ = prepare(torch.zeros(1, W.shape[0]), W, pack_as_bit)
    al = Wp.alpha.double().abs().reshape(-1, GROUP, Wp.b_max).sum(1)    # (G, b)
    al[:, 0] += Wp.zp.double().abs().reshape(-1, GROUP).sum(1)
    return float(al.max())


def fix(x: torch.Tensor, lsb: torch.Tensor) -> torch.Tensor:
    """round_half_even(x / 2^lsb) as int64. x: (M, ...) any float; lsb: (M,)."""
    sc = torch.ldexp(torch.ones_like(lsb, dtype=torch.float64), -lsb)
    sc = sc.reshape(-1, *([1] * (x.dim() - 1)))
    return torch.round(x.double() * sc).long()     # exact: power-of-2 scale, torch.round = RNE


def to_fp32(acc: torch.Tensor, lsb: torch.Tensor) -> torch.Tensor:
    """acc * 2^lsb rounded once to FP32 (|acc| < 2^53, so float64 is exact)."""
    sc = torch.ldexp(torch.ones_like(lsb, dtype=torch.float64), lsb)
    return (acc.double() * sc.reshape(-1, *([1] * (acc.dim() - 1)))).float()


def wrap(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Two's complement wrap to `bits` bits (sign-extended back to int64)."""
    if bits >= 63:
        return x.clone()
    m = 1 << bits
    return ((x + (m >> 1)) % m) - (m >> 1)


def _int_tables(ag, alpha, zp, lsb, fx: FixedPoint):
    """Integer half-LUT e (M, 8) and z (M,) or None for one (group, plane)."""
    if fx.convert == "products":
        c = fix(scale_stage(ag, alpha, FP16), lsb)                        # (M, 4)
        c0, c1, c2, c3 = c.unbind(-1)
        p, m, P, Q = c0 + c1, c0 - c1, c2 + c3, c2 - c3
        e = torch.stack([m - P, m - Q, m + Q, m + P, p - P, p - Q, p + Q, p + P], -1)
        z = None
        if zp is not None:
            t = fix(ag.half() * zp.half(), lsb)
            z = (t[:, 0] + t[:, 1]) + (t[:, 2] + t[:, 3])
        return e, z
    e, z = generate_lut(ag, alpha, zp, FP16)                                # FP16 LGU
    tab = hw_table(e, z, FP16)                                              # (M, 16)
    return fix(tab, lsb), "entries"


def int_hw_table(e: torch.Tensor, z) -> torch.Tensor:
    """The LGU output word in integers (M, 16): plane 0 full table with z, else
    e in 0..7 and 0 in 8..15 (same layout as lgu.hw_table)."""
    if z is None:
        return torch.cat([e, torch.zeros_like(e)], -1)
    k = torch.arange(8)
    full = torch.cat([-e[:, (~k) & 7], e], -1)
    return full + z[:, None]


def int_read(table: torch.Tensor, pattern: torch.Tensor, first: bool) -> torch.Tensor:
    """pe_rac.lut_read_hw on the integer table."""
    if first:
        return table.index_select(-1, pattern)
    s0 = (pattern >> 3) & 1
    k = pattern & 7
    v = table.index_select(-1, torch.where(s0 == 1, k, (~k) & 7))
    return torch.where((s0 == 1)[None, :], v, -v)


@dataclass
class FixedStats:
    lsb: torch.Tensor = None                # (M,) grid exponents used
    max_entry: int = 0                      # largest |entry| seen (units)
    entry_overflow: int = 0                 # entries outside EB bits (must be 0)
    max_acc: int = 0                        # largest |partial sum| (exact, units)
    out_overflow: int = 0                   # outputs outside AB bits (wrong after wrap)
    trace: list = field(default_factory=list)


def oracle_bound(a, W, pack_as_bit=True) -> torch.Tensor:
    """Largest |exact entry| per activation row (float64)."""
    ap, Wp, _ = prepare(a.double(), W, pack_as_bit)
    M, Kp = ap.shape
    best = torch.zeros(M, dtype=torch.float64)
    for g in range(Kp // GROUP):
        r = slice(g * GROUP, (g + 1) * GROUP)
        for i in range(Wp.b_max):
            if int(Wp.bits[r].max()) <= i:
                continue
            c = ap[:, r] * Wp.alpha[r, i].double()
            tot = c.abs().sum(1)
            if i == 0:
                tot = tot + (ap[:, r] * Wp.zp[r].double()).sum(1).abs()
            best = torch.maximum(best, tot)
    return best


def choose_lsb(a: torch.Tensor, W: BitPlaneMatrix, fx: FixedPoint, pack_as_bit: bool = True) -> torch.Tensor:
    """Grid exponent per activation row m (int64, (M,))."""
    if fx.lsb_rule == "bound":
        b = a.double().abs().amax(1) * weight_bound(W, pack_as_bit)
    elif fx.lsb_rule == "oracle":
        b = oracle_bound(a, W, pack_as_bit)
    else:
        raise ValueError(fx.lsb_rule)
    b = torch.where(b > 0, b, torch.ones_like(b))
    rb = fx.rule_bits or fx.entry_bits
    return ceil_log2(b) - (rb - 2)


def lut_gemm_fixed(a: torch.Tensor, W: BitPlaneMatrix, fx: FixedPoint = FixedPoint(),
                   pack_as_bit: bool = True, lsb: torch.Tensor | None = None, trace: bool = False):
    """E4 golden LUT GEMM. Returns (out FP32 (M, N), acc int64 (M, N) wrapped to
    AB bits, FixedStats). Same step order as golden.lut_gemm (any order gives
    the same integers)."""
    if lsb is None:
        lsb = choose_lsb(a, W, fx, pack_as_bit)
    ap, Wp, _ = prepare(a, W, pack_as_bit)
    M, Kp = ap.shape
    N, b = Wp.shape[1], Wp.b_max
    acc = torch.zeros(M, N, dtype=torch.long)
    st = FixedStats(lsb=lsb.clone())
    lim = (1 << (fx.entry_bits - 1)) - 1
    for g in range(Kp // GROUP):
        r = slice(g * GROUP, (g + 1) * GROUP)
        ag = ap[:, r]
        for i in range(b):
            if int(Wp.bits[r].max()) <= i:
                continue
            al = Wp.alpha[r, i].expand(M, GROUP)
            zp = Wp.zp[r].expand(M, GROUP) if i == 0 else None
            e, z = _int_tables(ag, al, zp, lsb, fx)
            if isinstance(z, str):                       # convert="entries": e is the table
                table = e if i == 0 else torch.cat([e[:, :8], torch.zeros_like(e[:, :8])], -1)
            else:
                table = int_hw_table(e, z)
            st.max_entry = max(st.max_entry, int(table.abs().max()))
            st.entry_overflow += int((table.abs() > lim).sum())
            v = int_read(table, pattern_bits(Wp.signs[r, :, i].T), i == 0)
            acc = acc + v
            st.max_acc = max(st.max_acc, int(acc.abs().max()))
            if trace:
                st.trace.append(dict(group=g, plane=i, table=table.clone(),
                                     acc=wrap(acc, fx.acc_bits).clone()))
    if fx.acc_bits < 63:
        lim_acc = 1 << (fx.acc_bits - 1)
        st.out_overflow = int(((acc < -lim_acc) | (acc >= lim_acc)).sum())
    accw = wrap(acc, fx.acc_bits)
    return to_fp32(accw, lsb), accw, st


def bits_needed(x: int) -> int:
    """Two's complement width that holds +-x."""
    return int(math.ceil(math.log2(x + 1))) + 1 if x > 0 else 1


# ---------------- index pre-inversion (RTL option PREINV) ----------------

def preinv_pattern(pattern: torch.Tensor) -> torch.Tensor:
    """Stored sign pattern with the half-LUT index pre-inverted:
    (s0, k) -> (s0, k xor ~s0), so the RAC reads e[k'] for every pattern
    (no inverters). Done offline for weights / by the BQU for K and V."""
    s0 = (pattern >> 3) & 1
    return torch.where(s0 == 1, pattern, pattern ^ 7)


def preinv_table16(table: torch.Tensor) -> torch.Tensor:
    """The LGU plane-0 word (full table, index = pattern) re-ordered for
    pre-inverted patterns: entry q' holds the entry of the original pattern
    q with preinv(q) = q'. preinv is an involution, so this is the same
    permutation."""
    q = torch.arange(16)
    return table[..., preinv_pattern(q)]
