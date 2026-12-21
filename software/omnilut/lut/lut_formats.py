"""E3 follow-up (extension, off by default): other number formats for the LUT
entries, compared on the same operands.

E3 (fixed.py) stores LUT entries as EB-bit integers on ONE grid 2^lsb per
activation row. On P·V that grid is set by the largest probability (the
attention sink), so the many small probabilities get few bits: EB 24 is
needed. This module models the alternatives as numerics (accuracy only; the
bit-exact golden model of the E3 datapath stays fixed.py, and
LutFormat("row", eb) here gives the same numbers as lut_gemm_fixed):

  kind      entries                          where the exponent comes from
  -------   -------------------------------  --------------------------------------
  fp16      FP16 table, FP32 RAC (paper)     -
  row       EB-bit ints, one grid per row    rule: "bound" (E3: max|a| x B_W, offline B_W)
                                             "tight" (max over groups of max|a_g| x B_g,
                                              B_g stored per group) | "oracle" (largest
                                              entry of the row, needs a pass over the tables)
                                             | "expb" (exponent-add bound, min with bound)
  bfp       EB-bit ints, one grid per        the LGU itself, from the largest FP16 exponent of
            table / group / block of groups  its 4 products (+ zero-point products on plane 0);
            ("block floating point")         the RAC shifts the entry left by
                                             d = lsb_table - lsb_floor in [0, S] before the
                                             integer add; lsb_floor = row grid of EB + S bits
  split     EB-bit ints, row grids for two   P·V: the first `split` groups (the sink token's
            classes of groups                group) get their own grid; the classes run as two
                                             passes and their FP32 results are added once per
                                             output. Other GEMMs: same as row.
  pclass    EB-bit ints, row grids for C      groups are sorted into C classes by their largest
            magnitude classes of groups      activation (D binades per class: for P·V the
                                             probabilities, known after softmax); each class is
                                             one pass with its own row grid (any rule), passes
                                             added once per output in FP32. RAC unchanged.
  mf        mini-float entries (1, E, M):    per-row bias from the row bound: the largest
            FP8 e4m3 / e5m2, FP12 e4m7, ...  binade holds the bound, 2^E binades below it,
            M = 0 is a power-of-two (log)    subnormals under that. Accumulation exact (the
            entry                            RAC shifts each entry by its exponent into an
                                             integer accumulator), one FP32 rounding.

Integer formats quantize the 4 FP16 products c_j = a_j alpha_j (and the 4 zero-point
products t_j on plane 0) and then add exactly (as the E3 LGU does), so the output is
    out[m, n] = sum_{j,i} s_{j,n,i} fix(c_{m,j,i}) 2^lsb + sum_j fix(t_{m,j}) 2^lsb
which is one matmul. Mini-float formats round the table ENTRIES (sums of 4 products
from the paper's FP16 LGU), so they gather from the 16-entry tables.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .golden_model.bitplanes import BitPlaneMatrix
from .golden_model.golden import GROUP, prepare
from .fixed import ceil_log2, weight_bound

F16 = torch.float16


@dataclass(frozen=True)
class LutFormat:
    kind: str = "row"            # fp16 | row | bfp | split | mf
    eb: int = 16                 # entry bits (integer kinds)
    rule: str = "bound"          # row / split / bfp floor: bound | tight | oracle
    share: str = "table"         # bfp: table | group | block<n> (n groups share one exponent)
    shift: int = 8               # bfp: S, the RAC's shift range 0..S
    split: int = 1               # split: groups in the first class (1 = tokens 0..3)
    classes: int = 2             # pclass: number of magnitude classes (passes)
    class_bits: int = 8          # pclass: D, binades of max|a_g| / max|a| per class
    e_bits: int = 4              # mf
    m_bits: int = 3              # mf

    def label(self) -> str:
        if self.kind == "fp16":
            return "fp16-lut/fp32-rac"
        if self.kind == "row":
            return f"row-{self.rule}-eb{self.eb}"
        if self.kind == "bfp":
            return f"bfp-{self.share}-eb{self.eb}-s{self.shift}"
        if self.kind == "split":
            return f"split{self.split}-{self.rule}-eb{self.eb}"
        if self.kind == "mf":
            return f"mf-e{self.e_bits}m{self.m_bits}"
        if self.kind == "pclass":
            return f"pclass{self.classes}x{self.class_bits}-{self.rule}-eb{self.eb}"
        raise ValueError(self.kind)

    @property
    def stored_bits(self) -> int:
        """Bits per stored LUT entry (what the PE's LUT register holds)."""
        return 1 + self.e_bits + self.m_bits if self.kind == "mf" else (16 if self.kind == "fp16" else self.eb)


def parse_format(s: str) -> LutFormat:
    """'row:bound:24', 'bfp:table:16:8', 'split:bound:20[:1]', 'mf:4:3', 'fp16'."""
    p = s.split(":")
    k = p[0]
    if k == "fp16":
        return LutFormat("fp16")
    if k == "row":
        return LutFormat("row", eb=int(p[2]), rule=p[1])
    if k == "bfp":
        return LutFormat("bfp", eb=int(p[2]), share=p[1], shift=int(p[3]))
    if k == "split":
        return LutFormat("split", eb=int(p[2]), rule=p[1], split=int(p[3]) if len(p) > 3 else 1)
    if k == "mf":
        return LutFormat("mf", e_bits=int(p[1]), m_bits=int(p[2]))
    if k == "pclass":          # pclass:<rule>:<EB>:<classes>:<D>
        return LutFormat("pclass", eb=int(p[2]), rule=p[1], classes=int(p[3]), class_bits=int(p[4]))
    raise ValueError(s)


@dataclass
class FormatStats:
    entry_bits: int = 0          # largest stored entry magnitude, in bits incl. sign (int kinds)
    entry_overflow: int = 0      # entries outside EB bits (must be 0)
    out_bits: int = 0            # accumulator bits the outputs needed (incl. sign)
    max_shift: int = 0           # bfp: largest alignment shift used
    mean_shift: float = 0.0      # bfp: mean shift over tables


def _bits(x: float) -> int:
    return int(math.ceil(math.log2(x + 1))) + 1 if x > 0 else 1


def _fix(x: torch.Tensor, lsb: torch.Tensor) -> torch.Tensor:
    """round_half_even(x / 2^lsb), float64 integers (x, lsb broadcastable)."""
    return torch.round(torch.ldexp(x.double(), -lsb))


def _operands(a, W, pack_as_bit=True):
    ap, Wp, _ = prepare(a, W, pack_as_bit)
    M, Kp = ap.shape
    G, b = Kp // GROUP, Wp.b_max
    a16 = ap.to(F16)
    c = (a16[:, :, None] * Wp.alpha.to(F16)[None]).double()            # (M, Kp, b) FP16 products
    t = (a16 * Wp.zp.to(F16)[None]).double()                           # (M, Kp)
    s = torch.where(Wp.signs, 1.0, -1.0).double()                      # (Kp, N, b)
    return ap, Wp, c, t, s, M, G, b


def _group_bounds(ap, Wp, G, b):
    """B_g (G, b): per (group, plane) sum of |alpha| (+ sum|zp| on plane 0), and
    max|a| per (row, group) (M, G)."""
    al = Wp.alpha.double().abs().reshape(G, GROUP, b).sum(1)
    al[:, 0] += Wp.zp.double().abs().reshape(G, GROUP).sum(1)
    amax = ap.double().abs().reshape(ap.shape[0], G, GROUP).amax(-1)
    return al, amax


def _table_bound(c, t, M, G, b):
    """Exact largest |entry| per (row, group, plane) (M, G, b) = sum|c| (+|sum t| on plane 0)."""
    tb = c.abs().reshape(M, G, GROUP, b).sum(2)
    tb[:, :, 0] += t.reshape(M, G, GROUP).sum(-1).abs()
    return tb


def fp16_exp_field(x: torch.Tensor) -> torch.Tensor:
    """FP16 biased exponent field of x (already FP16 values), 0 counted as 1."""
    f = (x.to(F16).view(torch.int16).long() >> 10) & 0x1F
    return torch.clamp(f, min=1)


def _row_lsb(fmt_rule, width, ap, Wp, c, t, M, G, b, groups=None):
    """Row grid exponent (M,) for `width`-bit entries over the given groups: bool mask
    (G,) for all rows or (M, G) per row. Rules: bound | tight | oracle | expb."""
    if groups is None:
        groups = torch.ones(G, dtype=torch.bool)
    if groups.dim() == 1:
        groups = groups[None].expand(M, G)
    gm = groups.double()
    if fmt_rule == "bound":
        Bg, amax = _group_bounds(ap, Wp, G, b)
        bnd = (amax * gm).amax(1) * (Bg.amax(1)[None] * gm).amax(1)
    elif fmt_rule == "tight":
        Bg, amax = _group_bounds(ap, Wp, G, b)
        bnd = (amax[:, :, None] * Bg[None] * gm[:, :, None]).amax((1, 2))
    elif fmt_rule == "oracle":
        bnd = (_table_bound(c, t, M, G, b) * gm[:, :, None]).amax((1, 2))
    elif fmt_rule == "expb":
        # exponent-add bound (no multipliers): |a_j x_j| < 2^(E(a_j) + E(x_j)) with
        # E(x) = FP16 exponent field - 14 (0 counted as 1), x = max_i |alpha_j,i| or zp_j;
        # a table entry has at most 8 such terms (plane 0), so it is < 2^(max + 3).
        # Taken together with the bound rule (min of the two exponents).
        ea = fp16_exp_field(ap.double()) - 14                                  # (M, Kp)
        eA = fp16_exp_field(Wp.alpha.double().abs().amax(1)) - 14              # (Kp,)
        ez = fp16_exp_field(Wp.zp.double()) - 14
        nz = ap != 0
        e = torch.where(nz, ea + torch.maximum(eA, ez)[None], torch.full_like(ea, -10**6))
        e = e.reshape(M, G, GROUP).amax(-1)
        e = torch.where(groups, e, torch.full_like(e, -10**6)).amax(1) + 3       # (M,)
        lb = _row_lsb("bound", width, ap, Wp, c, t, M, G, b, groups)
        return torch.minimum(torch.where(e > -10**5, e - (width - 2), lb), lb)
    else:
        raise ValueError(fmt_rule)
    bnd = torch.where(bnd > 0, bnd, torch.ones_like(bnd))
    return ceil_log2(bnd) - (width - 2)


def _classes_out(fmt, classes, ap, Wp, c, t, s, M, G, b, gidx, st):
    """Run each class of groups ((M, G) bool masks) as its own pass on its own row grid,
    round each pass to FP32 and add them in FP32 (one add per output per extra pass)."""
    res = torch.zeros(M, s.shape[1], dtype=torch.float32)
    ob = 0
    for cls in classes:
        if not bool(cls.any()):
            continue
        lsb = _row_lsb(fmt.rule, fmt.eb, ap, Wp, c, t, M, G, b, cls)
        rows = cls[:, gidx].double()                                        # (M, Kp)
        cc, tt = c * rows[:, :, None], t * rows
        out, qc, qt = _int_out(cc, tt, s, lsb[:, None, None], lsb[:, None])
        st2 = FormatStats()
        _entry_stats(qc, qt, M, G, b, fmt.eb, st2)
        st.entry_bits = max(st.entry_bits, st2.entry_bits)
        st.entry_overflow += st2.entry_overflow
        ob = max(ob, _bits(float(torch.ldexp(out.abs().amax(1), -lsb).max())))
        res = res + out.float()
    st.out_bits = ob
    return res, st


def _int_out(c, t, s, lsb_c, lsb_t):
    """Quantized products summed exactly: returns (out_real float64 (M, N), q_c, q_t)."""
    qc = _fix(c, lsb_c)                                       # units
    qt = _fix(t, lsb_t)
    out = torch.einsum("mkb,knb->mn", torch.ldexp(qc, lsb_c), s) + torch.ldexp(qt, lsb_t).sum(1, keepdim=True)
    return out, qc, qt


def _entry_stats(qc, qt, M, G, b, eb, st: FormatStats):
    ent = qc.abs().reshape(M, G, GROUP, b).sum(2)
    ent[:, :, 0] += qt.reshape(M, G, GROUP).sum(-1).abs()
    st.entry_bits = _bits(float(ent.max()))
    st.entry_overflow = int((ent > (1 << (eb - 1)) - 1).sum())


def lut_gemm_format(a: torch.Tensor, W: BitPlaneMatrix, fmt: LutFormat, pack_as_bit: bool = True):
    """Output (M, N) float32 of the LUT GEMM with entries in `fmt`, and FormatStats."""
    st = FormatStats()
    if fmt.kind == "fp16":
        from .golden_model import lut_gemm
        from .fixed import FP16
        o, _ = lut_gemm(a, W, FP16, pack_as_bit)
        return o.float(), st
    ap, Wp, c, t, s, M, G, b = _operands(a, W, pack_as_bit)
    gidx = torch.arange(G * GROUP) // GROUP                     # group of each padded row

    if fmt.kind == "row":
        lsb = _row_lsb(fmt.rule, fmt.eb, ap, Wp, c, t, M, G, b)
        out, qc, qt = _int_out(c, t, s, lsb[:, None, None], lsb[:, None])
        _entry_stats(qc, qt, M, G, b, fmt.eb, st)
        st.out_bits = _bits(float(torch.ldexp(out.abs().amax(1), -lsb).max()))
        return out.float(), st

    if fmt.kind == "split":
        first = (torch.arange(G) < fmt.split)[None].expand(M, G)
        return _classes_out(fmt, [first, ~first], ap, Wp, c, t, s, M, G, b, gidx, st)

    if fmt.kind == "pclass":
        # classes by activation magnitude: group g of row m is in class
        # k = min(C - 1, floor(log2(max|a_m| / max|a_m,g|) / D)); all-zero groups are skipped
        am = ap.double().abs().reshape(M, G, GROUP).amax(-1)
        rm = am.amax(1, keepdim=True)
        r = torch.log2(rm.clamp(min=1e-300) / am.clamp(min=1e-300))
        k = torch.clamp(torch.floor(r / fmt.class_bits), max=fmt.classes - 1).long()
        nz = am > 0
        classes = [(k == q) & nz for q in range(fmt.classes)]
        return _classes_out(fmt, classes, ap, Wp, c, t, s, M, G, b, gidx, st)

    if fmt.kind == "bfp":
        floor = _row_lsb(fmt.rule, fmt.eb + fmt.shift, ap, Wp, c, t, M, G, b)     # (M,)
        # LGU rule (lgu.v BFP_S): largest FP16 exponent field E of the table's products
        # (field 0 counted as 1), |product| < 2^(E-14), so |entry| < 2^(E-12)
        # (2^(E-11) on plane 0 with the 4 zero-point products).
        ex = fp16_exp_field(c).reshape(M, G, GROUP, b).amax(2) - 12          # (M, G, b)
        tex = fp16_exp_field(t).reshape(M, G, GROUP).amax(-1) - 12
        ex[:, :, 0] = torch.maximum(ex[:, :, 0], tex) + 1
        if fmt.share == "group":
            ex = ex.amax(2, keepdim=True).expand(M, G, b)
        elif fmt.share.startswith("block"):
            n = int(fmt.share[5:])
            pad = (-G) % n
            e2 = torch.cat([ex, ex.new_full((M, pad, b), -10**6)], 1) if pad else ex
            e2 = e2.reshape(M, -1, n * b).amax(-1, keepdim=True).expand(M, (G + pad) // n, n * b)
            ex = e2.reshape(M, G + pad, b)[:, :G]
        elif fmt.share != "table":
            raise ValueError(fmt.share)
        lsb_t = ex - (fmt.eb - 2)
        lsb_t = torch.minimum(torch.maximum(lsb_t, floor[:, None, None]), floor[:, None, None] + fmt.shift)
        d = (lsb_t - floor[:, None, None]).double()
        st.max_shift, st.mean_shift = int(d.max()), float(d.mean())
        lc = lsb_t[:, gidx, :]                                   # (M, Kp, b)
        out, qc, qt = _int_out(c, t, s, lc, lsb_t[:, gidx, 0])
        _entry_stats(qc, qt, M, G, b, fmt.eb, st)
        st.out_bits = _bits(float(torch.ldexp(out.abs().amax(1), -floor).max()))
        return out.float(), st

    if fmt.kind == "mf":
        return _mf_gemm(a, W, fmt, pack_as_bit, st)
    raise ValueError(fmt.kind)


def round_minifloat(x: torch.Tensor, emax: torch.Tensor, e_bits: int, m_bits: int) -> torch.Tensor:
    """Round x (float64) to a sign + E + M mini-float whose largest binade is
    [2^(emax-1), 2^emax) (bias per row: emax broadcastable to x), RNE, with
    2^E - 1 normal binades below emax and subnormals under them (code 0)."""
    emin = emax - (2 ** e_bits - 1)                      # smallest normal binade starts at 2^(emin-1)
    _, e = torch.frexp(x)                                # |x| in [2^(e-1), 2^e)
    e = torch.maximum(e.long(), emin)
    q = torch.ldexp(torch.round(torch.ldexp(x, m_bits + 1 - e)), e - m_bits - 1)
    top = torch.ldexp(torch.ones_like(x), emax) * (1 - 2.0 ** -(m_bits + 1))
    return torch.clamp(q, -top, top)


def _mf_gemm(a, W, fmt, pack_as_bit, st):
    from .lgu import generate_lut, hw_table
    from .fixed import FP16
    from .pe_rac import pattern_bits
    ap, Wp, _ = prepare(a, W, pack_as_bit)
    M, Kp = ap.shape
    G, b, N = Kp // GROUP, Wp.b_max, Wp.shape[1]
    ag = ap.reshape(M, G, GROUP)
    al = Wp.alpha.reshape(G, GROUP, b)
    zp = Wp.zp.reshape(G, GROUP)
    bound = ap.double().abs().amax(1) * weight_bound(Wp, False)
    emax = ceil_log2(torch.where(bound > 0, bound, torch.ones_like(bound)))     # (M,)
    out = torch.zeros(M, N, dtype=torch.float64)
    sg = Wp.signs.reshape(G, GROUP, N, b)
    gi = torch.arange(G)[:, None]
    for i in range(b):
        e, z = generate_lut(ag, al[None, :, :, i].expand(M, G, GROUP),
                            zp[None].expand(M, G, GROUP) if i == 0 else None, FP16)
        tab = hw_table(e, z, FP16).double()                                     # (M, G, 16)
        if i > 0:                                                               # full table from half-LUT
            k = torch.arange(8)
            tab = torch.cat([-tab[..., (~k) & 7], tab[..., :8]], -1)
        tab = round_minifloat(tab, emax[:, None, None], fmt.e_bits, fmt.m_bits)
        pat = pattern_bits(sg[:, :, :, i].permute(0, 2, 1))                    # (G, N)
        out += tab[:, gi, pat].sum(1)                                           # (M, N)
    grid = emax - (2 ** fmt.e_bits - 1) - fmt.m_bits - 1                         # subnormal step
    st.out_bits = _bits(float(torch.ldexp(out.abs().amax(1), -grid).max()))
    st.entry_bits = fmt.stored_bits
    return out.float(), st


def lut_gemm_bfp(a: torch.Tensor, W: BitPlaneMatrix, eb: int = 16, shift: int = 8, acc_bits: int = 32,
                 rule: str = "bound", pack_as_bit: bool = True):
    """Step-by-step golden model of the per-table block floating point option
    (lgu.v / rac.v / pe.v BFP_S), in the order of golden.lut_gemm. Returns
    (out FP32 (M, N), acc int64 (M, N) on the floor grid wrapped to acc_bits,
    floor (M,), trace: list of dict(group, plane, table (M, 16) EB-bit ints in the
    lgu.hw_table layout, shamt (M,), acc (M, N) after the step))."""
    from .fixed import fix, int_hw_table, int_read, to_fp32, wrap
    from .pe_rac import pattern_bits
    ap, Wp, c, t, s, M, G, b = _operands(a, W, pack_as_bit)
    floor = _row_lsb(rule, eb + shift, ap, Wp, c, t, M, G, b)
    N = Wp.shape[1]
    acc = torch.zeros(M, N, dtype=torch.long)
    trace = []
    for g in range(G):
        r = slice(g * GROUP, (g + 1) * GROUP)
        for i in range(b):
            if int(Wp.bits[r].max()) <= i:
                continue
            ex = fp16_exp_field(c[:, r, i]).amax(1) - 12
            if i == 0:
                ex = torch.maximum(ex, fp16_exp_field(t[:, r]).amax(1) - 12) + 1
            lsb_t = torch.minimum(torch.maximum(ex - (eb - 2), floor), floor + shift)
            ci = fix(c[:, r, i], lsb_t)
            c0, c1, c2, c3 = ci.unbind(-1)
            p, m, P, Q = c0 + c1, c0 - c1, c2 + c3, c2 - c3
            e = torch.stack([m - P, m - Q, m + Q, m + P, p - P, p - Q, p + Q, p + P], -1)
            z = None
            if i == 0:
                ti = fix(t[:, r], lsb_t)
                z = (ti[:, 0] + ti[:, 1]) + (ti[:, 2] + ti[:, 3])
            table = int_hw_table(e, z)
            assert int(table.abs().max()) < (1 << (eb - 1)), "entry overflow"
            sh = lsb_t - floor
            v = int_read(table, pattern_bits(Wp.signs[r, :, i].T), i == 0)
            acc = acc + v * (1 << sh)[:, None]
            trace.append(dict(group=g, plane=i, table=table.clone(), shamt=sh.clone(),
                              acc=wrap(acc, acc_bits).clone()))
    accw = wrap(acc, acc_bits)
    return to_fp32(accw, floor), accw, floor, trace
