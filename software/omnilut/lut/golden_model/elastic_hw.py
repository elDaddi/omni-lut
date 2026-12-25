"""Bit-exact golden model of the E1 / E2 decode hardware (extension, not in the paper).

E1, elastic bit-planes (software: omnilut/elastic.py). Every cached token has a
plane offset d(s) from its position: sink (s < S), recent (age < W_k, the
smallest window wins) or old. A key channel c reads b_c + d planes of its
alpha ladder (native planes, then the static extension alphas from
calibration); a value token reads v_bits + d planes (extension alphas = the
last native alpha halved, an exponent shift).

E2, value-row skipping (software: the e3_tau path of omnilut/elastic.py). A
token whose score provably cannot matter (s^(n) + U^(n) < m_n - tau after n
key planes) is left out of the softmax and its value row is never fetched.

How the hardware computes it (decode, one query, one head):

* Two Q·Kᵀ passes on the OS-V array. The MAIN pass holds the old tokens (one
  tier, the same planes for every token, as in the paper). The RING pass holds
  the sink and recent tokens (whose extra planes live in a small ring buffer),
  ordered by plane offset, largest first, so that at every step the lanes that
  read the step's plane are a prefix of the tile: one lane count per step
  (thermometer enable per array row), no per-lane tier logic.
* Key rows (channels) are sorted by native bits and every bit class is padded
  with zero rows to whole groups of 4, so one step (group g, plane i) is read
  by tier d exactly when i < clamp(b_g + d, 1, W).
* Steps run plane-major (all groups of plane 0, then plane 1, ...). The step
  list is cut into segments at the tap planes n (the planes after which a tier
  is tested); each segment is its own OS-V run from +0, drained to its own
  accumulator words. A lane with no step in a segment drains +0.
* Bound unit, on LGU 0's output: for every step with plane i >= 1,
  B = |table entry at the sign pattern of c_j = a_j alpha_j| = sum_j |c_j|
  (the largest-magnitude LUT entry), accumulated in FP32 per (tier, plane)
  for the tiers that read the step; then U_k[n] = sum_{i >= n} mag_k[i]
  (suffix sum, FP32, from the top plane down).
* Skip unit, two passes over the stored segments (alongside the softmax's
  max pass and exp/sum pass): x_j = score after the planes below tap n_j
  (sum of the segments up to that tap, FP32, in order); lo = x - U, up = x + U.
  Pass 1: M_j = max over ALL tokens of lo_j. Pass 2: token t (tier tested at
  tap jt) is skipped iff up_t < M_jt - tau. Score for the softmax = sum of all
  its segments.

Why one test per token reproduces the software rule. The software tests a
token after every plane n = 1..P-1 and takes m_n over surviving tokens only.
In exact arithmetic (i) m_n is non-decreasing in n and a dropped token's lower
bound stays below m_n - tau, so the max over all tokens equals the max over
survivors, and (ii) the upper bound s^(n) + U^(n) is non-increasing in n, so a
token dropped at any plane also fails the test at its last tested plane
n = P - 1. So the drop set is {t : up_t^(P_t - 1) < M_(P_t - 1) - tau}: only the
partial score at that one plane is needed per token, plus the partial scores
at the other tiers' test planes for the maxima. In floating point the two can
differ on near-ties; tests/test_elastic_hw.py measures that against the
software rule. P per tier follows the software: clamp(max layer bits + d, 1, W).

Not modelled: the e3_mass_cap rule (needs a sort; it gave no perplexity gain),
the softmax (VPU) and key-plane early exit (the hardware reads every key plane
of every token; E2 saves value rows only).

The P·V pass: the kept tokens, sorted by planes (largest first, then by
position), groups of 4, the last group padded with zero rows; per-row plane
counts handled like AS-Bit (alpha = 0 on planes a row lacks). This is the
plain golden lut_gemm with those rows.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from ..lgu import generate_lut, hw_table, scale_stage
from ..numerics import HW, Numerics
from ..pe_rac import lut_read_hw, pattern_bits
from .bitplanes import BitPlaneMatrix
from .golden import GROUP, lut_gemm

F16, F32 = torch.float16, torch.float32
PMAX = 10         # planes the bound unit tracks (0..9: sink 8 planes + AS-Bit + 1)
NT_MAX = 4        # tiers per pass in the bound unit
J_MAX = 4         # tap planes (tested planes) in the skip unit
NSEG_MAX = J_MAX + 1


# ---------------------------------------------------------------- tiers

@dataclass
class TierPolicy:
    """The E1 policy (KVQuantConfig e1_* fields). Offsets d = planes - k_bits."""
    k_bits: int
    sink_tokens: int = 0
    sink_planes: int = 8
    recent: list = field(default_factory=list)     # [[W, planes], ...]
    old_planes: int | None = None

    def tiers(self):
        """[(name, d)] in hardware tier order: sink, recent by window, old."""
        out = []
        if self.sink_tokens:
            out.append(("sink", self.sink_planes - self.k_bits))
        for w, p in sorted(self.recent, key=lambda x: x[0]):
            out.append((f"r{w}", p - self.k_bits))
        old = self.old_planes if self.old_planes is not None else self.k_bits
        out.append(("old", old - self.k_bits))
        return out

    def intervals(self, T: int) -> dict:
        """Position interval [lo, hi) of every tier for cache length T (the
        query is at position T-1, age = T-1-s). What the address generator's
        comparators compute."""
        S = min(self.sink_tokens, T)
        out = {"sink": (0, S)} if self.sink_tokens else {}
        prev = 0
        for w, _ in sorted(self.recent, key=lambda x: x[0]):
            lo, hi = max(S, T - w), max(S, T - prev)
            out[f"r{w}"] = (min(lo, hi), hi)
            prev = w
        wmax = max([w for w, _ in self.recent], default=0)
        out["old"] = (S, max(S, T - wmax))
        return out

    def offsets(self, T: int) -> torch.Tensor:
        """d of each of the T cached tokens (= elastic.tier_matrix(cfg, T)[T-1])."""
        d = torch.zeros(T, dtype=torch.long)
        dd = dict(self.tiers())
        for name, (lo, hi) in self.intervals(T).items():
            d[lo:hi] = dd[name]
        return d

    def tier_of(self, T: int) -> list:
        """Tier name of each token."""
        out = [None] * T
        for name, (lo, hi) in self.intervals(T).items():
            for s in range(lo, hi):
                out[s] = name
        return out


def tier_order(policy: TierPolicy) -> list:
    """Tiers in hardware walk order: plane offset descending, ties by position
    (sink, old, then recent tiers from the widest window to the narrowest), so
    walking the tiers' position intervals in this order lists tokens sorted by
    (planes desc, position asc). Static per layer (a small config table)."""
    rank = {"sink": (0, 0), "old": (1, 0)}
    for w, _ in policy.recent:
        rank[f"r{w}"] = (2, -w)
    return sorted(policy.tiers(), key=lambda x: (-x[1], rank[x[0]]))


def ring_order(policy: TierPolicy, T: int):
    """Lane order of the RING pass and its tiers [(name, d, n_lanes)]: tier_order
    without the old tier, positions ascending inside a tier."""
    iv = policy.intervals(T)
    lanes, lst = [], []
    for name, d in tier_order(policy):
        if name == "old":
            continue
        lo, hi = iv[name]
        lanes += list(range(lo, hi))
        lst.append((name, d, hi - lo))
    return lanes, lst


def main_order(policy: TierPolicy, T: int):
    lo, hi = policy.intervals(T)["old"]
    return list(range(lo, hi)), [("old", dict(policy.tiers())["old"], hi - lo)]


# ---------------------------------------------------------------- key rows

@dataclass
class KeyRows:
    """Key channels in hardware row order: sorted by native bits (stable,
    most first), each bit class padded to whole groups with zero rows."""
    perm: torch.Tensor      # (Kp,) channel index, -1 = pad row
    alpha: torch.Tensor     # (Kp, W) FP16 ladder: native planes, then extension, then 0
    zp: torch.Tensor        # (Kp,) FP16
    bits: torch.Tensor      # (Kp,) native bits (pad rows: the class's bits)

    @property
    def Kp(self):
        return self.perm.numel()

    def group_bits(self) -> torch.Tensor:
        return self.bits.view(-1, GROUP)[:, 0]


def key_rows(alpha_full: torch.Tensor, zp: torch.Tensor, bits: torch.Tensor) -> KeyRows:
    """alpha_full (C, W): per-channel ladder (elastic.key_ladder), zp (C,), bits (C,)."""
    order = torch.sort(-bits, stable=True).indices
    perm, b_out = [], []
    for b in sorted(set(bits.tolist()), reverse=True):
        ch = [int(c) for c in order.tolist() if int(bits[c]) == b]
        ch += [-1] * ((-len(ch)) % GROUP)
        perm += ch
        b_out += [b] * len(ch)
    perm = torch.tensor(perm, dtype=torch.long)
    W = alpha_full.shape[1]
    al = torch.zeros(len(perm), W, dtype=F16)
    z = torch.zeros(len(perm), dtype=F16)
    ok = perm >= 0
    al[ok] = alpha_full[perm[ok]].to(F16)
    z[ok] = zp[perm[ok]].to(F16)
    return KeyRows(perm, al, z, torch.tensor(b_out, dtype=torch.long))


def rows_of(x: torch.Tensor, rows: KeyRows) -> torch.Tensor:
    """Channel vector(s) (..., C) -> row order (..., Kp), 0 on pad rows."""
    ok = rows.perm >= 0
    out = torch.zeros(*x.shape[:-1], rows.Kp, dtype=x.dtype)
    out[..., ok] = x[..., rows.perm[ok]]
    return out


def tier_planes(b: int, d: int, W: int) -> int:
    return max(1, min(W, b + d))


# ---------------------------------------------------------------- Q·Kᵀ pass

@dataclass
class QKPass:
    steps: list            # [(group, plane, e)], e = tiers (prefix, d descending) reading the step
    seg_end: list          # per step: 1 if the step ends a segment (not the last step)
    tier_cum: list         # lanes of the first e tiers, e = 0..NT
    taps: list             # local tap planes (global taps below the pass's planes)
    segs: torch.Tensor     # (L+1, N_lanes) FP32 segment sums
    mag: torch.Tensor      # (NT, PMAX) FP32
    U: torch.Tensor        # (NT, PMAX + 1) FP32, U[k, n] = sum_{i>=n} mag[k, i]
    tables: list           # per step: LGU output (16,) FP16 (for the testbench)
    bounds: list           # per step: B (FP16) or None (plane 0)
    a: torch.Tensor        # (Kp,) FP16 query in row order
    srow: torch.Tensor     # (N, Kp, W) bool lane planes in row order (pad rows +1)


def qk_steps(rows: KeyRows, d_tiers: list, W: int):
    """Plane-major step list of a pass whose tiers have offsets d_tiers
    (descending). Returns [(g, i, e)]."""
    gb = rows.group_bits().tolist()
    steps = []
    for i in range(W):
        for g, b in enumerate(gb):
            e = sum(1 for d in d_tiers if i < tier_planes(b, d, W))
            if e:
                steps.append((g, i, e))
    return steps


def qk_pass(q: torch.Tensor, signs: torch.Tensor, rows: KeyRows, tiers: list, taps_global: list,
            num: Numerics = HW) -> QKPass:
    """One OS-V pass. q: (C,) query (scaled), FP16; signs: (N, C, W) bool, the
    lanes' key bit-planes (channel order); tiers: [(name, d, n_lanes)] with d
    descending and lanes in that order."""
    W = rows.alpha.shape[1]
    d_t = [d for _, d, _ in tiers]
    steps = qk_steps(rows, d_t, W)
    planes = max(i for _, i, _ in steps) + 1
    taps = [n for n in taps_global if n < planes]
    cum = [0]
    for _, _, n in tiers:
        cum.append(cum[-1] + n)
    cum += [cum[-1]] * (NT_MAX + 1 - len(cum))
    N = signs.shape[0]
    a = rows_of(q.to(F16)[None], rows)[0]                      # (Kp,)
    srow = torch.ones(N, rows.Kp, W, dtype=torch.bool)
    ok = rows.perm >= 0
    srow[:, ok] = signs[:, rows.perm[ok]]
    lane = torch.arange(N)
    acc = torch.zeros(1, N, dtype=num.acc_dtype)
    segs, seg_end, tables, bounds = [], [], [], []
    mag = torch.zeros(NT_MAX, PMAX, dtype=F32)
    for idx, (g, i, e) in enumerate(steps):
        r = slice(g * GROUP, (g + 1) * GROUP)
        ag, al = a[r][None], rows.alpha[r, i][None]
        zp = rows.zp[r][None] if i == 0 else None
        ev, z = generate_lut(ag, al, zp, num)
        table = hw_table(ev, z, num)                           # (1, 16)
        pat = pattern_bits(srow[:, r, i])                      # (N,)
        v = lut_read_hw(table, pat, i == 0)                    # (1, N)
        en = lane < cum[e]
        acc = torch.where(en[None], acc + v.to(num.acc_dtype), acc)
        tables.append(table[0].clone())
        if i >= 1:
            c = scale_stage(ag, al, num)                       # (1, 4)
            pc = pattern_bits(~torch.signbit(c))               # sign pattern of c
            B = lut_read_hw(table, pc, False).abs()[0, 0]      # FP16, = sum |c_j|
            bounds.append(B)
            for k in range(e):
                mag[k, i] = mag[k, i] + B.to(F32)
        else:
            bounds.append(None)
        nxt = steps[idx + 1][1] if idx + 1 < len(steps) else None
        end = nxt is not None and any(i < n <= nxt for n in taps)
        seg_end.append(int(end))
        if end or nxt is None:
            segs.append(acc[0].clone())
            acc = torch.zeros(1, N, dtype=num.acc_dtype)
    U = torch.zeros(NT_MAX, PMAX + 1, dtype=F32)
    for k in range(NT_MAX):
        u = torch.zeros((), dtype=F32)
        for n in range(PMAX - 1, 0, -1):
            u = mag[k, n] + u
            U[k, n] = u
    return QKPass(steps, seg_end, cum, taps, torch.stack(segs), mag, U, tables, bounds, a, srow)


# ---------------------------------------------------------------- skip unit

def tap_planes(policy: TierPolicy, bmax_layer: int, W: int) -> tuple:
    """Global tap planes N (sorted) and the tap index tested by each tier
    (None = never tested: fewer than 2 planes)."""
    n_of = {}
    for name, d in policy.tiers():
        P = max(1, min(W, bmax_layer + d))
        n_of[name] = P - 1 if P >= 2 else None
    N = sorted(set(v for v in n_of.values() if v is not None))
    assert len(N) <= J_MAX, f"{len(N)} tap planes > {J_MAX}"
    return N, {k: (N.index(v) if v is not None else None) for k, v in n_of.items()}


@dataclass
class SkipToken:
    segs: torch.Tensor      # (L+1,) FP32
    lmap: list              # per global tap j: cumulative index (0..L)
    U: list                 # per global tap j: U of the token's tier at n_j (FP32)
    jt: int | None          # tested tap


def skip_token_values(tok: SkipToken):
    """(x_j per tap, s_full) as the skip unit computes them (FP32, in order)."""
    cum = [tok.segs[0]]
    for l in range(1, tok.segs.numel()):
        cum.append(cum[-1] + tok.segs[l])
    return [cum[l] for l in tok.lmap], cum[-1]


def skip_unit(tokens: list, n_taps: int, tau: float):
    """Pass 1 (maxima), threshold, pass 2 (tests). Returns (keep (T,) bool,
    scores (T,) FP32, M (J,), th (J,))."""
    M = [torch.tensor(float("-inf"), dtype=F32) for _ in range(n_taps)]
    tau32 = torch.tensor(tau, dtype=F32)
    for t in tokens:
        x, _ = skip_token_values(t)
        for j in range(n_taps):
            lo = x[j] - t.U[j]
            if lo > M[j]:
                M[j] = lo
    th = [m - tau32 for m in M]
    keep, scores = [], []
    for t in tokens:
        x, s = skip_token_values(t)
        scores.append(s)
        if t.jt is None:
            keep.append(True)
        else:
            up = x[t.jt] + t.U[t.jt]
            keep.append(not bool(up < th[t.jt]))
    return torch.tensor(keep), torch.stack(scores), torch.stack(M), torch.stack(th)


def skip_unit_final(scores: torch.Tensor, tau: float):
    """The simpler rule (rtl/e12/e2_final.v): pass 1 M = max score, th = M - tau,
    pass 2 skip iff score < th, all FP32. Needs no bound and no partial scores.
    Returns (keep (T,) bool, M, th)."""
    s = scores.to(F32)
    M = s.max()
    th = M - torch.tensor(tau, dtype=F32)
    return ~(s < th), M, th


# ---------------------------------------------------------------- values

def exp_shift(a: torch.Tensor, k: int) -> torch.Tensor:
    """fp16(a * 2^-k), round to nearest even (exact in FP32 before the cast)."""
    return (a.to(F32) * 2.0 ** -k).to(F16)


def value_alpha_row(alpha_native: torch.Tensor, vb: int, planes: int, W: int) -> torch.Tensor:
    """(W,) alphas a value row uses: native planes, extension = last native
    alpha shifted, 0 from `planes` on."""
    out = torch.zeros(W, dtype=F16)
    for i in range(min(planes, W)):
        out[i] = alpha_native[i] if i < vb else exp_shift(alpha_native[vb - 1], i - vb + 1)
    return out


def pv_rows(keep: torch.Tensor, offsets: torch.Tensor, v_bits: int, Wv: int):
    """Row order of the P·V pass: kept tokens sorted by planes (desc), then
    position; and each row's plane count."""
    pl = (v_bits + offsets).clamp(1, Wv)
    idx = [s for s in range(keep.numel()) if keep[s]]
    idx = sorted(idx, key=lambda s: (-int(pl[s]), s))
    return idx, [int(pl[s]) for s in idx]


def pv_pass(p16: torch.Tensor, v_signs: torch.Tensor, v_zp: torch.Tensor, v_alpha: torch.Tensor,
            order: list, planes: list, v_bits: int, num: Numerics = HW):
    """P·V on the kept rows. p16 (T,) FP16 probabilities (0 for skipped);
    v_signs (T, D, Wv) bool from the BQU; v_zp (T,), v_alpha (T, >= v_bits)
    native alphas. Returns (out (1, D) FP32, BitPlaneMatrix rows, a (1, Kp))."""
    Wv = v_signs.shape[-1]
    R = len(order)
    Kp = R + (-R) % GROUP
    D = v_signs.shape[1]
    signs = torch.ones(Kp, D, Wv, dtype=torch.bool)
    alpha = torch.zeros(Kp, Wv, dtype=F16)
    zp = torch.zeros(Kp, dtype=F16)
    bits = torch.zeros(Kp, dtype=torch.long)
    a = torch.zeros(1, Kp, dtype=F16)
    for r, (s, P) in enumerate(zip(order, planes)):
        signs[r] = v_signs[s]
        alpha[r] = value_alpha_row(v_alpha[s], v_bits, P, Wv)
        zp[r] = v_zp[s]
        bits[r] = P
        a[0, r] = p16[s]
    Wm = BitPlaneMatrix(signs, alpha, zp, bits)
    out, _ = lut_gemm(a, Wm, num, pack_as_bit=False)
    return out, Wm, a


# ---------------------------------------------------------------- one decode step

@dataclass
class DecodeCase:
    policy: TierPolicy
    T: int
    rows: KeyRows
    taps: list
    tier_tap: dict
    main: QKPass | None
    ring: QKPass | None
    main_lanes: list
    ring_lanes: list
    main_tiers: list
    ring_tiers: list
    tokens: list            # SkipToken per position
    keep: torch.Tensor      # (T,) bool
    scores: torch.Tensor    # (T,) FP32
    M: torch.Tensor
    th: torch.Tensor
    p16: torch.Tensor       # (T,) FP16 softmax over kept (0 elsewhere)
    pv_order: list
    pv_planes: list
    out: torch.Tensor       # (1, D) FP32
    pv_matrix: BitPlaneMatrix
    pv_a: torch.Tensor


def decode_step(q: torch.Tensor, k_signs: torch.Tensor, rows: KeyRows, v_signs: torch.Tensor,
                v_zp: torch.Tensor, v_alpha: torch.Tensor, v_bits: int, policy: TierPolicy,
                bmax_layer: int, tau: float, num: Numerics = HW) -> DecodeCase:
    """One query against T cached tokens. k_signs (T, C, W) bool key planes
    (full ladder, channel order); v_signs (T, D, Wv) bool; v_zp (T,);
    v_alpha (T, >= v_bits) native value alphas (FP16)."""
    T = k_signs.shape[0]
    W = rows.alpha.shape[1]
    Wv = v_signs.shape[-1]
    taps, tier_tap = tap_planes(policy, bmax_layer, W)
    tiers_all = policy.tier_of(T)
    offs = policy.offsets(T)
    passes = {}
    m_l, m_t = main_order(policy, T)
    r_l, r_t = ring_order(policy, T)
    r_t = [t for t in r_t if t[2] > 0]
    for key, lanes, tl in (("main", m_l, m_t), ("ring", r_l, r_t)):
        passes[key] = qk_pass(q, k_signs[lanes], rows, tl, taps, num) if lanes else None
    tokens = [None] * T
    for key, lanes, tl in (("main", m_l, m_t), ("ring", r_l, r_t)):
        ps = passes[key]
        if ps is None:
            continue
        k_of = {name: k for k, (name, _, _) in enumerate(tl)}
        L = len(ps.taps)
        lmap = [ps.taps.index(n) if n in ps.taps else L for n in taps]
        for li, s in enumerate(lanes):
            k = k_of[tiers_all[s]]
            tokens[s] = SkipToken(ps.segs[:, li], lmap, [ps.U[k, n] for n in taps],
                                  tier_tap[tiers_all[s]])
    keep, scores, M, th = skip_unit(tokens, len(taps), tau)
    # softmax over the kept tokens (VPU, outside the RTL): FP32, then FP16
    s = scores.masked_fill(~keep, float("-inf"))
    p16 = torch.softmax(s, 0).to(F16)
    order, planes = pv_rows(keep, offs, v_bits, Wv)
    out, Wm, a = pv_pass(p16, v_signs, v_zp, v_alpha, order, planes, v_bits, num)
    return DecodeCase(policy, T, rows, taps, tier_tap, passes["main"], passes["ring"], m_l, r_l,
                      m_t, r_t, tokens, keep, scores, M, th, p16, order, planes, out, Wm, a)


# ---------------------------------------------------------------- software rule (reference)

def software_rule_keep(q: torch.Tensor, k_signs: torch.Tensor, alpha_full: torch.Tensor,
                       bits: torch.Tensor, offsets: torch.Tensor, bmax_layer: int, tau: float):
    """The e3_tau rule of omnilut/elastic.py (ElasticAttention._e3) for the
    newest query, in float64: plane-major partial scores (no zero point),
    per-tier bound from the planes the tier has left, m over SURVIVING
    tokens, a test after every plane 1..P-1. Returns keep (T,) bool and the
    full scores (T,) (without q.zp)."""
    q = q.double()
    a = alpha_full.double()                                   # (C, W)
    W = a.shape[1]
    col = torch.arange(W)
    T = k_signs.shape[0]
    sg = torch.where(k_signs, 1.0, -1.0).double()             # (T, C, W)
    s = torch.zeros(T, dtype=torch.float64)
    alive = torch.ones(T, dtype=torch.bool)
    P = (bmax_layer + offsets).clamp(1, W)
    am = {}
    for d in set(offsets.tolist()):
        am[d] = a * (col[None] < (bits + d).clamp(1, W)[:, None])
    mag = {d: q.abs() @ v for d, v in am.items()}              # (W,)
    for j in range(int(P.max())):
        u = torch.zeros(T, dtype=torch.float64)
        for t in range(T):
            d = int(offsets[t])
            if j < int(P[t]):
                s[t] += (q * sg[t, :, j] * am[d][:, j]).sum()
                u[t] = mag[d][j + 1:].sum()
        testable = alive & (P > j + 1)
        if not testable.any():
            continue
        lower = torch.where(alive, s - u, torch.tensor(float("-inf"), dtype=torch.float64))
        m = lower.max()
        drop = testable & (s + u < m - tau)
        alive &= ~drop
    return alive, s


# ---------------------------------------------------------------- synthetic data

def synthetic_case(seed: int, T: int, policy: TierPolicy, v_bits: int, method: str = "bcq",
                   as_bit_frac: float = 0.25, D: int = 64, tau: float = 8.0, q_scale: float = 3.0,
                   num: Numerics = HW):
    """A decode step on synthetic data shaped like attention: keys with
    outlier channels, an attention-sink first token, a query whose scores
    spread over tens of logits. Keys calibrated through the real key
    quantizer (+ AS-Bit) with the E1 extension alphas (elastic.key_extension);
    key and value planes from the golden BQU (FP16)."""
    from omnilut.elastic import key_extension, key_ladder
    from omnilut.quant.key_channel import calibrate_key_quantizer
    from .bqu import bqu_key, bqu_value

    g = torch.Generator().manual_seed(seed)
    scale = torch.ones(D)
    scale[torch.randperm(D, generator=g)[:4]] = 6.0
    mean = torch.randn(D, generator=g)

    def keys(n):
        return torch.randn(n, D, generator=g) * scale + mean

    k_cal = keys(2048)
    q_cal = torch.randn(512, D, generator=g)
    kq = calibrate_key_quantizer(k_cal, policy.k_bits, method, rounds=10, as_bit_frac=as_bit_frac,
                                 q_energy=q_cal.pow(2).mean(0))
    d_list = [d for _, d in policy.tiers()]
    extra = max(0, max(d_list))
    ext = key_extension(kq, k_cal, extra)
    full, bits = key_ladder(kq, ext)                       # (C, W)
    W = full.shape[1]
    k = keys(T)
    q = torch.randn(D, generator=g) * q_scale / D ** 0.5
    k[0] = mean + 4.0 * q / q.norm() * scale.mean()        # sink-like first token
    q16 = q.to(F16)
    k_signs = bqu_key(k.to(F16), kq.zp.to(F16), full.to(F16))      # (T, C, W)
    rows = key_rows(full, kq.zp, bits)
    Wv = v_bits + extra
    v = torch.randn(T, D, generator=g) * (0.5 + torch.rand(T, 1, generator=g))
    v_signs, v_zp, v_alpha = bqu_value(v.to(F16), v_bits, Wv, planes=Wv)
    bmax_layer = int(bits.max())
    case = decode_step(q16, k_signs, rows, v_signs, v_zp, v_alpha[:, :v_bits], v_bits, policy,
                       bmax_layer, tau, num)
    extras = dict(q=q16, keys=k, k_signs=k_signs, full=full, bits=bits, kq=kq, values=v,
                  v_signs=v_signs, v_zp=v_zp, v_alpha_bqu=v_alpha, bmax_layer=bmax_layer, tau=tau)
    return case, extras
