#!/usr/bin/env python
"""E3 follow-up: statistics of the LUT entries on real tensors (what the LGU writes and the
RACs read), for Q·Kᵀ, P·V and AW, with the same sampling as e4_accuracy.py.

For every sampled GEMM the exact 16-entry tables are built from the LGU's FP16 products
(plane 0 with the zero point folded in), and the script records log2 histograms (bins of
0.25 from -48 to +16) of:
  entry_abs        |entry| (absolute)
  entry_rel_row    |entry| / largest |entry| of the activation row (what one row grid sees)
  entry_rel_table  |entry| / largest |entry| of its table (what a per-table exponent sees)
  table_rel_row    largest |entry| of a table / largest of the row
  table_range      largest / smallest nonzero |entry| inside a table
  row_max          largest |entry| of a row (across rows)
  bound_slack      bound-rule bound / largest |entry| of the row (bits E3 wastes)
  out_rel_row      |exact output| / largest |entry| of the row (the RAC's final sum)
  psum_rel_out     largest |partial sum| along the reduction / |final output|
plus, per GEMM kind: the share of the row maximum set by the first group (sink), by the
first plane, the rank of the largest table, the per-plane mean of table_rel_row, the
fraction of entries below the EB 16/20/24 row grid (rounded to 0), and how much of the
exact output comes from tables more than 2^-k below the row maximum (k = 4, 8, 12, 16).

  python software/scripts/e3_lut_stats.py --model facebook/opt-1.3b      # laptop, ~10 min CPU
  python software/scripts/e3_lut_stats.py --synthetic

Writes the histograms to --out (JSON, for results/extensions/make_e3_stats_figures.py) and
prints RESULT lines.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from e4_accuracy import build_parser, collect  # noqa: E402
from omnilut.lut.fixed import ceil_log2, weight_bound  # noqa: E402
from omnilut.lut.golden_model.golden import GROUP, prepare  # noqa: E402

LO, HI, STEP = -48.0, 16.0, 0.25
NB = int((HI - LO) / STEP)
HISTS = ["entry_abs", "entry_rel_row", "entry_rel_table", "table_rel_row", "table_range", "row_max",
         "bound_slack", "out_rel_row", "psum_rel_out"]
KS = [4, 8, 12, 16]


def hist(x: torch.Tensor) -> torch.Tensor:
    x = x[(x > 0) & torch.isfinite(x)]
    l = torch.log2(x.double()).clamp(LO, HI - 1e-9)
    return torch.bincount(((l - LO) / STEP).long(), minlength=NB)[:NB]


def full_tables(a, W):
    """Exact 16-entry tables (M, G, b, 16) from the FP16 products, plane 0 with z; mask of
    the (group, plane) steps that exist; the padded/packed operands."""
    ap, Wp, _ = prepare(a, W, True)
    M, Kp = ap.shape
    G, b = Kp // GROUP, Wp.b_max
    a16 = ap.to(torch.float16)
    c = (a16[:, :, None] * Wp.alpha.to(torch.float16)[None]).double().reshape(M, G, GROUP, b)
    t = (a16 * Wp.zp.to(torch.float16)[None]).double().reshape(M, G, GROUP).sum(-1)
    pat = torch.arange(16)
    sg = torch.stack([((pat >> (3 - j)) & 1) * 2 - 1 for j in range(4)], -1).double()   # (16, 4)
    tab = torch.einsum("mgjb,pj->mgbp", c, sg)
    tab[:, :, 0] += t[:, :, None]
    used = Wp.bits.reshape(G, GROUP).amax(1)[:, None] > torch.arange(b)[None]          # (G, b)
    return tab, used, ap, Wp


class Stats:
    def __init__(self):
        self.h = {}
        self.s = {}

    def addh(self, kind, name, x):
        k = (kind, name)
        self.h[k] = self.h.get(k, torch.zeros(NB, dtype=torch.long)) + hist(x)

    def adds(self, kind, name, v, n=1.0):
        d = self.s.setdefault(kind, {})
        sv, sn = d.get(name, (0.0, 0.0))
        d[name] = (sv + float(v), sn + n)


def make_meas(st: Stats):
    def meas(kind, x, W, ref_unq, acc, probs_of=None):
        tab, used, ap, Wp = full_tables(x, W)
        M, G, b, _ = tab.shape
        tab = tab * used[None, :, :, None]
        ab = tab.abs()
        tmax = ab.amax(-1)                                                   # (M, G, b)
        rmax = tmax.amax((1, 2))                                             # (M,)
        ok = rmax > 0
        if not bool(ok.any()):
            return
        ab, tmax, rmax = ab[ok], tmax[ok], rmax[ok]
        um = used[None].expand(ab.shape[0], G, b)
        ent = ab[um]                                                         # (n_tables, 16)
        tm = tmax[um]
        rm_e = rmax[:, None, None].expand(-1, G, b)[um]
        st.addh(kind, "entry_abs", ent.flatten())
        st.addh(kind, "entry_rel_row", (ent / rm_e[:, None]).flatten())
        st.addh(kind, "entry_rel_table", (ent / tm.clamp(min=1e-300)[:, None]).flatten())
        st.addh(kind, "table_rel_row", tm / rm_e)
        mn = torch.where(ent > 0, ent, torch.full_like(ent, math.inf)).amin(-1)
        st.addh(kind, "table_range", tm / mn)
        st.addh(kind, "row_max", rmax)
        bnd = ap[ok].double().abs().amax(1) * weight_bound(Wp, False)
        st.addh(kind, "bound_slack", bnd / rmax)
        # exact output and partial sums in the golden step order (group by group, plane 0 first)
        sgn = torch.where(Wp.signs, 1.0, -1.0).double()                    # (Kp, N, b)
        from omnilut.lut.pe_rac import pattern_bits
        steps = []
        for g in range(G):
            for i in range(b):
                if bool(used[g, i]):
                    steps.append((g, i))
        contrib = []
        for g, i in steps:
            pat = pattern_bits(Wp.signs[g * GROUP:(g + 1) * GROUP, :, i].T)                # (N,)
            contrib.append(tab[ok][:, g, i, :][:, pat])                                     # (M', N)
        cs = torch.stack(contrib, 0)                                                        # (S, M', N)
        ps = cs.cumsum(0)
        out = ps[-1]
        st.addh(kind, "out_rel_row", (out.abs() / rmax[:, None]).flatten())
        st.addh(kind, "psum_rel_out", (ps.abs().amax(0) / out.abs().clamp(min=1e-300)).flatten())
        # summary numbers
        nrow = rmax.shape[0]
        st.adds(kind, "rows", nrow, 1)
        st.adds(kind, "sink_group_sets_row_max", float((tmax[:, 0].amax(-1) >= rmax).sum()), nrow)
        st.adds(kind, "plane0_sets_row_max", float((tmax[:, :, 0].amax(-1) >= rmax).sum()), nrow)
        nonsink = tmax[:, 1:].amax((1, 2)) if G > 1 else torch.zeros_like(rmax)
        st.adds(kind, "log2_nonsink_over_row_max", float(torch.log2((nonsink / rmax).clamp(min=2.0 ** -48)).sum()), nrow)
        for i in range(b):
            m = um[:, :, i]
            if bool(m.any()):
                st.adds(kind, f"log2_table_rel_row_plane{i}",
                        float(torch.log2((tmax[:, :, i] / rmax[:, None])[m].clamp(min=2.0 ** -48)).sum()), int(m.sum()))
        for eb in (16, 20, 24):
            lsb = ceil_log2(rmax) - (eb - 2)
            below = ent < torch.ldexp(torch.full_like(rm_e, 0.5), (lsb[:, None, None].expand(-1, G, b)[um]))[:, None]
            st.adds(kind, f"frac_entries_round_to_0_eb{eb}_oracle", float(below.sum()), ent.numel())
        for k in KS:
            small = (tmax < rmax[:, None, None] * 2.0 ** -k)                                # (M', G, b)
            sm = torch.stack([small[:, g, i] for g, i in steps], 0)                       # (S, M')
            part = (cs * sm[:, :, None]).sum(0)
            st.adds(kind, f"out_share_tables_below_2^-{k}",
                    float((part.abs().sum() / out.abs().sum().clamp(min=1e-300))), 1)
            st.adds(kind, f"frac_tables_below_2^-{k}", float(small[um].sum()), int(um.sum()))
    return meas


def synthetic(meas, n=12, seed=0):
    from omnilut.lut.golden_model import BitPlaneMatrix
    from e4_accuracy import weight_bitplanes
    g = torch.Generator().manual_seed(seed)
    D = 64
    for s in range(n):
        T = int(torch.randint(256, 1024, (1,), generator=g))
        k = torch.randn(T, D, generator=g)
        k[:, :4] *= 6
        k[0, 0] = 12.0                                    # sink key
        Wk = BitPlaneMatrix.from_values_bcuq(k.T.contiguous(), 4)
        q = torch.randn(1, D, generator=g) * 0.4
        q[0, 0] += 0.5
        meas("QK", q, Wk, None, None)
        pr = torch.softmax(q.double() @ Wk.dequant(), -1).float()
        v = torch.randn(T, D, generator=g)
        v[0] *= 0.05
        meas("PV", pr, BitPlaneMatrix.from_values_bcuq(v, 4), None, None)
        if s % 4 == 0:
            x = torch.randn(4, 512, generator=g)
            x[:, :6] *= 30
            Ww, _ = weight_bitplanes(torch.randn(512, 128, generator=g) * 0.02)
            meas("AW", x, Ww, None, None)


def report(st: Stats, a, where):
    out = dict(where=where, bins=dict(lo=LO, hi=HI, step=STEP),
               hist={f"{k}|{n}": v.tolist() for (k, n), v in st.h.items()},
               summary={k: {n: sv / max(sn, 1e-30) for n, (sv, sn) in d.items()} for k, d in st.s.items()})
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=0)
    print(f"\n=== E3 LUT entry statistics, {where} ===")
    centers = torch.arange(NB, dtype=torch.float64) * STEP + LO + STEP / 2

    def pct(kind, name, qs=(0.01, 0.1, 0.5, 0.9, 0.99)):
        h = st.h.get((kind, name))
        if h is None or int(h.sum()) == 0:
            return "-"
        c = h.double().cumsum(0) / h.sum()
        return " ".join(f"{float(centers[int((c >= q).nonzero()[0])]):+.1f}" for q in qs)

    for kind in ("QK", "PV", "AW"):
        if kind not in st.s:
            continue
        sm = out["summary"][kind]
        print(f"\n{kind} ({int(st.s[kind]['rows'][0])} rows)")
        print("  log2 percentiles 1/10/50/90/99 %:")
        for n in HISTS:
            print(f"    {n:16s} {pct(kind, n)}")
        for n, v in sm.items():
            if n != "rows":
                print(f"  {n:40s} {v:9.4f}")
        print(f"RESULT {kind} entry/rowmax log2 p1/p10/p50/p90/p99: {pct(kind, 'entry_rel_row')} | "
              f"table/rowmax: {pct(kind, 'table_rel_row')} | in-table range: {pct(kind, 'table_range')}")
        print(f"RESULT {kind} sink sets row max {sm['sink_group_sets_row_max']:.2f}, non-sink max 2^"
              f"{sm['log2_nonsink_over_row_max']:.1f} | out share from tables <2^-8 of max: "
              f"{sm['out_share_tables_below_2^-8']:.3f}, <2^-12: {sm['out_share_tables_below_2^-12']:.3f} | "
              f"entries rounded to 0 at EB16/20/24: {sm['frac_entries_round_to_0_eb16_oracle']:.3f}/"
              f"{sm['frac_entries_round_to_0_eb20_oracle']:.3f}/{sm['frac_entries_round_to_0_eb24_oracle']:.3f}",
              flush=True)


def main():
    p = build_parser(__doc__.split("\n")[0])
    p.add_argument("--synthetic", action="store_true")
    p.set_defaults(out="results/extensions/e3_lut_stats.json")
    a = p.parse_args()
    st = Stats()
    meas = make_meas(st)
    t0 = time.time()
    if a.synthetic:
        synthetic(meas, seed=a.seed)
        where = "synthetic"
    else:
        _, layers = collect(a, meas)
        where = f"{a.model}, KV{a.bits} {a.k_quant.upper()} AS{round(a.as_bit_frac * 100)}, layers {layers}"
    report(st, a, where)
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
