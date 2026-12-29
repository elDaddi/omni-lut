"""Write test vectors for the E1 / E2 decode RTL (extensions E1 elastic
bit-planes, E2 value-row skipping) from the golden model
software/omnilut/lut/golden_model/elastic_hw.py.

    python hardware/scripts/export_e12_vectors.py [--out results/test_vectors/e12]

One folder per case (one query, one head, T cached tokens, synthetic data):
  Q·Kᵀ passes, prefix main_ (old tokens) and ring_ (sink + recent tokens):
    <p>dims.txt     "Kp N W NS NSEG"
    <p>a.hex        Kp FP16 query in key-row order (bit classes padded to groups of 4)
    <p>alpha.hex    Kp*W FP16 alpha ladders (native, extension, 0), row-major
    <p>zp.hex       Kp FP16
    <p>steps.txt    NS lines "group plane e seg_end" (plane-major)
    <p>tiercum.txt  NT+1 lane counts (lanes of the first e tiers)
    <p>signs.hex    NS*N 4-bit patterns, [s*N + n] (lane order of the pass)
    <p>segs.hex     NSEG*N FP32 segment sums, [l*N + n]
    <p>u.hex        NT*PMAX FP32 bound table U[t][n]
  Skip unit:
    skip_cfg.txt    "nj tau_hex"
    skip_slots.txt  per slot: "L jt lmap0..lmap3 U0..U3" (U hex; jt 7 = never tested)
    skip_tokens.txt per token (position order): "pass lane slot keep score_hex"  (pass 0 main, 1 ring)
    skip_mth.txt    J lines "M_hex th_hex"
  Skip unit with the final-score rule (e2_final.v), same scores and tau:
    final_cfg.txt    "T tau_hex M_hex th_hex"
    final_tokens.txt per token (position order): "keep score_hex"
  P·V pass (kept tokens, value ladder computed by the core):
    pv_dims.txt     "Kp N B NS vb"
    pv_a.hex, pv_zp.hex, pv_alpha.hex (native alphas, dead beef on planes >= vb),
    pv_planes.txt, pv_steps.txt ("group plane"), pv_signs.hex, pv_out.hex (N FP32)
  Address generator:
    walk_cfg.txt    "T S nrec W0 W1 W2 nord ord0 .. ord4"  (tier codes: 0 sink, 1 old, 2+k recent k)
    walk_main.txt, walk_ring.txt, walk_pv.txt   "pos code" per emitted token
    keep.txt        T lines 0/1
    cls.txt         T lines: tier code of every position
  Cache write path (tb_e1_kv.v):
    kv_rows.txt     Kp lines: channel of every Key row, 255 = padding row
    kv_kplanes.txt  T lines: planes each Key is written with (AS-Bit plane included)
Plus results/test_vectors/e12/bqu_<case>_{value,key}/: BQU vectors (tb_bqu format plus
planes.txt, the planes each token is written with) for the value path writing extension
planes (tb_bqu VEXT = 1) and the key path with the full alpha ladder.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # hardware/
sys.path[:0] = [HW, os.path.join(os.path.dirname(HW), "software"), os.path.dirname(os.path.abspath(__file__))]

import torch

from omnilut.lut.golden_model.elastic_hw import (
    J_MAX, NSEG_MAX, NT_MAX, PMAX, TierPolicy, skip_unit_final, synthetic_case, tier_order)
from omnilut.lut.pe_rac import pattern_bits

F16, F32 = torch.float16, torch.float32

CASES = {
    # name: (policy, v_bits, T, seed, method, as_bit_frac, q_scale)
    "kv3_sink8_r64x4": (TierPolicy(3, 1, 8, [[64, 4]]), 3, 300, 0, "bcq", 0.25, 6.0),
    "kv4_s4x5_r16x6_o3": (TierPolicy(4, 4, 5, [[16, 6]], old_planes=3), 4, 260, 1, "bcq", 0.25, 8.0),
    "kv3_s1x8_r16x5_r64x4_as20": (TierPolicy(3, 1, 8, [[16, 5], [64, 4]]), 3, 200, 2, "bcuq", 0.2, 6.0),
    # the auto-tuned E1 policies (s4.py; OPT-1.3B / LLaMA2-7B picks)
    "auto_b4_s1x8_r16x6_o3": (TierPolicy(4, 1, 8, [[16, 6]], old_planes=3), 4, 240, 3, "bcq", 0.25, 5.0),
    "auto_b4_s4x8_r16x6_r64x5_o3": (TierPolicy(4, 4, 8, [[16, 6], [64, 5]], old_planes=3), 4, 280, 4, "bcq", 0.25, 5.0),
}


def h16(x):
    return [f"{v & 0xFFFF:04x}" for v in x.to(F16).contiguous().reshape(-1).view(torch.int16).tolist()]


def h32(x):
    return [f"{v & 0xFFFFFFFF:08x}" for v in x.to(F32).contiguous().reshape(-1).view(torch.int32).tolist()]


def write(path, lines):
    with open(path, "w", newline="\n") as f:
        f.write("\n".join(str(l) for l in lines) + "\n")


def tier_code(name, policy):
    if name == "sink":
        return 0
    if name == "old":
        return 1
    ws = sorted(w for w, _ in policy.recent)
    return 2 + ws.index(int(name[1:]))


def export_case(out, name, spec):
    pol, vb, T, seed, method, frac, qs = spec
    c, x = synthetic_case(seed, T, pol, vb, method=method, as_bit_frac=frac, q_scale=qs)
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    rows = c.rows
    W = rows.alpha.shape[1]
    for pre, ps in (("main_", c.main), ("ring_", c.ring)):
        assert ps is not None
        N = ps.srow.shape[0]
        write(os.path.join(d, pre + "dims.txt"), [f"{rows.Kp} {N} {W} {len(ps.steps)} {ps.segs.shape[0]}"])
        write(os.path.join(d, pre + "a.hex"), h16(ps.a))
        write(os.path.join(d, pre + "alpha.hex"), h16(rows.alpha))
        write(os.path.join(d, pre + "zp.hex"), h16(rows.zp))
        write(os.path.join(d, pre + "steps.txt"),
              [f"{g} {i} {e} {se}" for (g, i, e), se in zip(ps.steps, ps.seg_end)])
        write(os.path.join(d, pre + "tiercum.txt"), ps.tier_cum[:NT_MAX + 1])
        pats = []
        for g, i, _ in ps.steps:
            pats += [f"{v:x}" for v in pattern_bits(ps.srow[:, 4 * g:4 * g + 4, i]).tolist()]
        write(os.path.join(d, pre + "signs.hex"), pats)
        write(os.path.join(d, pre + "segs.hex"), h32(ps.segs))
        write(os.path.join(d, pre + "u.hex"), h32(ps.U[:, :PMAX]))

    # skip unit: slots = (pass, tier)
    taps = c.taps
    slots, toks = [], []
    for p, (ps, lanes, tiers) in enumerate(((c.main, c.main_lanes, c.main_tiers),
                                            (c.ring, c.ring_lanes, c.ring_tiers))):
        L = len(ps.taps)
        lmap = [ps.taps.index(n) if n in ps.taps else L for n in taps]
        lmap += [L] * (J_MAX - len(lmap))
        base = len(slots)
        for k, (tname, _, _) in enumerate(tiers):
            jt = c.tier_tap[tname]
            U = [ps.U[k, n] for n in taps] + [torch.zeros((), dtype=F32)] * (J_MAX - len(taps))
            slots.append(f"{L} {7 if jt is None else jt} " + " ".join(map(str, lmap)) + " "
                         + " ".join(h32(torch.stack(U))))
        tier_of = c.policy.tier_of(T)
        k_of = {t[0]: k for k, t in enumerate(tiers)}
        for li, s in enumerate(lanes):
            toks.append((s, p, li, base + k_of[tier_of[s]]))
    assert len(slots) <= 8
    toks.sort()
    write(os.path.join(d, "skip_cfg.txt"), [f"{len(taps)} {h32(torch.tensor(x['tau']))[0]}"])
    write(os.path.join(d, "skip_slots.txt"), slots)
    write(os.path.join(d, "skip_tokens.txt"),
          [f"{p} {li} {sl} {int(c.keep[s])} {h32(c.scores[s])[0]}" for s, p, li, sl in toks])
    write(os.path.join(d, "skip_mth.txt"), [f"{a} {b}" for a, b in zip(h32(c.M), h32(c.th))])

    fkeep, fM, fth = skip_unit_final(c.scores, x["tau"])
    write(os.path.join(d, "final_cfg.txt"), [" ".join([str(T)] + h32(torch.stack([torch.tensor(x["tau"]), fM, fth])))])
    write(os.path.join(d, "final_tokens.txt"), [f"{int(k)} {h}" for k, h in zip(fkeep, h32(c.scores))])

    # P·V
    Wm, a = c.pv_matrix, c.pv_a
    Kp, D = Wm.signs.shape[0], Wm.signs.shape[1]
    Wv = x["v_signs"].shape[-1]
    alpha_nat = torch.full((Kp, Wv), float("nan"), dtype=F16)
    for r, s in enumerate(c.pv_order):
        alpha_nat[r, :vb] = x["v_alpha_bqu"][s, :vb]
    ah = h16(alpha_nat)
    ah = [v if v != "7e00" else "dead" for v in ah]
    for r in range(len(c.pv_order), Kp):           # pad rows: alpha 0
        for i in range(Wv):
            ah[r * Wv + i] = "0000"
    steps = [(g, i) for g in range(Kp // 4) for i in range(Wv) if int(Wm.bits[4 * g:4 * g + 4].max()) > i]
    write(os.path.join(d, "pv_dims.txt"), [f"{Kp} {D} {Wv} {len(steps)} {vb}"])
    write(os.path.join(d, "pv_a.hex"), h16(a[0]))
    write(os.path.join(d, "pv_zp.hex"), h16(Wm.zp))
    write(os.path.join(d, "pv_alpha.hex"), ah)
    write(os.path.join(d, "pv_planes.txt"), Wm.bits.tolist())
    write(os.path.join(d, "pv_steps.txt"), [f"{g} {i}" for g, i in steps])
    pats = []
    for g, i in steps:
        pats += [f"{v:x}" for v in pattern_bits(Wm.signs[4 * g:4 * g + 4, :, i].T).tolist()]
    write(os.path.join(d, "pv_signs.hex"), pats)
    write(os.path.join(d, "pv_out.hex"), h32(c.out[0]))

    # address generator
    ws = sorted(w for w, _ in pol.recent)
    ordc = [tier_code(n, pol) for n, _ in tier_order(pol)]
    write(os.path.join(d, "walk_cfg.txt"),
          [" ".join(map(str, [T, pol.sink_tokens, len(ws)] + (ws + [0, 0, 0])[:3]
                         + [len(ordc)] + (ordc + [0] * 5)[:5]))])
    tier_of = pol.tier_of(T)
    write(os.path.join(d, "walk_main.txt"), [f"{s} 1" for s in c.main_lanes])
    write(os.path.join(d, "walk_ring.txt"), [f"{s} {tier_code(tier_of[s], pol)}" for s in c.ring_lanes])
    write(os.path.join(d, "walk_pv.txt"), [f"{s} {tier_code(tier_of[s], pol)}" for s in c.pv_order])
    write(os.path.join(d, "keep.txt"), [int(v) for v in c.keep.tolist()])
    write(os.path.join(d, "cls.txt"), [tier_code(t, pol) for t in tier_of])

    meta = dict(case=name, T=T, policy=dict(k_bits=pol.k_bits, sink=[pol.sink_tokens, pol.sink_planes],
                                            recent=pol.recent, old_planes=pol.old_planes),
                v_bits=vb, method=method, as_bit_frac=frac, tau=x["tau"], taps=taps,
                tier_tap=c.tier_tap, kept=int(c.keep.sum()), skipped=int((~c.keep).sum()),
                main=dict(lanes=len(c.main_lanes), steps=len(c.main.steps), segs=c.main.segs.shape[0]),
                ring=dict(lanes=len(c.ring_lanes), steps=len(c.ring.steps), segs=c.ring.segs.shape[0],
                          tiers=c.ring_tiers),
                pv=dict(rows=len(c.pv_order), Kp=Kp, steps=len(steps)), key_rows=rows.Kp, W=W, Wv=Wv)
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)

    # Cache write path (tb_e1_kv.v): Key row order, and the planes a Key is written
    # with when it is the newest token: the longest channel (AS-Bit included) + its offset
    write(os.path.join(d, "kv_rows.txt"), [255 if v < 0 else v for v in rows.perm.tolist()])
    write(os.path.join(d, "kv_kplanes.txt"),
          [min(W, max(1, x["bmax_layer"] + int(pol.offsets(t + 1)[t]))) for t in range(T)])

    # BQU with extension planes (tb_bqu format, + planes.txt for VEXT = 1).
    # A value token is written with the planes it has when it is the newest
    # token (the most it will ever be read with): vb + its offset then, clamped.
    from export_bqu_vectors import h16 as bh16, word
    from omnilut.lut.golden_model.bqu import bqu_value
    for path, sub in ((0, "value"), (1, "key")):
        bd = os.path.join(out, f"bqu_{name}_{sub}")
        os.makedirs(bd, exist_ok=True)
        if path == 0:
            xs, BM = x["values"].half(), Wv
            planes = [min(Wv, max(1, vb + int(pol.offsets(t + 1)[t]))) for t in range(T)]
            sg = torch.zeros(T, D, BM, dtype=torch.bool)
            zp, al = torch.zeros(T, dtype=F16), torch.zeros(T, BM, dtype=F16)
            for t in range(T):
                sg[t:t + 1], zp[t:t + 1], al[t:t + 1] = bqu_value(xs[t:t + 1], vb, BM, planes=planes[t])
            kzp, kal = torch.zeros(D), torch.zeros(D, BM)
        else:
            xs, BM = x["keys"].half(), W
            planes = [vb] * T
            sg = x["k_signs"]
            zp, al = torch.zeros(T, dtype=F16), torch.zeros(T, BM, dtype=F16)
            kzp, kal = x["kq"].zp, x["full"]
        write(os.path.join(bd, "dims.txt"), [f"{T} {D} {BM} {path} {vb} 1"])
        write(os.path.join(bd, "set.txt"), [0] * T)
        write(os.path.join(bd, "planes.txt"), planes)
        write(os.path.join(bd, "x.hex"), [word(bh16(xs[t]), 16) for t in range(T)])
        write(os.path.join(bd, "key_zp.hex"), [word(bh16(kzp), 16)])
        write(os.path.join(bd, "key_alpha.hex"), [word(bh16(kal.reshape(-1)), 16)])
        write(os.path.join(bd, "signs.hex"),
              [word([int(sg[t, ch, i]) for i in range(BM) for ch in range(D)], 1) for t in range(T)])
        write(os.path.join(bd, "zp.hex"), [word(bh16(zp[t:t + 1]), 16) for t in range(T)])
        write(os.path.join(bd, "alpha.hex"), [word(bh16(al[t]), 16) for t in range(T)])
    print(f"{name:28s} T={T} kept={meta['kept']} main {meta['main']} ring lanes={meta['ring']['lanes']} "
          f"steps={meta['ring']['steps']} segs={meta['ring']['segs']} pv rows={meta['pv']['rows']} "
          f"taps={taps}")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="results/test_vectors/e12")
    args = ap.parse_args()
    for name, spec in CASES.items():
        export_case(args.out, name, spec)
    print(f"written to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
