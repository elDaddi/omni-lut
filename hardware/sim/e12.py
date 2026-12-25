"""E1 / E2 decode attention as the RTL does it (quant.e12_hw = True; extensions,
not in the paper). RTL: hardware/rtl/e12/, lut_core.v E12 = 1, bqu.v VEXT = 1;
golden: software/omnilut/lut/golden_model/elastic_hw.py.

Without e12_hw the simulator models E1 / E2 by their average effect (mean plane
offset, e3_v_skip, e3_k_read_frac). With it:
  - Q.K^T is two OS-V passes. MAIN: the old tokens with the old planes. RING:
    sink + recent tokens with the most planes of any of their tiers (lanes
    with fewer planes are switched off, their RACs do not read).
  - Every key plane is read (the RTL has no key-plane early exit), so
    e3_k_read_frac is ignored.
  - Each pass is cut into segments at the tiers' test planes; every extra
    segment costs a read-out of the tile (COLS + NRAC + 5 cycles) and one more
    score word per token.
  - P.V reads only the kept rows (e3_v_skip), as before.
  - Logic energy and area from hardware/syn/results_e12.json
    (hardware/scripts/run_synth_e12.py): block power (OpenSTA estimate) x the
    cycles the block works, and the core's leakage scaled by the added area.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from functools import lru_cache
from math import ceil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SYNTH = os.path.join(ROOT, "hardware", "syn", "results_e12.json")
FIFO_WIDTH = (4 * 32 + 6) / (4 * 32)   # FIFO entry: 4 pattern bits per RAC + a 6-bit lane count


@lru_cache(maxsize=None)
def logic(path=SYNTH):
    """Power (mW) of each block and the area added to the core."""
    r = json.load(open(path))
    p = {n: b["power_w_estimate"]["total"] * 1e3 for n, b in r["blocks"].items()}
    return dict(power_mw=p, lanes=r["lanes"], area_rel=r["total"]["area_rel"],
                area_mm2=r["total"]["area_mm2"], bqu_mw_delta=next(
                    x["power_mw_estimate"] for x in r["parts"] if x["block"] == "bqu_e12"))


def enabled(quant):
    return bool(getattr(quant, "e12_hw", False)) and not quant.kv_fp16


def tiers(quant):
    """[(name, planes, window)] of the policy: sink, recent windows ascending, old."""
    out = []
    if quant.e1_sink_tokens:
        out.append(("sink", quant.e1_sink_planes, quant.e1_sink_tokens))
    for w, p in sorted(quant.e1_recent or [], key=lambda x: x[0]):
        out.append((f"r{w}", p, w))
    old = quant.e1_old_planes if quant.e1_old_planes is not None else quant.k_bits
    out.append(("old", old, None))
    return out


def ring_tokens(quant, T):
    n_sink = min(quant.e1_sink_tokens, T)
    w = max([w for w, _ in (quant.e1_recent or [])], default=0)
    return min(T, n_sink + w)


def _steps(hd, quant, planes, g, key_steps):
    q = replace(quant, k_bits=planes, k_bits_high=planes + (quant.k_bits_high - quant.k_bits))
    return key_steps(hd, q, g)


def passes(hd, quant, T, g, key_steps):
    """[(tokens, steps, segments)] of the MAIN and RING passes for cache length T."""
    bmax = quant.k_bits_high if quant.as_bit_frac > 0 else quant.k_bits
    W = max(p for _, p, _ in tiers(quant)) + bmax - quant.k_bits
    # a tier is tested after n planes, n = clamp(bmax + d, 1, W) - 1 (golden elastic_hw.tap_planes);
    # a pass with P planes ends a segment after every n < P, and at its end
    taps = sorted({min(max(bmax + p - quant.k_bits, 1), W) - 1 for _, p, _ in tiers(quant)} - {0})
    n_ring = ring_tokens(quant, T)
    old = tiers(quant)[-1][1]
    ring_planes = max([p for n, p, _ in tiers(quant) if n != "old"], default=old)
    out = []
    for n, planes in ((T - n_ring, old), (n_ring, ring_planes)):
        if n <= 0:
            continue
        P = planes + bmax - quant.k_bits                   # planes of the pass incl. AS-Bit
        segs = 1 + sum(1 for t in taps if t < P)
        out.append((n, max(1, _steps(hd, quant, planes, g, key_steps)), segs))
    return out


def logic_pj(hw, quant, T, kept, qk_steps_total, qk_cycles, pv_steps, bqu_vectors):
    """Energy (pJ) of the E1 / E2 logic for ONE head of one decode step.
    qk_steps_total: LUT steps of both passes (all tiles); qk_cycles: their cycles."""
    L = logic()
    p = L["power_mw"]
    ps = 1e6 / hw.freq_mhz                         # ps per cycle
    e = lambda mw, cycles: mw * 1e-3 * cycles * ps   # W x ps = pJ
    out = 0.0
    out += e(p["e2_skip_1slot"], 2 * T)            # one lane-cycle per token and pass (max, keep)
    out += e(p["e12_walk"], 2 * T + kept)          # main + ring lists, P.V row list
    out += e(p["e2_bound"] + p["sideband_fifo"], qk_steps_total)
    out += e(p["e1_lane_count"], qk_steps_total)
    out += e(128 * p["e1_lane_gate"], qk_cycles)
    out += e(4 * p["fp16_exp_shift"], pv_steps)
    out += e(L["bqu_mw_delta"], bqu_vectors)       # 9 instead of 5 BQU planes, one cycle per vector
    return out
