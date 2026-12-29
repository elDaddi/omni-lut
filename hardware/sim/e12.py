"""E1 / E2 decode attention as the RTL does it (quant.e12_hw = True; extensions,
not in the paper). RTL: hardware/rtl/e12/, lut_core.v E12 = 1, bqu_loop.v,
bqu_feed.v, kv_writer_e1.v;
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
  - A token with more planes than the BQU has encoder stages (5, AS-Bit included) makes a
    second round. write_cost() charges its energy and the cycles the cache write takes
    longer, as waiting time of the whole array (an upper bound: in the RTL most of it is
    hidden behind other work).
  - Logic energy and area from hardware/syn/results_dc.json: PrimeTime energy
    per operation x operations, and the core's leakage scaled by the added area
    (relative to hw.e12_core_mm2: 0.8045 mm2, 0.4315 with E3's integer LUT).
    Five small blocks have no recorded inputs. Their power is the open-source
    flow's estimate (results_e12.json; the cache writer: the clock energy of its added
    registers, and its area is from the open-source flow too); it is below 0.1 % of the core's.
    Only the blocks the policy needs are counted: E1 alone has no bound / skip
    unit and no segments; E2 alone has no ring pass, lane counts, exponent
    shifters or wider BQU.
  - quant.e2_rule "final" swaps the bound and skip units for e2_final.v (drop a
    token when its final score is tau below the best): no segments either.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from functools import lru_cache
from math import ceil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SYNTH = os.path.join(ROOT, "hardware", "syn", "results_dc.json")
FIFO_WIDTH = (4 * 32 + 6) / (4 * 32)   # FIFO entry: 4 pattern bits per RAC + a 6-bit lane count


# blocks of results_dc.json "e12" that each extension needs (the walker serves both)
E1_BLOCKS = {"fifo_e12", "e1_lane_gate", "e1_lane_count", "fp16_exp_shift", "bqu_loop", "kv_writer_e1", "e12_walk"}
BQU_STAGES = 5                         # encoder stages of bqu_loop.v
E2_BLOCKS = {"e2_bound", "sideband_fifo", "e2_skip", "e2_skip_1slot", "e12_walk"}
E2_FINAL_BLOCKS = {"e2_final", "e12_walk"}     # quant.e2_rule "final"


@lru_cache(maxsize=None)
def logic(path=SYNTH):
    """Power (mW) of each block while it works, and the area of each part added to the core."""
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    ns = r["period_ps"] / 1000.0
    p = {n: b["pj_per_op"] / ns for n, b in r["blocks"].items() if "pj_per_op" in b}   # one operation per working cycle
    parts = r["e12"]["parts"]
    p.update({x["block"]: x["power_mw"] / x["count"] for x in parts if x.get("estimate")})
    area = {x["block"]: x["area_mm2"] for x in parts}
    area["e2_final"] = r["blocks"]["e2_final"]["area_um2"] / 1e6
    return dict(power_mw=p, lanes=r["e12"]["lanes"], core_mm2=r["core"]["base"]["area_mm2"], part_mm2=area,
                bqu_pj=[r["blocks"][b]["pj_per_op"] - r["blocks"]["bqu"]["pj_per_op"]
                        for b in ("bqu_loop", "bqu_loop_2r")])   # per head vector, over the base BQU


def uses(quant):
    """(E1, E2): which of the two the policy uses."""
    e1 = bool(quant.e1_sink_tokens or quant.e1_recent or quant.e1_old_planes is not None)
    return e1, quant.e3_v_skip > 0


def added_mm2(quant):
    """Core area the E1 / E2 logic of this policy adds (mm2)."""
    e1, e2 = uses(quant)
    blocks = (E1_BLOCKS if e1 else set()) | ((E2_FINAL_BLOCKS if quant.e2_rule == "final" else E2_BLOCKS) if e2 else set())
    return sum(a for b, a in logic()["part_mm2"].items() if b in blocks)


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
        segs = 1 + sum(1 for t in taps if t < P) if uses(quant)[1] and quant.e2_rule == "bound" else 1    # segments only for E2's bound rule
        out.append((n, max(1, _steps(hd, quant, planes, g, key_steps)), segs))
    return out


def logic_pj(hw, quant, T, kept, qk_steps_total, qk_cycles, pv_steps):
    """Energy (pJ) of the E1 / E2 logic for ONE head of one decode step, without the cache write.
    qk_steps_total: LUT steps of both passes (all tiles); qk_cycles: their cycles."""
    L = logic()
    p = L["power_mw"]
    e1, e2 = uses(quant)
    ps = 1e6 / hw.freq_mhz                         # ps per cycle
    e = lambda mw, cycles: mw * 1e-3 * cycles * ps   # W x ps = pJ
    out = e(p["e12_walk"], 2 * T + kept)           # main + ring lists, P.V row list
    if e2 and quant.e2_rule == "final":
        out += e(p["e2_final"], 2 * T / L["lanes"])   # all lanes in one block (max, keep)
    elif e2:
        out += e(p["e2_skip_1slot"], 2 * T)        # one lane-cycle per token and pass (max, keep)
        out += e(p["e2_bound"] + p["sideband_fifo"], qk_steps_total)
    if e1:
        out += e(p["e1_lane_count"], qk_steps_total)
        out += e(128 * p["e1_lane_gate"], qk_cycles)
        out += e(4 * p["fp16_exp_shift"], pv_steps)
    return out


def write_cost(hw, quant, path, T, decode):
    """Writing the head vectors of one KV head on one path ("k" or "v"): (pJ, cycles) more
    than the base BQU and writer need. T new tokens: the prompt, or one token in decode.

    Prompt, tokens back to back: one cycle per token that needs a second round; Values also
    wait when a group of 4 has more planes to write than cycles to arrive in (bqu_feed.v).
    Decode, one token per head: the write ends later by the second round (S cycles, Keys)
    or by the planes above the native ones (Values)."""
    if not uses(quant)[0]:
        return 0.0, 0
    L, S = logic(), BQU_STAGES
    top = quant.k_bits_high if quant.as_bit_frac > 0 else quant.k_bits
    planes = lambda p: p + (top - quant.k_bits if path == "k" else quant.v_bits - quant.k_bits)
    ts = tiers(quant)
    if decode:                                       # the newest token: smallest recent window, or old
        newest = [p for n, p, _ in ts if n.startswith("r")] or [ts[-1][1]]
        groups = [(planes(newest[0]), 1)]
    else:
        groups, left, prev = [], T, 0
        for n, p, w in ts:
            k = left if n == "old" else min(left, w - prev)
            prev = w if n != "sink" and w else prev
            groups.append((planes(p), k))
            left -= k
    pj = cycles = 0.0
    for P, n in groups:
        two = P > S
        pj += n * L["bqu_pj"][two] + n * (P + two) * L["power_mw"]["kv_writer_e1"] * hw_ns(hw)
        if decode:
            cycles += (S if two else 0) if path == "k" else max(0, P + two - quant.v_bits)
        else:
            cycles += n * two
            if path == "v":
                full, rest = divmod(n, 4)
                cycles += sum(c * max(0, P + two - m * (1 + two)) for c, m in ((full, 4), (rest > 0, rest or 1)))
    return pj, cycles


def hw_ns(hw):
    return 1e3 / hw.freq_mhz
