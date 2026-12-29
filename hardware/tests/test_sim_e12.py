"""E1 / E2 as the RTL builds them (quant.e12_hw, hardware/sim/e12.py)."""
import os
import sys
from dataclasses import replace

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "hardware"))

from sim import e12  # noqa: E402
from sim.config import HardwareConfig, QuantConfig  # noqa: E402
from sim.models import get_model  # noqa: E402
from sim.workload import decode_layer_ops, key_steps  # noqa: E402

E1E2 = QuantConfig(k_bits=3, v_bits=3, e1_sink_tokens=1, e1_sink_planes=8, e1_recent=[[64, 4]],
                   e3_v_skip=0.33, e3_k_read_frac=0.9)


def test_passes_match_rtl_vectors():
    # results/test_vectors/e12/kv3_sink8_r64x4: main 2 segments, ring 4 segments (taps 3, 4, 8)
    p = e12.passes(64, E1E2, 300, 4, key_steps)
    assert [(n, s) for n, _, s in p] == [(235, 2), (65, 4)]


def test_final_rule_reads_the_same_keys_with_less_logic():
    # e2_rule "final": no segments; same key and value reads at the same skip share
    m, hw = get_model("opt-6.7b"), HardwareConfig()
    q = replace(E1E2, e12_hw=True)
    b = {o.name: o for o in decode_layer_ops(m, q, hw, 8192)}
    f = {o.name: o for o in decode_layer_ops(m, replace(q, e2_rule="final"), hw, 8192)}
    assert all(f[n].dram_read == b[n].dram_read for n in ("qk", "av"))
    assert f["qk"].seg_extra == f["qk_ring"].seg_extra == 0
    assert 0 < f["qk"].logic_pj < b["qk"].logic_pj
    assert e12.added_mm2(replace(q, e2_rule="final")) < 0.5 * e12.added_mm2(q)


def test_e12_reads_every_key_plane_and_counts_logic():
    m, hw = get_model("opt-6.7b"), HardwareConfig()
    avg = {o.name: o for o in decode_layer_ops(m, E1E2, hw, 8192)}
    rtl = {o.name: o for o in decode_layer_ops(m, replace(E1E2, e12_hw=True), hw, 8192)}
    assert set(rtl) - set(avg) == {"qk_ring"}
    assert rtl["qk"].dram_read > avg["qk"].dram_read           # e3_k_read_frac ignored
    assert rtl["av"].dram_read == avg["av"].dram_read           # value rows skipped as before
    assert rtl["qk"].logic_pj > 0 and rtl["qk"].seg_extra == 1 and rtl["qk_ring"].seg_extra == 3
    assert rtl["qk"].N + rtl["qk_ring"].N == 8192


def test_combination_plans():
    """sim_combinations: a plan in the search's notation gives the same quant fields as the search."""
    sys.path[:0] = [os.path.join(ROOT, "hardware", "scripts"), os.path.join(ROOT, "software")]
    import sim_combinations as S
    from omnilut.s4 import Candidate
    for c in (Candidate(3, 0.25, 1, 8, ((64, 4),), 3),
              Candidate(4, 0.25, 4, 8, ((16, 6), (64, 5)), 3), Candidate(4, 0.25, 0, 8, ((16, 6),), 3)):
        want = {k: v for k, v in c.kv_dict().items() if k not in ("e1", "as_bit_frac")}
        got = S.plan_quant(c.name())
        assert got.get("e1_sink_tokens", 0) == want.pop("e1_sink_tokens")
        assert got.get("e1_sink_planes", 8) == want.pop("e1_sink_planes")
        assert {k: got[k] for k in want} == want
    with pytest.raises(ValueError):
        S.plan_quant("b4 x3")
    with pytest.raises(ValueError):
        S.plan_quant("s1x8")


def test_prefill_planes():
    """e1_prefill_planes 3 on a 4-plane code: the prefill costs what KV3's does (plus the writes of
    the planes only decode reads); decode does not change."""
    from sim.workload import prefill_layer_ops
    m, hw = get_model("opt-6.7b"), HardwareConfig()
    q = QuantConfig(k_bits=4, v_bits=4, e1_sink_tokens=4, e1_recent=[[16, 6], [64, 5]], e1_old_planes=3)
    p3 = replace(q, e1_prefill_planes=3)
    a, b = (prefill_layer_ops(m, x, hw, 2048) for x in (p3, QuantConfig(k_bits=3, v_bits=3)))
    assert [(o.steps, o.dram_read) for o in a] == [(o.steps, o.dram_read) for o in b]
    extra = sum(o.dram_write for o in a) - sum(o.dram_write for o in b)
    planes = 4 * 5 + 16 * 3 + 48 * 2                                  # sink, newest 16, next 48
    assert extra == pytest.approx(2 * planes * m.n_kv_heads * m.head_dim / 8)
    assert decode_layer_ops(m, p3, hw, 4096) == decode_layer_ops(m, q, hw, 4096)


def test_e1_write_cost():
    """Second rounds in the BQU (5 stages): only tokens with more than 5 planes, AS-Bit included."""
    hw = HardwareConfig()
    hand = replace(E1E2, e12_hw=True)
    # prompt: the sink key (9 planes) makes one more round; its value (8 planes) also holds the write port
    assert e12.write_cost(hw, hand, "k", 8192, False)[1] == 1
    assert e12.write_cost(hw, hand, "v", 8192, False)[1] == 1 + 7
    # decode: a new token has 4 + 1 key planes, so no second round
    assert e12.write_cost(hw, hand, "k", 1, True)[1] == 0
    tuned = QuantConfig(k_bits=4, v_bits=4, e1_sink_tokens=1, e1_recent=[[16, 6]], e1_old_planes=3, e12_hw=True)
    assert e12.write_cost(hw, tuned, "k", 1, True)[1] == 5
    assert e12.write_cost(hw, tuned, "k", 8192, False)[1] == 17
    assert e12.write_cost(hw, tuned, "k", 1, True)[0] > e12.write_cost(hw, hand, "k", 1, True)[0]
    assert e12.write_cost(hw, QuantConfig(e3_v_skip=0.5, e12_hw=True), "k", 1, True) == (0.0, 0)
    # E1 adds less than 2 % of the core
    assert e12.added_mm2(replace(hand, e3_v_skip=0.0)) == pytest.approx(0.0129, abs=1e-4)
