"""E1 / E2 as the RTL builds them (quant.e12_hw, hardware/sim/e12.py)."""
import os
import sys
from dataclasses import replace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
