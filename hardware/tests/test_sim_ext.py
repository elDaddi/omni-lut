"""Simulator knobs for the E1 / E3 extension studies (off by default)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.config import QuantConfig, load_config  # noqa: E402
from sim.simulate import run  # noqa: E402
from sim.workload import decode_layer_ops, e1_mean_plane_offset  # noqa: E402
from sim.models import get_model  # noqa: E402
from sim.config import HardwareConfig  # noqa: E402


def test_e1_offset():
    q = QuantConfig(k_bits=3, v_bits=3, e1_sink_tokens=1, e1_sink_planes=8, e1_recent=[[64, 4]])
    assert abs(e1_mean_plane_offset(q, 2048) - (5 + 64) / 2048) < 1e-9
    assert e1_mean_plane_offset(QuantConfig(), 2048) == 0.0
    q = QuantConfig(k_bits=4, v_bits=4, e1_sink_tokens=1, e1_recent=[[512, 4]], e1_old_planes=3)
    assert abs(e1_mean_plane_offset(q, 2048) - (4 - (2048 - 513)) / 2048) < 1e-9


def test_e3_scales_kv_reads():
    m, hw = get_model("opt-6.7b"), HardwareConfig()
    base = {o.name: o for o in decode_layer_ops(m, QuantConfig(), hw, 4096)}
    e3 = {o.name: o for o in decode_layer_ops(m, QuantConfig(e3_v_skip=0.5, e3_k_read_frac=0.8), hw, 4096)}
    q = m.n_heads * m.head_dim * hw.act_bits / 8
    assert abs((e3["av"].dram_read) / (base["av"].dram_read) - 0.5) < 1e-6
    assert e3["qk"].dram_read < base["qk"].dram_read
    assert e3["av"].steps < base["av"].steps


def test_defaults_unchanged():
    d = dict(model="opt-125m", workload=dict(input_tokens=256, output_tokens=4))
    a = run(load_config(d)).total.energy_j
    d["quant"] = dict(e3_v_skip=0.0, e3_k_read_frac=1.0)
    assert run(load_config(d)).total.energy_j == a
