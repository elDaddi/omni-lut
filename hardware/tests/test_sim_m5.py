"""M5 batch-aware dataflow (batch > 1, per-op dataflow, weight re-fetch) and E2 on top."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.config import HardwareConfig, QuantConfig, load_config  # noqa: E402
from sim.models import get_model  # noqa: E402
from sim.simulate import run, weight_refetch_bytes  # noqa: E402
from sim.workload import decode_layer_ops, prefill_layer_ops  # noqa: E402

BASE = dict(model="opt-125m", workload=dict(input_tokens=256, output_tokens=4),
            hardware=dict(fold_pipelining=True, psum_drain_per_cycle=4))


def cfg(**kw):
    d = {k: (dict(v) if isinstance(v, dict) else v) for k, v in BASE.items()}
    for k, v in kw.items():
        d.setdefault(k, {}).update(v)
    return load_config(d)


def test_batch1_defaults_unchanged():
    a = run(cfg())
    b = run(cfg(hardware=dict(weight_buffer_kb=256)))          # buffer only matters for M > 1 decode / OS / OS-V
    assert b.decode.energy_j == a.decode.energy_j
    assert b.decode.latency_cycles == a.decode.latency_cycles


def test_auto_at_batch1_keeps_osv_decode():
    r = run(cfg(hardware=dict(decode_aw_dataflow="auto", weight_buffer_kb=256)))
    assert {x.dataflow for x in r.decode_first_layer if x.kind == "AW"} == {"osv"}


def test_batched_ops_scale():
    m, hw, q = get_model("opt-6.7b"), HardwareConfig(), QuantConfig()
    one = {o.name: o for o in decode_layer_ops(m, q, hw, 2048)}
    four = {o.name: o for o in decode_layer_ops(m, q, hw, 2048, batch=4)}
    assert four["fc1"].M == 4 and four["fc1"].w_bytes == one["fc1"].w_bytes
    # weights read once, activations x4
    act = lambda o: o.M * o.K * hw.act_bits / 8  # noqa: E731
    assert abs(four["fc1"].dram_read - act(four["fc1"]) - (one["fc1"].dram_read - act(one["fc1"]))) < 1e-6
    for n in ("qk", "av"):
        assert four[n].count == 4 * one[n].count
        assert abs(four[n].dram_read - 4 * one[n].dram_read) < 1e-6
    pre1 = prefill_layer_ops(m, q, hw, 512)
    pre2 = prefill_layer_ops(m, q, hw, 512, batch=2)
    assert sum(o.macs for o in pre2) == 2 * sum(o.macs for o in pre1)


def test_refetch_by_dataflow():
    m, q = get_model("opt-6.7b"), QuantConfig()
    hw = HardwareConfig(weight_buffer_kb=256)
    fc1 = [o for o in decode_layer_ops(m, q, hw, 2048, batch=64) if o.name == "fc1"][0]
    assert weight_refetch_bytes(fc1, hw, "ws") == 0
    assert weight_refetch_bytes(fc1, hw, "os") == fc1.w_bytes            # 2 row tiles of 32 tokens
    assert weight_refetch_bytes(fc1, hw, "osv") == 63 * fc1.w_bytes
    assert weight_refetch_bytes(fc1, HardwareConfig(), "osv") == 0        # no buffer limit = old model


def test_m5_beats_paper_dataflow_when_batched():
    kw = dict(workload=dict(batch=16), hardware=dict(weight_buffer_kb=256))
    paper = run(cfg(**kw))
    m5 = run(cfg(workload=dict(batch=16), hardware=dict(weight_buffer_kb=256, decode_aw_dataflow="auto")))
    assert m5.decode.latency_cycles < paper.decode.latency_cycles
    assert m5.decode.energy_j < paper.decode.energy_j
    assert {x.dataflow for x in m5.decode_first_layer if x.kind == "AW"} <= {"ws", "os"}
    e2 = run(cfg(workload=dict(batch=16), hardware=dict(weight_buffer_kb=256, decode_aw_dataflow="auto",
                                                         osv_attention_mapping="per_row_heads")))
    assert e2.decode.latency_cycles <= m5.decode.latency_cycles
