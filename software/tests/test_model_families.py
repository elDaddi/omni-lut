"""E1 / E2 on models with grouped K/V heads (Llama 3, Mistral, Qwen3) and on long
contexts: tiny random models, no download."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pytest
import torch

pytest.importorskip("transformers")
from transformers import (LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM,  # noqa: E402
                          Qwen3Config, Qwen3ForCausalLM)

from omnilut import elastic  # noqa: E402
from omnilut.calib.collect import CalibConfig, collect_calibration  # noqa: E402
from omnilut.calib.keys import build_key_quantizers  # noqa: E402
from omnilut.eval import perplexity as pp  # noqa: E402
from omnilut.patch_attention import KVHook, KVQuantConfig  # noqa: E402
from omnilut.quant.key_channel import ChannelBCQuant  # noqa: E402

FAMILIES = {"llama": (LlamaConfig, LlamaForCausalLM), "mistral": (MistralConfig, MistralForCausalLM),
            "qwen3": (Qwen3Config, Qwen3ForCausalLM)}
D = 16
TAU = 0.02      # random tiny models have flat scores
TIERS = dict(e1=True, e1_sink_tokens=1, e1_sink_planes=8, e1_recent=[[8, 4]])


def make(family, kv_heads=2, layers=1, **kw):
    # One layer where outputs are compared across numerics: the smallest and largest value of
    # a token lie exactly on a native level, so rounding noise of 1e-7 from an earlier layer
    # can flip the sign of their extension planes.
    torch.manual_seed(0)
    conf, cls = FAMILIES[family]
    if family == "mistral":
        kw.setdefault("sliding_window", None)
    c = conf(vocab_size=101, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
             num_attention_heads=4, num_key_value_heads=kv_heads, head_dim=D,
             max_position_embeddings=256, **kw)
    return cls(c).eval()


def ids(T=48, seed=1):
    return torch.randint(0, 101, (1, T), generator=torch.Generator().manual_seed(seed))


@pytest.fixture(scope="module", params=list(FAMILIES))
def grouped(request):
    m = make(request.param)
    stats = collect_calibration(m, None, CalibConfig(nsamples=2, seqlen=64, tokens_per_sample=32,
                                                     key_rope="post"),
                                device="cpu", ids=ids(400, 3))
    return request.param, m, stats


def config(**kw):
    kw = {**dict(k_quant="bcuq", v_quant="bcuq", as_bit_frac=0.25, v_group_size=D, key_rope="post"), **kw}
    return KVQuantConfig("omni", 3, 3, **kw)


def quantizers(stats, cfg, extra=5):
    kqs = build_key_quantizers(stats, cfg, verbose=False)
    for n, q in kqs.items():
        q.ext = elastic.key_extension(q, stats.keys[n], extra)
    return kqs


@torch.no_grad()
def logits(m, cfg, kqs, x, block=None):
    with KVHook(m, cfg, kqs) as h:
        if block:
            h._stack.query_block = block
        out = m(x).logits
    return out, getattr(h, "e3", None)


@pytest.mark.parametrize("k_quant", ["bcq", "bcuq"])
def test_native_planes_match_the_post_rope_hook(grouped, k_quant):
    """No tiers, nothing skipped: the plain KV3 hook, which leaves attention to the model."""
    _, m, stats = grouped
    base = config(k_quant=k_quant)
    kqs = quantizers(stats, base)
    ref, _ = logits(m, base, kqs, ids())
    assert not torch.allclose(ref, m(ids()).logits, atol=1e-3)
    for kw in (dict(e1=True), dict(e3_tau=1e9)):
        got, _ = logits(m, config(k_quant=k_quant, **kw), kqs, ids())
        assert torch.allclose(got, ref, atol=1e-4), kw


@pytest.mark.parametrize("kw", [TIERS, dict(e3_tau=TAU), dict(TIERS, e3_tau=TAU)])
def test_grouped_equals_repeated_heads(kw):
    """A grouped model is a full-head model whose K/V heads are copies: same output, same
    skipped rows and planes."""
    m, full = make("llama"), make("llama", kv_heads=4)
    sd = m.state_dict()
    for n in list(sd):
        if "k_proj" in n or "v_proj" in n:
            sd[n] = sd[n].view(2, D, -1).repeat_interleave(2, 0).reshape(4 * D, -1)
    full.load_state_dict(sd)
    stats = collect_calibration(m, None, CalibConfig(nsamples=2, seqlen=64, tokens_per_sample=32,
                                                     key_rope="post"), device="cpu", ids=ids(400, 3))
    cfg = config(**kw)
    kqs = quantizers(stats, cfg)

    def rep(x):
        return x.view(2, D, *x.shape[1:]).repeat_interleave(2, 0).reshape(4 * D, *x.shape[1:])
    kqs4 = {}
    for n, q in kqs.items():
        kqs4[n] = ChannelBCQuant(rep(q.zp), rep(q.alpha), rep(q.bits), q.encoder, q.method)
        kqs4[n].ext = rep(q.ext)
    a, ea = logits(m, cfg, kqs, ids())
    b, eb = logits(full, cfg, kqs4, ids())
    assert torch.allclose(a, b, atol=1e-4)
    assert ea == eb
    if "e3_tau" in kw:
        assert ea["e3_v_rows_skipped"] > 0


@pytest.mark.parametrize("kw", [TIERS, dict(e3_tau=TAU), dict(TIERS, e3_tau=TAU),
                                dict(TIERS, e3_tau=TAU, e3_mass_cap=5.0)])
def test_query_blocks_do_not_change_the_result(grouped, kw):
    _, m, stats = grouped
    cfg = config(**kw)
    kqs = quantizers(stats, cfg)
    ref, e = logits(m, cfg, kqs, ids())
    assert "e3_tau" not in kw or e["e3_v_rows_skipped"] > 0
    for block in (1, 7, 20):
        got, eg = logits(m, cfg, kqs, ids(), block)
        assert torch.allclose(got, ref, atol=1e-4) and eg == e, block


@pytest.mark.parametrize("tiers", [{}, TIERS])
def test_final_rule_on_grouped_heads(grouped, tiers):
    """E2 simple version: no skipping at a huge tau, at least the bound rule's share at the
    same tau, every key plane read, and the same result for any query block."""
    _, m, stats = grouped
    kqs = quantizers(stats, config(**tiers))
    plain, _ = logits(m, config(**dict(tiers, e3_tau=1e9)), kqs, ids())
    got, e = logits(m, config(**dict(tiers, e3_tau=1e9, e3_rule="final")), kqs, ids())
    assert torch.allclose(got, plain, atol=1e-4) and e["e3_v_rows_skipped"] == 0
    _, bound = logits(m, config(**dict(tiers, e3_tau=TAU)), kqs, ids())
    cfg = config(**dict(tiers, e3_tau=TAU, e3_rule="final"))
    ref, e = logits(m, cfg, kqs, ids())
    assert e["e3_v_rows_skipped"] >= bound["e3_v_rows_skipped"] > 0
    assert e["e3_avg_k_planes"] == e["e3_full_k_planes"]
    got, eg = logits(m, cfg, kqs, ids(), 7)
    assert torch.allclose(got, ref, atol=1e-4) and eg["e3_v_rows_skipped"] == e["e3_v_rows_skipped"]


def test_tier_rows_and_average():
    cfg = config(**TIERS)
    full = elastic.tier_matrix(cfg, 30)
    assert torch.equal(elastic.tier_matrix(cfg, 30, rows=(10, 20)), full[10:20, :20])
    ref = elastic.avg_planes(cfg, 30)
    old, elastic.QUERY_BLOCK = elastic.QUERY_BLOCK, 7
    try:
        assert elastic.avg_planes(cfg, 30) == ref
    finally:
        elastic.QUERY_BLOCK = old


def test_sliding_window_is_refused():
    m = make("mistral", sliding_window=32)
    stats = collect_calibration(m, None, CalibConfig(nsamples=1, seqlen=64, tokens_per_sample=32,
                                                     key_rope="post"), device="cpu", ids=ids(400, 3))
    cfg = config(e3_tau=TAU)
    kqs = quantizers(stats, cfg)
    logits(m, cfg, kqs, ids(32))
    with pytest.raises(ValueError, match="sliding"):
        logits(m, cfg, kqs, ids(33))


def test_long_chunk_nll_in_parts(grouped, monkeypatch):
    _, m, _ = grouped
    x = ids(65)
    ref = pp.chunk_nll(m, x)
    for block in (8, 32, 64):
        monkeypatch.setattr(pp, "LOGIT_BLOCK", block)
        assert abs(pp.chunk_nll(m, x) - ref) < 1e-5
