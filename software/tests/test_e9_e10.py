"""E9 (dense-and-sparse KV outlier slots) and E10 (constrained-mantissa
scales): extension studies, all off by default."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from omnilut.patch_attention import KVHook, KVQuantConfig
from omnilut.quant.bcuq import fake_quant_bcuq
from omnilut.quant.key_channel import calibrate_key_quantizer
from omnilut.quant.outliers import (constrain_alpha, e9_bits_per_elem, fake_quant_bcuq_ext,
                                    key_calib_outliers, round_mantissa, with_key_outliers)


def _vals(seed=0, shape=(2, 50, 128)):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(*shape, generator=g)
    x[..., 5] += 12.0                      # a fixed outlier channel
    return x


def test_round_mantissa():
    x = torch.tensor([1.0, 1.0625, 1.1, 1.9, 3.0, 0.3, 5e-3])
    assert torch.equal(round_mantissa(x, None), x)
    p2 = round_mantissa(x, 0)
    assert torch.all(torch.log2(p2) == torch.round(torch.log2(p2)))
    y = round_mantissa(x, 3)
    m, _ = torch.frexp(y)
    assert torch.all((m * 16) == torch.round(m * 16))
    assert ((y - x).abs() / x).max() <= 1 / 16 + 1e-6
    assert torch.equal(round_mantissa(y, 3), y)


def test_ext_equals_bcuq_without_options():
    x = _vals()
    for b in (3, 4):
        a = fake_quant_bcuq(x, b, dim=-1, group_size=64)
        e = fake_quant_bcuq_ext(x, b, 64)
        assert torch.allclose(a, e, atol=1e-5)


@pytest.mark.parametrize("slots", [1, 2])
def test_value_slots_exact_and_better(slots):
    x = _vals()
    base = fake_quant_bcuq_ext(x, 3, 64)
    y = fake_quant_bcuq_ext(x, 3, 64, slots=slots)
    exact = (y == x).reshape(2, 50, 2, 64).sum(-1)
    assert (exact >= slots).all()
    assert (y[..., 5] == x[..., 5]).all()            # the outlier is a slot
    assert (y - x).pow(2).mean() < 0.2 * (base - x).pow(2).mean()


def test_value_slot_picks_best_end():
    x = torch.tensor([[[-10.0, 0.0, 0.1, 0.2, 0.3, 5.0, 0.4, 0.5]]])
    y = fake_quant_bcuq_ext(x, 2, None, slots=1)
    # removing -10 shrinks the range more than removing 5: dense range is [0, 5]
    assert y[0, 0, 0] == -10.0 and y[0, 0, 1:].min() >= 0 and y[0, 0, 1:].max() <= 5.0


def test_value_mantissa():
    x = _vals()
    y0 = fake_quant_bcuq_ext(x, 4, 64)
    y3 = fake_quant_bcuq_ext(x, 4, 64, mant=3)
    y0m = fake_quant_bcuq_ext(x, 4, 64, mant=0)
    e = lambda y: (y - x).pow(2).mean().item()      # noqa: E731
    assert e(y0) <= e(y3) * 1.05 + 1e-9 and e(y3) < e(y0m)


def _keys(n=3000, c=128, seed=0):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(n, c, generator=g) * (torch.rand(c, generator=g) * 2 + 0.2)
    spikes = torch.rand(n, c, generator=g) < 0.01
    return k + spikes * 8.0 * torch.randn(n, c, generator=g).sign()


def test_key_calib_outliers():
    k = _keys()
    k_fit, w, m = key_calib_outliers(k, 1, 64)
    assert m.reshape(-1, 2, 64).sum(-1).eq(1).all()
    assert (w == (~m).float()).all()
    assert (k_fit.amax(0) <= k.amax(0)).all()
    assert (k_fit.amax(0) - k_fit.amin(0)).mean() < (k.amax(0) - k.amin(0)).mean()


@pytest.mark.parametrize("method", ["bcq", "bcuq"])
def test_key_slots_reduce_error(method):
    k, x = _keys(), _keys(seed=1)[None, :500]
    q0 = calibrate_key_quantizer(k, 3, method)
    k_fit, w, _ = key_calib_outliers(k, 1, 64)
    q1 = calibrate_key_quantizer(k_fit, 3, method, fit_w=w if method == "bcq" else None)
    f = with_key_outliers(q1, 1, 64)
    y = f(x)
    exact = (y == x).reshape(1, 500, 2, 64).sum(-1)
    assert (exact >= 1).all()
    assert (y - x).pow(2).mean() < (q0(x[0]) - x[0]).pow(2).mean()


@pytest.mark.parametrize("method", ["bcq", "bcuq"])
def test_key_mantissa(method):
    k = _keys()
    q = calibrate_key_quantizer(k, 3, method)
    qm = calibrate_key_quantizer(k, 3, method, alpha_mant=2)
    assert torch.equal(round_mantissa(qm.alpha, 2), qm.alpha)
    plain = constrain_alpha(k, q.zp, q.alpha, 2, refit=False)
    x = _keys(seed=1)
    e = lambda qq: (qq(x) - x).pow(2).mean().item()      # noqa: E731
    if method == "bcq":   # refit at least as good as plain rounding
        from omnilut.quant.key_channel import ChannelBCQuant
        qp = ChannelBCQuant(q.zp, plain, q.bits, q.encoder, method)
        assert e(qm) <= e(qp) * 1.02
    assert e(qm) < e(q) * 1.3


def test_bits_and_labels():
    assert abs(e9_bits_per_elem(1, 64) - 22 / 64) < 1e-9
    assert abs(e9_bits_per_elem(1, 128) - 23 / 128) < 1e-9
    c = KVQuantConfig(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", v_quant="bcuq",
                      v_group_size=64, e9_v_slots=1, e9_k_slots=2, k_scale_mant=3,
                      v_scale_mant=3)
    assert c.label().endswith("-e9k2-e9v1-km3-vm3")
    plain = KVQuantConfig(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", v_quant="bcuq")
    assert "e9" not in plain.label() and "-km" not in plain.label()


def test_validation():
    with pytest.raises(ValueError):
        KVQuantConfig(mode="omni", k_quant="bcuq_tok", e9_k_slots=1)
    with pytest.raises(ValueError):
        KVQuantConfig(mode="omni", v_quant="uniform", e9_v_slots=1)
    with pytest.raises(ValueError):
        KVQuantConfig(mode="omni", k_bits=3, v_bits=3, e9_v_slots=1, e1=True)
    with pytest.raises(ValueError):
        KVQuantConfig(mode="omni", k_quant="bcq", e9_k_slots=1, k_drop_zp=True)


# ------------------------------------------------------------- end to end

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tiny():
    from transformers import OPTConfig, OPTForCausalLM
    from omnilut.calib.collect import CalibConfig, collect_calibration
    torch.manual_seed(0)
    cfg = OPTConfig(vocab_size=512, hidden_size=128, num_hidden_layers=2, ffn_dim=128,
                    num_attention_heads=2, max_position_embeddings=256,
                    word_embed_proj_dim=128)
    m = OPTForCausalLM(cfg).eval()
    torch.manual_seed(2)
    stats = collect_calibration(m, None, CalibConfig(nsamples=4, seqlen=128,
                                tokens_per_sample=64), ids=torch.randint(0, 512, (1, 2000)))
    torch.manual_seed(1)
    return m, stats, torch.randint(0, 512, (1, 4 * 128))


def _ppl(m, stats, ids, **kw):
    from omnilut.eval.perplexity import perplexity
    from omnilut.calib.keys import build_key_quantizers
    cfg = KVQuantConfig(mode="omni", k_quant=kw.pop("k_quant", "bcq"), v_quant="bcuq",
                        v_group_size=64, **kw)
    kqs = build_key_quantizers(stats, cfg, verbose=False, fit_cache={})
    with KVHook(m, cfg, kqs):
        return perplexity(m, ids, seqlen=128)[0]


def test_hook_runs_and_defaults_unchanged(tiny):
    m, stats, ids = tiny
    base = _ppl(m, stats, ids, k_bits=3, v_bits=3)
    for kw in (dict(e9_v_slots=1), dict(e9_v_slots=1, e9_k_slots=1),
               dict(k_scale_mant=3, v_scale_mant=3), dict(e9_k_slots=2, k_quant="bcuq")):
        p = _ppl(m, stats, ids, k_bits=3, v_bits=3, **kw)
        assert p == p and p < base * 1.5, (kw, p, base)
    assert _ppl(m, stats, ids, k_bits=3, v_bits=3) == base
