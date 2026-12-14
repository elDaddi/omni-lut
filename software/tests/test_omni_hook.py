"""End-to-end Omni-LUT hook tests on a tiny random OPT (no download)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import pytest
import torch

transformers = pytest.importorskip("transformers")
from omnilut.patch_attention import KVHook, KVQuantConfig  # noqa: E402
from omnilut.calib.collect import CalibConfig, collect_calibration  # noqa: E402
from omnilut.calib.keys import (build_key_quantizers, load_key_quantizers,  # noqa: E402
                                save_key_quantizers)
from omnilut.eval.perplexity import perplexity  # noqa: E402


@pytest.fixture(scope="module")
def tiny_opt():
    from transformers import OPTConfig, OPTForCausalLM
    torch.manual_seed(0)
    cfg = OPTConfig(vocab_size=512, hidden_size=64, num_hidden_layers=2,
                    ffn_dim=128, num_attention_heads=4, max_position_embeddings=256,
                    word_embed_proj_dim=64)
    return OPTForCausalLM(cfg).eval()


@pytest.fixture(scope="module")
def ids():
    torch.manual_seed(1)
    return torch.randint(0, 512, (1, 4 * 128))


@pytest.fixture(scope="module")
def stats(tiny_opt):
    torch.manual_seed(2)
    cal = torch.randint(0, 512, (1, 2000))
    return collect_calibration(tiny_opt, None, CalibConfig(nsamples=4, seqlen=128,
                               tokens_per_sample=64), ids=cal)


def test_bcuq_values_match_uniform_ppl(tiny_opt, ids):
    """A2 check: K uniform + V BC-UQ (and K BC-UQ dyn) == A1 uniform, exactly."""
    for b in (2, 3, 4):
        with KVHook(tiny_opt, KVQuantConfig("uniform", b, b)):
            u, _ = perplexity(tiny_opt, ids, seqlen=128)
        for kq in ("uniform", "bcuq_dyn"):
            with KVHook(tiny_opt, KVQuantConfig("omni", b, b, k_quant=kq, v_quant="bcuq")):
                o, _ = perplexity(tiny_opt, ids, seqlen=128)
            assert u == o, (b, kq, u, o)


def test_calibration_stats(stats):
    assert len(stats.keys) == 2
    for name, k in stats.keys.items():
        assert k.shape == (4 * 64, 64)
        assert stats.q_energy[name].shape == (64,)
        assert (stats.q_energy[name] > 0).all()


@pytest.mark.parametrize("k_quant", ["bcuq", "bcq"])
@pytest.mark.parametrize("enc", ["greedy", "optimal"])
def test_calibrated_keys_run(tiny_opt, ids, stats, k_quant, enc):
    base, _ = perplexity(tiny_opt, ids, seqlen=128)
    cfg = KVQuantConfig("omni", 3, 3, k_quant=k_quant, v_quant="bcuq", k_encoder=enc,
                        as_bit_frac=0.25)
    kqs = build_key_quantizers(stats, cfg, verbose=False)
    assert all(abs(q.avg_bits() - 3.25) < 1e-6 for q in kqs.values())
    with KVHook(tiny_opt, cfg, kqs) as h:
        q, _ = perplexity(tiny_opt, ids, seqlen=128)
    assert h.n_blocks == 2
    assert math.isfinite(q) and q != base
    after, _ = perplexity(tiny_opt, ids, seqlen=128)
    assert after == base


def test_missing_key_quantizers_raises(tiny_opt):
    with pytest.raises(ValueError):
        with KVHook(tiny_opt, KVQuantConfig("omni", 3, 3, k_quant="bcq")):
            pass


def test_save_load(tmp_path, stats):
    cfg = KVQuantConfig("omni", 2, 2, k_quant="bcq")
    kqs = build_key_quantizers(stats, cfg, verbose=False)
    p = tmp_path / "k.pt"
    save_key_quantizers(kqs, str(p))
    back = load_key_quantizers(str(p))
    x = torch.randn(1, 10, 64)
    for n in kqs:
        assert torch.equal(kqs[n](x), back[n](x))


def test_labels():
    assert KVQuantConfig("uniform", 3, 3).label() == "K3V3"
    c = KVQuantConfig("omni", 3, 3, k_quant="bcq", as_bit_frac=0.25, v_group_size=64)
    assert c.label() == "K3V3-kbcq-greedy-zpmid-as25-vbcuqg64"


def test_fp_first_tokens(tiny_opt, ids):
    """First n positions of K and V pass through exactly; the rest is quantized
    without them in the statistics."""
    from omnilut.quant.uniform import fake_quant_asym
    attn = tiny_opt.model.decoder.layers[0].self_attn
    seen = {}
    h0 = attn.k_proj.register_forward_hook(lambda m, i, o: seen.__setitem__("raw", o.clone()))
    with torch.no_grad():
        tiny_opt(ids[:, :128])
    h0.remove()
    cfg = KVQuantConfig("uniform", 3, 3, fp_first_tokens=1)
    assert cfg.label() == "K3V3-fp1"
    with KVHook(tiny_opt, cfg):
        h1 = attn.k_proj.register_forward_hook(lambda m, i, o: seen.__setitem__("q", o.clone()))
        with torch.no_grad():
            tiny_opt(ids[:, :128])
        h1.remove()
    raw = seen["raw"]
    assert torch.equal(seen["q"][:, :1], raw[:, :1])
    assert torch.equal(seen["q"][:, 1:], fake_quant_asym(raw[:, 1:], 3, dim=1))


def test_v_quant_none_leaves_values_exact(tiny_opt, ids):
    """v_quant "none" (key-only studies such as the AS-Bit sweep) must not touch V."""
    base = perplexity(tiny_opt, ids, 128)[0]
    cfg = KVQuantConfig(mode="uniform", k_bits=16, v_bits=16)
    cfg.v_quant = "none"
    with KVHook(tiny_opt, cfg):
        same = perplexity(tiny_opt, ids, 128)[0]
    assert same == pytest.approx(base, rel=1e-4)
    assert KVQuantConfig(mode="omni", k_quant="bcq", k_bits=3, v_quant="none").label().endswith("-vnone")
