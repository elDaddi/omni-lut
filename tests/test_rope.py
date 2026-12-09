"""Post-RoPE key quantization (key_rope "post") and W4 init option, on a tiny
random Llama. No download."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pytest
import torch

pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM, OPTConfig, OPTForCausalLM  # noqa: E402

from omnilut.calib.collect import CalibConfig, collect_calibration  # noqa: E402
from omnilut.calib.keys import build_key_quantizers  # noqa: E402
from omnilut.patch_attention import KVHook, KVQuantConfig  # noqa: E402
from omnilut.quant.weights import WeightQuantConfig, quantize_weight  # noqa: E402
from omnilut.rope_tap import btc, from_btc, rope_tap  # noqa: E402


def tiny_llama(kv_heads=4):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=101, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=kv_heads, max_position_embeddings=128)
    return LlamaForCausalLM(cfg).eval()


def ids(T=48, n=1, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 101, (n, T), generator=g)


@torch.no_grad()
def test_btc_roundtrip_and_identity_tap():
    x = torch.randn(2, 4, 5, 8)
    assert torch.equal(from_btc(btc(x), 4), x)
    m, x = tiny_llama(), ids()
    ref = m(x).logits
    seen = []
    names = [n for n, mod in m.named_modules() if n.endswith("self_attn")]
    with rope_tap(m, names, lambda n, q, k: (seen.append(n), (q, k))[1]):
        out = m(x).logits
    assert torch.equal(out, ref) and sorted(set(seen)) == sorted(names)
    assert torch.equal(m(x).logits, ref)          # unpatched afterwards


@torch.no_grad()
def test_post_rope_hook_differs_from_pre():
    m, x = tiny_llama(), ids()
    ref = m(x).logits
    outs = {}
    for rope in ("pre", "post"):
        cfg = KVQuantConfig("uniform", 3, 16, key_rope=rope)
        with KVHook(m, cfg):
            outs[rope] = m(x).logits
    assert not torch.equal(outs["pre"], ref) and not torch.equal(outs["post"], ref)
    assert not torch.allclose(outs["pre"], outs["post"])
    assert torch.equal(m(x).logits, ref)
    assert KVQuantConfig("omni", 4, 4, key_rope="post").label().endswith("-kpostrope")


def test_post_rope_needs_rope_model():
    m = OPTForCausalLM(OPTConfig(vocab_size=101, hidden_size=32, num_hidden_layers=1, ffn_dim=64,
                                 num_attention_heads=2, word_embed_proj_dim=32)).eval()
    with pytest.raises(ValueError, match="RoPE"):
        with KVHook(m, KVQuantConfig("uniform", 4, 16, key_rope="post")):
            pass


@pytest.mark.parametrize("kv_heads", [4, 2])
@torch.no_grad()
def test_post_rope_calibration_and_omni(kv_heads):
    m = tiny_llama(kv_heads)
    corpus = ids(T=400, seed=3)
    stats = {}
    for rope in ("pre", "post"):
        c = CalibConfig(nsamples=2, seqlen=64, tokens_per_sample=16, key_rope=rope)
        stats[rope] = collect_calibration(m, None, c, device="cpu", ids=corpus)
    C = 16 * kv_heads
    for rope in stats:
        k = next(iter(stats[rope].keys.values()))
        assert k.shape == (32, C)
        if rope == "post" or kv_heads == 4:      # pre-RoPE GQA q_energy has the query width
            assert next(iter(stats[rope].q_energy.values())).shape == (C,)
    name = next(iter(stats["pre"].keys))
    # Position 0 has no rotation: its key row is the same pre and post RoPE.
    assert torch.allclose(stats["pre"].keys[name][0].float(), stats["post"].keys[name][0].float(), atol=1e-3)
    assert not torch.allclose(stats["pre"].keys[name][1:].float(), stats["post"].keys[name][1:].float())
    assert CalibConfig(key_rope="post").tag().endswith("_postrope")
    cfg = KVQuantConfig("omni", 4, 4, k_quant="bcq", as_bit_frac=0.25, v_group_size=16, key_rope="post")
    kqs = build_key_quantizers(stats["post"], cfg)
    x = ids()
    ref = m(x).logits
    with KVHook(m, cfg, kqs):
        out = m(x).logits
    assert torch.isfinite(out).all() and not torch.equal(out, ref)


def test_weight_init_option():
    torch.manual_seed(0)
    w = torch.randn(8, 64)
    a = quantize_weight(w, WeightQuantConfig(4, "bcq", 32))
    b = quantize_weight(w, WeightQuantConfig(4, "bcq", 32, w_bcq_init="uniform"))
    assert a.shape == b.shape and not torch.equal(a, b)
    assert WeightQuantConfig(4, "bcq", 64).label() == "W4-bcq-g64"
    assert WeightQuantConfig(4, "bcq", 64, 50, "uniform").label() == "W4-bcq-g64-inituniform-r50"
