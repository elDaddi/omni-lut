"""Swapped K/V split (per-token keys, per-channel value blocks) and Hadamard rotation."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import pytest
import torch

from omnilut.patch_attention import KVHook, KVQuantConfig, _key_quantizer, _value_quantizer  # noqa: E402
from omnilut.quant.rotation import hadamard, rotated, rotation_matrix  # noqa: E402


@pytest.mark.parametrize("n", [1, 2, 64, 128])
def test_hadamard_orthonormal(n):
    h = hadamard(n, dtype=torch.float64)
    assert torch.allclose(h @ h.T, torch.eye(n, dtype=torch.float64))
    r = rotation_matrix("rand_hadamard", n, seed=3, dtype=torch.float64)
    assert torch.allclose(r @ r.T, torch.eye(n, dtype=torch.float64))


def test_hadamard_rejects_non_pow2():
    with pytest.raises(ValueError):
        hadamard(96)


def test_rotation_preserves_attention_scores():
    torch.manual_seed(0)
    B, T, H, D = 1, 10, 4, 16
    q, k = torch.randn(B, T, H * D), torch.randn(B, T, H * D)
    r = rotation_matrix("rand_hadamard", D, dtype=torch.float32)
    rot = lambda x: (x.reshape(B, T, H, D) @ r)
    s0 = torch.einsum("bthd,bshd->bhts", q.reshape(B, T, H, D), k.reshape(B, T, H, D))
    s1 = torch.einsum("bthd,bshd->bhts", rot(q), rot(k))
    assert torch.allclose(s0, s1, atol=1e-4)


@pytest.mark.parametrize("kind", ["hadamard", "rand_hadamard"])
def test_rotated_identity_is_exact(kind):
    x = torch.randn(2, 7, 64)
    y = rotated(lambda z: z, kind, head_dim=16)(x)
    assert torch.allclose(x, y, atol=1e-5)


def _cfg(**kw):
    d = dict(mode="omni", k_bits=3, v_bits=3, head_dim=16)
    d.update(kw)
    return KVQuantConfig(**d)


def test_bcuq_tok_one_grid_per_token_and_head():
    torch.manual_seed(0)
    x = torch.randn(1, 20, 64)
    y = _key_quantizer(_cfg(k_quant="bcuq_tok"))(x)
    g = y.reshape(1, 20, 4, 16)
    for t in range(20):
        for h in range(4):
            assert g[0, t, h].unique().numel() <= 8
    # min and max of each group are reproduced exactly
    xg = x.reshape(1, 20, 4, 16)
    assert torch.allclose(g.amax(-1), xg.amax(-1), atol=1e-5)
    assert torch.allclose(g.amin(-1), xg.amin(-1), atol=1e-5)


@pytest.mark.parametrize("T,tail", [(64, True), (70, True), (70, False), (10, True)])
def test_bcuq_chan_blocks_and_fp_tail(T, tail):
    torch.manual_seed(1)
    x = torch.randn(1, T, 32)
    y = _value_quantizer(_cfg(v_quant="bcuq_chan", v_group_size=32, v_tail_fp=tail))(x)
    n = T - T % 32 if tail else T
    assert torch.equal(y[:, n:], x[:, n:])          # FP16 tail untouched
    for b0 in range(0, n, 32):
        blk = y[0, b0:min(b0 + 32, n)]
        for c in range(32):
            assert blk[:, c].unique().numel() <= 8  # one grid per channel and block
    if n:
        assert not torch.equal(y[:, :n], x[:, :n])


def test_rotation_helps_per_token_keys_with_outlier_channel():
    torch.manual_seed(2)
    x = torch.randn(1, 256, 64)
    x[..., 5] += 30.0                               # fixed outlier channel, like OPT keys
    base = _key_quantizer(_cfg(k_quant="bcuq_tok"))
    rot = rotated(base, "rand_hadamard", 16)
    e0 = (base(x) - x).pow(2).mean()
    e1 = (rot(x) - x).pow(2).mean()
    assert e1 < 0.5 * e0


def test_labels():
    assert _cfg(k_quant="bcuq_tok", v_quant="bcuq_chan", v_group_size=128,
                k_rotate="hadamard", as_bit_frac=0.25).label() == "K3V3-kbcuq_tokghead-rotK-vbcuq_chanb128"
    assert _cfg(k_quant="bcuq_tok", k_group_size=32, v_quant="bcuq_chan", v_group_size=32,
                v_tail_fp=False, k_rotate="rand_hadamard", v_rotate="hadamard").label() == \
        "K3V3-kbcuq_tokg32-rrotK-vbcuq_chanb32-notail-rotV"


def test_rotate_with_calibrated_keys_rejected():
    with pytest.raises(ValueError):
        _cfg(k_quant="bcq", k_rotate="hadamard")


transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tiny_opt():
    from transformers import OPTConfig, OPTForCausalLM
    torch.manual_seed(0)
    cfg = OPTConfig(vocab_size=512, hidden_size=64, num_hidden_layers=2,
                    ffn_dim=128, num_attention_heads=4, max_position_embeddings=256,
                    word_embed_proj_dim=64)
    return OPTForCausalLM(cfg).eval()


def test_hook_end_to_end(tiny_opt):
    from omnilut.eval.perplexity import perplexity
    torch.manual_seed(1)
    ids = torch.randint(0, 512, (1, 2 * 128))
    base, _ = perplexity(tiny_opt, ids, seqlen=128)
    # Rotation alone (identity quantizer is not available, so use 16 bits) ~ FP.
    cfg16 = KVQuantConfig(mode="omni", k_bits=16, v_bits=16, k_quant="bcuq_tok",
                          v_quant="bcuq_chan", v_group_size=32,
                          k_rotate="rand_hadamard", v_rotate="hadamard")
    with KVHook(tiny_opt, cfg16) as h:
        p16, _ = perplexity(tiny_opt, ids, seqlen=128)
    assert cfg16.head_dim == 16 and h.n_blocks == 2
    assert abs(p16 - base) / base < 1e-3
    for kr in ("none", "rand_hadamard"):
        cfg = KVQuantConfig(mode="omni", k_bits=2, v_bits=2, k_quant="bcuq_tok",
                            v_quant="bcuq_chan", v_group_size=32, k_rotate=kr)
        with KVHook(tiny_opt, cfg):
            p, _ = perplexity(tiny_opt, ids, seqlen=128)
        assert math.isfinite(p) and p != base
