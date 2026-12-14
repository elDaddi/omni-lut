"""Hook tests on a tiny randomly initialised OPT (no download needed)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pytest

transformers = pytest.importorskip("transformers")
from omnilut.patch_attention import KVHook, KVQuantConfig  # noqa: E402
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


def test_identity_is_exact(tiny_opt, ids):
    base, _ = perplexity(tiny_opt, ids, seqlen=128)
    with KVHook(tiny_opt, KVQuantConfig("identity")) as h:
        ident, _ = perplexity(tiny_opt, ids, seqlen=128)
    assert h.n_blocks == 2
    assert ident == base


def test_hooks_removed(tiny_opt, ids):
    base, _ = perplexity(tiny_opt, ids, seqlen=128)
    with KVHook(tiny_opt, KVQuantConfig("uniform", 2, 2)):
        q, _ = perplexity(tiny_opt, ids, seqlen=128)
    after, _ = perplexity(tiny_opt, ids, seqlen=128)
    assert after == base
    assert q != base


def test_hook_changes_kv(tiny_opt, ids):
    """The hooked k_proj output equals fake-quant of the unhooked output."""
    from omnilut.quant.uniform import fake_quant_asym
    attn = tiny_opt.model.decoder.layers[0].self_attn
    seen = {}
    h0 = attn.k_proj.register_forward_hook(lambda m, i, o: seen.__setitem__("raw", o.clone()))
    with torch.no_grad():
        tiny_opt(ids[:, :128])
    h0.remove()
    with KVHook(tiny_opt, KVQuantConfig("uniform", 3, 3)):
        h1 = attn.k_proj.register_forward_hook(lambda m, i, o: seen.__setitem__("q", o.clone()))
        with torch.no_grad():
            tiny_opt(ids[:, :128])
        h1.remove()
    assert torch.equal(seen["q"], fake_quant_asym(seen["raw"], 3, dim=1))
