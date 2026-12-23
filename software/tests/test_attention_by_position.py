"""attention_by_position.py: band and distance shares against the model's own attention weights."""
import importlib.util
import os

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts", "attention_by_position.py")
spec = importlib.util.spec_from_file_location("attention_by_position", PATH)
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
T, Q0 = 700, 600


def tiny(family, impl="eager"):
    torch.manual_seed(0)
    if family == "opt":
        cfg = transformers.OPTConfig(vocab_size=100, hidden_size=64, word_embed_proj_dim=64,
                                     num_hidden_layers=2, num_attention_heads=4, ffn_dim=64,
                                     max_position_embeddings=T)
        cls = transformers.OPTForCausalLM
    else:
        cfg = transformers.LlamaConfig(vocab_size=100, hidden_size=64, intermediate_size=64,
                                       num_hidden_layers=2, num_attention_heads=4,
                                       num_key_value_heads=4 if family == "llama" else 2,
                                       max_position_embeddings=T)
        cls = transformers.LlamaForCausalLM
    cfg._attn_implementation = impl
    m = cls(cfg).eval()
    for n, p in m.named_parameters():       # peaked attention, so the bands differ
        if "q_proj.weight" in n or "k_proj.weight" in n:
            p.data.mul_(8)
    return m


@pytest.mark.parametrize("family", ["opt", "llama", "llama_gqa"])
def test_matches_model_attention(family):
    m = tiny(family)
    meter = A.Meter(m, T, Q0, head_chunk=3)
    ids = torch.randint(5, 100, (1, T))
    with torch.no_grad():
        out = m(ids, output_attentions=True, use_cache=False)
    meter.close()
    assert meter.max_err < 1e-4
    for li, row in enumerate(meter.rows):
        P = out.attentions[li][0, :, Q0:].double()                  # (H, Q, T)
        band, age, n = torch.zeros(4, len(A.BANDS)).double(), torch.zeros(T).double(), torch.zeros(T)
        for i, t in enumerate(range(Q0, T)):
            for s in range(t + 1):
                a = t - s
                b = 0 if s == 0 else 1 if a == 0 else 2 if a <= 16 else 3 if a <= 64 else \
                    4 if a <= 512 else 5
                band[:, b] += P[:, i, s] / (T - Q0)
                if s:
                    age[a] += P[:, i, s].mean()
                    n[a] += 1
        assert torch.allclose(row["band"], band, atol=1e-5)
        assert torch.allclose(row["band"].sum(1), torch.ones(4).double(), atol=1e-5)
        assert torch.allclose(row["age"], age / n.clamp_min(1), atol=1e-6)


def test_self_check_sees_a_wrong_output():
    m = tiny("opt", "sdpa")
    meter = A.Meter(m, T, Q0)
    m.model.decoder.layers[1].self_attn.register_forward_hook(lambda *_: None)
    m.model.decoder.layers[1].self_attn.out_proj.register_forward_hook(
        lambda _m, _i, o: o * 1.05 if o.shape[1] == T else o)
    with torch.no_grad():
        m(torch.randint(5, 100, (1, T)), use_cache=False)
    meter.close()
    assert meter.max_err > 0.03
