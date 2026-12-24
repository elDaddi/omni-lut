"""Error-compensated W4 fit (omnilut.quant.compensate) on tiny inputs."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import copy

import pytest
import torch

from omnilut.quant.compensate import _input_stages, _first_block_inputs, compensated_quantize, find_blocks
from omnilut.quant.weights import WeightQuantConfig, quantize_model_weights, quantize_weight


def _data(N=64, K=48, T=2000, seed=0):
    """Laplace weights and correlated inputs, as in a trained layer."""
    torch.manual_seed(seed)
    w = torch.distributions.Laplace(0.0, 0.02).sample((N, K))
    x = torch.randn(T, 12) @ torch.randn(12, K) + 0.3 * torch.randn(T, K)
    return w, x


def _out_err(w, q, x):
    return ((x @ (q - w).T).pow(2).sum() / (x @ w.T).pow(2).sum()).item()


@pytest.mark.parametrize("g", [None, 16])
@pytest.mark.parametrize("quant", ["bcq", "rtn"])
def test_lower_output_error_same_format(g, quant):
    w, x = _data()
    cfg = WeightQuantConfig(4, quant, g, w_scale_dir="in", w_fit="comp")
    q = compensated_quantize(w, x.T @ x, cfg, block=16)
    plain = quantize_weight(w, WeightQuantConfig(4, quant, g, w_scale_dir="in"))
    assert _out_err(w, q, x) < 0.5 * _out_err(w, plain, x)
    # Same layout as the plain fit: at most 16 values per input channel and block.
    for col in q.T.reshape(-1, g or 64):
        assert col.unique().numel() <= 16


def test_uncorrelated_inputs_give_the_plain_fit():
    """With H = identity there is nothing to compensate."""
    w, _ = _data()
    cfg = WeightQuantConfig(4, "rtn", None, w_scale_dir="in", w_fit="comp")
    q = compensated_quantize(w, torch.eye(48), cfg)
    plain = quantize_weight(w, WeightQuantConfig(4, "rtn", None, w_scale_dir="in"))
    assert torch.allclose(q, plain, atol=1e-6)


def test_block_size_only_groups_the_updates():
    w, x = _data()
    cfg = WeightQuantConfig(4, "rtn", None, w_scale_dir="in", w_fit="comp")
    a = compensated_quantize(w, x.T @ x, cfg, block=1)
    b = compensated_quantize(w, x.T @ x, cfg, block=48)
    assert abs(_out_err(w, a, x) / _out_err(w, b, x) - 1) < 1e-2


def test_unused_input_channel_and_bad_direction():
    w, x = _data()
    x[:, 5] = 0
    q = compensated_quantize(w, x.T @ x, WeightQuantConfig(4, "bcq", None, w_scale_dir="in"))
    assert torch.isfinite(q).all()
    with pytest.raises(ValueError):
        compensated_quantize(w, x.T @ x, WeightQuantConfig(4, "bcq", None))


@pytest.fixture(scope="module")
def tiny_opt():
    pytest.importorskip("transformers")
    from transformers import OPTConfig, OPTForCausalLM
    torch.manual_seed(0)
    return OPTForCausalLM(OPTConfig(
        vocab_size=512, hidden_size=64, num_hidden_layers=2, ffn_dim=128,
        num_attention_heads=4, max_position_embeddings=256, word_embed_proj_dim=64)).eval()


def test_whole_model(tiny_opt):
    m = copy.deepcopy(tiny_opt)
    windows = [torch.randint(0, 512, (1, 64)) for _ in range(6)]
    _, blocks = find_blocks(m)
    item = _first_block_inputs(m, blocks, windows[:1], "cpu")[0]
    stages = _input_stages(blocks[0], item, "cpu")
    assert sorted(stages[0]) == ["self_attn.k_proj", "self_attn.q_proj", "self_attn.v_proj"]
    assert stages[1:] == [["self_attn.out_proj"], ["fc1"], ["fc2"]]
    cfg = WeightQuantConfig(4, "bcq", None, w_scale_dir="in", w_fit="comp", w_nsamples=6)
    s = quantize_model_weights(m, cfg, verbose=False, windows=windows)
    assert s["n_layers"] == 12 and 0 < s["rel_out_mse"] < 0.1
    assert cfg.label() == "W4-bcq-gch-in-comp6"
    assert torch.equal(m.lm_head.weight, tiny_opt.lm_head.weight)
    with torch.no_grad():
        assert torch.isfinite(m(windows[0]).logits).all()
    with pytest.raises(ValueError):
        quantize_model_weights(copy.deepcopy(tiny_opt), cfg, verbose=False)


def test_llama_blocks():
    """Rotary embeddings reach the blocks as keyword arguments; gate and up
    projection share one input."""
    pytest.importorskip("transformers")
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(
        vocab_size=512, hidden_size=64, num_hidden_layers=2, intermediate_size=96,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256)).eval()
    windows = [torch.randint(0, 512, (1, 64)) for _ in range(6)]
    _, blocks = find_blocks(m)
    item = _first_block_inputs(m, blocks, windows[:1], "cpu")[0]
    stages = _input_stages(blocks[0], item, "cpu")
    assert [len(s) for s in stages] == [3, 1, 2, 1]
    cfg = WeightQuantConfig(4, "bcq", None, w_bcq_init="best", w_scale_dir="in", w_fit="comp")
    s = quantize_model_weights(m, cfg, verbose=False, windows=windows)
    assert s["n_layers"] == 14 and 0 < s["rel_out_mse"] < 0.1
