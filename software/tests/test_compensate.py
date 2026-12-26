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


@pytest.mark.parametrize("quant", ["bcq", "rtn"])
def test_refinement_never_raises_the_output_error(quant):
    w, x = _data()
    H = x.T @ x
    A = H + 0.01 * H.diagonal().mean() * torch.eye(48)
    errs = []
    for n in range(4):
        cfg = WeightQuantConfig(4, quant, None, w_scale_dir="in", w_fit="comp", w_refine=n)
        q = compensated_quantize(w, H, cfg, block=16)
        d = q - w
        errs.append(((d @ A) * d).sum().item())
        for col in q.T:
            assert col.unique().numel() <= 16      # still one scale set per input channel
    assert all(b <= a * (1 + 1e-5) for a, b in zip(errs, errs[1:]))
    if quant == "bcq":
        assert errs[-1] < 0.95 * errs[0]
    assert cfg.label().endswith("-comp128-ref3")


def test_stacked_layers_equal_separate_layers():
    """Layers that share an input are fitted together, each with its own scales."""
    w, x = _data()
    w2 = w.flip(0) * 1.7
    cfg = WeightQuantConfig(4, "bcq", None, w_scale_dir="in", w_fit="comp", w_refine=1)
    both = compensated_quantize(torch.cat([w, w2]), x.T @ x, cfg, G=64)
    for q, one in zip(both.split(64), (w, w2)):
        assert torch.allclose(q, compensated_quantize(one, x.T @ x, cfg), atol=1e-6)


def test_scale_tuning(tiny_opt):
    """The scales move towards the original model's outputs; codes and layout stay."""
    from omnilut.quant.scale_tune import kl_to_teacher
    torch.manual_seed(1)
    windows = [torch.randint(0, 512, (1, 64)) for _ in range(38)]
    kls, weights = [], []
    for tune in (0, 32):
        m = copy.deepcopy(tiny_opt)
        cfg = WeightQuantConfig(4, "bcq", None, w_scale_dir="in", w_fit="comp", w_nsamples=6,
                                w_tune=tune, w_tune_lr=0.005)
        s = quantize_model_weights(m, cfg, verbose=False, windows=windows[:6],
                                   tune_windows=windows[6:6 + tune] or None)
        x = torch.randint(0, 512, (4, 64), generator=torch.Generator().manual_seed(9))
        with torch.no_grad():
            kls.append(kl_to_teacher(m(x).logits, tiny_opt(x).logits).item())
        weights.append({n: p.detach() for n, p in m.named_parameters()})
        assert all(p.grad is None and p.requires_grad for p in m.parameters())
    assert s["tune_steps"] == 32 and s["tune_skipped"] == 0
    assert kls[1] < kls[0]                          # on text neither step has seen
    for n, a in weights[0].items():
        b = weights[1][n]
        if "layers" in n and n.endswith("weight") and a.dim() == 2:
            assert not torch.equal(a, b)
            for ca, cb in zip(a.T, b.T):            # equal weights stay equal: same codes
                _, ia = ca.unique(return_inverse=True)
                assert all(cb[ia == k].unique().numel() == 1 for k in range(int(ia.max()) + 1))
        else:
            assert torch.equal(a, b)                # embeddings, norms, biases untouched
    assert cfg.label() == "W4-bcq-gch-in-comp6-tune32-lr0.005"
    with pytest.raises(ValueError):
        quantize_model_weights(copy.deepcopy(tiny_opt), cfg, verbose=False, windows=windows[:6])


def test_scale_tuning_in_fp16_with_rotary_embeddings():
    """FP16 gradients need loss scaling; an overflow skips a step, never breaks the weights."""
    pytest.importorskip("transformers")
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(
        vocab_size=512, hidden_size=64, num_hidden_layers=2, intermediate_size=96,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256)).half().eval()
    windows = [torch.randint(0, 512, (1, 64)) for _ in range(38)]
    cfg = WeightQuantConfig(4, "bcq", None, w_scale_dir="in", w_fit="comp", w_nsamples=6,
                            w_tune=32, w_tune_lr=0.005)
    s = quantize_model_weights(m, cfg, verbose=False, windows=windows[:6], tune_windows=windows[6:])
    assert s["tune_skipped"] < s["tune_steps"] == 32
    assert s["kl_last"] < s["kl_first"]
    assert all(p.dtype == torch.float16 and torch.isfinite(p).all() for p in m.parameters())
