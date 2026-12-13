"""A6 weight quantization and the shared runner (tiny random OPT, no download)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import copy
import pytest
import torch

from omnilut.quant.uniform import fake_quant_asym  # noqa: E402
from omnilut.quant.weights import (WeightQuantConfig, bcq_quantize_rows,  # noqa: E402
                                   quantize_model_weights, quantize_weight,
                                   split_config, target_linears)
from omnilut.runner import group_by_weights, parse_entries  # noqa: E402

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tiny_opt():
    from transformers import OPTConfig, OPTForCausalLM
    torch.manual_seed(0)
    cfg = OPTConfig(vocab_size=512, hidden_size=64, num_hidden_layers=2,
                    ffn_dim=128, num_attention_heads=4, max_position_embeddings=256,
                    word_embed_proj_dim=64)
    return OPTForCausalLM(cfg).eval()


def test_labels_and_split():
    assert WeightQuantConfig().label() == "W16"
    assert not WeightQuantConfig().enabled
    assert WeightQuantConfig(4).label() == "W4-bcq-g128"
    assert WeightQuantConfig(4, "rtn", None).label() == "W4-rtn-gch"
    w, rest = split_config(dict(w_bits=4, w_group_size=64, mode="omni", k_bits=4))
    assert w == dict(w_bits=4, w_group_size=64) and rest == dict(mode="omni", k_bits=4)


def test_rtn_is_groupwise_uniform():
    torch.manual_seed(0)
    w = torch.randn(8, 256)
    q = quantize_weight(w, WeightQuantConfig(4, "rtn", 128))
    ref = fake_quant_asym(w, 4, dim=-1, group_size=128)
    assert torch.allclose(q, ref)


@pytest.mark.parametrize("g", [32, 128, None])
def test_bcq_levels_and_error(g):
    torch.manual_seed(0)
    # Heavy-ish tails, like real LLM weights.
    w = torch.distributions.Laplace(0.0, 0.02).sample((64, 256))
    q = quantize_weight(w, WeightQuantConfig(4, "bcq", g))
    gs = g or 256
    for row in q.reshape(-1, gs):
        assert row.unique().numel() <= 16          # at most 2^4 levels per group
    rtn = quantize_weight(w, WeightQuantConfig(4, "rtn", g))
    e_bcq = (q - w).pow(2).mean().item()
    e_rtn = (rtn - w).pow(2).mean().item()
    # Least-squares BCQ fits heavy-tailed weights better than min/max RTN.
    assert e_bcq < e_rtn, (e_bcq, e_rtn)


def test_bcq_chunking_is_exact():
    torch.manual_seed(1)
    x = torch.randn(64, 128)
    a, _ = bcq_quantize_rows(x, 4, chunk_elems=1 << 30)
    b, _ = bcq_quantize_rows(x, 4, chunk_elems=128 * 5)
    assert torch.allclose(a, b, atol=1e-6)


def test_model_weights_only_block_linears(tiny_opt):
    m = copy.deepcopy(tiny_opt)
    names = [n for n, _ in target_linears(m)]
    assert len(names) == 2 * 6 and "lm_head" not in names
    before = {n: p.clone() for n, p in m.named_parameters()}
    s = quantize_model_weights(m, WeightQuantConfig(4, "bcq", 32), verbose=False)
    assert s["n_layers"] == 12 and 0 < s["rel_mse"] < 0.05
    for n, p in m.named_parameters():
        changed = not torch.equal(p, before[n])
        assert changed == (n.endswith(".weight") and n[:-len(".weight")] in names), n
    with torch.no_grad():
        x = torch.randint(0, 512, (1, 32))
        assert torch.isfinite(m(x).logits).all()


def test_w16_is_noop(tiny_opt):
    m = copy.deepcopy(tiny_opt)
    quantize_model_weights(m, WeightQuantConfig(16))
    for (_, a), (_, b) in zip(m.named_parameters(), tiny_opt.named_parameters()):
        assert torch.equal(a, b)


def test_grouping_by_weights():
    pairs = parse_entries([
        dict(mode="none"),
        dict(w_bits=4, mode="none"),
        dict(mode="omni", k_bits=4, v_bits=4, k_quant="bcuq"),
        dict(w_bits=4, mode="omni", k_bits=4, v_bits=4, k_quant="bcuq"),
    ], defaults=dict(v_group_size=64))
    groups = list(group_by_weights(pairs))
    assert [w.label() for w, _ in groups] == ["W16", "W4-bcq-g128"]
    assert [[c.mode for c in kv] for _, kv in groups] == [["none", "omni"], ["none", "omni"]]
    assert all(c.v_group_size == 64 for _, kv in groups for c in kv)


def test_scale_dir_in_is_rowwise_per_input_channel():
    """w_scale_dir "in": every input channel (column of W, a row of the LUT
    GEMM's reduction axis) has at most 2^b distinct values per block of
    output channels, i.e. its own (zp, alpha) set: the layout the LGU folds."""
    torch.manual_seed(1)
    w = torch.randn(64, 32)
    for g in (None, 16):
        cfg = WeightQuantConfig(w_bits=3, w_group_size=g, w_scale_dir="in")
        q = quantize_weight(w, cfg)
        assert q.shape == w.shape
        blocks = q.T.reshape(32, -1, g or 64)          # (in, blocks, outputs per block)
        for k in range(32):
            for blk in range(blocks.shape[1]):
                assert blocks[k, blk].unique().numel() <= 8
        # same as quantizing W^T with the default direction
        ref = quantize_weight(w.T.contiguous(), WeightQuantConfig(w_bits=3, w_group_size=g)).T
        assert torch.equal(q, ref)
    assert WeightQuantConfig(w_bits=4, w_group_size=128, w_scale_dir="in").label() == "W4-bcq-g128-in"
    assert WeightQuantConfig(w_bits=4, w_group_size=64).label() == "W4-bcq-g64"
    with pytest.raises(ValueError):
        quantize_weight(w, WeightQuantConfig(w_bits=4, w_scale_dir="sideways"))
