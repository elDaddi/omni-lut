"""lm-eval wrapper with the KV hook: batching/padding must not change scores.

Tiny random OPT plus a small byte-level BPE tokenizer trained in the test, so
nothing is downloaded. Skipped when lm_eval is not installed.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("lm_eval")

from omnilut.calib.collect import CalibConfig, collect_calibration  # noqa: E402
from omnilut.calib.keys import build_key_quantizers  # noqa: E402
from omnilut.patch_attention import KVHook, KVQuantConfig  # noqa: E402

TEXT = ("the quick brown fox jumps over the lazy dog. a stitch in time saves nine. "
        "all that glitters is not gold. the early bird catches the worm. ") * 20


@pytest.fixture(scope="module")
def tok():
    from tokenizers import ByteLevelBPETokenizer
    from transformers import PreTrainedTokenizerFast
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator([TEXT], vocab_size=300, min_frequency=1,
                            special_tokens=["</s>", "<pad>"])
    t = PreTrainedTokenizerFast(tokenizer_object=bpe._tokenizer, bos_token="</s>",
                                eos_token="</s>", pad_token="<pad>")
    return t


@pytest.fixture(scope="module")
def model(tok):
    from transformers import OPTConfig, OPTForCausalLM
    torch.manual_seed(0)
    cfg = OPTConfig(vocab_size=len(tok), hidden_size=64, num_hidden_layers=2,
                    ffn_dim=128, num_attention_heads=4, max_position_embeddings=512,
                    word_embed_proj_dim=64, pad_token_id=tok.pad_token_id,
                    bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
    return OPTForCausalLM(cfg).eval()


def _requests():
    from lm_eval.api.instance import Instance
    pairs = [("the quick brown", " fox jumps"), ("a stitch in", " time saves nine."),
             ("all that", " glitters is not gold"), ("the early bird catches", " the worm."),
             ("the lazy", " dog"), ("saves", " nine. the quick brown fox")]
    return [Instance(request_type="loglikelihood", doc={}, arguments=p, idx=i)
            for i, p in enumerate(pairs)]


def _scores(model, tok, bs):
    from scripts_zeroshot import make_lm  # noqa
    lm = make_lm(model, tok, bs)
    return torch.tensor([ll for ll, _ in lm.loglikelihood(_requests())])


@pytest.fixture(scope="module", autouse=True)
def _import_script():
    import importlib.util
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("scripts_zeroshot",
                                                  os.path.join(root, "scripts", "zeroshot.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules["scripts_zeroshot"] = mod


def test_batching_does_not_change_quantized_scores(model, tok):
    ids = tok(TEXT, return_tensors="pt").input_ids
    stats = collect_calibration(model, tok, CalibConfig(nsamples=4, seqlen=64,
                                tokens_per_sample=32), ids=ids)
    fp = _scores(model, tok, 1)
    for k_quant in ("bcq", "bcuq"):
        cfg = KVQuantConfig("omni", 3, 3, k_quant=k_quant, v_quant="bcuq", as_bit_frac=0.25)
        kqs = build_key_quantizers(stats, cfg, verbose=False)
        with KVHook(model, cfg, kqs):
            s1 = _scores(model, tok, 1)
            s8 = _scores(model, tok, 8)
        assert torch.allclose(s1, s8, atol=1e-4), (k_quant, s1, s8)
        assert not torch.allclose(s1, fp, atol=1e-4)
    # Hook removed: back to FP scores.
    assert torch.allclose(_scores(model, tok, 4), fp, atol=1e-4)


def test_padding_does_not_change_e1_e2_scores(model, tok):
    """E1 tiers + E2 skipping on right-padded batches, as lm-eval sends them.

    Other text in the padding must leave every real position bit-identical.
    Batch 1 against batch 8 is checked on tiers without extension planes: a value
    exactly on a native level (the group's min or max) has a zero residual, and
    the last float bit then picks the sign of its extension plane. Both signs
    are equally far from the value."""
    from omnilut.runner import key_quantizers_for
    ids = tok(TEXT, return_tensors="pt").input_ids
    stats = collect_calibration(model, tok, CalibConfig(nsamples=4, seqlen=64,
                                tokens_per_sample=32), ids=ids)
    base = dict(k_quant="bcq", v_quant="bcuq", as_bit_frac=0.25)
    e1 = dict(base, e1=True, e1_sink_tokens=1, e1_sink_planes=8, e1_recent=[[4, 4]])

    cfg = KVQuantConfig("omni", 3, 3, **dict(e1, e1_sink_planes=3, e1_recent=[[4, 3]],
                                             e1_old_planes=2))
    kqs, _ = key_quantizers_for(cfg, stats, {}, "cpu")
    with KVHook(model, cfg, kqs):
        assert torch.allclose(_scores(model, tok, 1), _scores(model, tok, 8), atol=1e-4)

    x = ids[0, :96].view(4, 24).clone()
    n_real = [24, 17, 9, 3]
    pad, other = x.clone(), x.clone()
    for r, n in enumerate(n_real):
        pad[r, n:] = tok.pad_token_id
        other[r, n:] = ids[0, 200:200 + 24 - n]
    # Small tau, so this random model really drops tokens.
    cfg = KVQuantConfig("omni", 3, 3, e3_tau=0.02, **e1)
    kqs, _ = key_quantizers_for(cfg, stats, {}, "cpu")
    with KVHook(model, cfg, kqs) as h, torch.no_grad():
        a, b = model(pad).logits, model(other).logits
        assert h._stack.e3_summary()["e3_v_rows_skipped"] > 0
    for r, n in enumerate(n_real):
        assert torch.equal(a[r, :n], b[r, :n])
