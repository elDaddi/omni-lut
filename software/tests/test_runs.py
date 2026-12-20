"""End-to-end smoke test of software/scripts/ppl.py with weight + KV configs.

load_model is swapped for a tiny random OPT and a tokenizer trained in the
test; WikiText-2 is replaced by a local text file. No download.
"""
import importlib.util
import json
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pytest
import torch

pytest.importorskip("transformers")

import omnilut.runner as runner  # noqa: E402
from omnilut.calib.collect import CalibConfig  # noqa: E402

TEXT = ("the quick brown fox jumps over the lazy dog. a stitch in time saves nine. "
        "all that glitters is not gold. the early bird catches the worm. ") * 60


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def fake_load(monkeypatch):
    from tokenizers import ByteLevelBPETokenizer
    from transformers import OPTConfig, OPTForCausalLM, PreTrainedTokenizerFast
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator([TEXT], vocab_size=300, min_frequency=1, special_tokens=["</s>"])
    tok = PreTrainedTokenizerFast(tokenizer_object=bpe._tokenizer, bos_token="</s>",
                                  eos_token="</s>")
    calls = []

    def load_model(name, dtype, device):
        torch.manual_seed(0)       # same "checkpoint" on every load
        cfg = OPTConfig(vocab_size=len(tok), hidden_size=64, num_hidden_layers=2,
                        ffn_dim=128, num_attention_heads=4, max_position_embeddings=256,
                        word_embed_proj_dim=64)
        calls.append(name)
        return OPTForCausalLM(cfg).eval(), tok

    monkeypatch.setattr(runner, "load_model", load_model)
    return calls


def test_ppl_sweep_with_weights(tmp_path, fake_load):
    ppl = _load_script("ppl")
    data = tmp_path / "wiki.raw"
    data.write_text(TEXT, encoding="utf-8")
    pairs = runner.parse_entries([
        dict(mode="none"),
        dict(mode="omni", k_bits=4, v_bits=4, k_quant="bcq", as_bit_frac=0.25),
        dict(w_bits=4, w_group_size=32, mode="none"),
        dict(w_bits=4, w_group_size=32, mode="omni", k_bits=4, v_bits=4, k_quant="bcq",
             as_bit_frac=0.25),
        dict(w_bits=4, w_group_size=32, w_quant="rtn", mode="none"),
    ], defaults=dict(v_group_size=16))
    out = tmp_path / "rows.jsonl"
    cache = tmp_path / "cache"
    calib = CalibConfig(nsamples=2, seqlen=64, tokens_per_sample=32, data_file=str(data))
    rows = ppl.run("tiny", pairs, seqlen=64, device="cpu", max_chunks=3,
                   data_file=str(data), out=str(out), calib_cfg=calib, calib_cache=str(cache))
    assert len(fake_load) == 3                      # one load per weight config
    by = {r["config"]: r["ppl"] for r in rows}
    assert set(by) == {"none", "K4V4-kbcq-greedy-zpmid-as25-vbcuqg16", "W4-bcq-g32_none",
                       "W4-bcq-g32_K4V4-kbcq-greedy-zpmid-as25-vbcuqg16", "W4-rtn-g32_none"}
    assert len(set(by.values())) == 5               # every config changes the model
    assert all(torch.isfinite(torch.tensor(v)) for v in by.values())
    # Separate calibration caches for the FP and the W4 model.
    names = sorted(os.listdir(cache))
    assert len(names) == 2 and any("W4-bcq-g32" in n for n in names)
    assert len(out.read_text().strip().splitlines()) == 5
    assert json.loads(out.read_text().splitlines()[2])["w_bits"] == 4


def test_ppl_e6_row(tmp_path, fake_load):
    """E6 rows carry the eval corpus and the prompt-scale summary."""
    ppl = _load_script("ppl")
    data = tmp_path / "wiki.raw"
    data.write_text(TEXT, encoding="utf-8")
    pairs = runner.parse_entries([
        dict(k_bits=3, v_bits=3),
        dict(k_bits=3, v_bits=3, e6_tokens=16),
    ], defaults=dict(mode="omni", k_quant="bcq", as_bit_frac=0.25, v_group_size=16))
    calib = CalibConfig(nsamples=2, seqlen=64, tokens_per_sample=32, data_file=str(data))
    rows = ppl.run("tiny", pairs, seqlen=64, device="cpu", max_chunks=2, data_file=str(data),
                   calib_cfg=calib, calib_cache=None)
    assert rows[0]["eval_data"] == "wikitext2" and "e6" not in rows[0]
    r = rows[1]
    assert r["config"].endswith("-e6std16") and r["e6"]["tokens"] == 16
    assert r["e6_s_median"] > 0 and 0 <= r["e6_frac_s_off_10pct"] <= 1
