"""Options added to chase the BCQ key gap: fixed offset, calibration sampling."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from omnilut.calib.collect import CalibConfig, doc_windows, keep_rows  # noqa: E402
from omnilut.patch_attention import KVQuantConfig  # noqa: E402
from omnilut.quant.bcq import bcq_fit, least_squares, least_squares_alpha  # noqa: E402
from omnilut.quant.key_channel import calibrate_key_quantizer  # noqa: E402


def _rows(r=6, n=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(r, n, generator=g) * torch.rand(r, 1, generator=g) * 3
    k[:, :5] += 8.0       # a few outlier tokens, like the sink
    return k


@pytest.mark.parametrize("offset", ["mid", "mean"])
def test_fixed_offset_keeps_zp(offset):
    k = _rows()
    fit = bcq_fit(k, 3, offset=offset)
    want = (k.amax(1) + k.amin(1)) / 2 if offset == "mid" else k.mean(1)
    assert torch.allclose(fit["zp"], want, atol=1e-5)
    assert (fit["alpha"] >= 0).all()
    assert (fit["alpha"][:, :-1] >= fit["alpha"][:, 1:]).all()


def test_joint_offset_not_worse_than_fixed():
    k = _rows()
    j = bcq_fit(k, 3, offset="joint")
    for off in ("mid", "mean"):
        f = bcq_fit(k, 3, offset=off)
        assert j["mse"].mean() <= f["mse"].mean() * 1.05


def test_least_squares_alpha_matches_joint_when_zp_known():
    g = torch.Generator().manual_seed(1)
    signs = torch.where(torch.rand(4, 500, 3, generator=g) > 0.5, 1.0, -1.0)
    alpha = torch.tensor([[2.0, 1.0, 0.5]]).repeat(4, 1)
    zp = torch.tensor([0.3, -1.0, 2.0, 0.0])
    k = zp[:, None] + (signs * alpha[:, None, :]).sum(-1)
    a = least_squares_alpha(k - zp[:, None], signs, ridge=0.0)
    assert torch.allclose(a, alpha, atol=1e-4)
    zp2, a2 = least_squares(k, signs, ridge=0.0)
    assert torch.allclose(a2, alpha, atol=1e-4)


def test_rounds_and_init_options_run():
    k = _rows()
    for init in ("greedy", "uniform", "best"):
        for rounds in (1, 3):
            fit = bcq_fit(k, 3, rounds=rounds, init=init, offset="mid")
            assert torch.isfinite(fit["mse"]).all()


def test_calibrate_key_quantizer_passes_offset():
    k_cal = _rows(r=8).T.contiguous()           # (N, C)
    q = calibrate_key_quantizer(k_cal, 3, "bcq", bcq_offset="mid")
    assert torch.allclose(q.zp, (k_cal.amax(0) + k_cal.amin(0)) / 2, atol=1e-5)
    cache = {}
    a = calibrate_key_quantizer(k_cal, 3, "bcq", fit_cache=cache, cache_key="L0", bcq_offset="joint")
    b = calibrate_key_quantizer(k_cal, 3, "bcq", fit_cache=cache, cache_key="L0", bcq_offset="mid")
    assert not torch.allclose(a.zp, b.zp)       # offset is part of the cache key


def test_keep_rows():
    g = torch.Generator().manual_seed(0)
    r = keep_rows(2048, 256, 4, g)
    assert r.numel() == 256 and r[:4].tolist() == [0, 1, 2, 3]
    assert r.unique().numel() == 256 and (r[1:] > r[:-1]).all()
    assert keep_rows(2048, 0, 4, g) is None
    assert keep_rows(100, 256, 4, g) is None


def test_calib_tag_and_label():
    assert CalibConfig().tag() == "_kf1"          # keep_first=1 is the default
    assert CalibConfig(keep_first=0).tag() == ""
    assert CalibConfig(keep_first=1, window_start="doc").tag() == "_kf1_doc"
    c = KVQuantConfig(mode="omni", k_bits=4, v_bits=4, k_quant="bcq", bcq_offset="mid",
                      bcq_rounds=3, bcq_init="uniform")
    assert "-inituniform" in c.label() and "-zpmid" in c.label() and "-r3" in c.label()
    assert "-zpmid" in KVQuantConfig(mode="omni", k_bits=4, v_bits=4, k_quant="bcq").label()
    assert "-zp" not in KVQuantConfig(mode="omni", k_bits=4, v_bits=4, k_quant="bcq",
                                      bcq_offset="joint").label()


class _CharTok:
    """Stand-in tokenizer: one token per character, plus a BOS id 0."""
    def __call__(self, text, return_tensors=None):
        class R:
            pass
        r = R()
        r.input_ids = torch.tensor([[0] + [ord(c) % 1000 + 1 for c in text]])
        return r


def test_doc_windows_start_at_headings():
    body = "word " * 200
    text = "".join(f"\n = Title {i} = \n\n = = Sub = = \n\n {body}\n" for i in range(10))
    wins = doc_windows(text, _CharTok(), nsamples=5, seqlen=64, seed=0)
    assert len(wins) == 5
    for w in wins:
        assert w.shape == (1, 64) and w[0, 0] == 0
        assert "".join(chr(t - 1) for t in w[0, 1:9].tolist()) == " = Title"


def test_diag_variant_parser():
    from diag_keys import DEFAULT_VARIANTS, parse_variant
    for v in DEFAULT_VARIANTS:
        parse_variant(v)
    label, meth, enc, fit = parse_variant("bcq:init=uniform,rounds=2,offset=mid,enc=optimal")
    assert meth == "bcq" and enc == "optimal"
    assert fit == dict(bcq_init="uniform", bcq_offset="mid", rounds=2)
    with pytest.raises(ValueError):
        parse_variant("bcq:foo=1")


@pytest.mark.parametrize("bits", [3, 4])
def test_best_bea_is_the_better_start_through_the_greedy_encoder(bits):
    from omnilut.quant.key_channel import channel_mse, fit_channel_params
    g = torch.Generator().manual_seed(0)
    k = torch.randn(2000, 64, generator=g) * (1 + torch.rand(2000, 1, generator=g) ** 8)
    mse = {i: channel_mse(k, *fit_channel_params(k, bits, "bcq", bcq_init=i), "greedy")
           for i in ("greedy", "uniform", "best_bea")}
    assert torch.allclose(mse["best_bea"], torch.minimum(mse["greedy"], mse["uniform"]), rtol=1e-4)


def test_key_start_stats():
    from key_start_stats import FITS, layer_stats
    g = torch.Generator().manual_seed(1)
    cal, test = torch.randn(1024, 32, generator=g), torch.randn(512, 32, generator=g)
    r = layer_stats(cal, test, torch.arange(0, 512, 256), torch.ones(32), 4)
    assert list(r) == list(FITS)
    assert r["bcuq"]["worse_cal"] == 0 and r["bcq uniform start"]["near_worse_cal"] == 0
    for f in r.values():
        assert f["cal"] >= f["near_cal"] - 1e-6 and 0 < f["test"] < 1
