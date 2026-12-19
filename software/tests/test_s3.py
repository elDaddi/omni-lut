"""S3 static mixed-plane baseline (per-layer +1 plane)."""
import pytest
import torch

from omnilut.calib.collect import CalibStats
from omnilut.patch_attention import KVQuantConfig
from omnilut.runner import key_quantizers_for


def _stats(n_layers=4, n=256, c=16):
    torch.manual_seed(0)
    keys, qe = {}, {}
    for i in range(n_layers):
        keys[f"l{i}"] = (torch.randn(n, c) * (1 + 3 * i)).half()   # later layers wider
        qe[f"l{i}"] = torch.ones(c)
    return CalibStats(keys=keys, q_energy=qe, n_tokens=n)


def test_s3_picks_layers_and_bits():
    st = _stats()
    cfg = KVQuantConfig(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", s3_hi_layers=1)
    kqs, avg = key_quantizers_for(cfg, st, {}, "cpu")
    assert cfg.s3_names == ["l3"]                 # largest score-error gain
    assert kqs["l3"].avg_bits() == 4 and kqs["l0"].avg_bits() == 3
    assert avg == pytest.approx(3.25)
    assert cfg.label().endswith("-s3score1")


def test_s3_first():
    cfg = KVQuantConfig(mode="omni", k_bits=3, v_bits=3, k_quant="bcq",
                        s3_hi_layers=2, s3_rank="first")
    key_quantizers_for(cfg, _stats(), {}, "cpu")
    assert cfg.s3_names == ["l0", "l1"]


def test_s3_rejects_e1():
    with pytest.raises(ValueError):
        KVQuantConfig(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", s3_hi_layers=1, e1=True)


def test_s3_heads_mix():
    st = _stats(n_layers=2, c=16)
    cfg = KVQuantConfig(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", s3_hi_layers=1,
                        s3_unit="head", head_dim=8)
    kqs, avg = key_quantizers_for(cfg, st, {}, "cpu")
    assert cfg.s3_names == {"l1": [0]} or cfg.s3_names == {"l1": [1]}
    h = cfg.s3_names["l1"][0]
    bits = kqs["l1"].bits
    assert int(bits[h * 8:(h + 1) * 8].min()) == 4 and int(bits[(1 - h) * 8:(2 - h) * 8].max()) == 3
    assert cfg.label().endswith("-s3score1h")
    from omnilut.patch_attention import _mix_heads
    lo, hi = (lambda x: x * 0), (lambda x: x)
    y = _mix_heads(lo, hi, [1], 8)(torch.ones(1, 2, 16))
    assert y[..., :8].sum() == 0 and y[..., 8:].sum() == 16
