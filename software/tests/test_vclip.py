"""E7 part 3 value clipping (omnilut.quant.vclip)."""
import pytest
import torch

from omnilut.patch_attention import KVQuantConfig, _value_quantizer
from omnilut.quant.bcuq import fake_quant_bcuq
from omnilut.quant.vclip import fake_quant_bcuq_clip


def test_gamma_one_equals_bcuq():
    x = torch.randn(2, 37, 128)
    for b in (2, 3, 4):
        a = fake_quant_bcuq_clip(x, b, 64, 1.0)
        r = fake_quant_bcuq(x, b, dim=-1, group_size=64)
        assert torch.allclose(a, r, atol=1e-5)


def test_clip_saturates_and_keeps_midpoint():
    x = torch.tensor([[[-4.0, -1.0, 0.0, 1.0, 4.0, 2.0, -2.0, 0.5]]])
    q = fake_quant_bcuq_clip(x, 3, None, 0.5)
    assert q.max() <= 2.0 + 1e-6 and q.min() >= -2.0 - 1e-6
    assert len(torch.unique(q)) <= 8


def test_mse_never_worse_than_plain():
    torch.manual_seed(0)
    x = torch.randn(4, 64, 128) * torch.rand(4, 64, 1)
    x[..., 3] *= 6                       # an outlier channel
    for b in (3, 4):
        e_plain = (fake_quant_bcuq(x, b, dim=-1, group_size=64) - x).pow(2).sum()
        e_mse = (fake_quant_bcuq_clip(x, b, 64, "mse") - x).pow(2).sum()
        assert e_mse <= e_plain + 1e-4


def test_config_and_label():
    c = KVQuantConfig(mode="omni", k_bits=3, v_bits=3, v_group_size=64, v_clip=0.9)
    assert c.label().endswith("-vclip0.9")
    assert KVQuantConfig(mode="omni", k_bits=3, v_bits=3, v_clip="mse").label().endswith("-vclipmse")
    vq = _value_quantizer(c)
    x = torch.randn(1, 5, 128)
    assert torch.allclose(vq(x), fake_quant_bcuq_clip(x, 3, 64, 0.9))
    with pytest.raises(ValueError):
        KVQuantConfig(mode="omni", k_bits=3, v_bits=3, v_clip=1.5)
    with pytest.raises(ValueError):
        KVQuantConfig(mode="omni", k_bits=3, v_bits=3, v_clip=0.9, e3_tau=8.0)
