import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pytest

from omnilut.quant.uniform import fake_quant_asym, quant_asym_codes


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_levels_and_range(bits):
    torch.manual_seed(0)
    x = torch.randn(4, 64, 32)
    codes, scale, zero, _ = quant_asym_codes(x, bits, dim=1)
    assert codes.min() >= 0 and codes.max() <= 2 ** bits - 1
    y = fake_quant_asym(x, bits, dim=1)
    # Error is at most half a step (plus float slack) per element.
    step = (x.amax(1, keepdim=True) - x.amin(1, keepdim=True)) / (2 ** bits - 1)
    assert ((y - x).abs() <= step / 2 + 1e-5).all()
    # At most 2^bits distinct values per channel.
    for c in range(3):
        assert y[0, :, c].unique().numel() <= 2 ** bits


def test_error_decreases_with_bits():
    torch.manual_seed(0)
    x = torch.randn(1, 128, 64)
    errs = [(fake_quant_asym(x, b, dim=-1) - x).pow(2).mean().item() for b in (2, 3, 4, 8)]
    assert errs == sorted(errs, reverse=True)
    assert errs[-1] < 1e-4


def test_min_max_exact():
    x = torch.tensor([[-1.0, 0.0, 0.5, 3.0]])
    y = fake_quant_asym(x, 2, dim=-1)
    assert torch.allclose(y[0, 0], x[0, 0], atol=1e-6)
    assert torch.allclose(y[0, -1], x[0, -1], atol=1e-6)


def test_groups_and_padding():
    torch.manual_seed(0)
    x = torch.randn(2, 100, 8)
    y = fake_quant_asym(x, 4, dim=1, group_size=32)   # 100 not a multiple of 32
    assert y.shape == x.shape
    # Each group of 32 tokens has its own range: group 0 must not see token 50.
    x2 = x.clone(); x2[:, 50, :] = 1e3
    y2 = fake_quant_asym(x2, 4, dim=1, group_size=32)
    assert torch.equal(y[:, :32], y2[:, :32])


def test_dtype_preserved():
    x = torch.randn(1, 16, 8, dtype=torch.float16)
    assert fake_quant_asym(x, 4).dtype == torch.float16
