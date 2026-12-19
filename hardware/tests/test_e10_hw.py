"""E10 hardware path (extension): software side of the mantissa-limited
LGU scale multipliers (RTL checks: hardware/scripts/run_e10_rtl_tests.py)."""
import os
import sys

import pytest
import torch


from omnilut.quant.outliers import fake_quant_bcuq_ext, round_mantissa
from omnilut.quant.weights import WeightQuantConfig, bcq_quantize_rows, quantize_weight
from scripts.export_e10_vectors import hw_grid, off_grid, values_bcuq_e10


def low_bits_zero(a: torch.Tensor, m: int) -> bool:
    return off_grid(a, m) == 0


@pytest.mark.parametrize("m", [1, 2, 3])
def test_round_mantissa_is_on_fp16_hw_grid(m):
    x = (1 + torch.rand(10000)) * 2.0 ** torch.randint(-14, 15, (10000,)).float()
    assert low_bits_zero(round_mantissa(x, m), m)


@pytest.mark.parametrize("m", [2, 3])
def test_hw_grid_equals_round_mantissa_for_normals(m):
    x = torch.rand(5000) * 8 + 2.0 ** -13
    assert torch.equal(hw_grid(x, m), round_mantissa(x, m))
    tiny = torch.rand(5000) * 2.0 ** -14
    assert low_bits_zero(hw_grid(tiny, m), m)


@pytest.mark.parametrize("bits,m", [(3, 3), (4, 2)])
def test_value_bitplanes_match_e10_fake_quant(bits, m):
    v = torch.randn(64, 64) * 3
    W = values_bcuq_e10(v, bits, m)            # asserts equality with the fake-quant itself
    assert low_bits_zero(W.alpha, m)
    assert torch.allclose(W.dequant().float(), fake_quant_bcuq_ext(v, bits, mant=m), atol=1e-5)


def test_weight_scale_mant_off_is_unchanged_and_on_is_on_grid():
    torch.manual_seed(0)
    w = torch.randn(64, 256) * 0.02
    base = WeightQuantConfig(w_bits=4, w_group_size=128)
    q0 = quantize_weight(w, base)
    q0b = quantize_weight(w, WeightQuantConfig(w_bits=4, w_group_size=128, w_scale_mant=None))
    assert torch.equal(q0, q0b)
    cfg = WeightQuantConfig(w_bits=4, w_group_size=128, w_scale_mant=3)
    assert cfg.label().endswith("-wm3")
    q3 = quantize_weight(w, cfg)
    e0, e3 = (q0 - w).pow(2).mean(), (q3 - w).pow(2).mean()
    assert e3 < 1.3 * e0                        # 3 mantissa bits cost little
    # every row is zp + sum_i s_i alpha_i with on-grid alphas: check via the fit
    x = w.reshape(-1, 128)
    y, _ = bcq_quantize_rows(x, 4, mant=3)
    assert torch.allclose(y, q3.reshape(-1, 128))


def test_weight_scale_mant_needs_bcq():
    with pytest.raises(ValueError):
        quantize_weight(torch.randn(8, 128), WeightQuantConfig(w_bits=4, w_quant="rtn", w_scale_mant=3))
