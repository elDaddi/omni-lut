"""A2: BC-UQ must reproduce plain uniform quantization level for level."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from omnilut.quant.bcuq import bcuq_codes, bcuq_encode, fake_quant_bcuq, pow2_basis
from omnilut.quant.binary_coding import decode, greedy_encode, optimal_encode, sign_table
from omnilut.quant.uniform import fake_quant_asym, quant_asym_codes


def test_pow2_basis():
    assert pow2_basis(3).tolist() == [2.0, 1.0, 0.5]
    assert pow2_basis(4).tolist() == [4.0, 2.0, 1.0, 0.5]   # paper: {4, 2, 1, 0.5}


@pytest.mark.parametrize("bits", [1, 2, 3, 4, 5, 8])
def test_levels_match_uniform_grid(bits):
    """The 2^b BC-UQ levels zp + S @ alpha are exactly x_min + k * delta."""
    xmin, xmax = torch.tensor(-1.25), torch.tensor(3.5)
    delta = (xmax - xmin) / (2 ** bits - 1)
    zp = (xmax + xmin) / 2
    alpha = delta * pow2_basis(bits)
    levels = zp + sign_table(bits) @ alpha                 # row k = code k
    expect = xmin + torch.arange(2 ** bits) * delta
    assert torch.allclose(levels, expect, atol=1e-6)


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
@pytest.mark.parametrize("dim,group", [(-1, None), (-1, 64), (1, None), (1, 32)])
def test_codes_equal_uniform(bits, dim, group):
    torch.manual_seed(0)
    x = torch.randn(2, 128, 256) * torch.linspace(0.1, 5, 256)
    cu, scale, zero, _ = quant_asym_codes(x, bits, dim, group)
    cb = bcuq_codes(x, bits, dim, group)
    diff = cu.long() != cb
    # Any mismatch must be a float tie exactly half-way between two levels.
    if diff.any():
        xg = (x.movedim(dim, -1))
        frac = ((xg.reshape(cu.shape) - zero) / scale)[diff]
        assert ((frac - frac.floor() - 0.5).abs() < 1e-3).all()
    assert diff.float().mean() < 1e-4
    # Same codes -> same value, up to float rounding of the two formulas.
    y_u = fake_quant_asym(x, bits, dim, group)
    y_b = fake_quant_bcuq(x, bits, dim, group)
    close = (y_u - y_b).abs() <= 1e-6 * x.abs().max()
    assert close.float().mean() >= 1 - diff.float().mean()


def test_exact_on_grid_points():
    """Inputs that sit on the grid come back exactly, with the same codes."""
    bits = 3
    codes = torch.randint(0, 2 ** bits, (4, 50))
    codes[:, 0], codes[:, 1] = 0, 2 ** bits - 1           # pin min and max
    x = codes.float() * 0.25 - 1.0                        # delta 0.25, exact in fp
    assert torch.equal(bcuq_codes(x, bits).reshape(codes.shape), codes)
    assert torch.equal(fake_quant_bcuq(x, bits), x)
    assert torch.equal(fake_quant_asym(x, bits), x)


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_greedy_equals_optimal_for_pow2(bits):
    torch.manual_seed(1)
    x = torch.randn(8, 500) * 2
    zp = torch.zeros(8)
    alpha = (0.3 * pow2_basis(bits)).expand(8, bits)
    g = greedy_encode(x, zp[:, None], alpha[:, None, :])
    o = optimal_encode(x, zp, alpha)
    assert torch.equal(decode(g, zp[:, None], alpha[:, None, :]),
                       decode(o, zp[:, None], alpha[:, None, :]))


def test_signs_are_pm1_and_shapes():
    x = torch.randn(1, 16, 64)
    s, zp, a, _ = bcuq_encode(x, 3, dim=-1, group_size=32)
    assert s.shape == (1, 16, 2, 32, 3)
    assert set(s.unique().tolist()) <= {-1.0, 1.0}


def test_dtype_preserved():
    x = torch.randn(1, 16, 8, dtype=torch.float16)
    assert fake_quant_bcuq(x, 4).dtype == torch.float16
