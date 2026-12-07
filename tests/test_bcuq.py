"""A2: BC-UQ must reproduce plain uniform quantization level for level."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from omnilut.quant.bcuq import (bcuq_codes, bcuq_encode, fake_quant_bcuq,
                                fake_quant_bcuq_bitplane, pow2_basis)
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
@pytest.mark.parametrize("dist", ["randn", "outlier", "student"])
def test_bit_exact_with_uniform(bits, dim, group, dist):
    """Same codes and bit-identical output as the A1 uniform quantizer."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 256, 256, generator=g)
    if dist == "outlier":
        x = x * torch.where(torch.arange(256) % 37 == 0, 60.0, 1.0)
    elif dist == "student":
        torch.manual_seed(0)
        x = torch.distributions.StudentT(2.0).sample((2, 256, 256))
    cu, *_ = quant_asym_codes(x, bits, dim, group)
    assert torch.equal(cu.long(), bcuq_codes(x, bits, dim, group))
    yu, yb = fake_quant_asym(x, bits, dim, group), fake_quant_bcuq(x, bits, dim, group)
    assert torch.equal(yu, yb)
    assert yu.stride() == yb.stride()   # layout changes matmul rounding downstream


def test_ties_round_half_to_even():
    """Exact half-way inputs follow torch.round (half to even), like A1."""
    bits = 3
    # range [0, 7] -> delta 1; values k + 0.5 are exact ties.
    x = torch.tensor([[0.0, 7.0, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5]])
    assert torch.equal(fake_quant_bcuq(x, bits), fake_quant_asym(x, bits))
    assert fake_quant_bcuq(x, bits)[0, 2:].tolist() == [0, 2, 2, 4, 4, 6, 6]


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_bitplane_form_matches(bits):
    """zp + sum s_i alpha_i (LUT datapath) equals x_min + code*delta up to float rounding."""
    torch.manual_seed(0)
    x = torch.randn(1, 128, 256) * 3
    y1 = fake_quant_bcuq(x, bits)
    y2 = fake_quant_bcuq_bitplane(x, bits)
    assert torch.allclose(y1, y2, atol=1e-5)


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
    s, zp, a, *_ = bcuq_encode(x, 3, dim=-1, group_size=32)
    assert s.shape == (1, 16, 2, 32, 3)
    assert set(s.unique().tolist()) <= {-1.0, 1.0}


def test_dtype_preserved():
    x = torch.randn(1, 16, 8, dtype=torch.float16)
    assert fake_quant_bcuq(x, 4).dtype == torch.float16
