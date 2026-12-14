"""A3/A4: BCQ Algorithm 1, the calibrated per-channel key quantizer, AS-Bit."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from omnilut.quant.bcq import bcq_fit, greedy_init, least_squares
from omnilut.quant.binary_coding import decode, optimal_encode, signs_to_codes
from omnilut.quant.key_channel import (ChannelBCQuant, as_bit_allocate,
                                       calibrate_key_quantizer, fit_channel_params)


def _keys(n=2000, c=48, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(n, c, generator=g)
    heavy = torch.distributions.StudentT(3.0).sample((n, c))   # outlier-ish channels
    scale = torch.linspace(0.2, 4.0, c)
    mix = torch.where(torch.arange(c) % 3 == 0, heavy, base)
    return mix * scale + torch.linspace(-1, 1, c)


def _mse(k, zp, alpha, encoder):
    q = ChannelBCQuant(zp, alpha, torch.full((zp.numel(),), alpha.shape[1]), encoder)
    return (q(k) - k).pow(2).mean(0)


def test_least_squares_recovers_exact_bcq():
    """If k is exactly representable, least squares recovers zp and alpha."""
    torch.manual_seed(0)
    R, N, b = 5, 400, 3
    signs = torch.where(torch.rand(R, N, b) > 0.5, 1.0, -1.0)
    zp = torch.randn(R)
    alpha = torch.tensor([[2.0, 0.7, 0.3]]).expand(R, b) * torch.rand(R, 1).add(0.5)
    k = decode(signs, zp[:, None], alpha[:, None, :])
    zp2, a2 = least_squares(k, signs, ridge=0.0)
    assert torch.allclose(zp2, zp, atol=1e-4)
    assert torch.allclose(a2, alpha, atol=1e-4)


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_bcq_beats_greedy_init_and_uniform(bits):
    k = _keys()
    fit = bcq_fit(k.T.contiguous(), bits, rounds=20)
    zp0, a0, s0 = greedy_init(k.T.contiguous(), bits)
    mse_init = (k.T - decode(s0, zp0[:, None], a0[:, None, :])).pow(2).mean(1)
    assert (fit["mse"] <= mse_init + 1e-6).all()
    # Calibrated per-channel BC-UQ (min/max, power-of-two basis) on the same data.
    zp_u, a_u = fit_channel_params(k, bits, "bcuq")
    mse_u = _mse(k, zp_u, a_u, "optimal")
    assert fit["mse"].mean() < mse_u.mean()
    assert (fit["alpha"] >= 0).all()
    assert (fit["alpha"][:, :-1] >= fit["alpha"][:, 1:]).all()   # sorted, largest first


def test_bcq_stops_when_codes_settle():
    fit = bcq_fit(_keys(c=8).T.contiguous(), 2, rounds=50)
    assert fit["rounds_run"] < 50


def test_optimal_encoder_never_worse_than_greedy():
    k = _keys()
    zp, alpha = fit_channel_params(k, 3, "bcq")
    assert (_mse(k, zp, alpha, "optimal") <= _mse(k, zp, alpha, "greedy") + 1e-6).all()


def test_calibrated_bcuq_greedy_is_nearest():
    k = _keys()
    zp, alpha = fit_channel_params(k, 3, "bcuq")
    g = ChannelBCQuant(zp, alpha, torch.full((48,), 3), "greedy")
    o = ChannelBCQuant(zp, alpha, torch.full((48,), 3), "optimal")
    assert torch.allclose(g(k), o(k), atol=1e-5)


def test_key_quantizer_shapes_and_levels():
    k = _keys()
    q = calibrate_key_quantizer(k, 2, "bcq")
    x = torch.randn(2, 37, 48) * 3
    y = q(x)
    assert y.shape == x.shape
    for c in (0, 5, 47):
        assert y[..., c].unique().numel() <= 4


def test_as_bit_allocate_picks_top_gain():
    qe = torch.tensor([1.0, 10.0, 1.0, 1.0])
    lo = torch.tensor([1.0, 1.0, 5.0, 1.0])
    hi = torch.tensor([0.5, 0.5, 0.5, 0.9])
    # dJ = [0.5, 5.0, 4.5, 0.1]
    assert as_bit_allocate(qe, lo, hi, 0.5).tolist() == [False, True, True, False]
    assert not as_bit_allocate(qe, lo, hi, 0.0).any()


@pytest.mark.parametrize("method", ["bcuq", "bcq"])
def test_as_bit_mixed_widths(method):
    k = _keys()
    qe = torch.rand(48) + 0.1
    q = calibrate_key_quantizer(k, 3, method, as_bit_frac=0.25, q_energy=qe)
    assert (q.bits == 4).sum() == 12 and (q.bits == 3).sum() == 36
    assert abs(q.avg_bits() - 3.25) < 1e-6
    assert q.alpha.shape == (48, 4)
    assert (q.alpha[q.bits == 3, 3] == 0).all()
    # Low-bit channels still have at most 8 levels.
    y = q(k)
    for c in torch.nonzero(q.bits == 3).flatten()[:3].tolist():
        assert y[:, c].unique().numel() <= 8
    # More bits never hurt the weighted calibration error.
    base = calibrate_key_quantizer(k, 3, method)
    err = lambda qq: ((qq(k) - k).pow(2).mean(0) * qe).sum()
    assert err(q) < err(base)


def test_state_dict_roundtrip():
    q = calibrate_key_quantizer(_keys(), 3, "bcq", encoder="optimal")
    q2 = ChannelBCQuant.from_state_dict(q.state_dict())
    x = torch.randn(10, 48)
    assert torch.equal(q(x), q2(x))


@pytest.mark.parametrize("bits", [2, 3, 4])
def test_bcq_range_pins_outer_levels(bits):
    k = _keys()
    zp, alpha = fit_channel_params(k, bits, "bcq_range")
    top, bot = zp + alpha.sum(-1), zp - alpha.sum(-1)
    assert torch.allclose(top, k.amax(0), rtol=1e-4, atol=1e-4)
    assert torch.allclose(bot, k.amin(0), rtol=1e-4, atol=1e-4)
    # Between BC-UQ (same range, fixed basis) and free BCQ in calibration MSE.
    zp_u, a_u = fit_channel_params(k, bits, "bcuq")
    m_r = _mse(k, zp, alpha, "optimal").mean()
    assert m_r <= _mse(k, zp_u, a_u, "optimal").mean() + 1e-6


@pytest.mark.parametrize("bits", [3, 4])
def test_bcq_best_init_not_worse(bits):
    k = _keys().T.contiguous()
    g = bcq_fit(k, bits, init="greedy")
    b = bcq_fit(k, bits, init="best")
    assert (b["mse"] <= g["mse"] + 1e-7).all()
