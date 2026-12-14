"""C3 golden model of the BQU (software/omnilut/lut/golden_model/bqu.py).

The FP16 BQU must quantize like the A2-A4 software quantizers except for
values within FP16 rounding of a decision boundary: there it may pick the
neighbouring level, never anything further away.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from omnilut.lut.golden_model.bqu import bqu_key, bqu_value, tse
from omnilut.quant.bcuq import bcuq_encode
from omnilut.quant.binary_coding import signs_to_codes
from omnilut.quant.key_channel import calibrate_key_quantizer


def decode16(s, zp, alpha):
    return zp.double() + (torch.where(s, 1.0, -1.0).double() * alpha.double()).sum(-1)


@pytest.mark.parametrize("D", [64, 128])
@pytest.mark.parametrize("bits", [2, 3, 4])
def test_value_path_matches_software(D, bits):
    g = torch.Generator().manual_seed(D + bits)
    x = (torch.randn(1000, D, generator=g) * torch.rand(1000, 1, generator=g) * 3).half()
    s, zp, alpha = bqu_value(x, bits)
    sw, *_ = bcuq_encode(x.float(), bits, dim=-1)
    sw = sw.reshape(1000, D, bits) > 0
    code_hw = signs_to_codes(torch.where(s, 1, -1))
    code_sw = signs_to_codes(torch.where(sw, 1, -1))
    diff = (code_hw - code_sw).abs()
    assert diff.max() <= 1                                  # at most one level apart
    assert (diff > 0).float().mean() < 3e-3                 # and only rarely
    # every value lands within (a little over) half a step of x
    _, delta, _ = tse(x, bits)
    err = (decode16(s, zp[:, None], alpha[:, None, :]) - x.double()).abs()
    assert (err <= delta.double()[:, None] * 0.5 * 1.01 + 1e-3).all()


def test_value_path_constant_token():
    x = torch.full((2, 64), 1.5, dtype=torch.float16)
    s, zp, alpha = bqu_value(x, 3)
    assert torch.equal(zp, x[:, 0]) and (alpha == 0).all()


@pytest.mark.parametrize("method", ["bcuq", "bcq"])
def test_key_path_matches_software(method):
    g = torch.Generator().manual_seed(3)
    scale = torch.ones(64)
    scale[:4] = 8.0
    keys = torch.randn(3000, 64, generator=g) * scale + torch.randn(64, generator=g)
    kq = calibrate_key_quantizer(keys[:2000], 3, method, rounds=10, as_bit_frac=0.25,
                                 q_energy=torch.ones(64))
    x = keys[2000:].half()
    s = bqu_key(x, kq.zp.half(), kq.alpha.half())
    sw = kq.encode(x.float()) > 0
    used = torch.arange(kq.alpha.shape[1])[None, :] < kq.bits[:, None]   # AS-Bit planes
    wrong = ((s != sw) & used[None]).any(-1)
    assert wrong.float().mean() < 3e-3
