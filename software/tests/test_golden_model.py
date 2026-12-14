"""A5: bit-exact golden model of the LUT datapath (LGU + PE/RAC).

Three kinds of checks:
  1. algebra   golden model in float64 == dequantize-then-matmul (~1e-12)
  2. bit-exact vectorized golden model == scalar version, bit for bit, in
               the hardware formats (FP16 LUT, FP32 / FP16 accumulate, BF16)
  3. attention Q·Kᵀ and P·V on the LUT path match the A2-A4 fake-quant
               reference (omnilut.quant) exactly in float64, and within FP16
               rounding in the hardware formats
"""
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from omnilut.lut.golden_model import (BitPlaneMatrix, lut_gemm, lut_gemm_folded,
                                      lut_gemm_scalar, pv_golden,
                                      pv_reference, qk_golden, qk_reference)
from omnilut.lut.lgu import full_table, generate_lut, table_stage
from omnilut.lut.numerics import EXACT, HW, Numerics
from omnilut.lut.pe_rac import lut_read, pattern_bits
from omnilut.quant.key_channel import calibrate_key_quantizer


def rand_bitplanes(K, N, b, gen, as_bit=False):
    s = torch.randint(0, 2, (K, N, b), generator=gen) * 2 - 1
    alpha = torch.rand(K, b, generator=gen) * 2.0 ** -torch.arange(b)
    zp = torch.randn(K, generator=gen)
    bits = torch.full((K,), b)
    if as_bit:
        bits = torch.where(torch.rand(K, generator=gen) < 0.25, b, b - 1)
        alpha = alpha * (torch.arange(b)[None] < bits[:, None])
    return BitPlaneMatrix.from_pm1(s, alpha, zp, bits)


def synth_keys(T, d, gen):
    """Keys with a few large outlier channels, as in real K caches."""
    scale = torch.ones(d)
    scale[torch.randperm(d, generator=gen)[:4]] = 8.0
    return torch.randn(T, d, generator=gen) * scale + torch.randn(d, generator=gen)


# ---------------------------------------------------------------- LGU / PE

def test_half_lut_covers_all_16_patterns():
    """Reading the half-LUT with every 4-bit pattern gives sum_j s_j c_j."""
    g = torch.Generator().manual_seed(1)
    a = torch.randn(5, 4, generator=g, dtype=torch.float64)
    alpha = torch.rand(5, 4, generator=g, dtype=torch.float64)
    e, _ = generate_lut(a, alpha, None, EXACT)
    pats = torch.arange(16)
    signs = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=4)), dtype=torch.float64)
    assert torch.equal(pattern_bits(signs), pats)
    got = lut_read(e, pats, None, EXACT)                       # (5, 16)
    expect = (a * alpha) @ signs.T
    assert torch.allclose(got, expect, atol=1e-14)
    assert torch.equal(full_table(e), got)


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16])
def test_half_lut_bit_identical_to_full_lut(dt):
    """Sign symmetry is exact in FP, so the 8-entry table plus negation
    equals a directly computed 16-entry table bit for bit, z included."""
    num = Numerics(dt, torch.float32)
    g = torch.Generator().manual_seed(2)
    a = torch.randn(64, 4, generator=g)
    alpha = torch.rand(64, 4, generator=g)
    zp = torch.randn(64, 4, generator=g)
    e, z = generate_lut(a, alpha, zp, num)
    c = a.to(dt) * alpha.to(dt)
    for p in range(16):
        s = [(p >> (3 - j)) & 1 for j in range(4)]
        t = [c[:, j] if s[j] else -c[:, j] for j in range(4)]
        direct = ((t[0] + t[1]) + (t[2] + t[3])) + z
        got = lut_read(e, torch.tensor([p]), z, num)[:, 0]
        assert torch.equal(got, direct), p


@pytest.mark.parametrize("dt", [torch.float16, torch.bfloat16])
def test_z_folded_in_lgu_bit_identical(dt):
    """RTL path (LGU sends the full table with z on plane 0, RAC only reads)
    equals the half-LUT read + z in the RAC, bit for bit, every pattern."""
    from omnilut.lut.lgu import hw_table
    from omnilut.lut.pe_rac import lut_read_hw
    num = Numerics(dt, torch.float32)
    g = torch.Generator().manual_seed(5)
    a = torch.randn(256, 4, generator=g) * 4
    alpha = torch.rand(256, 4, generator=g)
    zp = torch.randn(256, 4, generator=g) * 8
    pats = torch.arange(16)
    e, z = generate_lut(a, alpha, zp, num)
    assert torch.equal(lut_read_hw(hw_table(e, z, num), pats, True),
                       lut_read(e, pats, z, num))
    e, _ = generate_lut(a, alpha, None, num)
    assert torch.equal(lut_read_hw(hw_table(e, None, num), pats, False),
                       lut_read(e, pats, None, num))


def test_lgu_adder_count():
    """Table stage = 6 additions + 6 subtractions (paper Sec. IV-C)."""
    import inspect
    from omnilut.lut.lgu import lgu
    src = inspect.getsource(lgu.table_stage)
    body = src.split("c0, c1, c2, c3 = c.unbind(-1)")[1].split("return")[0]
    ops = [ln.split("#")[0] for ln in body.splitlines()]
    text = " ".join(ops)
    assert text.count("+") == 6 and text.count(" - ") == 6


# ----------------------------------------------------------- golden GEMM

@pytest.mark.parametrize("K", [4, 13, 64])
@pytest.mark.parametrize("b,as_bit", [(1, False), (2, False), (3, False), (4, False),
                                      (2, True), (3, True), (4, True)])
@pytest.mark.parametrize("pack", [False, True])
def test_gemm_algebra_exact(K, b, as_bit, pack):
    g = torch.Generator().manual_seed(K * 10 + b)
    W = rand_bitplanes(K, 9, b, g, as_bit)
    a = torch.randn(3, K, generator=g, dtype=torch.float64)
    out, st = lut_gemm(a, W, EXACT, pack)
    ref = a @ W.dequant()
    assert torch.allclose(out, ref, rtol=0, atol=1e-12 * (1 + ref.abs().max()))
    assert st.lookups == st.lut_steps * 3 * 9


@pytest.mark.parametrize("num", [HW, Numerics.make("fp16", "fp16"), Numerics.make("bf16", "fp32")],
                         ids=lambda n: n.label())
@pytest.mark.parametrize("as_bit", [False, True])
def test_gemm_vectorized_equals_scalar(num, as_bit):
    g = torch.Generator().manual_seed(7)
    W = rand_bitplanes(10, 5, 3, g, as_bit)
    a = torch.randn(2, 10, generator=g)
    out, _ = lut_gemm(a, W, num)
    assert out.dtype == num.acc_dtype
    assert torch.equal(out, lut_gemm_scalar(a, W, num))


@pytest.mark.parametrize("as_bit", [False, True])
def test_folded_order(as_bit):
    """WS reduction order (folds of `rows` steps + accumulator): equal to the
    sequential order bit for bit when one fold holds every step, exact in
    float64, and within FP32 rounding of it in the hardware formats."""
    g = torch.Generator().manual_seed(11)
    W = rand_bitplanes(64, 7, 4, g, as_bit)
    a = torch.randn(3, 64, generator=g)
    seq, st = lut_gemm(a, W, HW)
    assert torch.equal(lut_gemm_folded(a, W, st.lut_steps, HW), seq)
    folded = lut_gemm_folded(a, W, 8, HW)
    assert torch.allclose(folded, seq, rtol=1e-5, atol=1e-5)
    ex = lut_gemm_folded(a.double(), W, 8, EXACT)
    assert torch.allclose(ex, a.double() @ W.dequant(), rtol=0, atol=1e-10)


def test_as_bit_packing_saves_steps():
    """3-bit keys with 25% of channels at 4 bits, d = 128: packing puts the
    32 high-bit channels into 8 groups, so 32*3 + 8 = 104 LUT steps instead
    of 32*4 = 128."""
    C = 128
    s = torch.ones(C, 2, 4)
    alpha = torch.ones(C, 4)
    bits = torch.full((C,), 3)
    bits[torch.randperm(C, generator=torch.Generator().manual_seed(0))[:32]] = 4
    alpha[bits == 3, 3] = 0
    W = BitPlaneMatrix.from_pm1(s, alpha, torch.zeros(C), bits)
    a = torch.randn(1, C)
    _, packed = lut_gemm(a, W, HW, pack_as_bit=True)
    _, plain = lut_gemm(a, W, HW, pack_as_bit=False)
    assert packed.lut_steps == 32 * 3 + 8
    assert plain.lut_steps + plain.skipped_steps == 128


# ------------------------------------------------------- attention: Q·Kᵀ

def key_quantizer(keys_cal, q_cal, bits, method, as_frac):
    return calibrate_key_quantizer(keys_cal, bits, method, rounds=8, as_bit_frac=as_frac,
                                   q_energy=q_cal.pow(2).mean(0))


@pytest.mark.parametrize("method", ["bcuq", "bcq"])
@pytest.mark.parametrize("bits,as_frac", [(4, 0.0), (3, 0.0), (3, 0.25), (2, 0.25)])
def test_qk_matches_fake_quant(method, bits, as_frac):
    g = torch.Generator().manual_seed(bits)
    d, T = 64, 96
    keys_cal = synth_keys(512, d, g)
    q_cal = torch.randn(256, d, generator=g)
    kq = key_quantizer(keys_cal, q_cal, bits, method, as_frac)
    keys = synth_keys(T, d, g)
    q = torch.randn(8, d, generator=g)
    ref = qk_reference(q, keys, kq)
    # exact: same bit-planes, same algebra -> equal up to float64 rounding
    # (the reference dequantizes in float32, hence 1e-5)
    out, _ = qk_golden(q, keys, kq, EXACT)
    assert torch.allclose(out, ref, rtol=0, atol=1e-5 * ref.abs().max())
    # hardware formats: FP16 LUT entries, FP32 accumulation
    hw, _ = qk_golden(q, keys, kq, HW)
    rel = ((hw.double() - ref).norm() / ref.norm()).item()
    assert rel < 5e-3, rel


# -------------------------------------------------------- attention: P·V

@pytest.mark.parametrize("bits", [2, 3, 4])
def test_pv_matches_fake_quant(bits):
    g = torch.Generator().manual_seed(10 + bits)
    T, d = 200, 64
    v = torch.randn(T, d, generator=g) * torch.rand(T, 1, generator=g) * 3
    logits = torch.randn(4, T, generator=g) * 3
    p = torch.softmax(logits, -1)
    ref = pv_reference(p, v, bits)
    out, _ = pv_golden(p, v, bits, EXACT)
    assert torch.allclose(out, ref, rtol=0, atol=1e-5 * ref.abs().max())
    hw, _ = pv_golden(p, v, bits, HW)
    rel = ((hw.double() - ref).norm() / ref.norm()).item()
    assert rel < 5e-3, rel


def test_bitplanes_match_quantizers():
    """The BitPlaneMatrix built for the LUT path dequantizes to exactly what
    the perplexity runs use (omnilut.quant)."""
    from omnilut.quant.bcuq import fake_quant_bcuq
    g = torch.Generator().manual_seed(3)
    v = torch.randn(50, 64, generator=g)
    W = BitPlaneMatrix.from_values_bcuq(v, 3)
    assert torch.allclose(W.dequant(torch.float32), fake_quant_bcuq(v, 3, dim=-1), atol=1e-6)
    keys_cal = synth_keys(256, 64, g)
    kq = key_quantizer(keys_cal, torch.randn(64, 64, generator=g), 3, "bcq", 0.25)
    keys = synth_keys(40, 64, g)
    Wk = BitPlaneMatrix.from_keys(keys, kq)
    assert torch.equal(Wk.dequant(torch.float32).T, kq(keys))
