"""E4 (extension): fixed-point LUT entries + integer RAC golden model."""
import os
import sys

import pytest
import torch

from omnilut.lut.fixed import (FP16, FixedPoint, ceil_log2, choose_lsb, fix, int_read, lut_gemm_fixed,
                               preinv_pattern, preinv_table16, to_fp32, weight_bound, wrap)
from omnilut.lut.golden_model import BitPlaneMatrix, lut_gemm
from omnilut.lut.golden_model.golden import GROUP, prepare


def case(seed=0, M=3, K=13, N=7, b=4, zp_scale=1.0):
    g = torch.Generator().manual_seed(seed)
    s = torch.randint(0, 2, (K, N, b), generator=g) * 2 - 1
    alpha = torch.rand(K, b, generator=g) * 2.0 ** -torch.arange(b)
    bits = torch.randint(2, b + 1, (K,), generator=g)
    alpha[torch.arange(b)[None, :] >= bits[:, None]] = 0
    W = BitPlaneMatrix.from_pm1(s, alpha, torch.randn(K, generator=g) * zp_scale, bits)
    return torch.randn(M, K, generator=g) * 3, W


def test_fix_and_ceil_log2():
    x = torch.tensor([[0.5, 1.5, 2.5, -2.5, -0.5, 3.0]])
    assert fix(x, torch.tensor([0])).tolist() == [[0, 2, 2, -2, 0, 3]]          # half to even
    assert fix(torch.tensor([[1.0]]), torch.tensor([-3])).item() == 8
    assert ceil_log2(torch.tensor([1.0, 1.5, 2.0, 0.25, 0.3])).tolist() == [0, 1, 1, -2, -1]
    assert wrap(torch.tensor([128, -129, 5]), 8).tolist() == [-128, 127, 5]
    assert to_fp32(torch.tensor([[3]]), torch.tensor([-1])).item() == 1.5


def scalar_e4(a, W, lsb):
    """Independent scalar version of the integer datapath (products converted)."""
    ap, Wp, _ = prepare(a, W, True)
    M, Kp = ap.shape
    N, b = Wp.shape[1], Wp.b_max
    out = torch.zeros(M, N, dtype=torch.long)
    for m in range(M):
        L = lsb[m:m + 1]
        for g in range(Kp // GROUP):
            ks = range(g * GROUP, (g + 1) * GROUP)
            for i in range(b):
                if max(int(Wp.bits[k]) for k in ks) <= i:
                    continue
                c = [int(fix((ap[m, k].half() * Wp.alpha[k, i].half()).reshape(1, 1), L)) for k in ks]
                t = [int(fix((ap[m, k].half() * Wp.zp[k].half()).reshape(1, 1), L)) for k in ks]
                for n in range(N):
                    v = sum(c[j] if Wp.signs[k, n, i] else -c[j] for j, k in enumerate(ks))
                    if i == 0:
                        v += (t[0] + t[1]) + (t[2] + t[3])
                    out[m, n] += v
    return out


@pytest.mark.parametrize("eb", [8, 12, 16, 24])
def test_integer_datapath_matches_scalar(eb):
    a, W = case(eb)
    fx = FixedPoint(eb, 32)
    out, acc, st = lut_gemm_fixed(a, W, fx)
    assert st.entry_overflow == 0 and st.out_overflow == 0
    assert torch.equal(acc, scalar_e4(a, W, st.lsb))
    assert torch.equal(out, to_fp32(acc, st.lsb))


@pytest.mark.parametrize("rule", ["bound", "oracle"])
def test_bound_never_overflows(rule):
    for seed in range(5):
        a, W = case(seed, zp_scale=5.0)
        for eb in (6, 8, 16):
            _, _, st = lut_gemm_fixed(a, W, FixedPoint(eb, 40, lsb_rule=rule))
            assert st.entry_overflow == 0
            assert st.max_entry < (1 << (eb - 1))


def test_bound_rule_is_upper_bound():
    a, W = case(1)
    lb = choose_lsb(a, W, FixedPoint(16, 32, lsb_rule="bound"))
    lo = choose_lsb(a, W, FixedPoint(16, 32, lsb_rule="oracle"))
    assert (lb >= lo).all()
    assert weight_bound(W) > 0


def test_error_shrinks_with_width_and_beats_fp16_when_wide():
    a, W = case(2, M=4, K=64, N=32)
    ref = a.double() @ W.dequant()
    o16, _ = lut_gemm(a, W, FP16)
    errs = []
    for eb in (10, 14, 18, 24):
        out, _, _ = lut_gemm_fixed(a, W, FixedPoint(eb, 48))
        errs.append(((out.double() - ref).norm() / ref.norm()).item())
    assert errs == sorted(errs, reverse=True)
    assert errs[-1] <= ((o16.double() - ref).norm() / ref.norm()).item()


def test_wrap_is_harmless_when_the_result_fits():
    a, W = case(3, K=64, N=16)
    _, acc64, st = lut_gemm_fixed(a, W, FixedPoint(16, 64))
    need = int(acc64.abs().max()).bit_length() + 1
    _, accw, stw = lut_gemm_fixed(a, W, FixedPoint(16, need))
    assert stw.out_overflow == 0 and torch.equal(acc64, accw)


def test_entries_variant_runs():
    a, W = case(4)
    out, _, st = lut_gemm_fixed(a, W, FixedPoint(16, 32, convert="entries"))
    ref = a.double() @ W.dequant()
    assert st.entry_overflow == 0
    assert ((out.double() - ref).norm() / ref.norm()).item() < 1e-2


def test_preinv_read_equals_plain_read():
    g = torch.Generator().manual_seed(0)
    e = torch.randint(-1000, 1000, (2, 8), generator=g)
    z = torch.randint(-50, 50, (2,), generator=g)
    k = torch.arange(8)
    full = torch.cat([-e[:, (~k) & 7], e], -1) + z[:, None]
    half = torch.cat([e, torch.zeros_like(e)], -1)
    pats = torch.arange(16)
    pp = preinv_pattern(pats)
    assert torch.equal(preinv_pattern(pp), pats)                      # involution
    # PREINV RAC: idx = first ? p' : {0, p'[2:0]}, negate when !first and s0 == 0
    for first, tab in ((True, full), (False, half)):
        t2 = preinv_table16(tab) if first else tab
        v = t2.index_select(-1, pp) if first else t2.index_select(-1, pp & 7)
        if not first:
            v = torch.where(((pp >> 3) & 1 == 1)[None, :], v, -v)
        assert torch.equal(v, int_read(tab, pats, first))


def test_accuracy_script_measure_smoke():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))
    import e4_accuracy as ea
    a, W = case(5, M=2, K=32, N=8)
    acc = ea.Acc()
    ea.measure("AW", a, W, None, acc, [12, 16], ["bound"])
    assert acc.mean(("AW", "fp16"), "err") < 1e-2
    assert acc.mean(("AW", "e4-bound-16"), "err") < 1e-2
    Wb, x = ea.weight_bitplanes(torch.randn(64, 256), cols=128)
    assert Wb.shape == (64, 128)
    assert ((Wb.dequant().float() - x).norm() / x.norm()) < 0.2
