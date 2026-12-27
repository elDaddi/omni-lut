"""E1 / E2 decode hardware golden model (omnilut/lut/golden_model/elastic_hw.py)
against the software rules of omnilut/elastic.py."""
import types

import pytest
import torch

from omnilut.elastic import tier_matrix
from omnilut.lut.golden_model import BitPlaneMatrix, lut_gemm
from omnilut.lut.golden_model.bqu import tse
from omnilut.lut.golden_model.elastic_hw import (
    TierPolicy, exp_shift, key_rows, skip_unit_final, software_rule_keep, synthetic_case, tier_order,
    value_alpha_row)
from omnilut.lut.numerics import EXACT

POLICIES = {
    "kv3_sink8_r64x4": (TierPolicy(3, 1, 8, [[64, 4]]), 3),               # E1 r64 (paper deck)
    "kv3_sink8_r16x5_r64x4": (TierPolicy(3, 1, 8, [[16, 5], [64, 4]]), 3),
    "kv4_s4x5_r16x6_o3": (TierPolicy(4, 4, 5, [[16, 6]], old_planes=3), 4),  # auto-tune pick
    "auto_b4_s1x8_r16x6_o3": (TierPolicy(4, 1, 8, [[16, 6]], old_planes=3), 4),          # auto-tuned (LLaMA2-7B 3.15 bits)
    "auto_b4_s4x8_r16x6_r64x5_o3": (TierPolicy(4, 4, 8, [[16, 6], [64, 5]], old_planes=3), 4),  # auto-tuned (3.21 bits)
}


def _cfg(p: TierPolicy):
    return types.SimpleNamespace(k_bits=p.k_bits, e1_prompt_tokens=0, e1_old_planes=p.old_planes, e1_recent=p.recent,
                                 e1_sink_tokens=p.sink_tokens, e1_sink_planes=p.sink_planes)


@pytest.mark.parametrize("name", list(POLICIES))
def test_offsets_match_software_tiers(name):
    p, _ = POLICIES[name]
    for T in (1, 2, 4, 5, 15, 16, 17, 70, 130):
        assert torch.equal(p.offsets(T), tier_matrix(_cfg(p), T)[T - 1]), T


def test_tier_order_is_planes_then_position():
    p = TierPolicy(3, 2, 4, [[16, 4], [64, 4], [256, 3]], old_planes=3)
    T = 400
    iv = p.intervals(T)
    walk = [s for n, _ in tier_order(p) for s in range(*iv[n])]
    d = p.offsets(T)
    assert walk == sorted(range(T), key=lambda s: (-int(d[s]), s))


def test_key_rows_pad_each_bit_class():
    C, W = 13, 6
    bits = torch.tensor([3, 4, 3, 3, 4, 3, 4, 3, 3, 3, 4, 3, 3])
    rows = key_rows(torch.rand(C, W), torch.randn(C), bits)
    assert rows.Kp % 4 == 0
    gb = rows.bits.view(-1, 4)
    assert (gb == gb[:, :1]).all()                       # every group has one bit width
    assert sorted(rows.perm[rows.perm >= 0].tolist()) == list(range(C))


@pytest.mark.parametrize("name", list(POLICIES))
@pytest.mark.parametrize("method", ["bcq", "bcuq"])
def test_skip_matches_software_rule(name, method):
    """One test per token at its last tested plane, max over all tokens ==
    the software's test after every plane with the max over survivors."""
    pol, vb = POLICIES[name]
    total = mism = 0
    for seed, T, qs in [(0, 300, 6.0), (1, 260, 3.0), (2, 200, 10.0)]:
        c, x = synthetic_case(seed, T, pol, vb, method=method, q_scale=qs)
        ref_keep, ref_s = software_rule_keep(x["q"].float(), x["k_signs"], x["full"].to(torch.float16).float(),
                                             x["bits"], pol.offsets(T), x["bmax_layer"], x["tau"])
        total += T
        mism += int((c.keep != ref_keep).sum())
        # scores: the hardware adds q.zp (plane 0 LUT) and rounds in FP16/FP32
        zdot = (x["q"].double() * x["kq"].zp.half().double()).sum()
        err = (c.scores.double() - ref_s - zdot).abs().max().item()
        assert err < 0.05 * (ref_s.abs().max().item() + 1), err
        assert c.keep.any()
    assert mism <= total * 0.002, f"{mism} of {total} decisions differ"


@pytest.mark.parametrize("name", list(POLICIES))
@pytest.mark.parametrize("method", ["bcq", "bcuq"])
def test_final_rule_skips_at_least_the_same_tokens(name, method):
    """score < best - tau (final score) holds for every token the bound rule
    skips: score <= s + U < max(s - U) - tau <= best - tau."""
    pol, vb = POLICIES[name]
    more = 0
    for seed, T, qs in [(0, 300, 6.0), (1, 260, 3.0), (2, 200, 10.0)]:
        c, x = synthetic_case(seed, T, pol, vb, method=method, q_scale=qs)
        keep, M, th = skip_unit_final(c.scores, x["tau"])
        assert not (keep & ~c.keep).any()
        assert keep[c.scores.argmax()] and M == c.scores.max()
        more += int((c.keep & ~keep).sum())
    assert more > 0


def test_skipping_happens_and_keeps_the_top_tokens():
    pol, vb = POLICIES["kv3_sink8_r64x4"]
    c, _ = synthetic_case(1, 400, pol, vb, q_scale=8.0)
    assert 0 < int((~c.keep).sum()) < 400
    top = torch.argsort(c.scores, descending=True)[:5]
    assert c.keep[top].all()
    assert float(c.p16.float().sum()) == pytest.approx(1.0, abs=2e-3)
    assert (c.p16[~c.keep] == 0).all()


def test_value_extension_alphas_equal_bqu():
    """The core's exponent shift of the last native alpha == the BQU's
    extension alphas delta * 2^(b-2-i) (normal deltas)."""
    x = torch.randn(64, 64).half()
    for vb, Wv in [(3, 8), (4, 6), (2, 7)]:
        _, _, alpha = tse(x, vb, Wv, planes=Wv)
        for t in range(64):
            row = value_alpha_row(alpha[t, :vb], vb, Wv, Wv)
            assert torch.equal(row, alpha[t]), (vb, t)
    assert exp_shift(torch.tensor(2.0 ** -14, dtype=torch.float16), 3).item() == 2.0 ** -17
    assert exp_shift(torch.tensor(3 * 2.0 ** -24, dtype=torch.float16), 1).item() == 2 * 2.0 ** -24  # RNE tie


def test_no_tiers_no_skip_is_plain_omni_lut():
    """E1 off (one tier, native planes) and tau = inf: scores == q . K_hat and
    the P.V output == plain lut_gemm on all tokens."""
    pol = TierPolicy(3)
    c, x = synthetic_case(3, 64, pol, 3, tau=float("inf"))
    assert c.keep.all() and c.ring is None and len(c.taps) == 1
    khat = x["kq"].zp.half().double() + (torch.where(x["k_signs"], 1.0, -1.0).double()
                                         * x["full"].half().double()).sum(-1)
    ref = khat @ x["q"].double()
    assert (c.scores.double() - ref).abs().max() < 1e-2
    W = BitPlaneMatrix(x["v_signs"][:, :, :3], x["v_alpha_bqu"][:, :3], x["v_zp"],
                       torch.full((64,), 3))
    out, _ = lut_gemm(c.p16[None], W, pack_as_bit=False)
    assert torch.equal(out, c.out)


def test_pv_matches_float64_reference():
    pol, vb = POLICIES["kv3_sink8_r16x5_r64x4"]
    c, x = synthetic_case(4, 200, pol, vb, q_scale=6.0)
    out64, _ = lut_gemm(c.pv_a, c.pv_matrix, EXACT, pack_as_bit=False)
    ref = c.pv_a.double() @ c.pv_matrix.dequant()
    assert (out64 - ref).abs().max() < 1e-9
    assert (c.out.double() - ref).abs().max() < 2e-3 * ref.abs().max()


def test_prefill_reads_a_prefix_of_the_stored_planes():
    """Prefill of a 4-plane code with 3 planes: the WS datapath (golden.lut_gemm_folded) with the
    step list cut to the first planes gives the scores of the software's truncated keys."""
    from omnilut.elastic import decode_keys
    from omnilut.lut.golden_model import BitPlaneMatrix, lut_gemm_folded
    from omnilut.lut.numerics import HW
    from omnilut.quant.key_channel import calibrate_key_quantizer
    torch.manual_seed(0)
    k = torch.randn(200, 64) * torch.linspace(0.5, 3, 64)
    kq = calibrate_key_quantizer(k, 4, method="bcq", as_bit_frac=0.25, q_energy=torch.rand(64))
    full = BitPlaneMatrix.from_keys(k[:32], kq)
    q = torch.randn(8, 64)
    keep = torch.arange(full.b_max - 1)[None] < full.bits[:, None] - 1
    cut = BitPlaneMatrix(full.signs[..., :-1], full.alpha[:, :-1] * keep, full.zp, full.bits - 1)
    out = lut_gemm_folded(q, cut, 32, HW).double()
    want = q.double() @ decode_keys(k[None, :32], kq, torch.zeros(64, 0), [-1])[-1][0].double().T
    assert (out - want).norm() / want.norm() < 2e-3
