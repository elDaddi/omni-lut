"""E3 follow-up: LUT entry formats (omnilut/lut/lut_formats.py)."""
import torch

from omnilut.lut.fixed import FixedPoint, lut_gemm_fixed
from omnilut.lut.golden_model import BitPlaneMatrix
from omnilut.lut.lut_formats import (LutFormat, lut_gemm_bfp, lut_gemm_format, parse_format,
                                     round_minifloat)


def _pv(T=200, D=32, M=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(T, D, generator=g)
    W = BitPlaneMatrix.from_values_bcuq(v, 4)
    lg = torch.randn(M, T, generator=g) * 2
    lg[:, 0] += 8                                      # sink
    return torch.softmax(lg, -1), W


def _rel(o, a, W):
    ref = a.double() @ W.dequant()
    return float((o.double() - ref).norm() / ref.norm())


def test_row_equals_e3_golden():
    a, W = _pv()
    for eb in (16, 24):
        for rule in ("bound", "oracle"):
            o1, _, _ = lut_gemm_fixed(a, W, FixedPoint(eb, 64, lsb_rule=rule))
            o2, st = lut_gemm_format(a, W, LutFormat("row", eb, rule))
            assert torch.equal(o1, o2) and st.entry_overflow == 0


def test_bfp_vectorized_equals_step_golden():
    a, W = _pv(seed=1)
    for eb, s in ((16, 8), (12, 4)):
        o1, st = lut_gemm_format(a, W, LutFormat("bfp", eb, share="table", shift=s))
        o2, _, _, tr = lut_gemm_bfp(a, W, eb, s, 64)
        assert torch.equal(o1, o2)
        assert st.entry_overflow == 0 and st.max_shift <= s
        assert all(int(t["table"].abs().max()) < (1 << (eb - 1)) for t in tr)


def test_bfp_beats_row_on_sink_rows():
    a, W = _pv(seed=2)
    row = _rel(lut_gemm_format(a, W, LutFormat("row", 16))[0], a, W)
    bfp = _rel(lut_gemm_format(a, W, LutFormat("bfp", 16, shift=8))[0], a, W)
    r24 = _rel(lut_gemm_format(a, W, LutFormat("row", 24))[0], a, W)
    assert bfp < row / 3 and bfp < 3 * r24


def test_split_zero_is_row():
    a, W = _pv(seed=3)
    o1, _ = lut_gemm_format(a, W, LutFormat("row", 16))
    o2, _ = lut_gemm_format(a, W, LutFormat("split", 16, split=0))
    assert torch.equal(o1, o2)


def test_minifloat_rounding():
    x = torch.tensor([1.0, 1.1, 0.75, -3.0, 1e-9, 7.9], dtype=torch.float64)
    y = round_minifloat(x, torch.tensor(3), 4, 3)        # binades up to [4, 8)
    assert torch.equal(y[:4], torch.tensor([1.0, 1.125, 0.75, -3.0], dtype=torch.float64))
    assert y[4] == 0 and y[5] == 7.5                     # flush tiny, clamp at the top
    a, W = _pv(seed=4)
    f16 = _rel(lut_gemm_format(a, W, LutFormat("fp16"))[0], a, W)
    e5m10 = _rel(lut_gemm_format(a, W, parse_format("mf:5:10"))[0], a, W)
    e4m3 = _rel(lut_gemm_format(a, W, parse_format("mf:4:3"))[0], a, W)
    assert e5m10 < 2 * f16 and e4m3 > 10 * f16


def test_parse_labels():
    for s in ("fp16", "row:bound:24", "row:tight:16", "split:bound:20", "bfp:table:16:8",
              "bfp:block8:16:8", "mf:4:3"):
        assert parse_format(s).label()



def test_pclass_one_class_equals_row():
    a, W = _pv()
    for rule in ("bound", "tight", "oracle"):
        o1, _ = lut_gemm_format(a, W, LutFormat("row", 16, rule))
        o2, _ = lut_gemm_format(a, W, parse_format(f"pclass:{rule}:16:1:8"))
        assert torch.equal(o1, o2)


def test_pclass_and_expb_safe_and_better():
    a, W = _pv(T=512)
    e_row = _rel(lut_gemm_format(a, W, LutFormat("row", 16, "bound"))[0], a, W)
    for f in ("pclass:bound:16:2:8", "pclass:bound:16:4:4", "pclass:expb:16:3:6", "row:expb:16"):
        o, st = lut_gemm_format(a, W, parse_format(f))
        assert st.entry_overflow == 0 and st.out_bits <= 32
        assert _rel(o, a, W) <= e_row * 1.001
    assert _rel(lut_gemm_format(a, W, parse_format("pclass:bound:16:4:4"))[0], a, W) < 0.5 * e_row
