"""Option ZP_END: 8 LUT entries on every plane, the zero point's part added once at the end."""
import pytest
import torch

from omnilut.lut.golden_model import BitPlaneMatrix
from omnilut.lut.golden_model.golden import lut_gemm_folded
from omnilut.lut.golden_model.zp_end import lut_gemm_zp_end, plane_major_steps


def case(M=5, K=64, N=24, bits=4, seed=3):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(K, N, generator=g) * 0.3 + 0.2
    return torch.randn(M, K, generator=g), BitPlaneMatrix.from_values_bcuq(w, bits)


def exact(a, W, zp=True):
    w = (W.signs.double() * 2 - 1 if W.signs.dtype == torch.bool or W.signs.min() >= 0 else W.signs.double())
    v = torch.einsum("knb,kb->kn", w, W.alpha.double())
    return a.half().double() @ (v + (W.zp.double().reshape(-1, 1) if zp else 0))


@pytest.mark.parametrize("rows,overlap", [(None, False), (8, False), (8, True), (32, False), (32, True)])
def test_same_result_as_the_default_up_to_rounding(rows, overlap):
    a, W = case()
    new, old, ref = lut_gemm_zp_end(a, W, rows=rows, overlap=overlap), lut_gemm_folded(a, W, rows or 32), exact(a, W)
    assert (new - ref).norm() / ref.norm() < 2e-3
    assert (new - ref).norm() < 2 * (old - ref).norm()


def test_zero_point_left_out_shifts_every_output_of_a_token_equally():
    a, W = case()
    d = lut_gemm_zp_end(a, W).double() - lut_gemm_zp_end(a, W, use_zp=False).double()
    assert (d - d.mean(1, keepdim=True)).abs().max() < 1e-4
    s = [torch.softmax(lut_gemm_zp_end(a, W, use_zp=z).double(), 1) for z in (True, False)]
    assert (s[0] - s[1]).abs().max() < 1e-4


def test_plane_0_comes_first():
    _, W = case()
    assert [i for _, i in plane_major_steps(W)] == [i for i in range(4) for _ in range(16)]
