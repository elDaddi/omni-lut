"""Test vectors for the option ZP_END (zero point added once at the end).

    python hardware/scripts/export_zp_end_vectors.py

Same data as export_test_vectors.py, with plane-major steps and the results of
software/omnilut/lut/golden_model/zp_end.py. Folders results/test_vectors/zp_end/<case>/:
a, alpha, zp, signs, steps, dims as in export_test_vectors.py, and
    out.hex            OS-V
    out_ws_r<R>.hex    WS, R PE rows;  out_ovl_r<R>.hex: WS with overlapped folds
    out_osv_nozp.hex, out_ws_nozp.hex   zero point left out (Q·Kᵀ; one scale set, WS with 32 rows)
"""
from __future__ import annotations

import os

import torch
from export_test_vectors import BitPlaneMatrix, HW, make_cases, sets_cases, to_hex, write_lines  # sets sys.path

from omnilut.lut.golden_model.golden import pattern_bits, prepare
from omnilut.lut.golden_model.zp_end import lut_gemm_zp_end, lut_gemm_zp_end_sets, plane_major_steps

OUT = os.path.join(os.path.dirname(HW), "results", "test_vectors", "zp_end")
F16, F32 = torch.float16, torch.float32


def export(name, a, sets, rows):
    d = os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    ps = [prepare(a, W, True) for W in sets]
    ap, W0 = ps[0][0], ps[0][1]
    steps = plane_major_steps(W0)
    signs = torch.cat([p[1].signs for p in ps], 1)
    put = lambda f, lines: write_lines(os.path.join(d, f), lines)
    put("a.hex", to_hex(ap, F16))
    put("alpha.hex", sum([to_hex(p[1].alpha, F16) for p in ps], []))
    put("zp.hex", sum([to_hex(p[1].zp, F16) for p in ps], []))
    put("signs.hex", [f"{v:x}" for g, i in steps for v in pattern_bits(signs[4 * g:4 * g + 4, :, i].T).tolist()])
    put("steps.txt", [f"{g} {i}" for g, i in steps])
    put("out.hex", to_hex(lut_gemm_zp_end_sets(a, sets), F32))
    for R in rows:
        put(f"out_ws_r{R}.hex", to_hex(lut_gemm_zp_end_sets(a, sets, rows=R), F32))
        put(f"out_ovl_r{R}.hex", to_hex(lut_gemm_zp_end_sets(a, sets, rows=R, overlap=True), F32))
    if len(sets) == 1:
        put("out_osv_nozp.hex", to_hex(lut_gemm_zp_end(a, sets[0], use_zp=False), F32))
        put("out_ws_nozp.hex", to_hex(lut_gemm_zp_end(a, sets[0], rows=32, use_zp=False), F32))
    put("dims.txt", [f"{ap.shape[0]} {ap.shape[1]} {signs.shape[1]} {W0.b_max} {len(steps)} {ap.shape[1] // 4} {len(sets)}"])


def more_cases():
    """Long enough for several folds after plane 0, and many tokens (no extra fold)."""
    g = torch.Generator().manual_seed(7)
    for name, M, K, N, b in [("pv_tile_like", 48, 128, 16, 4), ("tight_overlap", 33, 160, 16, 2),
                          ("edge_overlap", 40, 160, 16, 2)]:
        v = torch.randn(K, N, generator=g) * 3 * torch.rand(K, 1, generator=g) + torch.randn(K, 1, generator=g)
        yield name, torch.softmax(3 * torch.randn(M, K, generator=g), -1), [BitPlaneMatrix.from_values_bcuq(v, b)], (32, 4)


def main():
    for name, (a, W, _) in make_cases(0).items():
        export(name, a, [W], (32, 4))
    for name, rows, a, sets, _ in sets_cases(0):
        export("sets_" + name, a, sets, (rows,))
    for c in more_cases():
        export(*c)
    print("written to", OUT)


if __name__ == "__main__":
    main()
