"""E3 follow-up: golden test vectors for the per-table block floating point
LUT option (lgu/rac/pe #(.INT_LUT(1), .EB, .AB, .BFP_S)), from
software/omnilut/lut/lut_formats.py lut_gemm_bfp.

    python hardware/scripts/export_bfp_vectors.py            # EB 16, S 8, AB 32

-> results/test_vectors/bfp_eb<EB>_s<S>/<case>/ with the files of
export_e4_vectors.py (tb_pe_row reads them), where lsb.hex is the row's floor
grid, acc.hex / out.hex are integers on that grid, and shamt.hex holds the
LGU's shift per (step, row). Same synthetic cases as the FP16 vectors.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # hardware/
sys.path[:0] = [HW, os.path.join(os.path.dirname(HW), "software")]

import torch  # noqa: E402

from omnilut.lut.golden_model.golden import prepare  # noqa: E402
from omnilut.lut.lut_formats import lut_gemm_bfp  # noqa: E402
from omnilut.lut.pe_rac import pattern_bits  # noqa: E402
from scripts.export_e4_vectors import ihex  # noqa: E402
from scripts.export_test_vectors import make_cases, to_hex, write_lines  # noqa: E402


def export_case(out_dir, name, a, W, desc, eb, S, ab):
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    out, acc, floor, tr = lut_gemm_bfp(a, W, eb, S, ab)
    ap, Wp, _ = prepare(a, W, True)
    M, Kp = ap.shape
    N, b = Wp.shape[1], Wp.b_max
    write_lines(os.path.join(d, "a.hex"), to_hex(ap, torch.float16))
    write_lines(os.path.join(d, "alpha.hex"), to_hex(Wp.alpha, torch.float16))
    write_lines(os.path.join(d, "zp.hex"), to_hex(Wp.zp, torch.float16))
    write_lines(os.path.join(d, "bits.txt"), [str(v) for v in Wp.bits.tolist()])
    signs, tabs, accs, steps, shs = [], [], [], [], []
    for t in tr:
        g, i = t["group"], t["plane"]
        signs += [f"{v:x}" for v in pattern_bits(Wp.signs[g * 4:(g + 1) * 4, :, i].T).tolist()]
        h = ihex(t["table"], eb)
        tabs += [" ".join(h[m * 16:(m + 1) * 16]) for m in range(M)]
        h = ihex(t["acc"], 32)
        accs += [" ".join(h[m * N:(m + 1) * N]) for m in range(M)]
        shs += [f"{v:x}" for v in t["shamt"].tolist()]
        steps.append(f"{g} {i}")
    write_lines(os.path.join(d, "signs.hex"), signs)
    write_lines(os.path.join(d, "lut16.hex"), tabs)
    write_lines(os.path.join(d, "shamt.hex"), shs)
    write_lines(os.path.join(d, "acc.hex"), accs)
    write_lines(os.path.join(d, "out.hex"), ihex(acc, 32))
    write_lines(os.path.join(d, "lsb.hex"), ihex(floor, 8))
    write_lines(os.path.join(d, "out_fp32.hex"), to_hex(out, torch.float32))
    write_lines(os.path.join(d, "steps.txt"), steps)
    n_groups = sum(1 for s in steps if s.endswith(" 0"))
    write_lines(os.path.join(d, "dims.txt"), [f"{M} {Kp} {N} {b} {len(steps)} {n_groups}"])
    ref = a.double() @ W.dequant()
    meta = dict(case=name, description=desc, M=M, N=N, eb=eb, shift=S, acc_bits=ab,
                floor=floor.tolist(), max_shamt=max(int(t["shamt"].max()) for t in tr),
                rel_error_vs_float64=((out.double() - ref).norm() / ref.norm()).item())
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eb", type=int, default=16)
    ap.add_argument("--shift", type=int, default=8)
    ap.add_argument("--ab", type=int, default=32)
    ap.add_argument("--out", default="results/test_vectors")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = os.path.join(args.out, f"bfp_eb{args.eb}_s{args.shift}")
    for name, (a, W, desc) in make_cases(args.seed).items():
        m = export_case(out, name, a, W, desc, args.eb, args.shift, args.ab)
        print(f"{name:26s} M={m['M']:2d} N={m['N']:4d} max shift {m['max_shamt']:2d} "
              f"rel.err {m['rel_error_vs_float64']:.2e}")


if __name__ == "__main__":
    main()
