"""E10 (extension): RTL checks for the mantissa-limited scale path
(lgu #(.ALPHA_MB(m)), fp_mul #(.BW(m))). Off-by-default option; the normal
regression is hardware/scripts/run_rtl_tests.py.

    python hardware/scripts/run_e10_rtl_tests.py              # m = 3 and 2 (~4 min)
    python hardware/scripts/run_e10_rtl_tests.py --mant 3

Checks, for each m:
  1. fp_mul BW=m vs the full FP16 multiplier on every on-grid b (tb_fp_mul_e10)
  2. LGU, one PE row (LGU + 4 PEs) and the small core (4x2x8, OS-V and WS)
     with ALPHA_MB=m against the golden model on E10 vectors
     (hardware/scripts/export_e10_vectors.py -> results/test_vectors/e10_m<m>/)
  3. negative control: the E10 LGU on the ordinary (full-precision alpha)
     vectors must FAIL, so the checks see the dropped bits
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.run_rtl_tests import (ARRAY, BUILD, FP, LUT, ROOT, RTL, SMALL, VEC, compile_tb, rel, sim)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mant", type=int, nargs="+", default=[3, 2])
    ap.add_argument("--na", type=int, default=1000, help="random a values per on-grid b in check 1")
    args = ap.parse_args()
    os.makedirs(BUILD, exist_ok=True)
    tb = lambda f: os.path.join(RTL, "tb", f)
    fp_mul = [os.path.join(RTL, "fp", "fp_mul.v")]
    jobs, expect_fail = [], set()
    for m in args.mant:
        d = os.path.join(VEC, f"e10_m{m}")
        if not glob.glob(os.path.join(d, "*", "lut16.hex")):
            subprocess.run([sys.executable, "hardware/scripts/export_e10_vectors.py", "--mant", str(m)],
                           cwd=ROOT, check=True)
        cases = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(d, "*", "dims.txt")))
        v = compile_tb(f"tb_fp_mul_e10_m{m}", tb("tb_fp_mul_e10.v"), fp_mul, params=dict(BW=m, NA=args.na))
        jobs.append((f"fp_mul BW={m}", v))
        v = compile_tb(f"tb_lgu_e10_m{m}", tb("tb_lgu.v"), [LUT[0]] + FP, params=dict(ALPHA_MB=m))
        jobs += [(f"lgu m={m} " + os.path.basename(c), v, "+dir=" + rel(c)) for c in cases]
        v = compile_tb(f"tb_pe_row_e10_m{m}", tb("tb_pe_row.v"), LUT + FP, params=dict(ALPHA_MB=m))
        jobs += [(f"pe_row m={m} " + os.path.basename(c), v, "+dir=" + rel(c)) for c in cases]
        v = compile_tb(f"tb_core_small_e10_m{m}", tb("tb_core.v"), ARRAY + LUT + FP,
                       params=dict(SMALL, ACC_DEPTH=512, ALPHA_MB=m))      # 4096 outputs on 32 lanes in OS-V
        for c in cases:
            for mode in ("osv", "ws"):
                jobs.append((f"core 4x2x8 {mode:3s} m={m} " + os.path.basename(c), v,
                             "+dir=" + rel(c), "+mode=" + mode))
        # negative control on the ordinary vectors (full-precision alphas)
        neg = os.path.join(VEC, "unit_k16_n8_b4")
        if os.path.exists(os.path.join(neg, "lut16.hex")):
            name = f"lgu m={m} full-precision alphas (must FAIL)"
            jobs.append((name, os.path.join(BUILD, f"tb_lgu_e10_m{m}.vvp"), "+dir=" + rel(neg)))
            expect_fail.add(name)

    fails = 0
    for name, vvp, *simargs in jobs:
        ok, lines, dt = sim(vvp, *simargs)
        good = (not ok) if name in expect_fail else ok
        fails += not good
        print(f"{'PASS' if good else 'FAIL'}  {name:52s} {dt:5.1f}s  "
              f"{lines[-1].split(': ', 1)[-1] if lines else '(no result)'}")
    print(f"\n{len(jobs) - fails}/{len(jobs)} checks passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
