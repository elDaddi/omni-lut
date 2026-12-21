"""E3 follow-up: RTL checks for the per-table block floating point LUT option
(INT_LUT = 1, BFP_S > 0: lgu.v exponent + shift, rac.v shifted add) against
software/omnilut/lut/lut_formats.py lut_gemm_bfp (vectors from
hardware/scripts/export_bfp_vectors.py). Off by default.

    python hardware/scripts/run_bfp_rtl_tests.py          # EB 16, S 8, AB 32, ~1 min

Checks: one PE row (LGU + 4 PEs of 32 RACs, OS-V and WS, every partial sum)
for every synthetic case with N <= 128; negative control (must FAIL): the
plain E3 RTL (BFP_S = 0) on the BFP vectors.
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.run_rtl_tests import BUILD, FP, LUT, ROOT, RTL, VEC, compile_tb, rel, sim  # noqa: E402

FIX = [os.path.join(RTL, "fix", f) for f in ("fp16_to_fix.v", "fix_to_fp32.v")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eb", type=int, default=16)
    ap.add_argument("--shift", type=int, default=8)
    ap.add_argument("--ab", type=int, default=32)
    args = ap.parse_args()
    os.makedirs(BUILD, exist_ok=True)
    d = os.path.join(VEC, f"bfp_eb{args.eb}_s{args.shift}")
    if not glob.glob(os.path.join(d, "*", "shamt.hex")):
        subprocess.run([sys.executable, "hardware/scripts/export_bfp_vectors.py", "--eb", str(args.eb),
                        "--shift", str(args.shift), "--ab", str(args.ab)], cwd=ROOT, check=True)
    cases = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(d, "*", "shamt.hex"))
                   if int(open(os.path.join(os.path.dirname(p), "dims.txt")).read().split()[2]) <= 128)
    tb = os.path.join(RTL, "tb", "tb_pe_row.v")
    tag = f"eb{args.eb}_s{args.shift}"
    prm = dict(INT_LUT=1, EB=args.eb, AB=args.ab, BFP_S=args.shift)
    v = compile_tb(f"tb_pe_row_bfp_{tag}", tb, LUT + FP + FIX, params=prm)
    jobs = [(f"pe_row bfp {tag} " + os.path.basename(c), v, "+dir=" + rel(c)) for c in cases]
    v0 = compile_tb(f"tb_pe_row_bfp0_{tag}", tb, LUT + FP + FIX, params=dict(prm, BFP_S=0))
    neg = "pe_row plain E3 RTL on BFP vectors (must FAIL)"
    jobs.append((neg, v0, "+dir=" + rel(os.path.join(d, "pv_bcuq_v4_decode"))))
    ok = 0
    for name, vvp, *plus in jobs:
        passed, lines, secs = sim(vvp, *plus)
        msg = lines[-1] if lines else "(no output)"
        good = (not passed) if name == neg else passed
        ok += good
        print(f"{'PASS' if good else 'FAIL'}  {name:55s} {secs:5.1f}s  {msg}", flush=True)
    print(f"\n{ok}/{len(jobs)} checks passed")
    sys.exit(0 if ok == len(jobs) else 1)


if __name__ == "__main__":
    main()
