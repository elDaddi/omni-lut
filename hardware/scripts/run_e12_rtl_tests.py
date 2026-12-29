"""E1 / E2 (extensions): RTL checks for the elastic bit-plane decode and
value-row skipping hardware (lut_core E12 = 1, e2_bound, e2_skip, e12_walk,
fp16_exp_shift, BQU VEXT = 1; E1's own BQU and cache writer: run_bqu_loop_tests.py
and run_e1_kv_tests.py). Off by default; the normal regression is
hardware/scripts/run_rtl_tests.py (E12 = 0, VEXT = 0 is the original circuit).

    python hardware/scripts/run_e12_rtl_tests.py           # small array, every case
    python hardware/scripts/run_e12_rtl_tests.py --full    # + the full 32x4x32 array

Checks, bit for bit against the golden model
(software/omnilut/lut/golden_model/elastic_hw.py, vectors from
hardware/scripts/export_e12_vectors.py), for every case:
  1. tb_e12: Q.K^T main + ring passes (segment sums, bound table U), skip unit
     (maxima, thresholds, keep bits, scores), address generator (lane lists,
     P.V row list, tier classifier), P.V on the kept rows with the value ladder
  2. tb_bqu with VEXT = 1: values written with their extension planes; keys
     with the full alpha ladder
  3. tb_e2_final: the skip unit with the final-score rule (e2_final.v), 32 lanes
     and 4 lanes, own maximum and the VPU's
  4. negative control that must FAIL: the value BQU vectors on VEXT = 0
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.run_rtl_tests import ARRAY, BQU, BUILD, FP, FULL, LUT, ROOT, RTL, SMALL, VEC, compile_tb, rel, sim

E12 = [os.path.join(RTL, "e12", f) for f in ("e2_bound.v", "e2_skip.v", "e12_walk.v")]
E2F = [os.path.join(RTL, "e12", "e2_final.v")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--full", action="store_true", help="also the full 32x4x32 array (slow)")
    ap.add_argument("--regen", action="store_true", help="write the vectors again")
    ap.add_argument("--jobs", type=int, default=os.cpu_count(), help="simulations at the same time")
    args = ap.parse_args()
    os.makedirs(BUILD, exist_ok=True)
    d = os.path.join(VEC, "e12")
    if args.regen or not glob.glob(os.path.join(d, "*", "final_tokens.txt")):
        subprocess.run([sys.executable, "hardware/scripts/export_e12_vectors.py"], cwd=ROOT, check=True)
    cases = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(d, "*", "pv_out.hex")))
    tb = lambda f: os.path.join(RTL, "tb", f)
    jobs, expect_fail = [], set()
    arrays = [("4x2x8", SMALL)] + ([("32x4x32", FULL)] if args.full else [])
    for tag, prm in arrays:
        v = compile_tb(f"tb_e12_{tag}", tb("tb_e12.v"), ARRAY + LUT + FP + E12, params=prm)
        jobs += [(f"e12 {tag} " + os.path.basename(c), v, "+dir=" + rel(c)) for c in cases]
    for lanes, own in ((32, 1), (32, 0), (4, 1)):
        v = compile_tb(f"tb_e2_final_{lanes}_{own}", tb("tb_e2_final.v"), E2F + FP, params=dict(LANES=lanes, OWN_MAX=own))
        jobs += [(f"e2_final {lanes} lanes own_max={own} " + os.path.basename(c), v, "+dir=" + rel(c)) for c in cases]
    for c in cases:
        for sub in ("value", "key"):
            b = os.path.join(d, f"bqu_{os.path.basename(c)}_{sub}")
            T, D, BM = map(int, open(os.path.join(b, "dims.txt")).read().split()[:3])
            v = compile_tb(f"tb_bqu_e12_d{D}_b{BM}", tb("tb_bqu.v"), BQU + FP, params=dict(D=D, BMAX=BM, VEXT=1))
            jobs.append((f"bqu VEXT {sub} " + os.path.basename(c), v, "+dir=" + rel(b)))
            if sub == "value":
                v0 = compile_tb(f"tb_bqu_d{D}_b{BM}", tb("tb_bqu.v"), BQU + FP, params=dict(D=D, BMAX=BM))
                name = f"bqu VEXT=0 on extension values (must FAIL) " + os.path.basename(c)
                jobs.append((name, v0, "+dir=" + rel(b)))
                expect_fail.add(name)

    fails = 0
    pool = ThreadPoolExecutor(args.jobs)
    for (name, *_), (ok, lines, dt) in zip(jobs, pool.map(lambda j: sim(*j[1:]), jobs)):
        good = (not ok) if name in expect_fail else ok
        fails += not good
        print(f"{'PASS' if good else 'FAIL'}  {name:64s} {dt:6.1f}s  "
              f"{lines[-1].split(': ', 1)[-1] if lines else '(no result)'}", flush=True)
    print(f"\n{len(jobs) - fails}/{len(jobs)} checks passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
