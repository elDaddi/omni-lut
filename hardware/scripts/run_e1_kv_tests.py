"""E1 (extension): RTL checks of the whole cache write path with the default E1 blocks:
bqu_feed.v -> bqu_loop.v (5 encoder stages used twice) -> kv_writer_e1.v -> cache ->
Q.K^T and P.V on lut_core (E12 = 1), bit for bit against the golden model.

    python hardware/scripts/run_e1_kv_tests.py

Three token patterns per case (planes of the policy, random planes, random planes with
idle cycles) and three negative controls that must FAIL. See hardware/rtl/tb/tb_e1_kv.v.
bqu_loop.v alone is checked by run_bqu_loop_tests.py.
"""
from __future__ import annotations

import glob
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.run_e12_rtl_tests import E12
from scripts.run_rtl_tests import ARRAY, BUILD, FP, LUT, ROOT, RTL, SMALL, VEC, compile_tb, rel, sim


def main():
    os.makedirs(BUILD, exist_ok=True)
    d = os.path.join(VEC, "e12")
    if not glob.glob(os.path.join(d, "*", "kv_rows.txt")):
        subprocess.run([sys.executable, "hardware/scripts/export_e12_vectors.py"], cwd=ROOT, check=True)
    src = ARRAY + [os.path.join(RTL, "array", "kv_writer_e1.v")] \
        + [os.path.join(RTL, "bqu", f) for f in ("bqu_loop.v", "bqu_feed.v")] + LUT + FP + E12
    v = compile_tb("tb_e1_kv", os.path.join(RTL, "tb", "tb_e1_kv.v"), src, params=SMALL)
    cases = [os.path.basename(os.path.dirname(p)) for p in sorted(glob.glob(os.path.join(d, "*", "kv_rows.txt")))]
    args = lambda c, *x: (v, "+dir=" + rel(os.path.join(d, c)), "+vdir=" + rel(os.path.join(d, f"bqu_{c}_value")),
                          "+kdir=" + rel(os.path.join(d, f"bqu_{c}_key")), *x)
    jobs = [(f"pat={p} {c}", args(c, f"+pat={p}")) for c in cases for p in (0, 1, 2)]
    neg = [(f"{why} (must FAIL)", args(cases[1], "+pat=1", f"+bad={b}"))
           for b, why in ((1, "groups of 4 not spaced"), (2, "round 2 given to the last token"), (3, "round 2 lost"))]
    fails = 0
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for (name, _), (ok, lines, dt) in zip(jobs + neg, pool.map(lambda j: sim(*j[1]), jobs + neg)):
            good = (not ok and any(l.startswith("FAIL e1_kv") for l in lines)) if "must FAIL" in name else ok
            fails += not good
            print(f"{'PASS' if good else 'FAIL'}  {name:48s} {dt:5.1f}s  {lines[-1].split(': ', 1)[-1] if lines else '(no result)'}", flush=True)
    n = len(jobs) + len(neg)
    print(f"\n{n - fails}/{n} checks passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
