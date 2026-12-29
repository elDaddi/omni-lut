"""E1 (extension): RTL checks for bqu_loop.v, the BQU that sends tokens with many
planes through its encoder stages a second time. Bit for bit against the golden
model (vectors of run_e12_rtl_tests.py) and against bqu.v on random tokens.

    python hardware/scripts/run_bqu_loop_tests.py

Includes negative controls that must FAIL (wrong scale bank in round 2, a sender
that ignores in_ready). See hardware/rtl/tb/tb_bqu_loop.v.
"""
from __future__ import annotations

import glob
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.run_rtl_tests import BQU, BUILD, FP, ROOT, RTL, VEC, compile_tb, rel, sim


def main():
    os.makedirs(BUILD, exist_ok=True)
    if not glob.glob(os.path.join(VEC, "e12", "bqu_*", "alpha.hex")):
        subprocess.run([sys.executable, "hardware/scripts/export_e12_vectors.py"], cwd=ROOT, check=True)
    src = BQU + [os.path.join(RTL, "bqu", "bqu_loop.v")] + FP
    built = {}

    def tb(D, BM, S, J):
        if (D, BM, S, J) not in built:
            built[D, BM, S, J] = compile_tb(f"tb_bqu_loop_d{D}_b{BM}_s{S}_j{J}", os.path.join(RTL, "tb", "tb_bqu_loop.v"),
                                            src, params=dict(D=D, BMAX=BM, S=S, JOIN=J))
        return built[D, BM, S, J]

    jobs, expect_fail = [], set()
    for J in (1, 0):
        for b in sorted(glob.glob(os.path.join(VEC, "e12", "bqu_*"))):
            T, D, BM = map(int, open(os.path.join(b, "dims.txt")).read().split()[:3])
            S = 5 if BM > 5 else 3
            if BM <= S or BM > 2 * S:
                continue
            for pat in (0, 1, 2):
                jobs.append((f"golden join={J} pat={pat} S={S} {os.path.basename(b)}", tb(D, BM, S, J),
                             "+dir=" + rel(b), f"+pat={pat}"))
        for D, n in ((16, 1000), (128, 120)):
            for pat in (0, 1, 2):
                jobs.append((f"random join={J} pat={pat} D={D}, 9 planes", tb(D, 9, 5, J), f"+rnd={pat + 1}", f"+n={n}", f"+pat={pat}"))
        for bad, why in ((1, "round 2 reads round 1's scales"), (2, "in_ready ignored")):
            name = f"join={J} {why} (must FAIL)"
            jobs.append((name, tb(16, 9, 5, J), "+rnd=5", "+n=200", "+pat=2", f"+bad={bad}"))
            expect_fail.add(name)
    fails = 0
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for (name, *_), (ok, lines, dt) in zip(jobs, pool.map(lambda j: sim(*j[1:]), jobs)):
            good = (not ok and any(l.startswith("FAIL bqu_loop") for l in lines)) if name in expect_fail else ok
            fails += not good
            print(f"{'PASS' if good else 'FAIL'}  {name:62s} {dt:5.1f}s  {lines[-1].split(': ', 1)[-1] if lines else '(no result)'}", flush=True)
    print(f"\n{len(jobs) - fails}/{len(jobs)} checks passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
