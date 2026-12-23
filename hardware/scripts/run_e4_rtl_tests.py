"""E4 (extension): RTL checks for the integer LUT / RAC option
(INT_LUT = 1, EB, AB, PREINV). Off by default; the normal regression is
hardware/scripts/run_rtl_tests.py (INT_LUT = 0 is the original circuit).

    python hardware/scripts/run_e4_rtl_tests.py                 # EB 16 and 24 + PREINV, ~5 min
    python hardware/scripts/run_e4_rtl_tests.py --eb 16 --full  # + the full 32x4x32 array

Checks, against the golden model (software/omnilut/lut/fixed.py, vectors from
hardware/scripts/export_e4_vectors.py):
  1. fp16_to_fix (EB) and fix_to_fp32 on random values (tb_fix)
  2. LGU, one PE row (LGU + 4 PEs, OS-V and WS) and the small core (4x2x8,
     OS-V and WS) for every case, bit for bit (integers), and the small core
     on weights with several scale sets
  3. the same with PREINV = 1 on pre-inverted vectors (EB 16)
  4. negative controls that must FAIL: the integer LGU on the EB=16 vectors
     with the lsb exponents ignored (FP LUT vectors), and PREINV RTL on
     ordinary patterns
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.run_rtl_tests import ARRAY, BUILD, FP, FULL, LUT, ROOT, RTL, SMALL, VEC, compile_tb, rel, sim

FIX = [os.path.join(RTL, "fix", f) for f in ("fp16_to_fix.v", "fix_to_fp32.v")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eb", type=int, nargs="+", default=[16, 24])
    ap.add_argument("--ab", type=int, default=32)
    ap.add_argument("--no-preinv", action="store_true")
    ap.add_argument("--full", action="store_true", help="also the full 32x4x32 array (slow)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count(), help="simulations at the same time")
    args = ap.parse_args()
    os.makedirs(BUILD, exist_ok=True)
    tb = lambda f: os.path.join(RTL, "tb", f)
    variants = [(eb, 0) for eb in args.eb] + ([] if args.no_preinv else [(16, 1)])
    jobs, expect_fail = [], set()
    for eb, pi in variants:
        d = os.path.join(VEC, f"e4_eb{eb}" + ("_pi" if pi else ""))
        if not glob.glob(os.path.join(d, "*", "lsb.hex")) or not (pi or os.path.isdir(os.path.join(d, "sets"))):
            subprocess.run([sys.executable, "hardware/scripts/export_e4_vectors.py", "--eb", str(eb),
                            "--ab", str(args.ab)] + (["--preinv"] if pi else []), cwd=ROOT, check=True)
        cases = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(d, "*", "lsb.hex")))
        tag = f"eb{eb}" + ("_pi" if pi else "")
        prm = dict(INT_LUT=1, EB=eb, AB=args.ab, PREINV=pi)
        if not pi:
            v = compile_tb(f"tb_fix_{tag}", tb("tb_fix.v"), FIX, params=dict(EB=eb))
            jobs.append((f"converters EB={eb}", v, "+dir=" + rel(os.path.join(VEC, "e4_conv"))))
        v = compile_tb(f"tb_lgu_e4_{tag}", tb("tb_lgu.v"), [LUT[0]] + FP + FIX, params=prm)
        jobs += [(f"lgu {tag} " + os.path.basename(c), v, "+dir=" + rel(c)) for c in cases]
        v = compile_tb(f"tb_pe_row_e4_{tag}", tb("tb_pe_row.v"), LUT + FP + FIX, params=prm)
        jobs += [(f"pe_row {tag} " + os.path.basename(c), v, "+dir=" + rel(c)) for c in cases
                 if int(open(os.path.join(c, "dims.txt")).read().split()[2]) <= 128]  # one row = 128 columns
        v = compile_tb(f"tb_core_small_e4_{tag}", tb("tb_core.v"), ARRAY + LUT + FP + FIX,
                       params=dict(SMALL, ACC_DEPTH=512, **prm))       # 4096 outputs on 32 lanes in OS-V
        for c in cases:
            for mode in ("osv", "ws"):
                jobs.append((f"core 4x2x8 {mode:3s} {tag} " + os.path.basename(c), v,
                             "+dir=" + rel(c), "+mode=" + mode))
        v = compile_tb(f"tb_core_ovl_e4_{tag}", tb("tb_core.v"), ARRAY + LUT + FP + FIX,
                       params=dict(SMALL, WS_OVERLAP=1, **prm))
        jobs += [(f"core 4x2x8 ws overlap {tag} " + os.path.basename(c), v, "+dir=" + rel(c), "+mode=ws")
                 for c in cases if int(open(os.path.join(c, "dims.txt")).read().split()[2]) <= 64]
        if not pi:      # weights with their own scales per block of outputs: every row uses its own LGU in OS-V
            for c, exe, modes in (("small_decode", f"small_e4_{tag}", ("osv", "ws")),
                                  ("small_prefill", f"small_e4_{tag}", ("osv", "ws")), ("small_prefill", f"ovl_e4_{tag}", ("ws",))):
                jobs += [(f"core 4x2x8 {m:3s} {tag} {'overlap ' if 'ovl' in exe else ''}sets/{c}",
                          os.path.join(BUILD, f"tb_core_{exe}.vvp"), "+dir=" + rel(os.path.join(d, "sets", c)), "+mode=" + m)
                         for m in modes]
        if args.full and not pi:
            v = compile_tb(f"tb_core_full_e4_{tag}", tb("tb_core.v"), ARRAY + LUT + FP + FIX,
                           params=dict(FULL, **prm))
            for c in cases:
                mode = "ws" if "prefill" in c else "osv"
                jobs.append((f"core 32x4x32 {mode:3s} {tag} " + os.path.basename(c), v,
                             "+dir=" + rel(c), "+mode=" + mode))
        # negative controls
        if pi:
            plain = os.path.join(VEC, "e4_eb16", "qk_bcq_k3_as25_decode")
            name = "pe_row PREINV RTL on ordinary patterns (must FAIL)"
            jobs.append((name, os.path.join(BUILD, f"tb_pe_row_e4_{tag}.vvp"), "+dir=" + rel(plain)))
            expect_fail.add(name)
        elif eb == 16:
            fpv = os.path.join(VEC, "qk_bcq_k3_as25_decode")
            if os.path.exists(os.path.join(fpv, "lut16.hex")):
                name = "lgu INT on FP16-LUT vectors (must FAIL)"
                jobs.append((name, os.path.join(BUILD, f"tb_lgu_e4_{tag}.vvp"), "+dir=" + rel(fpv)))
                expect_fail.add(name)

    fails = 0
    pool = ThreadPoolExecutor(args.jobs)
    for (name, *_), (ok, lines, dt) in zip(jobs, pool.map(lambda j: sim(*j[1:]), jobs)):
        good = (not ok) if name in expect_fail else ok
        fails += not good
        print(f"{'PASS' if good else 'FAIL'}  {name:56s} {dt:5.1f}s  "
              f"{lines[-1].split(': ', 1)[-1] if lines else '(no result)'}", flush=True)
    print(f"\n{len(jobs) - fails}/{len(jobs)} checks passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
