"""Verilog tests of the option ZP_END: 8 LUT entries on every plane, zero point added once at the end.

    python hardware/scripts/run_zp_end_tests.py            # small arrays
    python hardware/scripts/run_zp_end_tests.py --full     # + the 32x4x32 array

Every output is compared bit for bit with software/omnilut/lut/golden_model/zp_end.py, and the
cycle counts with hardware/sim/rtl_timing.py.
"""
import argparse
import glob
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from run_rtl_tests import ARRAY, BUILD, FP, FULL, HW, LUT, ROOT, RTL, SMALL, TALL, VEC, compile_tb, rel, sim

sys.path.insert(0, HW)
from sim import rtl_timing  # noqa: E402

SRC = ARRAY + LUT + [os.path.join(RTL, "lut", "zp_chain.v")] + FP


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--only-full", action="store_true", help="only the 32x4x32 array")
    ap.add_argument("--regen", action="store_true")
    args = ap.parse_args()
    os.makedirs(BUILD, exist_ok=True)
    if args.regen or not glob.glob(os.path.join(VEC, "zp_end", "*", "dims.txt")):
        subprocess.run([sys.executable, "hardware/scripts/export_zp_end_vectors.py"], cwd=ROOT, check=True)
    cases = {os.path.basename(os.path.dirname(p)): [int(x) for x in open(p).read().split()]
             for p in sorted(glob.glob(os.path.join(VEC, "zp_end", "*", "dims.txt")))}
    arrays = [("4x2x8", SMALL), ("32x4x2", TALL)] + ([("32x4x32", FULL)] if args.full else [])
    if args.only_full:
        arrays = [("32x4x32", FULL)]
    builds = [(l, prm, ov) for l, prm in arrays for ov in (0, 1)]
    mem = dict(ZP_END=1, ACT_D=16384, ALPHA_D=8192, K_D=2048, ACC_DEPTH=1024)
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        exe = dict(zip([(l, ov) for l, _, ov in builds], pool.map(
            lambda b: compile_tb(f"tb_zp_{b[0]}_{b[2]}", os.path.join(RTL, "tb", "tb_core.v"), SRC,
                                 params=dict(b[1], WS_OVERLAP=b[2], **mem)), builds)))
        jobs = []
        for label, prm, ov in builds:
            R, C, n = prm["ROWS"], prm["COLS"], prm["NRAC"]
            for c, (M, Kp, N, B, NS, NG, sets) in cases.items():
                if sets > 1 and (sets != -(-N // (C * n)) or not os.path.exists(os.path.join(VEC, "zp_end", c, f"out_ws_r{R}.hex"))):
                    continue
                if (N > 128 and n < 32 and sets == 1) or (n == 32 and M == 1 and ov):
                    continue
                for mode in (["ws"] if ov else ["ws", "osv"]):
                    if n == 32 and mode != ("osv" if M == 1 else "ws"):
                        continue
                    for nozp in ([0, 1] if sets == 1 and (mode == "osv" or R == 32) else [0]):
                        if mode == "ws":
                            want = rtl_timing.ws_cycles(M, NS, N, R, C, n, bool(ov), zp_end=True, zp_groups=0 if nozp else NG)
                        else:
                            want = rtl_timing.osv_cycles(M, NS, N, R, C, n, zp_end=True)
                        jobs.append((f"{label} {mode}{' overlap' if ov else ''}{' no zp' if nozp else ''} {c}", want, exe[label, ov],
                                     "+dir=" + rel(os.path.join(VEC, "zp_end", c)), "+mode=" + mode, *(["+no_zp"] if nozp else [])))
        fails = 0
        for (name, want, *_), (ok, lines, dt) in zip(jobs, pool.map(lambda j: sim(*j[2:]), jobs)):
            m = re.search(r"(\d+) cycles", lines[-1]) if lines else None
            cyc = int(m.group(1)) if m else None
            good = ok and cyc == want
            fails += not good
            print(f"{'PASS' if good else 'FAIL'}  {name:48s} {dt:5.1f}s  cycles {cyc}" + ("" if cyc == want else f", formula {want}"), flush=True)
            if not ok:
                print("\n".join("      " + l for l in lines[:4]))
    print(f"\n{len(jobs) - fails}/{len(jobs)} checks passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
