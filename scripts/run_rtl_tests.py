"""Build and run the Track C RTL testbenches with Icarus Verilog.

    python scripts/run_rtl_tests.py            # all checks (~2 min)
    python scripts/run_rtl_tests.py --regen    # rewrite the test vectors first
    python scripts/run_rtl_tests.py --only lgu pe_row

Needs iverilog and vvp on PATH. Test vectors are made when missing:
    results/test_vectors/fp/        scripts/gen_fp_vectors.py (NumPy)
    results/test_vectors/<case>/    scripts/export_test_vectors.py (golden model, PyTorch)
Build outputs go to rtl/build/. Exit code 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RTL = os.path.join(ROOT, "rtl")
VEC = os.path.join(ROOT, "results", "test_vectors")
BUILD = os.path.join(RTL, "build")

FP = sorted(glob.glob(os.path.join(RTL, "fp", "*.v")))
LUT = [os.path.join(RTL, "lut", f) for f in ("lgu.v", "rac.v", "pe.v")]
FP_UNITS = ["fp16_add", "fp16_mul", "fp32_add", "fp16_to_fp32"]


def run(cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


def rel(p):
    return os.path.relpath(p, ROOT).replace(os.sep, "/")   # short, no backslashes for vvp


def compile_tb(name, tb, srcs, defines=()):
    out = os.path.join(BUILD, name + ".vvp")
    cmd = ["iverilog", "-g2005", "-Wall", "-o", rel(out)] + [f"-D{d}" for d in defines] \
        + [rel(tb)] + [rel(x) for x in srcs]
    r = run(cmd)
    if r.returncode != 0:
        print(r.stdout + r.stderr)
        raise SystemExit(f"compile failed: {name}")
    return out


def sim(vvp, arg):
    t = time.time()
    r = run(["vvp", "-n", rel(vvp), arg])
    lines = [l for l in r.stdout.splitlines() if l.startswith(("PASS", "FAIL", "MISMATCH"))]
    ok = r.returncode == 0 and any(l.startswith("PASS") for l in lines) \
        and not any(l.startswith("FAIL") for l in lines)
    return ok, lines, time.time() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--regen", action="store_true", help="regenerate all test vectors")
    ap.add_argument("--only", nargs="*", choices=["fp", "lgu", "pe_row"],
                    default=["fp", "lgu", "pe_row"])
    args = ap.parse_args()
    for tool in ("iverilog", "vvp"):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} not found on PATH (see rtl/README.md, 'Install')")
    os.makedirs(BUILD, exist_ok=True)

    if args.regen or not os.path.exists(os.path.join(VEC, "fp", "fp16_add.hex")):
        print("making FP unit vectors ...")
        subprocess.run([sys.executable, "scripts/gen_fp_vectors.py"], cwd=ROOT, check=True)
    cases = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(VEC, "*", "dims.txt")))
    if args.regen or not cases:
        print("making golden-model vectors ...")
        subprocess.run([sys.executable, "scripts/export_test_vectors.py"], cwd=ROOT, check=True)
        cases = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(VEC, "*", "dims.txt")))

    jobs = []
    tb = lambda f: os.path.join(RTL, "tb", f)
    if "fp" in args.only:
        for u in FP_UNITS:
            v = compile_tb("tb_" + u, tb("tb_fp.v"), FP, ["UNIT_" + u.upper()])
            jobs.append((u, v, "+vec=" + rel(os.path.join(VEC, "fp", u + ".hex"))))
    if "lgu" in args.only:
        v = compile_tb("tb_lgu", tb("tb_lgu.v"), [LUT[0]] + FP)
        jobs += [("lgu " + os.path.basename(c), v, "+dir=" + rel(c)) for c in cases]
    if "pe_row" in args.only:
        v = compile_tb("tb_pe_row", tb("tb_pe_row.v"), LUT + FP)
        jobs += [("pe_row " + os.path.basename(c), v, "+dir=" + rel(c)) for c in cases]

    fails = 0
    for name, vvp, arg in jobs:
        ok, lines, dt = sim(vvp, arg)
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:40s} {dt:5.1f}s  {lines[-1].split(': ', 1)[-1] if lines else '(no result)'}")
        if not ok:
            for l in lines[:10]:
                print("      " + l)
    print(f"\n{len(jobs) - fails}/{len(jobs)} checks passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
