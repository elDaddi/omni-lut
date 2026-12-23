"""Build and run the RTL testbenches with Icarus Verilog.

    python hardware/scripts/run_rtl_tests.py            # unit + small-array checks (~3 min on 4 cores)
    python hardware/scripts/run_rtl_tests.py --full     # + the full 32x4x32 array
    python hardware/scripts/run_rtl_tests.py --regen    # rewrite the test vectors first
    python hardware/scripts/run_rtl_tests.py --only lgu pe_row core bqu kv

Needs iverilog and vvp on PATH. Test vectors are made when missing:
    results/test_vectors/fp/        hardware/scripts/gen_fp_vectors.py (NumPy)
    results/test_vectors/<case>/    hardware/scripts/export_test_vectors.py (golden model, PyTorch)
    results/test_vectors/sets/<case>/ same script (weights with one scale set per PE row's outputs)
    results/test_vectors/bqu/<case>/  hardware/scripts/export_bqu_vectors.py (BQU golden model)
    results/test_vectors/kv/<case>/   hardware/scripts/export_kv_vectors.py (BQU -> cache -> attention)
Build outputs go to hardware/rtl/build/. Exit code 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # hardware/
ROOT = os.path.dirname(HW)                                          # repo root (testbenches read results/test_vectors)
RTL = os.path.join(HW, "rtl")
VEC = os.path.join(ROOT, "results", "test_vectors")
BUILD = os.path.join(RTL, "build")

FP = sorted(glob.glob(os.path.join(RTL, "fp", "*.v")))
LUT = [os.path.join(RTL, "lut", f) for f in ("lgu.v", "rac.v", "pe.v")]
BQU = [os.path.join(RTL, "bqu", "bqu.v")]
ARRAY = [os.path.join(RTL, "array", f) for f in ("fifo.v", "accumulator.v", "lut_array.v", "lut_core.v",
                                                 "kv_writer.v")]
SMALL = dict(ROWS=4, COLS=2, NRAC=8)       # quick array for every case, both dataflows
TALL = dict(ROWS=32, COLS=4, NRAC=2)       # all 32 rows: WS_OVERLAP weight loads span a whole fold
FULL = dict(ROWS=32, COLS=4, NRAC=32)      # the paper's array
FP_UNITS = ["fp16_add", "fp16_mul", "fp32_add", "fp16_to_fp32"]


def run(cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


def rel(p):
    return os.path.relpath(p, ROOT).replace(os.sep, "/")   # short, no backslashes for vvp


def compile_tb(name, tb, srcs, defines=(), params=None):
    out = os.path.join(BUILD, name + ".vvp")
    top = os.path.splitext(os.path.basename(tb))[0]
    cmd = ["iverilog", "-g2005", "-Wall", "-o", rel(out)] + [f"-D{d}" for d in defines] \
        + [f"-P{top}.{k}={v}" for k, v in (params or {}).items()] \
        + [rel(tb)] + [rel(x) for x in srcs]
    r = run(cmd)
    if r.returncode != 0:
        print(r.stdout + r.stderr)
        raise SystemExit(f"compile failed: {name}")
    return out


def sim(vvp, *args):
    t = time.time()
    r = run(["vvp", "-n", rel(vvp), *args])
    lines = [l for l in r.stdout.splitlines() if l.startswith(("PASS", "FAIL", "MISMATCH", "ERROR"))]
    ok = r.returncode == 0 and any(l.startswith("PASS") for l in lines) \
        and not any(l.startswith(("FAIL", "ERROR")) for l in lines)
    return ok, lines, time.time() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--regen", action="store_true", help="regenerate all test vectors")
    ap.add_argument("--only", nargs="*", choices=["fp", "lgu", "pe_row", "core", "bqu", "kv"],
                    default=["fp", "lgu", "pe_row", "core", "bqu", "kv"])
    ap.add_argument("--full", action="store_true",
                    help="also run the full 32x4x32 array (decode cases in OS-V, prefill in WS)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count(), help="simulations running at the same time")
    args = ap.parse_args()
    for tool in ("iverilog", "vvp"):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} not found on PATH (see hardware/rtl/README.md, 'Install')")
    os.makedirs(BUILD, exist_ok=True)

    if args.regen or not os.path.exists(os.path.join(VEC, "fp", "fp16_add.hex")):
        print("making FP unit vectors ...")
        subprocess.run([sys.executable, "hardware/scripts/gen_fp_vectors.py"], cwd=ROOT, check=True)
    cases = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(VEC, "*", "dims.txt")))
    if args.regen or not cases or not glob.glob(os.path.join(VEC, "*", "lut16.hex")) \
            or not glob.glob(os.path.join(VEC, "sets", "*", "dims.txt")):
        print("making golden-model vectors ...")
        subprocess.run([sys.executable, "hardware/scripts/export_test_vectors.py"], cwd=ROOT, check=True)
        cases = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(VEC, "*", "dims.txt")))

    bqu_cases = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(VEC, "bqu", "*", "dims.txt")))
    if args.regen or not bqu_cases:
        print("making BQU vectors ...")
        subprocess.run([sys.executable, "hardware/scripts/export_bqu_vectors.py"], cwd=ROOT, check=True)
        bqu_cases = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(VEC, "bqu", "*", "dims.txt")))

    kv_cases = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(VEC, "kv", "*", "dims.txt")))
    if args.regen or not kv_cases:
        print("making KV end-to-end vectors ...")
        subprocess.run([sys.executable, "hardware/scripts/export_kv_vectors.py"], cwd=ROOT, check=True)
        kv_cases = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(VEC, "kv", "*", "dims.txt")))

    jobs = []
    tb = lambda f: os.path.join(RTL, "tb", f)
    if "fp" in args.only:
        for u in FP_UNITS:
            v = compile_tb("tb_" + u, tb("tb_fp.v"), FP, ["UNIT_" + u.upper()])
            jobs.append((u, v, "+vec=" + rel(os.path.join(VEC, "fp", u + ".hex"))))
    if "lgu" in args.only:
        v = compile_tb("tb_lgu", tb("tb_lgu.v"), [LUT[0]] + FP)
        jobs += [("lgu " + os.path.basename(c), v, "+dir=" + rel(c)) for c in cases]
    dims = {c: [int(x) for x in open(os.path.join(c, "dims.txt")).read().split()] for c in cases}
    if "pe_row" in args.only:
        v = compile_tb("tb_pe_row", tb("tb_pe_row.v"), LUT + FP)
        jobs += [("pe_row " + os.path.basename(c), v, "+dir=" + rel(c)) for c in cases
                 if dims[c][2] <= 128]                              # one row holds 128 columns
    if "core" in args.only:
        v = v0 = compile_tb("tb_core_small", tb("tb_core.v"), ARRAY + LUT + FP, params=SMALL)
        for c in cases:
            if dims[c][2] > 128:          # the big AW cases are for --full (minutes each here)
                continue
            for mode in ("osv", "ws"):
                jobs.append((f"core 4x2x8 {mode:3s} " + os.path.basename(c), v,
                             "+dir=" + rel(c), "+mode=" + mode))
        for label, prm in (("4x2x8", SMALL), ("32x4x2", TALL)):       # overlapped WS folds
            v = compile_tb(f"tb_core_ovl_{label}", tb("tb_core.v"), ARRAY + LUT + FP, params=dict(prm, WS_OVERLAP=1))
            jobs += [(f"core {label} ws overlap " + os.path.basename(c), v, "+dir=" + rel(c), "+mode=ws")
                     for c in cases if dims[c][2] <= 64]
        # weights with their own scales per block of outputs: every row uses its own LGU in OS-V
        sets = lambda c: os.path.join(VEC, "sets", c)
        t32 = compile_tb("tb_core_32x4x2", tb("tb_core.v"), ARRAY + LUT + FP, params=TALL)
        ovl = {k: os.path.join(BUILD, f"tb_core_ovl_{k}.vvp") for k in ("4x2x8", "32x4x2")}
        for label, exe, c, modes in [("4x2x8", v0, "small_decode", ("osv", "ws")), ("4x2x8", v0, "small_prefill", ("osv", "ws")),
                                     ("32x4x2", t32, "tall_prefill", ("osv", "ws")),
                                     ("4x2x8 overlap", ovl["4x2x8"], "small_decode", ("ws",)),
                                     ("4x2x8 overlap", ovl["4x2x8"], "small_prefill", ("ws",)),
                                     ("32x4x2 overlap", ovl["32x4x2"], "tall_prefill", ("ws",))]:
            jobs += [(f"core {label} {m:3s} sets/{c}", exe, "+dir=" + rel(sets(c)), "+mode=" + m) for m in modes]
        if args.full:
            v = compile_tb("tb_core_full", tb("tb_core.v"), ARRAY + LUT + FP,
                           params=dict(FULL, ALPHA_D=8192, K_D=2048))      # full_decode has 40 scale sets
            for c in cases:
                mode = "osv" if dims[c][0] == 1 else "ws"          # M = 1: decode
                jobs.append((f"core 32x4x32 {mode:3s} " + os.path.basename(c), v,
                             "+dir=" + rel(c), "+mode=" + mode))
            jobs += [(f"core 32x4x32 {m:3s} sets/{c}", v, "+dir=" + rel(sets(c)), "+mode=" + m)
                     for c, m in (("full_decode", "osv"), ("full_prefill", "ws"))]

    if "bqu" in args.only:
        built = {}
        for c in bqu_cases:
            D = int(open(os.path.join(c, "dims.txt")).read().split()[1])
            if D not in built:
                built[D] = compile_tb(f"tb_bqu_d{D}", tb("tb_bqu.v"), BQU + FP, params=dict(D=D))
            jobs.append(("bqu " + os.path.basename(c), built[D], "+dir=" + rel(c)))

    if "kv" in args.only:
        built = {}
        sizes = [("4x2x8", SMALL)] + ([("32x4x32", FULL)] if args.full else [])
        for label, prm in sizes:
            for c in kv_cases:
                D = int(open(os.path.join(c, "dims.txt")).read().split()[1])
                if (label, D) not in built:
                    built[label, D] = compile_tb(f"tb_kv_{label}_d{D}", tb("tb_kv.v"), ARRAY + BQU + LUT + FP,
                                                 params=dict(prm, D=D))
                # full array: the prompt and one decode step (the small array does all steps)
                jobs.append((f"kv {label} " + os.path.basename(c), built[label, D], "+dir=" + rel(c),
                             *(["+steps=1"] if prm is FULL else [])))

    fails = 0
    pool = ThreadPoolExecutor(args.jobs)
    for (name, *_), (ok, lines, dt) in zip(jobs, pool.map(lambda j: sim(*j[1:]), jobs)):
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name:40s} {dt:5.1f}s  {lines[-1].split(': ', 1)[-1] if lines else '(no result)'}", flush=True)
        if not ok:
            for l in lines[:10]:
                print("      " + l)
    print(f"\n{len(jobs) - fails}/{len(jobs)} checks passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
