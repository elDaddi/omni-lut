"""RTL cycles vs the simulator's cycles, on the same GEMMs.

Runs the full 32x4x32 lut_core in Verilator on operations of OPT-6.7B size
(and small ones), checks every output bit for bit against the golden model,
and compares the measured cycles (start to done) with
  * hardware/sim/rtl_timing.py   must match exactly, or the script fails
  * the simulator, calibrated    (hardware/configs/omni_opt6.7b.yaml)
  * the simulator, code defaults

    python hardware/scripts/run_latency_check.py            # all cases (~12 min on 4 cores)
    python hardware/scripts/run_latency_check.py --quick    # small cases and attention tiles only
    python hardware/scripts/run_latency_check.py --md results/latency_check.md

Needs verilator (5.x), PyTorch and pyyaml. Data is synthetic: cycle counts do
not depend on the values. Vectors: results/test_vectors/latency/ (reused).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HW)
sys.path[:0] = [HW, os.path.join(ROOT, "software")]

from sim import array, rtl_timing  # noqa: E402
from sim.config import HardwareConfig, load_config  # noqa: E402
from sim.workload import GemmOp  # noqa: E402

RTL = os.path.join(HW, "rtl")
VEC = os.path.join(ROOT, "results", "test_vectors", "latency")
BUILD = os.path.join(RTL, "build", "latency")

# name: (what it stands for, M, K, N, planes, high-bit rows at planes+1, modes, quick)
# Weight layers (names with linear or fc1) have one scale set per 128 outputs, as in
# the OPT 4-bit weight runs: in OS-V every PE row then uses its own LGU.
CASES = {
    "small_ws_4folds":   ("small WS, 4 folds x 2 column tiles", 8, 128, 256, 4, 0, "ws ovl osv", True),
    "small_ws_partial":  ("small WS, last fold and tile partly full", 40, 60, 200, 3, 16, "ws ovl osv", True),
    "ws_m1":             ("WS with one token", 1, 128, 256, 4, 0, "ws ovl", True),
    "pre_qk_tile":       ("prefill Q·Kᵀ, one 256x256 tile", 256, 128, 256, 4, 32, "ws ovl", True),
    "pre_pv_tile":       ("prefill P·V, one 256-token tile", 256, 256, 128, 4, 0, "ws ovl", True),
    "pre_linear_cut":    ("prefill linear, 512 tokens, K and N cut to 256", 512, 256, 256, 4, 0, "ws ovl", False),
    "bat16_linear_cut":  ("batch-16 decode linear in WS, K cut to 256, N to 1024", 16, 256, 1024, 4, 0, "ws ovl", False),
    "bat64_linear_cut":  ("batch-64 decode linear in WS, K cut to 256, N to 512", 64, 256, 512, 4, 0, "ws ovl", False),
    "dec_qk_8k":         ("decode Q·Kᵀ, one head, 8192 keys", 1, 128, 8192, 4, 32, "osv", False),
    "dec_pv_8k":         ("decode P·V, one head, 8192 values", 1, 8192, 128, 4, 0, "osv", False),
    "dec_linear":        ("decode q_proj, full 4096x4096", 1, 4096, 4096, 4, 0, "osv", False),
    "dec_fc1_cut":       ("decode fc1, 16384 outputs, K cut to 512", 1, 512, 16384, 4, 0, "osv", False),
}


def make_case(name, seed):
    import torch
    from omnilut.lut.golden_model import BitPlaneMatrix, lut_gemm_sets
    from omnilut.lut.golden_model.golden import prepare
    torch.set_num_threads(1)
    _, M, K, N, b, n_high, modes, _ = CASES[name]
    d = os.path.join(VEC, name)
    if os.path.exists(os.path.join(d, "done")):
        return
    os.makedirs(d, exist_ok=True)
    g = torch.Generator().manual_seed(seed)
    B = b + (1 if n_high else 0)
    bits = torch.full((K,), b)
    bits[torch.randperm(K, generator=g)[:n_high]] = B
    alpha = (0.5 + torch.rand(K, B, generator=g)) * 2.0 ** -torch.arange(B)
    alpha[torch.arange(B)[None] >= bits[:, None]] = 0
    signs = torch.randint(0, 2, (K, N, B), generator=g, dtype=torch.int8) * 2 - 1
    zp = torch.randn(K, generator=g) * 0.1
    W = BitPlaneMatrix.from_pm1(signs, alpha, zp, bits)
    n_sets = -(-N // 128) if "linear" in name or "fc1" in name else 1
    blk = 128 if n_sets > 1 else N
    Ws = [BitPlaneMatrix.from_pm1(signs[:, n:n + blk], alpha * f, zp * f, bits)
          for n, f in zip(range(0, N, blk), (1 + torch.arange(n_sets) / 7).tolist())]
    a = torch.randn(M, K, generator=g)
    ap, Wp, _ = prepare(a, W, True)
    Kp = ap.shape[1]
    steps = [(q, i) for q in range(Kp // 4) for i in range(B) if int(Wp.bits[4 * q:4 * q + 4].max()) > i]

    def put(f, text):
        with open(os.path.join(d, f), "w", newline="\n") as fh:
            fh.write(text)

    def h16(x):
        return "\n".join(f"{v & 0xFFFF:04x}" for v in x.half().contiguous().view(torch.int16).reshape(-1).tolist()) + "\n"

    def h32(x):
        return "\n".join(f"{v & 0xFFFFFFFF:08x}" for v in x.float().contiguous().view(torch.int32).reshape(-1).tolist()) + "\n"
    put("a.hex", h16(ap)); P = [prepare(a, w, True)[1] for w in Ws]
    put("alpha.hex", "".join(h16(w.alpha) for w in P)); put("zp.hex", "".join(h16(w.zp) for w in P))
    hexd = "0123456789abcdef"
    with open(os.path.join(d, "signs.hex"), "w", newline="\n") as fh:
        w = torch.tensor([8, 4, 2, 1])
        for q, i in steps:
            p = (Wp.signs[4 * q:4 * q + 4, :, i].long() * w[:, None]).sum(0).tolist()
            fh.write(" ".join(hexd[v] for v in p) + "\n")
    put("steps.txt", "\n".join(f"{q} {i}" for q, i in steps) + "\n")
    put("dims.txt", f"{M} {Kp} {N} {B} {len(steps)} {Kp // 4} {n_sets}\n")
    if "osv" in modes:
        put("out.hex", h32(lut_gemm_sets(a, Ws)))
    if "ws" in modes:
        put("out_ws_r32.hex", h32(lut_gemm_sets(a, Ws, rows=32)))
    put("done", "")


def build(overlap):
    """Verilator, hierarchical (PE and LGU compiled once each): ~1 min per variant."""
    top = f"lat_top{overlap}"
    exe = os.path.join(BUILD, top, "V" + top)
    srcs = [os.path.join(RTL, "tb", "tb_core.v")] \
        + [os.path.join(RTL, "array", f + ".v") for f in ("fifo", "accumulator", "lut_array", "lut_core")] \
        + [os.path.join(RTL, "lut", f + ".v") for f in ("lgu", "rac", "pe")] + sorted(glob.glob(os.path.join(RTL, "fp", "*.v")))
    if os.path.exists(exe) and os.path.getmtime(exe) > max(map(os.path.getmtime, srcs)):
        return exe
    os.makedirs(BUILD, exist_ok=True)
    with open(os.path.join(BUILD, top + ".v"), "w") as f:
        f.write(f"module {top}; tb_core #(.WS_OVERLAP({overlap}), .ACT_D(262144), .ALPHA_D(524288), .K_D(131072),\n"
                "  .STEP_D(16384), .W_D(16777216), .ACC_DEPTH(16384)) t(); endmodule\n")
    with open(os.path.join(BUILD, "hier.vlt"), "w") as f:
        f.write('`verilator_config\nhier_block -module "pe"\nhier_block -module "lgu"\n')
    r = subprocess.run(["verilator", "--hierarchical", "--cc", "--exe", "--main", "--build", "--timing", "-O3",
                        "-Wno-fatal", "-Wno-lint", "-Wno-style", "-j", "4", "--Mdir", top, "--top-module", top,
                        "hier.vlt", top + ".v", *srcs], cwd=BUILD, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"verilator failed:\n{(r.stdout + r.stderr)[-3000:]}")
    return exe


def sim_cycles(mode, dims, hw):
    M, Kp, N, B, NS, NG, n_sets = dims
    return array.run_op(GemmOp("x", "AW", "prefill", M, Kp, N, NS, NG, scale_sets=n_sets), hw, "osv" if mode == "osv" else "ws").cycles


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--md")
    ap.add_argument("--json")
    a = ap.parse_args()
    if shutil.which("verilator") is None:
        raise SystemExit("verilator not found on PATH")
    names = [n for n, c in CASES.items() if (c[7] or not a.quick) and (not a.only or n in a.only)]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(a.jobs) as ex:
        list(ex.map(make_case, names, [list(CASES).index(n) for n in names]))
    modes = {m for n in names for m in CASES[n][6].split()}
    exes = {o: build(o) for o in ((0, 1) if "ovl" in modes else (0,))}
    cal = load_config(os.path.join(HW, "configs", "omni_opt6.7b.yaml")).hardware

    def one(job):
        name, mode = job
        d = os.path.join(VEC, name)
        t = time.time()
        r = subprocess.run([exes[int(mode == "ovl")], "+dir=" + os.path.relpath(d, ROOT),
                            "+mode=" + ("osv" if mode == "osv" else "ws")], cwd=ROOT, capture_output=True, text=True)
        m = re.search(r"^PASS .* (\d+) cycles", r.stdout, re.M)
        dims = [int(x) for x in open(os.path.join(d, "dims.txt")).read().split()]
        M, _, N, _, NS, _, _ = dims
        f = rtl_timing.osv_cycles(M, NS, N) if mode == "osv" else rtl_timing.ws_cycles(M, NS, N, overlap=mode == "ovl")
        row = dict(case=name, what=CASES[name][0], mode=mode, M=M, steps=NS, N=N, bit_exact=bool(m),
                   rtl=int(m.group(1)) if m else None, formula=f, sim_calibrated=sim_cycles(mode, dims, cal),
                   sim_default=sim_cycles(mode, dims, HardwareConfig()))
        print(f"{'ok  ' if row['rtl'] == f else 'FAIL'} {name:18s} {mode:4s} M={M:<4d} steps={NS:<6d} N={N:<6d} "
              f"RTL {row['rtl']}  formula {f}  sim calibrated {row['sim_calibrated']}  default {row['sim_default']}  "
              f"({time.time() - t:.0f} s)" + ("" if m else "\n" + r.stdout[-600:] + r.stderr[-300:]), flush=True)
        return row
    jobs = [(n, m) for n in names for m in CASES[n][6].split()]
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(one, jobs))
    bad = [r for r in rows if r["rtl"] != r["formula"]]
    print(f"\n{len(rows) - len(bad)}/{len(rows)} runs bit-exact with the predicted cycle count")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rows, fh, indent=1)
    if a.md:
        label = dict(ws="WS", ovl="WS, overlapped folds", osv="OS-V")
        with open(a.md, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("| Operation | Dataflow | M | LUT steps | N | RTL cycles | Simulator, calibrated | Simulator, code defaults |\n"
                     "|---|---|---:|---:|---:|---:|---:|---:|\n")
            for r in rows:
                pc = [f"{r[k]:,.0f} ({100 * (r[k] / r['rtl'] - 1):+.1f} %)" for k in ("sim_calibrated", "sim_default")]
                fh.write(f"| {r['what']} | {label[r['mode']]} | {r['M']} | {r['steps']} | {r['N']} | {r['rtl']:,} | {pc[0]} | {pc[1]} |\n")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
