"""The 8 x 8 attention example of hardware/REFERENCE.md: one query against 8 keys, 3 bit-planes.

    python hardware/scripts/worked_example.py          # steps, event counts, cycles and energy
    python hardware/scripts/worked_example.py --rtl    # also run it on the Verilog core and print every cycle

Data: hardware/examples/attention_8x8.json. The keys are quantized with the
repository's own code (BCQ, 3 bits, offline fit; signs from the BQU's greedy encoder),
the arithmetic is the golden model's, the counts and cycles come from the simulator's
functions and the energy from the two energy tables (DRAM standby power is left out). Needs PyTorch and pyyaml;
--rtl also needs Icarus Verilog.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import subprocess
import sys

HW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HW)
sys.path[:0] = [HW, os.path.join(ROOT, "software"), os.path.join(HW, "scripts")]

import torch  # noqa: E402

from omnilut.lut.golden_model import BitPlaneMatrix, lut_gemm  # noqa: E402
from omnilut.quant.key_channel import calibrate_key_quantizer  # noqa: E402
from sim import array, bqu, rtl_timing  # noqa: E402
from sim.config import HardwareConfig  # noqa: E402
from sim.energy import load_energy_table, op_energy_pj  # noqa: E402
from sim.workload import GemmOp  # noqa: E402

DATA = os.path.join(HW, "examples", "attention_8x8.json")
BUILD = os.path.join(HW, "rtl", "build", "worked_example")
TABLES = {"synthesis": "energy_synth_asap7_mem.yaml", "assumed": "energy_pratyush.yaml"}
STATES = {0: "finish", 4: "clear", 5: "stream", 6: "wait", 7: "read out"}


def example(bits=3):
    """(query 1 as (1, 8), keys as bit-planes, exact scores)."""
    with open(DATA) as f:
        d = json.load(f)
    q = torch.tensor(d["Q"], dtype=torch.float32)[:1]
    k = torch.tensor(d["K"], dtype=torch.float32)               # channels x keys
    kq = calibrate_key_quantizer(k.T, bits, "bcq")
    return q, BitPlaneMatrix.from_keys(k.T, kq), (q @ k)[0]


def cost(q, W):
    """The operation as the simulator sees it, with the cycle count of the Verilog design."""
    M, K = q.shape
    N, b = W.shape[1], W.b_max
    op = GemmOp("qk", "AA", "decode", M, K, N, steps=K // 4 * b, n_groups=K // 4)
    hw = HardwareConfig(timing="rtl")
    return op, hw, array.run_op(op, hw, "osv")


def energy(c, hw, table, dram_bytes=0.0):
    e = load_energy_table(os.path.join(HW, "configs", TABLES[table]))
    return op_energy_pj(c, bqu.BquCost(), dram_bytes, 0.0, e, hw)


def run_rtl(q, W):
    """Run the example on the full 32x4x32 lut_core. Returns (PASS/FAIL line, trace rows)."""
    from export_test_vectors import Numerics, export_case
    export_case(BUILD, "qk", q, W, "8x8 example, query 1", Numerics(), True)
    rtl = os.path.join(HW, "rtl")
    src = [os.path.join(rtl, "tb", f) for f in ("tb_core.v", "trace_core.v")]
    for d in ("array", "lut", "fp", "e12", "fix"):
        src += sorted(glob.glob(os.path.join(rtl, d, "*.v")))
    exe = os.path.join(BUILD, "tb.vvp")
    subprocess.run(["iverilog", "-g2005", "-s", "tb_core", "-s", "trace_core", "-o", exe, *src], check=True)
    r = subprocess.run(["vvp", "-n", exe, "+dir=" + os.path.relpath(os.path.join(BUILD, "qk"), ROOT).replace(os.sep, "/"),
                        "+mode=osv"], cwd=ROOT, capture_output=True, text=True)
    out = r.stdout.splitlines()
    verdict = next((s for s in out if s.startswith(("PASS", "FAIL"))), "FAIL: no result\n" + r.stdout[-500:])
    rows = []
    for s in out:
        if s.startswith("TRACE"):
            t = s.split()[1:]
            acc = struct.unpack(">f", bytes.fromhex(t[7]))[0] if "x" not in t[7] else float("nan")
            rows.append([int(v) for v in t[:7]] + [acc])
    return verdict, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rtl", action="store_true", help="run the Verilog core and print every cycle")
    args = ap.parse_args()
    q, W, exact = example()
    out, st = lut_gemm(q, W, trace=True)

    print("Query 1:", [round(v, 2) for v in q[0].tolist()])
    print("\nStep  channels  plane  a*alpha (what the table is built from)   key 1: signs  read     running sum")
    for s, t in enumerate(st.trace):
        g, i = t["group"], t["plane"]
        c = [round(float(q[0, 4 * g + j] * W.alpha[4 * g + j, i]), 3) for j in range(4)]
        signs = "".join("1" if W.signs[4 * g + j, 0, i] else "0" for j in range(4))
        acc = float(t["acc"][0, 0])
        prev = float(st.trace[s - 1]["acc"][0, 0]) if s else 0.0
        print(f"{s + 1:>4}  {4 * g + 1}-{4 * g + 4:<7} {i + 1:>4}   {str(c):<42} {signs:>10} {acc - prev:>9.3f} {acc:>11.3f}"
              + (f"   (zero point {float(t['z'][0]):+.3f} is in the table)" if t["z"] is not None else ""))
    print("\nScores  table:", [round(v, 3) for v in out[0].tolist()])
    print("        exact:", [round(v, 3) for v in exact.tolist()])

    op, hw, c = cost(q, W)
    print(f"\nTables built {c.lut_builds:.0f}, lookups {c.lookups:.0f}, table entries loaded into the PE {c.lut_entry_moves:.0f}, "
          f"FIFO bits {c.fifo_bits:.0f}, SRAM bits read {c.sram_act_bits + c.sram_weight_bits:.0f}, written {c.sram_out_bits:.0f}")
    print(f"Cycles: 1 token x 1 pass x ({op.steps} steps + 41) + 3 = {rtl_timing.osv_cycles(1, op.steps, op.N)} "
          f"= {rtl_timing.osv_cycles(1, op.steps, op.N) * 2} ns at 500 MHz")
    kv_bytes = op.K * op.N * W.b_max / 8 + op.K * (W.b_max + 1) * 2       # key bits + zp and scales per channel
    for name in TABLES:
        e = energy(c, hw, name, kv_bytes)
        print(f"Energy, {name:<9} table (pJ): " + ", ".join(f"{k} {v:.1f}" for k, v in e.items() if v))

    if args.rtl:
        verdict, rows = run_rtl(q, W)
        print("\n" + verdict)
        print("\ncycle  controller  scales+acts at LGU  table leaves LGU  table in PE 0, RACs add  output line  sum of RAC 0")
        yes = lambda v: "x" if v else "."
        for cyc, state, _, lin, lout, pe, oe, acc in rows:
            print(f"{cyc:>5}  {STATES.get(state, state):<10}  {yes(lin):^18}  {yes(lout):^16}  {yes(pe):^23}  {yes(oe):^11}  {acc:>8.3f}")
        sys.exit(0 if verdict.startswith("PASS") else 1)


if __name__ == "__main__":
    main()
