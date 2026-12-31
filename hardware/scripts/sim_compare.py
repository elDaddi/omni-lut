"""B4: Omni-LUT vs the FPE and FIGLUT baselines (Sec. VI-B).

Runs four designs on the same workload with the same energy table, so only
the ratios are meaningful (the paper's absolute joules come from 7 nm
synthesis):
  FPE          64x64 FP16 array, W4A16KV16
  FIGLUT       32x4 LUT array for AW-GEMM + FPE backend for AA-GEMM, W4A16KV16
  Omni-LUT-KV4 / -KV3   (quant settings from --config, with k/v bits 4 or 3)

    python hardware/scripts/sim_compare.py                # Table VI setting (OPT-6.7B, 8192 in / 512 out)
    python hardware/scripts/sim_compare.py --fig11        # + Fig. 11 (a) and (b) sweeps
    python hardware/scripts/sim_compare.py --fig12        # + Fig. 12 TOPS/W over models and contexts
    python hardware/scripts/sim_compare.py --all

The hardware block (array timing) and energy file come from --config;
--energy overrides the energy file. For this comparison: hardware/configs/energy_synth_asap7_mem_clk.yaml,
which also charges PEs without work (hardware/syn/clock_energy.md).
"""
import argparse
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.config import load_config  # noqa: E402
from sim.energy import COMPUTE  # noqa: E402
from sim.simulate import compute_energy_j, run  # noqa: E402

DESIGNS = [
    ("FPE", "fpe", None),
    ("FIGLUT", "figlut", None),
    ("Omni-KV4", "omni", 4),
    ("Omni-KV3", "omni", 3),
]


class Runner:
    def __init__(self, config_path, energy=None):
        with open(config_path) as f:
            self.base = yaml.safe_load(f) or {}
        if energy:
            self.base["energy"] = energy

    def run(self, design, kv_bits, model=None, tin=None, tout=None):
        d = dict(self.base)
        d["design"] = design
        if model:
            d["model"] = model
        wl = dict(d.get("workload") or {})
        if tin:
            wl["input_tokens"] = tin
        if tout:
            wl["output_tokens"] = tout
        d["workload"] = wl
        q = dict(d.get("quant") or {})
        if kv_bits:
            q.update(k_bits=kv_bits, k_bits_high=kv_bits + 1, v_bits=kv_bits)
        d["quant"] = q
        return run(load_config(d))


def summary(r):
    t = r.total
    e = t.energy_pj
    sec = t.latency_cycles / (r.config.hardware.freq_mhz * 1e6)
    return {
        "latency_s": sec,
        "compute_j": compute_energy_j(t),
        "sram_j": e["sram"] * 1e-12,
        "dram_j": e["dram"] * 1e-12,
        "static_j": e["static"] * 1e-12,
        "total_j": t.energy_j,
        "tops": 2 * t.macs / sec / 1e12,
        "tops_per_w": 2 * t.macs / t.energy_j / 1e12 if t.energy_j else 0.0,
        "tops_per_w_compute": 2 * t.macs / compute_energy_j(t) / 1e12 if compute_energy_j(t) else 0.0,
    }


def table_vi(rn):
    print("\n=== Table VI setting: OPT-6.7B, 8192 in / 512 out ===")
    print("paper GEMM compute energy: FPE 163.3 J, FIGLUT 93.4 J, Omni-KV4 64.0 J, Omni-KV3 59.9 J")
    print("paper total energy, Omni-KV4 vs FPE / FIGLUT: -50% / -38% (Fig. 11b at 8192 in)")
    rows = {name: summary(rn.run(d, b, tin=8192, tout=512)) for name, d, b in DESIGNS}
    print(f"{'design':<10}{'latency s':>10}{'compute J':>11}{'SRAM J':>9}{'DRAM J':>9}{'static J':>10}"
          f"{'total J':>9}{'TOPS':>7}{'TOPS/W':>8}{'cmp/Omni4':>11}{'tot/Omni4':>11}")
    o = rows["Omni-KV4"]
    for name, s in rows.items():
        print(f"{name:<10}{s['latency_s']:>10.1f}{s['compute_j']:>11.2f}{s['sram_j']:>9.2f}{s['dram_j']:>9.2f}"
              f"{s['static_j']:>10.2f}{s['total_j']:>9.2f}{s['tops']:>7.2f}{s['tops_per_w']:>8.2f}"
              f"{s['compute_j'] / o['compute_j']:>11.2f}{s['total_j'] / o['total_j']:>11.2f}")
    print(f"paper compute ratios (x / Omni-KV4): FPE 2.55, FIGLUT 1.46, Omni-KV3 0.94")
    print(f"ours: Omni-KV4 total energy vs FPE {100 * (o['total_j'] / rows['FPE']['total_j'] - 1):+.0f}%, "
          f"vs FIGLUT {100 * (o['total_j'] / rows['FIGLUT']['total_j'] - 1):+.0f}%")


def sweep(rn, title, points, key, paper_note):
    print(f"\n=== {title} ===\n{paper_note}")
    print(f"{key:>8}" + "".join(f"{n:>22}" for n, _, _ in DESIGNS[1:]) + "      (total energy / FPE, DRAM|SRAM|compute shares of FPE)")
    for p in points:
        tin, tout = (2048, p) if key == "out" else (p, 512)
        res = {n: summary(rn.run(d, b, tin=tin, tout=tout)) for n, d, b in DESIGNS}
        f = res["FPE"]["total_j"]
        line = f"{p:>8}"
        for n, _, _ in DESIGNS[1:]:
            s = res[n]
            line += f"  {s['total_j'] / f:5.2f} ({s['dram_j'] / f:.2f}|{s['sram_j'] / f:.2f}|{s['compute_j'] / f:.2f})"
        print(line + f"   FPE {f:.1f} J")


def fig12(rn):
    print("\n=== Fig. 12: TOPS/W, 512 output tokens ===")
    print("paper: Omni-KV4 / FIGLUT = 1.25x-1.91x across models; Omni ~85-110% above FPE at 128/1024 tokens")
    print("The paper does not say whether Fig. 12 includes DRAM energy; both are shown.")
    for key, label in [("tops_per_w_compute", "compute energy only (GEMM core, as Table VI)"),
                       ("tops_per_w", "total energy (compute + SRAM + DRAM + leakage)")]:
        print(f"\n-- TOPS/W from {label}")
        print(f"{'model':<11}{'in':>6}{'FPE':>8}{'FIGLUT':>8}{'Omni4':>8}{'Omni3':>8}{'Omni4/FIGLUT':>14}{'Omni4/FPE':>11}")
        for model in ["opt-1.3b", "opt-6.7b", "opt-30b", "llama3-8b"]:
            for tin in [128, 1024, 8192]:
                res = {n: summary(rn.run(d, b, model=model, tin=tin, tout=512)) for n, d, b in DESIGNS}
                t = {n: s[key] for n, s in res.items()}
                print(f"{model:<11}{tin:>6}{t['FPE']:>8.2f}{t['FIGLUT']:>8.2f}{t['Omni-KV4']:>8.2f}{t['Omni-KV3']:>8.2f}"
                      f"{t['Omni-KV4'] / t['FIGLUT']:>14.2f}{t['Omni-KV4'] / t['FPE']:>11.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="hardware/configs/omni_opt6.7b.yaml")
    ap.add_argument("--energy", default=None, help="energy table, overrides the one in --config")
    ap.add_argument("--fig11", action="store_true")
    ap.add_argument("--fig12", action="store_true")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    rn = Runner(args.config, args.energy)
    print(f"energy table: {rn.base.get('energy')}")
    if load_config(rn.base).energy and rn.run("omni", 4, tin=128, tout=1).energy_is_placeholder:
        print("NOTE: energy table still marked placeholder: true")
    table_vi(rn)
    if args.fig11 or args.all:
        sweep(rn, "Fig. 11(a): 2048 in, output tokens 256-8K", [256, 512, 1024, 2048, 4096, 8192], "out",
              "paper at 8192 out: Omni-KV4 -59% vs FPE, -54% vs Tender, -46% vs FIGLUT")
        sweep(rn, "Fig. 11(b): 512 out, input tokens 1K-32K", [1024, 2048, 4096, 8192, 16384, 32768], "in",
              "paper at 8192 in: Omni-KV4 -50% vs FPE, -38% vs FIGLUT; Omni-KV3 lowest even at 32K")
    if args.fig12 or args.all:
        fig12(rn)


if __name__ == "__main__":
    main()
