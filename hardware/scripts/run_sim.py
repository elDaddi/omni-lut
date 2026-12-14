"""Run the Omni-LUT simulator on one config and print per-layer tables + totals.

    python hardware/scripts/run_sim.py hardware/configs/omni_opt6.7b.yaml
    python hardware/scripts/run_sim.py hardware/configs/omni_opt6.7b.yaml --input-tokens 2048 --output-tokens 256
    python hardware/scripts/run_sim.py hardware/configs/omni_opt6.7b.yaml --json results/sim/opt6.7b.json

Run from the repo root.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.config import load_config  # noqa: E402
from sim.energy import COMPONENTS, COMPUTE  # noqa: E402
from sim.simulate import compute_energy_j, run, throughput_tops  # noqa: E402
from sim.workload import key_bits_per_vector, key_steps  # noqa: E402


def op_table(title, rows, hw):
    print(f"\n{title}")
    hdr = f"{'op':<10}{'M':>6}{'K':>7}{'N':>7}{'count':>7}{'compute cyc':>14}{'DRAM cyc':>12}{'bound':>9}{'util':>7}{'energy uJ':>11}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        e_uj = sum(r.energy_pj.values()) * 1e-6
        print(f"{r.name:<10}{r.M:>6}{r.K:>7}{r.N:>7}{r.count:>7}{r.compute_cycles:>14,.0f}"
              f"{r.memory_cycles:>12,.0f}{r.bound:>9}{r.utilization:>7.2f}{e_uj:>11.1f}")


def phase_summary(name, p, hw):
    sec = p.latency_cycles / (hw.freq_mhz * 1e6)
    print(f"\n{name}: latency {sec:.3f} s | compute-only {p.compute_cycles / (hw.freq_mhz * 1e6):.3f} s | "
          f"effective {throughput_tops(p, hw):.3f} TOPS | DRAM {p.dram_bytes / 1e9:.2f} GB | energy {p.energy_j:.2f} J")
    tot = sum(p.energy_pj.values()) or 1.0
    for k in COMPONENTS:
        v = p.energy_pj[k]
        print(f"    {k:<12}{v * 1e-12:>10.3f} J  {100 * v / tot:5.1f}%")


def compute_core_table(p):
    """Same rows as the paper's Table VII (energy part)."""
    comp = {k: p.energy_pj[k] for k in COMPUTE}
    tot = sum(comp.values()) or 1.0
    print("\nCompute-core energy (compare with Table VII: PE array 90.1%, LGU 5.4%, BQU 0.25%, FIFOs 3.9%)")
    for k, v in comp.items():
        print(f"    {k:<12}{v * 1e-12:>10.3f} J  {100 * v / tot:5.1f}%")
    print(f"    {'total':<12}{compute_energy_j(p):>10.3f} J")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--input-tokens", type=int)
    ap.add_argument("--output-tokens", type=int)
    ap.add_argument("--json", help="write the full result as JSON here")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.input_tokens:
        cfg.workload.input_tokens = args.input_tokens
    if args.output_tokens:
        cfg.workload.output_tokens = args.output_tokens
    r = run(cfg)
    hw, q, m = cfg.hardware, cfg.quant, r.model

    if r.energy_is_placeholder:
        print("WARNING: energy table is still PLACEHOLDER values; joules are not meaningful yet.")
    k_eff = key_bits_per_vector(m.head_dim, q) / m.head_dim
    print(f"design: {cfg.design}")
    print(f"model {m.name}: {m.n_layers} layers, d={m.d_model}, heads={m.n_heads}/{m.n_kv_heads} kv, head_dim={m.head_dim}")
    print(f"workload: {cfg.workload.input_tokens} in / {cfg.workload.output_tokens} out, batch 1")
    print(f"quant: W{q.w_bits}, K{q.k_bits} (+{q.as_bit_frac:.0%} channels at {q.k_bits_high} bits -> "
          f"{k_eff:.2f} bits/elem, {key_steps(m.head_dim, q, hw.group_size)} LUT steps per q.k), V{q.v_bits}")
    print(f"array {hw.rows}x{hw.cols} PEs x {hw.rac_per_pe} RAC @ {hw.freq_mhz:.0f} MHz, "
          f"prefill {hw.prefill_dataflow.upper()}, decode {hw.decode_dataflow.upper()}, DRAM {hw.dram_gbps} GB/s")

    op_table("Prefill, one layer (attention ops summed over heads and FlashAttention tiles)", r.prefill_layer, hw)
    op_table("Decode, one layer, first step", r.decode_first_layer, hw)
    op_table("Decode, one layer, last step", r.decode_last_layer, hw)
    phase_summary("PREFILL (all layers)", r.prefill, hw)
    phase_summary("DECODE (all layers, all steps)", r.decode, hw)
    phase_summary("TOTAL", r.total, hw)
    compute_core_table(r.total)

    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(r.to_dict(), f, indent=1)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
