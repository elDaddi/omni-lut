"""Effect of each simulator assumption (ASSUMPTIONS.md): change one, keep the rest.

Setting of Table VI: OPT-6.7B, 8192 input and 512 output tokens, W4 KV4.

    python hardware/scripts/sim_assumptions.py
"""
import copy
import os
import sys

import yaml

HW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HW)

from sim.config import load_config  # noqa: E402
from sim.simulate import run  # noqa: E402

ENERGY = "hardware/configs/energy_synth_asap7_mem_clk.yaml"
# label, hardware overrides, quant overrides, energy table
CASES = [
    ("reported", {}, {}, ENERGY),
    ("folds do not overlap", {"fold_pipelining": False}, {}, ENERGY),
    ("same, with the cycle counts of the Verilog", {"fold_pipelining": False, "timing": "rtl"}, {}, ENERGY),
    ("128 outputs read out per cycle", {"psum_drain_per_cycle": 128}, {}, ENERGY),
    ("DRAM at 90 % of its peak", {"dram_gbps": 46.08}, {}, ENERGY),
    ("clock 400 MHz", {"freq_mhz": 400}, {}, ENERGY),
    ("full attention square in prefill", {"causal": False}, {}, ENERGY),
    ("5-bit key channels scattered", {}, {"as_bit_layout": "scattered"}, ENERGY),
    ("one attention head per row in decode", {"osv_attention_mapping": "per_row_heads"}, {}, ENERGY),
    ("own weight scales per 128 outputs", {}, {"w_scale_group": 128}, ENERGY),
    ("activations stay on chip", {"activations_in_dram": False}, {}, ENERGY),
    ("K/V tiles stay on chip in prefill", {"kv_tile_reuse_on_chip": True}, {}, ENERGY),
    ("baselines use OS in decode", {"baseline_decode_dataflow": "os"}, {}, ENERGY),
    ("idle PEs cost nothing", {}, {}, "hardware/configs/energy_synth_asap7_mem.yaml"),
    ("no glitches", {}, {}, "hardware/configs/energy_synth_asap7_mem_clk_noglitch.yaml"),
    ("SRAM at the published 7 nm value", {}, {}, "hardware/configs/energy_synth_asap7_mem_sram7_clk.yaml"),
]


def evaluate(hardware, quant, energy):
    """{design: (seconds, joules, effective TOPS)}"""
    with open(os.path.join(HW, "configs", "omni_opt6.7b.yaml"), encoding="utf-8") as f:
        base = yaml.safe_load(f)
    out = {}
    for design in ("omni", "fpe", "figlut"):
        d = copy.deepcopy(base)
        d.update(design=design, energy=energy)
        d["hardware"].update(hardware)
        d["quant"].update(quant)
        t = run(load_config(d)).total
        sec = t.latency_cycles / (d["hardware"].get("freq_mhz", 500) * 1e6)
        out[design] = (sec, t.energy_j, 2 * t.macs / sec / 1e12)
    return out


def main():
    os.chdir(os.path.dirname(HW))
    print("| One change | Time | Energy | TOPS | TOPS FPE | TOPS FIGLUT | Energy against FPE | against FIGLUT |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, hardware, quant, energy in CASES:
        r = evaluate(hardware, quant, energy)
        (sec, joule, tops), fpe, fig = r["omni"], r["fpe"], r["figlut"]
        print(f"| {label} | {sec:.1f} s | {joule:.0f} J | {tops:.2f} | {fpe[2]:.2f} | {fig[2]:.2f} "
              f"| −{100 * (1 - joule / fpe[1]):.0f} % | −{100 * (1 - joule / fig[1]):.0f} % |")


if __name__ == "__main__":
    main()
