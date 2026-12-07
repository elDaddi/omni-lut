"""B3: energy model. Event counts x per-event energy from a YAML table.

The table (configs/sim/energy_pratyush.yaml) lists energy per event in pJ.
Components follow Table VII of the paper (PE array, LGU, BQU, FIFOs)
plus the accumulator, on-chip SRAM, off-chip DRAM and leakage, so the
output can be compared with Table VII and Fig. 11 (DRAM / SRAM / compute).
"""
from dataclasses import dataclass

import yaml

REQUIRED = [
    "fp16_add", "fp16_mul", "compare", "lut_read", "lut_entry_move",
    "weight_reg_bit", "fifo_bit", "sram_read_bit", "sram_write_bit",
    "dram_bit", "static_power_mw",
]

COMPONENTS = ["pe_array", "lgu", "bqu", "fifo", "accumulator", "fp_array", "sram", "dram", "static"]
COMPUTE = ["pe_array", "lgu", "bqu", "fifo", "accumulator", "fp_array"]
# fp_array: FP16 systolic array of the baselines (FPE, FIGLUT's AA backend), incl. FPE's INT4->FP16 dequantizers


@dataclass
class EnergyTable:
    values: dict
    source: str = ""

    def __getitem__(self, k):
        return self.values[k]

    @property
    def is_placeholder(self):
        return bool(self.values.get("placeholder", False))


def load_energy_table(path):
    with open(path) as f:
        data = yaml.safe_load(f)
    missing = [k for k in REQUIRED if k not in data or data[k] is None]
    if missing:
        raise ValueError(f"{path}: missing energy values {missing}")
    return EnergyTable(values=data, source=str(path))


def op_energy_pj(cost, bqu, dram_read_bytes, dram_write_bytes, e, hw):
    """Energy (pJ) of one op, split into components. cost: ArrayCost, bqu: BquCost."""
    g = hw.group_size
    out = dict.fromkeys(COMPONENTS, 0.0)
    out["pe_array"] = (cost.lookups * (e["lut_read"] + e["fp16_add"])
                       + cost.lut_entry_moves * e["lut_entry_move"]
                       + cost.weight_reg_bits * e["weight_reg_bit"])
    # LGU: scaling stage (4 multiplies) + table stage (6 add + 6 sub) per LUT;
    # zero-point term on the first bit-plane: 4-element dot product (4 mul + 3 add)
    # added to every stored entry (lut_entries adds).
    per_lut = g * e["fp16_mul"] + 12 * e["fp16_add"]
    per_zp = g * e["fp16_mul"] + (g - 1) * e["fp16_add"] + hw.lut_entries * e["fp16_add"]
    out["lgu"] = cost.lut_builds * per_lut + cost.lut_builds_zp * per_zp
    out["bqu"] = bqu.compares * e["compare"] + bqu.addsubs * e["fp16_add"] + bqu.muls * e["fp16_mul"]
    out["fifo"] = cost.fifo_bits * e["fifo_bit"]
    out["accumulator"] = (cost.accum_adds * e["fp16_add"]
                          + cost.post_scale_muls * (e["fp16_mul"] + e["fp16_add"])   # FIGLUT post-lookup scaling
                          + cost.post_adds * e["fp16_add"])                          # FIGLUT offset
    out["lgu"] += cost.lut_builds_unscaled * hw.figlut_lut_adds * e["fp16_add"]       # FIGLUT LUT generator
    out["fp_array"] = (cost.fp_macs + cost.dequant_ops) * (e["fp16_mul"] + e["fp16_add"])
    # SRAM: array-side reads/writes, plus DRAM fills (written into SRAM) and
    # write-backs (read out of SRAM).
    sram_reads = cost.sram_act_bits + cost.sram_weight_bits + dram_write_bytes * 8
    sram_writes = cost.sram_out_bits + dram_read_bytes * 8
    out["sram"] = sram_reads * e["sram_read_bit"] + sram_writes * e["sram_write_bit"]
    out["dram"] = (dram_read_bytes + dram_write_bytes) * 8 * e["dram_bit"]
    return out


def static_energy_pj(cycles, e, hw):
    seconds = cycles / (hw.freq_mhz * 1e6)
    return e["static_power_mw"] * 1e-3 * seconds * 1e12
