"""B3: energy model. Event counts x per-event energy from a YAML table.

The table (hardware/configs/energy_pratyush.yaml) lists energy per event in pJ.
Components follow Table VII of the paper (PE array, LGU, BQU, FIFOs)
plus the accumulator, on-chip SRAM, off-chip DRAM and leakage, so the
output can be compared with Table VII and Fig. 11 (DRAM / SRAM / compute).
"""
from dataclasses import dataclass
from math import ceil

import yaml

REQUIRED = [
    "fp16_add", "fp16_mul", "compare", "lut_read", "lut_entry_move",
    "weight_reg_bit", "fifo_bit", "sram_read_bit", "sram_write_bit",
    "dram_bit", "static_power_mw",
]

# Optional block-level energies (pJ), e.g. from synthesis (hardware/configs/energy_synth_asap7.yaml).
# When a key is present it replaces the primitive-op formula for that block;
# when absent the formula below is used (energy_pratyush.yaml has none of them).
#   rac_lookup      one RAC operation (LUT read + sign flip + accumulate), replaces lut_read + fp16_add
#   lgu_lut_build   one LUT built by an LGU (all pipeline stages), replaces 4 mul + 12 add
#   lgu_zp_extra    extra energy of a LUT that carries the zero-point term (first bit-plane)
#   accum_add       one add in the output accumulator, replaces fp16_add there
#   bqu_vector      one key or value head vector quantized by the BQU, replaces the compare/add/mul count
#   fp_mac          one MAC of the baselines' FP16 PE (incl. its registers), replaces fp16_mul + fp16_add
#   figlut_lut_build  one FIGLUT LUT (adders only), replaces figlut_lut_adds x fp16_add
#   vpu_op          one FP16 element-op on the non-GEMM VPU, replaces fp16_mul + fp16_add
#   out_convert     E4 (extension): one integer -> FP32 conversion per LUT-array output
#                   (absent = 0, the paper's FP32 RACs need none)
#   dram_read_bit, dram_write_bit   DRAM energy per bit by direction, both replace dram_bit
#   dram_background_mw   DRAM standby and refresh power of 8 GB, charged for the whole run (absent = 0:
#                   dram_bit is then meant to include it)
#   dram_extra_8gb_mw    the same for every further 8 GB that the weights and KV cache need
#   Clock (hardware/syn/clock_energy.md): registers draw clock power in every cycle the array runs, also in
#   PEs without work. Tables with these keys hold operation energies without that part.
#   pe_clock, fp_pe_clock      one LUT PE / one FP16 PE, per cycle of the operation
#   lgu_clock, figlut_lgu_clock, fifo_clock   one LGU / one Weight FIFO, per cycle it is in use
#   bqu_clock                  the BQU, per cycle of an operation that writes keys or values
#   weight_hop_bit             one weight bit shifted by one row, replaces weight_reg_bit
OPTIONAL = ["rac_lookup", "lgu_lut_build", "lgu_zp_extra", "accum_add", "bqu_vector",
            "fp_mac", "figlut_lut_build", "vpu_op", "out_convert",
            "dram_read_bit", "dram_write_bit", "dram_background_mw", "dram_extra_8gb_mw",
            "pe_clock", "fp_pe_clock", "lgu_clock", "figlut_lgu_clock", "fifo_clock", "bqu_clock", "weight_hop_bit"]

COMPONENTS = ["pe_array", "lgu", "bqu", "fifo", "accumulator", "fp_array", "e12", "vpu", "sram", "dram", "static"]
COMPUTE = ["pe_array", "lgu", "bqu", "fifo", "accumulator", "fp_array", "e12"]   # e12: E1/E2 RTL logic (sim/e12.py)
# vpu: non-GEMM operators (hardware/sim/vpu.py); only in SimResult.vpu / system_total, never in a GEMM op
# fp_array: FP16 systolic array of the baselines (FPE, FIGLUT's AA backend), incl. FPE's INT4->FP16 dequantizers


@dataclass
class EnergyTable:
    values: dict
    source: str = ""

    def __getitem__(self, k):
        return self.values[k]

    def get(self, k, default=None):
        v = self.values.get(k)
        return default if v is None else v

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
    lookup = e.get("rac_lookup", e["lut_read"] + e["fp16_add"])
    accum = e.get("accum_add", e["fp16_add"])
    out["pe_array"] = (cost.lookups * lookup
                       + cost.lut_entry_moves * e["lut_entry_move"]
                       + cost.weight_reg_bits * e["weight_reg_bit"])
    # LGU: scaling stage (4 multiplies) + table stage (6 add + 6 sub) per LUT;
    # zero-point term on the first bit-plane: 4-element dot product (4 mul + 3 add)
    # added to every entry of that LUT (lut_entries_zp adds).
    per_lut = e.get("lgu_lut_build", g * e["fp16_mul"] + 12 * e["fp16_add"])
    per_zp = e.get("lgu_zp_extra", g * e["fp16_mul"] + (g - 1) * e["fp16_add"] + hw.lut_entries_zp * e["fp16_add"])
    out["lgu"] = cost.lut_builds * per_lut + cost.lut_builds_zp * per_zp
    if e.get("bqu_vector") is not None:
        out["bqu"] = bqu.vectors * e["bqu_vector"]
    else:
        out["bqu"] = bqu.compares * e["compare"] + bqu.addsubs * e["fp16_add"] + bqu.muls * e["fp16_mul"]
    out["fifo"] = cost.fifo_bits * e["fifo_bit"]
    out["accumulator"] = (cost.accum_adds * accum
                          + cost.post_scale_muls * (e["fp16_mul"] + accum)           # FIGLUT post-lookup scaling
                          + cost.post_adds * accum)                                  # FIGLUT offset
    if cost.lookups and e.get("out_convert"):                                         # E4 int -> FP32, per output
        out["accumulator"] += cost.sram_out_bits / hw.psum_bits * e["out_convert"]
    out["lgu"] += cost.lut_builds_unscaled * e.get("figlut_lut_build", hw.figlut_lut_adds * e["fp16_add"])  # FIGLUT LUT generator
    out["fp_array"] = (cost.fp_macs * e.get("fp_mac", e["fp16_mul"] + e["fp16_add"])
                       + cost.dequant_ops * (e["fp16_mul"] + e["fp16_add"]))      # INT4 -> FP16 dequantizers
    # Clock of every register in use, for each cycle of the operation (0 in tables without these keys).
    if cost.fp_macs:
        out["fp_array"] += cost.lookup_slots * e.get("fp_pe_clock", 0.0)
    else:
        out["pe_array"] += cost.lookup_slots / hw.rac_per_pe * e.get("pe_clock", 0.0)
        out["lgu"] += cost.lgu_slots * e.get("figlut_lgu_clock" if cost.lut_builds_unscaled else "lgu_clock", 0.0)
        out["fifo"] += cost.fifo_slots * e.get("fifo_clock", 0.0)
    if bqu.vectors:
        out["bqu"] += cost.cycles * e.get("bqu_clock", 0.0)
    if e.get("weight_hop_bit") is not None:
        part = "fp_array" if cost.fp_macs else "pe_array"
        out["pe_array"] -= cost.weight_reg_bits * e["weight_reg_bit"]
        out[part] += cost.weight_hop_bits * e["weight_hop_bit"]
    # SRAM: array-side reads/writes, plus DRAM fills (written into SRAM) and
    # write-backs (read out of SRAM).
    sram_reads = cost.sram_act_bits + cost.sram_weight_bits + cost.sram_psum_bits + dram_write_bytes * 8
    sram_writes = cost.sram_out_bits + cost.sram_psum_bits + dram_read_bytes * 8
    out["sram"] = sram_reads * e["sram_read_bit"] + sram_writes * e["sram_write_bit"]
    out["dram"] = 8 * (dram_read_bytes * e.get("dram_read_bit", e["dram_bit"])
                       + dram_write_bytes * e.get("dram_write_bit", e["dram_bit"]))
    return out


def with_dram_capacity(e, footprint_bytes):
    """The table with dram_background_mw raised to the memory this run needs, in steps of 8 GB."""
    extra = max(0, ceil(footprint_bytes / 2**33) - 1) * e.get("dram_extra_8gb_mw", 0.0)
    if not extra:
        return e
    return EnergyTable(dict(e.values, dram_background_mw=e.get("dram_background_mw", 0.0) + extra), e.source)


def dram_background_pj(cycles, e, hw):
    """Same memory for every design, so it is not scaled with the core's area as leakage is."""
    return e.get("dram_background_mw", 0.0) * 1e-3 * cycles / (hw.freq_mhz * 1e6) * 1e12


def static_energy_pj(cycles, e, hw):
    seconds = cycles / (hw.freq_mhz * 1e6)
    return e["static_power_mw"] * 1e-3 * seconds * 1e12
