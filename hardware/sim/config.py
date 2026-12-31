"""Simulator configuration: hardware, quantization and workload settings.

Everything the simulator assumes lives here, with the paper section it
comes from. A YAML file (hardware/configs/*.yaml) overrides any field.
Fields marked ASSUMPTION are not stated in the paper; they are our guess
and should be checked or swept.
"""
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class HardwareConfig:
    # --- Stated in the paper -------------------------------------------
    rows: int = 32               # PE rows, one LGU per row (Sec. IV-D, Fig. 9). ASSUMPTION: "32x4" read as 32 rows x 4 cols
    cols: int = 4                # PEs per row
    rac_per_pe: int = 32         # 32 binary weights share one LUT in each PE (Sec. IV-D)
    group_size: int = 4          # 4 activations build one LUT (Sec. IV-C)
    lut_entries: int = 8         # half-LUT: 8 of the 16 entries stored, sign flip gives the rest (Sec. IV-C)
    act_bits: int = 16           # FP16 activations (W4A16KVx, Sec. V-D)
    freq_mhz: float = 500.0      # Table I
    dram_gbps: float = 51.2      # LPDDR5 peak bandwidth (Sec. V-C)
    flash_tile: int = 256        # FlashAttention tile size (Sec. V-C)
    prefill_dataflow: str = "ws"     # WS for prefill (Sec. IV-D)
    decode_dataflow: str = "osv"     # OS-V for decode (Sec. IV-D)
    lut_entries_zp: int = 16     # LUT of a group's first bit-plane: all 16 entries, z already added (our RTL, hardware/rtl/lut/lgu.v)
    lgu_pipeline_stages: int = 3     # scaling + table generation (Sec. IV-C) + the zero-point stage of our RTL
    bqu_width: int = 128             # one head vector per pass, no extra cycles (Sec. IV-B)
    causal: bool = True              # decoder-only LLMs: prefill attention skips tiles above the diagonal
    # --- Baselines (B4, Sec. V-D, Table I) -------------------------------
    fpe_rows: int = 64               # FPE: 64x64 FP16 systolic array (also FIGLUT's FP backend for AA-GEMM)
    fpe_cols: int = 64
    baseline_prefill_dataflow: str = "ws"   # FIGLUT is weight-stationary (FIGLUT paper, Sec. IV)
    baseline_decode_dataflow: str = "ws"    # ASSUMPTION: baselines have no OS-V; FPE uses the same as FIGLUT ("ws" or "os")
    area_mm2_omni: float = 0.53      # Table I. Leakage (static_power_mw, given for Omni-LUT) is scaled by
    area_mm2_fpe: float = 0.64       # area for the baselines. ASSUMPTION: leakage proportional to area.
    area_mm2_figlut: float = 1.03    # FIGLUT incl. its FP backend (Table I footnote)
    figlut_lut_adds: int = 14        # FIGLUT LUT generator: 14 additions per 4-input LUT, no multipliers (FIGLUT paper)
    # --- ASSUMPTIONS (not in the paper) --------------------------------
    timing: str = "rtl"               # Array cycles for WS and OS-V. "rtl": the cycle counts of our Verilog
                                      # (rtl_timing.py, checked against lut_core by run_latency_check.py).
                                      # "model": the formulas in array.py with the two knobs below; they were once
                                      # tuned to the paper's Fig. 10 and are kept only to compare
                                      # (hardware/configs/omni_opt6.7b_fig10.yaml).
    rtl_ws_overlap: bool = True       # timing "rtl": lut_core's WS_OVERLAP option, the next fold's weights load while
                                      # the current fold streams (needs a second weight register per PE).
                                      # False = lut_core's own default, one fold after the other.
    fold_pipelining: bool = True      # Do consecutive folds overlap on the FP16 array of the baselines (fp_array.py)?
                                      # ASSUMPTION: yes, like ours. Also used by timing "model" for the LUT array.
                                      # False = SCALE-Sim style, every fold pays its own load/fill/drain.
    psum_drain_per_cycle: int = 128   # OS: psums read out of the array per cycle at the end of a fold. 128 = one per
                                      # PE, as our Verilog does in OS-V. OS-V itself uses it only with timing "model".
    osv_attention_mapping: str = "broadcast"  # OS-V for attention ops whose N (= head_dim for A x V) is far below
                                              # the 4096-wide output tile. "broadcast": paper text, one LUT
                                              # broadcast, other LGUs gated. "per_row_heads": each row runs a
                                              # different head with its own LGU and FIFO (our reading, NOT stated).
    vpu_lanes: int = 64               # non-GEMM VPU (hardware/sim/vpu.py): FP16 element-ops per cycle, same for every
                                      # design. The paper gives no VPU size; only used for end-to-end results.
    psum_bits: int = 16               # finished outputs, written to the unified buffer in FP16
    accum_bits: int = 32              # partial sums between WS folds: the PEs and the accumulator add in FP32
    weights_scale_bits: int = 16      # FP16 alpha and zero point
    activations_in_dram: bool = True  # AW-GEMM inputs/outputs go to DRAM (False: they stay in the unified buffer)
    kv_tile_reuse_on_chip: bool = False  # prefill: K/V tiles stay on chip across query tiles (False: re-read per query tile, FlashAttention-2 style)

    @property
    def num_pes(self):
        return self.rows * self.cols

    @property
    def dram_bytes_per_cycle(self):
        return self.dram_gbps * 1e9 / (self.freq_mhz * 1e6)


@dataclass
class QuantConfig:
    """Same field names as the Track A configs (software/configs/a3_*.yaml)."""
    w_bits: int = 4                 # BCQ weights (W4)
    w_scale_group: int = 0          # outputs that share one set of weight scales (alpha per bit-plane + zero point,
                                    # per input row). 0 = one set for all outputs, as the paper describes: in decode
                                    # LGU 0 alone serves the array (accuracy runs: w_scale_dir: in, w_group_size:
                                    # null, w_fit: comp). 128 = one set per PE row, every row then uses its own LGU.
    k_bits: int = 4                 # low key bit width b
    k_bits_high: int = None         # high key bit width b_h for AS-Bit channels; default b + 1
    as_bit_frac: float = 0.25       # fraction of key channels at b_h (paper uses 25%)
    v_bits: int = 4                 # per-token BC-UQ values
    as_bit_layout: str = "packed"   # ASSUMPTION: high-bit channels permuted next to each other offline,
                                    # so they fill whole 4-channel groups ("scattered": spread evenly, worst case)
    kv_fp16: bool = False           # KV cache kept in FP16 (FPE / FIGLUT: W4A16KV16). Set automatically by `design`.

    def __post_init__(self):
        if self.k_bits_high is None:
            self.k_bits_high = self.k_bits + 1


@dataclass
class WorkloadConfig:
    input_tokens: int = 8192
    output_tokens: int = 512
    batch: int = 1                  # paper: edge serving, batch 1 (Sec. V-C)


@dataclass
class SimConfig:
    design: str = "omni"            # omni | figlut | fpe  (B4 baselines, Sec. V-D)
    model: object = "opt-6.7b"
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)
    quant: QuantConfig = field(default_factory=QuantConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    energy: str = "hardware/configs/energy_pratyush.yaml"


def _fill(cls, data):
    data = dict(data or {})
    names = {f.name for f in fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise KeyError(f"{cls.__name__}: unknown keys {sorted(unknown)}")
    return cls(**data)


def load_config(path_or_dict):
    """Read a simulator YAML (or a dict with the same layout)."""
    if isinstance(path_or_dict, (str, Path)):
        with open(path_or_dict) as f:
            data = yaml.safe_load(f) or {}
    else:
        data = dict(path_or_dict)
    return SimConfig(
        design=data.get("design", "omni"),
        model=data.get("model", "opt-6.7b"),
        workload=_fill(WorkloadConfig, data.get("workload")),
        quant=_fill(QuantConfig, data.get("quant")),
        hardware=_fill(HardwareConfig, data.get("hardware")),
        energy=data.get("energy", SimConfig.energy),
    )
