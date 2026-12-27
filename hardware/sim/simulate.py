"""Top level: prefill + all decode steps, per layer and per op.

For every op:
  compute cycles  from the array model (array.py)
  memory cycles   = DRAM bytes / (51.2 GB/s / 500 MHz)
  latency         = max(compute, memory)   (roofline, as in Sec. V-C)
  energy          from energy.py
All decoder layers are identical, so one layer is simulated and
multiplied by n_layers. Decode steps differ only in attention length, so
the linear layers are simulated once and the attention ops once per step.
"""
from dataclasses import dataclass, field, asdict

import copy

from . import array, bqu, fp_array, vpu
from .config import load_config
from .energy import COMPONENTS, COMPUTE, dram_background_pj, load_energy_table, op_energy_pj, static_energy_pj, with_dram_capacity
from .models import get_model
from .workload import decode_layer_ops, memory_footprint_bytes, prefill_layer_ops


@dataclass
class OpResult:
    name: str
    kind: str
    phase: str
    M: int
    K: int
    N: int
    count: int
    macs: float
    compute_cycles: float
    dram_bytes: float
    memory_cycles: float
    latency_cycles: float
    utilization: float
    energy_pj: dict

    @property
    def bound(self):
        return "memory" if self.memory_cycles > self.compute_cycles else "compute"


@dataclass
class PhaseTotal:
    macs: float = 0.0
    compute_cycles: float = 0.0
    latency_cycles: float = 0.0
    dram_bytes: float = 0.0
    energy_pj: dict = field(default_factory=lambda: dict.fromkeys(COMPONENTS, 0.0))

    def add(self, r, times=1):
        self.macs += r.macs * times
        self.compute_cycles += r.compute_cycles * times
        self.latency_cycles += r.latency_cycles * times
        self.dram_bytes += r.dram_bytes * times
        for k, v in r.energy_pj.items():
            self.energy_pj[k] += v * times

    def merge(self, o):
        self.macs += o.macs
        self.compute_cycles += o.compute_cycles
        self.latency_cycles += o.latency_cycles
        self.dram_bytes += o.dram_bytes
        for k, v in o.energy_pj.items():
            self.energy_pj[k] += v

    @property
    def energy_j(self):
        return sum(self.energy_pj.values()) * 1e-12


DESIGNS = ("omni", "figlut", "fpe")


def op_cost(op, cfg, phase):
    """Which engine runs this op, by design (Sec. V-D):
      omni   : every GEMM on the LUT array (WS prefill / OS-V decode)
      figlut : AW-GEMM on the LUT array with post-lookup scaling, AA-GEMM on the FP backend
      fpe    : every GEMM on the 64x64 FP16 array"""
    hw = cfg.hardware
    if cfg.design == "omni":
        df = hw.prefill_dataflow if phase == "prefill" else hw.decode_dataflow
        return array.run_op(op, hw, df)
    df = hw.baseline_prefill_dataflow if phase == "prefill" else hw.baseline_decode_dataflow
    if cfg.design == "figlut" and op.kind == "AW":
        return fp_array.figlut_aw(op, hw, df)
    if cfg.design in ("figlut", "fpe"):
        return fp_array.run_fp_op(op, hw, cfg.quant, df)
    raise ValueError(f"design must be one of {DESIGNS}, got {cfg.design}")


def simulate_op(op, model, cfg, etable, dataflow=None):
    hw = cfg.hardware
    cost = op_cost(op, cfg, op.phase)
    bq = bqu.op_cost(op, model.head_dim, cfg.quant)
    dram = op.dram_read + op.dram_write
    mem_cycles = dram / hw.dram_bytes_per_cycle
    latency = max(cost.cycles, mem_cycles)
    e = op_energy_pj(cost, bq, op.dram_read, op.dram_write, etable, hw)
    e["dram"] += dram_background_pj(latency, etable, hw)
    area = {"omni": hw.area_mm2_omni, "fpe": hw.area_mm2_fpe, "figlut": hw.area_mm2_figlut}[cfg.design]
    e["static"] = static_energy_pj(latency, etable, hw) * area / hw.area_mm2_omni
    return OpResult(op.name, op.kind, op.phase, op.M, op.K, op.N, op.count, op.macs,
                    cost.cycles, dram, mem_cycles, latency, cost.utilization, e)


@dataclass
class SimResult:
    config: object
    model: object
    prefill_layer: list          # OpResult per op, one layer
    decode_first_layer: list     # OpResult per op, one layer, first decode step
    decode_last_layer: list      # ... last decode step
    prefill: PhaseTotal          # all layers
    decode: PhaseTotal           # all layers, all decode steps
    energy_source: str = ""
    energy_is_placeholder: bool = False
    by_kind: dict = field(default_factory=dict)   # "AW" / "AA" -> PhaseTotal, prefill + decode
    vpu: PhaseTotal = field(default_factory=PhaseTotal)  # non-GEMM operators (hardware/sim/vpu.py), not in `total`

    @property
    def total(self):
        """GEMM engine only (what Table VI, Fig. 11 and Fig. 12 report)."""
        t = PhaseTotal()
        t.merge(self.prefill)
        t.merge(self.decode)
        return t

    @property
    def system_total(self):
        """End to end: GEMM engine + non-GEMM operators on the VPU (Fig. 14)."""
        t = self.total
        t.merge(self.vpu)
        return t

    def to_dict(self):
        def ops(rs):
            return [dict(asdict(r), bound=r.bound) for r in rs]

        def phase(p):
            return dict(asdict(p), energy_j=p.energy_j)
        return {
            "model": asdict(self.model),
            "config": asdict(self.config),
            "energy_source": self.energy_source,
            "energy_is_placeholder": self.energy_is_placeholder,
            "prefill_layer": ops(self.prefill_layer),
            "decode_first_layer": ops(self.decode_first_layer),
            "decode_last_layer": ops(self.decode_last_layer),
            "prefill": phase(self.prefill),
            "decode": phase(self.decode),
            "total": phase(self.total),
        }


def run(cfg, etable=None):
    """cfg: SimConfig or path to a YAML. Returns SimResult."""
    if not hasattr(cfg, "hardware"):
        cfg = load_config(cfg)
    if etable is None:
        etable = load_energy_table(cfg.energy)
    if cfg.design not in DESIGNS:
        raise ValueError(f"design must be one of {DESIGNS}, got {cfg.design}")
    if cfg.design != "omni" and not cfg.quant.kv_fp16:
        cfg = copy.deepcopy(cfg)
        cfg.quant.kv_fp16 = True      # FPE and FIGLUT keep the KV cache in FP16 (W4A16KV16)
    model = get_model(cfg.model)
    hw, wl = cfg.hardware, cfg.workload
    if wl.batch != 1:
        raise NotImplementedError("only batch 1 is modelled (the paper's edge setting)")
    L = model.n_layers
    T_in, T_out = wl.input_tokens, wl.output_tokens
    etable = with_dram_capacity(etable, memory_footprint_bytes(model, cfg.quant, T_in + T_out, hw.weights_scale_bits))

    by_kind = {"AW": PhaseTotal(), "AA": PhaseTotal()}

    # Prefill: one layer, x n_layers.
    pre = [simulate_op(op, model, cfg, etable, hw.prefill_dataflow)
           for op in prefill_layer_ops(model, cfg.quant, hw, T_in)]
    prefill = PhaseTotal()
    for r in pre:
        prefill.add(r, L)
        by_kind[r.kind].add(r, L)

    # Decode: step s appends token T_in + s, so the cache holds T_in + s + 1 tokens.
    decode = PhaseTotal()
    first = last = []
    for s in range(T_out):
        ops = decode_layer_ops(model, cfg.quant, hw, T_in + s + 1)
        if s == 0:
            first = [simulate_op(op, model, cfg, etable, hw.decode_dataflow) for op in ops]
            linear = [r for r in first if r.kind == "AW"]
            for r in linear:                       # identical in every step
                decode.add(r, L * T_out)
                by_kind["AW"].add(r, L * T_out)
            step = first
        else:
            step = linear + [simulate_op(op, model, cfg, etable, hw.decode_dataflow)
                             for op in ops if op.kind == "AA"]
        for r in step:
            if r.kind == "AA":
                decode.add(r, L)
                by_kind["AA"].add(r, L)
        if s == T_out - 1:
            last = step
    return SimResult(cfg, model, pre, first, last, prefill, decode,
                     etable.source, etable.is_placeholder, by_kind,
                     vpu_total(model, cfg, etable, T_in, T_out))


def vpu_total(model, cfg, etable, T_in, T_out):
    """Non-GEMM operators of the whole run on the VPU (hardware/sim/vpu.py)."""
    hw = cfg.hardware
    work = vpu.prefill_layer(model, T_in, hw.causal)
    for s in range(T_out):                 # decode step s: cache holds T_in + s + 1 tokens
        step = vpu.decode_layer(model, T_in + s + 1)
        work.elements += step.elements
        work.ops += step.ops
    work.elements *= model.n_layers
    work.ops *= model.n_layers
    t = PhaseTotal()
    t.latency_cycles = t.compute_cycles = vpu.cycles(work, hw)
    t.energy_pj["vpu"], t.energy_pj["sram"] = vpu.energy_pj(work, etable)
    t.energy_pj["dram"] = dram_background_pj(t.latency_cycles, etable, hw)
    area = {"omni": hw.area_mm2_omni, "fpe": hw.area_mm2_fpe, "figlut": hw.area_mm2_figlut}[cfg.design]
    t.energy_pj["static"] = static_energy_pj(t.latency_cycles, etable, hw) * area / hw.area_mm2_omni
    return t


def throughput_tops(phase_total, hw, use_latency=True):
    cycles = phase_total.latency_cycles if use_latency else phase_total.compute_cycles
    seconds = cycles / (hw.freq_mhz * 1e6)
    return 2 * phase_total.macs / seconds / 1e12 if seconds else 0.0


def compute_energy_j(p):
    return sum(p.energy_pj[k] for k in COMPUTE) * 1e-12
