"""B4: conventional FP16 systolic array (Sec. V-D).

Used for the FPE baseline (W4A16KV16: INT4 weights dequantized to FP16,
FP16 MACs) and for FIGLUT's FP backend, which runs all AA-GEMMs
(attention) because FIGLUT's LUTs only support AW-GEMM.

Array: fpe_rows x fpe_cols = 64 x 64 PEs, one FP16 MAC per PE per cycle
-> 4096 MAC/cycle = 4.1 TOPS at 500 MHz (Table I).

WS: rows hold the reduction K, columns hold outputs, M tokens stream.
OS: rows hold tokens, columns hold outputs, K streams through time.
Fold timing uses the same rules (and the same fold_pipelining switch) as
the LUT array in array.py, so the comparison is like for like.
"""
from math import ceil

from .array import ArrayCost, _fold_time


def _weight_bits(op, quant):
    # AW weights stay INT4 in SRAM and are dequantized on the way into the array;
    # AA operands (K^T, V) are FP16 in FPE / FIGLUT.
    return quant.w_bits if op.kind == "AW" else 16


def fp_ws(op, hw, quant):
    R, C = hw.fpe_rows, hw.fpe_cols
    red_folds = ceil(op.K / R)
    col_tiles = ceil(op.N / C)
    # per fold: load weights (R cycles) + stream M tokens + skew R + C - 2;
    # pipelined: the next fold's weights load while M streams.
    steady = max(op.M, R) if hw.fold_pipelining else op.M
    cycles = _fold_time(red_folds * col_tiles, steady, R + R + C - 2, 0, hw)
    cost = ArrayCost(cycles=cycles)
    cost.fp_macs = op.M * op.K * op.N
    cost.weight_reg_bits = op.K * op.N * hw.act_bits          # each FP16 weight loaded once
    cost.weight_hop_bits = cost.weight_reg_bits * R           # ... after shifting down the rows for R cycles
    cost.sram_weight_bits = op.K * op.N * _weight_bits(op, quant)
    cost.dequant_ops = op.K * op.N if op.kind == "AW" else 0
    cost.sram_act_bits = op.M * op.K * hw.act_bits * col_tiles  # activations re-streamed per column tile
    cost.sram_out_bits = op.M * op.N * hw.psum_bits
    cost.accum_adds = op.M * op.N * max(red_folds - 1, 0)
    cost.sram_psum_bits = cost.accum_adds * hw.accum_bits     # FP32 partial sums read and written back between folds
    cost.lookup_slots = cost.cycles * R * C
    return cost


def fp_os(op, hw, quant):
    R, C = hw.fpe_rows, hw.fpe_cols
    row_tiles = ceil(op.M / R)
    col_tiles = ceil(op.N / C)
    drain = min(op.M, R)                                       # psums shift out one row per cycle
    cycles = _fold_time(row_tiles * col_tiles, op.K, R + C - 2, drain, hw)
    cost = ArrayCost(cycles=cycles)
    cost.fp_macs = op.M * op.K * op.N
    cost.sram_weight_bits = op.K * op.N * _weight_bits(op, quant) * row_tiles
    cost.weight_reg_bits = op.K * op.N * hw.act_bits * row_tiles * min(R, op.M)  # systolic hops down the rows
    cost.weight_hop_bits = cost.weight_reg_bits
    cost.dequant_ops = op.K * op.N * row_tiles if op.kind == "AW" else 0
    cost.sram_act_bits = op.M * op.K * hw.act_bits * col_tiles
    cost.sram_out_bits = op.M * op.N * hw.psum_bits
    cost.lookup_slots = cost.cycles * R * C
    return cost


FP_DATAFLOWS = {"ws": fp_ws, "os": fp_os}


def run_fp_op(op, hw, quant, dataflow):
    try:
        fn = FP_DATAFLOWS[dataflow]
    except KeyError:
        raise ValueError(f"FP array dataflow must be one of {sorted(FP_DATAFLOWS)}, got {dataflow}")
    return fn(op, hw, quant).scaled(op.count)


def figlut_aw(op, hw, dataflow):
    """FIGLUT on an AW-GEMM: same LUT array as Omni-LUT (32x4 PEs, 32 RACs,
    4-input half-LUT), but (FIGLUT paper, Sec. IV):
      * the LUT is built from raw activations with adders only (no scaling);
      * each bit-plane's partial sum is multiplied by alpha_i AFTER the
        lookup and added into the accumulator (post-lookup scaling);
      * the offset z is added once per output at the end.
    Bit-planes must stay in separate folds so each can get its own alpha."""
    from .array import run_op
    assert op.kind == "AW"
    cost = run_op(op, hw, dataflow)
    cost.lut_builds_unscaled = cost.lut_builds
    # its LUTs have 8 entries on every bit-plane (no zero point inside)
    cost.lut_entry_moves *= cost.lut_builds * hw.lut_entries / (
        cost.lut_builds * hw.lut_entries + cost.lut_builds_zp * (hw.lut_entries_zp - hw.lut_entries))
    cost.lut_builds = 0.0
    cost.lut_builds_zp = 0.0
    bits = op.steps // op.n_groups
    if dataflow == "ws":
        folds_per_plane = ceil(op.n_groups / hw.rows)
    else:  # OS / OS-V: psums stay in the PE; one scale per plane at the end
        folds_per_plane = 1
    outs = op.M * op.N * op.count
    cost.post_scale_muls = outs * bits * folds_per_plane
    cost.post_adds = outs
    return cost
