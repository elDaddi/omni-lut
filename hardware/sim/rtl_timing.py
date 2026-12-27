"""Cycle counts of the RTL (hardware/rtl/array/lut_core.v), start to done.

Closed forms of the controller FSM. hardware/scripts/run_latency_check.py runs
the real RTL and fails if a measured cycle count differs from these by even
one cycle, so they can stand in for the RTL on operations that are too big
to simulate. HardwareConfig.timing = "rtl" makes the simulator use them.

They cover the array only: the RTL has no DRAM, so memory time stays a model
in both timing modes.
"""
from math import ceil


def ws_cycles(M, NS, N, rows=32, cols=4, rac=32, overlap=False):
    """WS GEMM, M tokens x N outputs over NS LUT steps.
    overlap False: lut_core default, each fold loads, streams and empties alone.
    overlap True:  lut_core #(.WS_OVERLAP(1)), a new fold every max(M, rows) cycles."""
    folds = ceil(NS / rows) * ceil(N / (cols * rac))
    if overlap:
        return (folds - 1) * max(M, rows) + M + rows + cols + 13 + max(rows - cols - 2, 0)
    return folds * (2 * rows + M + cols + 10) + 3


def osv_cycles(M, NS, N, rows=32, cols=4, rac=32):
    """OS-V GEMM: per token and 4096-output tile, NS steps + 5 pipeline cycles
    + `cols` cycles for the LUT to pass the row's PEs + `rac` cycles in which every
    row line sends its results (cols per row, rows*cols = 128 outputs per cycle)."""
    return M * ceil(N / (rows * cols * rac)) * (NS + rac + cols + 5) + 3
