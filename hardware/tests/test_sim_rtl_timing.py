"""The simulator's RTL timing mode: closed forms against cycle counts measured
on the full 32x4x32 RTL (hardware/scripts/run_latency_check.py)."""
import os

import pytest

from sim import rtl_timing
from sim.config import HardwareConfig, load_config
from sim.simulate import run

CFG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
MEASURED = [  # mode, M, LUT steps, N, cycles
    ("ws", 8, 128, 256, 675), ("ovl", 8, 128, 256, 305), ("osv", 8, 128, 256, 1355),
    ("ws", 40, 49, 200, 467), ("ovl", 40, 49, 200, 233), ("osv", 40, 49, 200, 3603),
    ("ws", 1, 128, 256, 619), ("ovl", 1, 128, 256, 298),
    ("ws", 256, 256, 128, 2659), ("ovl", 256, 256, 128, 2121),
]


@pytest.mark.parametrize("mode,M,NS,N,cycles", MEASURED)
def test_closed_forms_match_rtl(mode, M, NS, N, cycles):
    got = rtl_timing.osv_cycles(M, NS, N) if mode == "osv" else rtl_timing.ws_cycles(M, NS, N, overlap=mode == "ovl")
    assert got == cycles


def test_default_is_the_calibrated_model():
    assert HardwareConfig().timing == "model"


def test_calibrated_totals_agree_with_rtl_timing():
    cal = run(os.path.join(CFG, "omni_opt6.7b.yaml"))
    cfg = load_config(os.path.join(CFG, "omni_opt6.7b_rtl.yaml"))
    rtl = run(cfg)
    for a, b in ((cal.prefill, rtl.prefill), (cal.decode, rtl.decode)):
        assert abs(a.latency_cycles / b.latency_cycles - 1) < 0.002
    cfg.hardware.rtl_ws_overlap = False
    slow = run(cfg)
    assert 1.04 < slow.prefill.latency_cycles / rtl.prefill.latency_cycles < 1.06


def test_bad_timing_name():
    cfg = load_config(os.path.join(CFG, "omni_opt6.7b.yaml"))
    cfg.hardware.timing = "verilog"
    with pytest.raises(ValueError):
        run(cfg)
