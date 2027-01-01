"""The simulator's RTL timing mode: closed forms against cycle counts measured
on the full 32x4x32 RTL (hardware/scripts/run_latency_check.py)."""
import os

import pytest

from sim import array, rtl_timing
from sim.config import HardwareConfig, load_config
from sim.simulate import run
from sim.workload import GemmOp

CFG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")
MEASURED = [  # mode, M, LUT steps, N, cycles
    ("ws", 8, 128, 256, 691), ("ovl", 8, 128, 256, 307), ("osv", 8, 128, 256, 1355),
    ("ws", 40, 49, 200, 475), ("ovl", 40, 49, 200, 235), ("osv", 40, 49, 200, 3603),
    ("ws", 1, 128, 256, 635), ("ovl", 1, 128, 256, 300),
    ("ws", 256, 256, 128, 2675), ("ovl", 256, 256, 128, 2123),
]


@pytest.mark.parametrize("mode,M,NS,N,cycles", MEASURED)
def test_closed_forms_match_rtl(mode, M, NS, N, cycles):
    got = rtl_timing.osv_cycles(M, NS, N) if mode == "osv" else rtl_timing.ws_cycles(M, NS, N, overlap=mode == "ovl")
    assert got == cycles


@pytest.mark.parametrize("name", ["omni_opt6.7b.yaml", "omni_opt6.7b_rtl.yaml", "omni_kv3_opt6.7b.yaml", None])
def test_default_is_the_verilog(name):
    hw = load_config(os.path.join(CFG, name)).hardware if name else HardwareConfig()
    assert hw.timing == "rtl" and hw.rtl_ws_overlap
    for mode, M, NS, N, cycles in MEASURED:
        if mode != "ws":
            op = GemmOp("x", "AW", "prefill", M, NS, N, NS, NS)
            assert array.run_op(op, hw, "osv" if mode == "osv" else "ws").cycles == cycles


def test_tuned_formulas_agree_with_the_verilog():
    cal = run(os.path.join(CFG, "omni_opt6.7b_fig10.yaml"))
    cfg = load_config(os.path.join(CFG, "omni_opt6.7b.yaml"))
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


def test_zp_end_keeps_the_run_time():
    """Option ZP_END (zero point added at the end): bit-exact cycles in hardware/scripts/run_zp_end_tests.py."""
    base, opt = (load_config(os.path.join(CFG, "omni_opt6.7b_rtl.yaml")) for _ in range(2))
    opt.hardware.zp_end = True
    a, b = run(base), run(opt)
    for x, y in ((a.prefill, b.prefill), (a.decode, b.decode)):
        assert abs(y.latency_cycles / x.latency_cycles - 1) < 0.001
    assert opt.hardware.lut_entries_zp == 16 and rtl_timing.ws_cycles(256, 256, 128, zp_end=True, zp_groups=64) == 2667
    # 4 tokens, all steps of 2 folds carry a zero point: one fold more so that Z is ready
    assert rtl_timing.ws_cycles(64, 64, 128, zp_end=True, zp_groups=64) == 3 * (64 + 64 + 13) + 3


def test_zp_end_energy_of_the_8k_run():
    """hardware/syn/zp_end.md: Synopsys ratios of the new blocks in the simulator."""
    import importlib.util
    path = os.path.join(os.path.dirname(CFG), "scripts", "zp_end_energy.py")
    spec = importlib.util.spec_from_file_location("zp_end_energy", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _, (old, new) = mod.run_pair()
    assert old.total.energy_j == pytest.approx(182.3, abs=0.1)
    assert new.total.energy_j == pytest.approx(176.8, abs=0.1)
