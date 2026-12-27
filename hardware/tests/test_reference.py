"""The numbers printed in hardware/REFERENCE.md against their sources."""
import json
import os
import sys

import pytest

HW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HW, "scripts"))

from sim import rtl_timing  # noqa: E402
from sim.config import load_config  # noqa: E402
from sim.simulate import compute_energy_j, run  # noqa: E402

with open(os.path.join(HW, "REFERENCE.md"), encoding="utf-8") as f:
    TEXT = f.read()
with open(os.path.join(HW, "syn", "results_dc.json"), encoding="utf-8") as f:
    DC = json.load(f)


def cells(first):
    """Cells of the table row that starts with this first cell."""
    rows = [x for x in TEXT.splitlines() if x.startswith(f"| {first} |")]
    assert rows, f"no row {first!r}"
    return [c.strip().strip("*") for c in rows[0].strip("|").split("|")]


@pytest.mark.parametrize("row,block", [
    ("FP16 adder", "fp16_add"), ("FP16 multiplier", "fp16_mul"), ("FP32 adder", "fp32_add"), ("RAC", "rac"),
    ("PE (32 RACs + registers)", "pe"), ("LGU", "lgu"), ("Weight FIFO of one PE", "fifo"),
    ("Accumulator bank (32 FP32 adders)", "acc_bank"), ("BQU", "bqu"),
    ("*Baseline:* FP16 PE (FPE)", "fpe_pe"), ("*Baseline:* FIGLUT table generator", "figlut_lgu")])
def test_block_areas(row, block):
    area = float(cells(row)[4].replace(",", ""))
    assert area == pytest.approx(DC["blocks"][block]["area_um2"], abs=0.51)


def test_worked_example():
    pytest.importorskip("torch")
    import worked_example as w
    q, W, _ = w.example()
    out, st = w.lut_gemm(q, W, trace=True)
    printed = [float(x.replace("−", "-")) for x in cells("Table, 3-bit keys")[1:]]
    assert printed == pytest.approx(out[0].tolist(), abs=6e-4)
    op, hw, c = w.cost(q, W)
    assert (c.lut_builds, c.lookups, c.lut_entry_moves, c.fifo_bits) == (6, 48, 64, 192)
    assert rtl_timing.osv_cycles(1, op.steps, op.N) == 50
    e = w.energy(c, hw, "synthesis", 88)
    assert e["pe_array"] + e["lgu"] + e["fifo"] == pytest.approx(152.8, abs=0.06)
    assert e["sram"] == pytest.approx(67.7, abs=0.06) and e["dram"] == pytest.approx(2818, abs=0.6)


@pytest.mark.parametrize("design,row,total,seconds", [
    ("fpe", "FPE (64×64 FP16 array)", 294.5, 178.0), ("figlut", "FIGLUT", 252.3, 126.5),
    ("omni", "**Omni-LUT KV4**", 181.7, 78.1)])
def test_whole_run(design, row, total, seconds, monkeypatch):
    monkeypatch.chdir(os.path.dirname(HW))
    cfg = load_config("hardware/configs/omni_opt6.7b.yaml")
    cfg.design, cfg.energy = design, "hardware/configs/energy_synth_asap7_mem.yaml"
    t = run(cfg).total
    c = cells(row)
    assert float(c[6]) == total == pytest.approx(t.energy_j, abs=0.06)
    assert float(c[7].split()[0]) == seconds == pytest.approx(t.latency_cycles / 5e8, abs=0.06)
    logic = sum(float(x) for x in c[1:4] if x != "–")
    assert logic == pytest.approx(compute_energy_j(t), abs=0.2)


@pytest.mark.parametrize("design,row,compute,total", [
    ("fpe", "FPE", 142.0, 327.6), ("figlut", "FIGLUT", 92.1, 266.7), ("omni", "Omni-LUT KV4", 78.2, 183.1)])
def test_whole_run_with_clock(design, row, compute, total, monkeypatch):
    monkeypatch.chdir(os.path.dirname(HW))
    cfg = load_config("hardware/configs/omni_opt6.7b.yaml")
    cfg.design, cfg.energy = design, "hardware/configs/energy_synth_asap7_mem_clk.yaml"
    t = run(cfg).total
    assert compute == pytest.approx(compute_energy_j(t), abs=0.06) and total == pytest.approx(t.energy_j, abs=0.06)
    line = next(x for x in TEXT.splitlines() if x.startswith(f"| {row} |") and "(paper" in x)
    assert f"| {compute} (paper" in line and f"**{total}**" in line
