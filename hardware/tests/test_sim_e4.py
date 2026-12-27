"""E4 (extension): the simulator's out_convert energy key and the E4 tables."""
import os

import pytest

from sim.config import load_config
from sim.energy import EnergyTable, load_energy_table
from sim.simulate import run

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(ROOT, "hardware", "configs", "energy_pratyush.yaml")


def cfg(t_in=256, t_out=16):
    return load_config({"model": "opt-125m", "energy": BASE,
                        "workload": {"input_tokens": t_in, "output_tokens": t_out},
                        "quant": {"w_bits": 4, "k_bits": 4, "k_bits_high": 5, "as_bit_frac": 0.25, "v_bits": 4}})


def test_out_convert_absent_or_zero_changes_nothing():
    e = load_energy_table(BASE)
    r0 = run(cfg(), e).total.energy_j
    r1 = run(cfg(), EnergyTable(values={**e.values, "out_convert": 0.0})).total.energy_j
    assert r0 == r1


def test_out_convert_is_charged_per_output():
    e = load_energy_table(BASE)
    r0 = run(cfg(), e).total
    r1 = run(cfg(), EnergyTable(values={**e.values, "out_convert": 1.0})).total
    d = r1.energy_pj["accumulator"] - r0.energy_pj["accumulator"]
    assert d > 0
    assert r1.energy_pj["pe_array"] == r0.energy_pj["pe_array"]


@pytest.mark.parametrize("name", ["energy_pratyush_e4_eb16_ab32.yaml", "energy_synth_asap7_yosys_e4_eb16_ab32.yaml"])
def test_e4_tables_lower_compute_energy(name):
    p = os.path.join(ROOT, "hardware", "configs", name)
    if not os.path.exists(p):
        pytest.skip("run hardware/scripts/e4_energy.py")
    base = p.replace("_e4_eb16_ab32", "")
    r0 = run(cfg(), load_energy_table(base)).total
    r1 = run(cfg(), load_energy_table(p)).total
    assert r1.energy_pj["pe_array"] < 0.6 * r0.energy_pj["pe_array"]
    assert r1.energy_pj["dram"] == r0.energy_pj["dram"]
    assert r1.latency_cycles == r0.latency_cycles
