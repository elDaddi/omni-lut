"""Decode KV traffic and energy of the extension scenarios (E1, E3) vs KV4/KV3.

    python hardware/scripts/sim_extensions.py hardware/configs/ext_e1e3_opt6.7b.yaml
    python hardware/scripts/sim_extensions.py hardware/configs/ext_e1e3_opt6.7b.yaml --input-tokens 2048

Prints, per scenario: KV bytes read by decode attention, total decode DRAM,
decode energy, end-to-end energy and latency, each also relative to the first
scenario. Run from the repo root.
"""
import argparse
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402

from sim.config import load_config  # noqa: E402
from sim.simulate import run  # noqa: E402
from sim.workload import decode_layer_ops  # noqa: E402


def decode_kv_bytes(res):
    """KV-cache bytes read by decode attention over all steps and layers."""
    cfg, model = res.config, res.model
    T_in, T_out = cfg.workload.input_tokens, cfg.workload.output_tokens
    tot = 0.0
    for s in range(T_out):
        for op in decode_layer_ops(model, cfg.quant, cfg.hardware, T_in + s + 1):
            if op.kind == "AA":
                q = model.n_heads * model.head_dim * cfg.hardware.act_bits / 8
                tot += op.dram_read - (q if (op.name == "qk" and cfg.hardware.activations_in_dram) else 0)
    return tot * model.n_layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--input-tokens", type=int)
    ap.add_argument("--output-tokens", type=int)
    a = ap.parse_args()
    with open(a.config) as f:
        y = yaml.safe_load(f)
    rows = []
    for sc in y["scenarios"]:
        d = copy.deepcopy(y["base"])
        d["quant"] = sc["quant"]
        if a.input_tokens:
            d.setdefault("workload", {})["input_tokens"] = a.input_tokens
        if a.output_tokens:
            d.setdefault("workload", {})["output_tokens"] = a.output_tokens
        res = run(load_config(d))
        f = res.config.hardware.freq_mhz * 1e6
        tot = res.total
        rows.append(dict(name=sc["name"], kv=decode_kv_bytes(res) / 1e9,
                         dram=res.decode.dram_bytes / 1e9, e_dec=res.decode.energy_j,
                         e_tot=tot.energy_j, lat_dec=res.decode.latency_cycles / f,
                         lat_tot=tot.latency_cycles / f))
    b = rows[0]
    wl = y["base"].get("workload", {})
    print(f"model {y['base'].get('model')}, input {a.input_tokens or wl.get('input_tokens')}, "
          f"output {a.output_tokens or wl.get('output_tokens')}")
    hdr = (f"{'scenario':<30}{'decode KV GB':>13}{'rel':>6}{'decode DRAM GB':>15}{'decode J':>10}"
           f"{'rel':>6}{'total J':>9}{'rel':>6}{'decode s':>9}{'total s':>9}")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['name']:<30}{r['kv']:>13.1f}{r['kv']/b['kv']:>6.2f}{r['dram']:>15.1f}"
              f"{r['e_dec']:>10.2f}{r['e_dec']/b['e_dec']:>6.2f}{r['e_tot']:>9.2f}"
              f"{r['e_tot']/b['e_tot']:>6.2f}{r['lat_dec']:>9.2f}{r['lat_tot']:>9.2f}")


if __name__ == "__main__":
    main()
