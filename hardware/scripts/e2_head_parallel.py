"""E2 check: head-parallel OS-V (osv_attention_mapping per_row_heads) against
the paper's broadcast OS-V, in the Track B simulator.

Decode P.V (av) has only head_dim outputs per head, so with one broadcast LUT
the 4096-wide output tile is ~3% used. per_row_heads runs one head per row
(32 LGUs active instead of 1). Everything else (prefill WS, linear layers,
QK^T) is unchanged, so the gain shows up in decode attention only.

    python hardware/scripts/e2_head_parallel.py                      # default sweep
    python hardware/scripts/e2_head_parallel.py --energy hardware/configs/energy_synth_asap7.yaml
"""
import argparse
import json
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.config import load_config  # noqa: E402
from sim.simulate import run, throughput_tops  # noqa: E402


def one(model, t_in, t_out, kv, mapping, hw_base, energy):
    cfg = load_config({
        "model": model, "energy": energy,
        "workload": {"input_tokens": t_in, "output_tokens": t_out},
        "quant": {"w_bits": 4, "k_bits": kv, "k_bits_high": kv + 1, "as_bit_frac": 0.25,
                  "v_bits": kv},
        "hardware": {**hw_base, "osv_attention_mapping": mapping},
    })
    r = run(cfg)
    hw = cfg.hardware
    f = hw.freq_mhz * 1e6
    av = [x for x in r.decode_last_layer if x.name == "av"][0]
    aa = r.by_kind["AA"]
    return dict(model=model, t_in=t_in, t_out=t_out, kv=kv, mapping=mapping,
                decode_s=r.decode.latency_cycles / f, total_s=r.total.latency_cycles / f,
                decode_j=r.decode.energy_j, total_j=r.total.energy_j,
                attn_s=aa.latency_cycles / f, attn_j=aa.energy_j,
                decode_tops=throughput_tops(r.decode, hw),
                av_util_last=av.utilization, av_bound_last=av.bound)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="hardware/configs/omni_opt6.7b.yaml",
                    help="hardware block and energy file come from here")
    ap.add_argument("--energy", default=None)
    ap.add_argument("--models", nargs="+", default=["opt-6.7b", "llama2-7b", "opt-1.3b"])
    ap.add_argument("--inputs", nargs="+", type=int, default=[1024, 4096, 8192])
    ap.add_argument("--output-tokens", type=int, default=512)
    ap.add_argument("--kv", nargs="+", type=int, default=[4, 3])
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    with open(a.config) as fh:
        base = yaml.safe_load(fh) or {}
    hw_base = dict(base.get("hardware") or {})
    energy = a.energy or base.get("energy", "hardware/configs/energy_pratyush.yaml")
    print(f"energy: {energy}\nhardware: {hw_base}")
    hdr = (f"{'model':<10}{'in':>6}{'KV':>4}  {'decode s':>9} {'-> E2':>8} {'x':>6}  "
           f"{'total s':>8} {'-> E2':>8} {'x':>6}  {'decode J':>9} {'-> E2':>8} {'%':>6}  "
           f"{'total J':>8} {'-> E2':>8} {'%':>6}  {'av util':>8} {'-> E2':>6}")
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for m in a.models:
        for t in a.inputs:
            for kv in a.kv:
                b = one(m, t, a.output_tokens, kv, "broadcast", hw_base, energy)
                e = one(m, t, a.output_tokens, kv, "per_row_heads", hw_base, energy)
                rows += [b, e]
                print(f"{m:<10}{t:>6}{kv:>4}  {b['decode_s']:>9.3f} {e['decode_s']:>8.3f} "
                      f"{b['decode_s'] / e['decode_s']:>6.2f}  {b['total_s']:>8.3f} "
                      f"{e['total_s']:>8.3f} {b['total_s'] / e['total_s']:>6.2f}  "
                      f"{b['decode_j']:>9.3f} {e['decode_j']:>8.3f} "
                      f"{100 * (e['decode_j'] / b['decode_j'] - 1):>6.1f}  {b['total_j']:>8.3f} "
                      f"{e['total_j']:>8.3f} {100 * (e['total_j'] / b['total_j'] - 1):>6.1f}  "
                      f"{b['av_util_last']:>8.3f} {e['av_util_last']:>6.3f}")
    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        with open(a.json, "w") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
