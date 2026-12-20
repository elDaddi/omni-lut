"""E5 check in the simulator: what the AS-Bit channel layout costs.

Rows per (model, context, KV bits, batch):
  E5 (packed)   high-bit key channels reordered offline into frac of the LUT groups
  natural       AS-Bit channels where calibration put them: a fraction `touched`
                of the 4-channel groups holds >= 1 high channel, and the extra key
                plane is looked up for all of them

`touched` defaults to 1 - (1 - frac)^4 (channels independent, 68% at frac 25%);
pass the measured value from the Track A rows (e5.groups_touched_natural) with
--touched. Storage and DRAM traffic do not depend on the layout, so only the
q.k lookups change. Batched rows use M5's per-kernel dataflow choice.

    python hardware/scripts/e5_asbit_layout.py
    python hardware/scripts/e5_asbit_layout.py --touched 0.62 --models llama2-7b
"""
import argparse
import json
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.config import load_config  # noqa: E402
from sim.simulate import run  # noqa: E402

M5 = {"decode_aw_dataflow": "auto", "prefill_aw_dataflow": "auto", "prefill_aa_dataflow": "auto"}


def one(model, t_in, t_out, kv, batch, layout, touched, hw_base, energy, wbuf_kb):
    hw = dict(hw_base)
    if batch > 1:
        hw.update(M5, weight_buffer_kb=wbuf_kb)
    q = {"w_bits": 4, "k_bits": kv, "k_bits_high": kv + 1, "as_bit_frac": 0.25, "v_bits": kv,
         "as_bit_layout": layout}
    if layout == "measured":
        q["as_bit_touched_frac"] = touched
    cfg = load_config({"model": model, "energy": energy, "quant": q, "hardware": hw,
                       "workload": {"input_tokens": t_in, "output_tokens": t_out, "batch": batch}})
    r = run(cfg)
    f = cfg.hardware.freq_mhz * 1e6
    qk = [x for x in r.decode_last_layer if x.name == "qk"][0]
    return dict(model=model, t_in=t_in, kv=kv, batch=batch, layout=layout,
                touched=touched if layout == "measured" else None,
                decode_s=r.decode.latency_cycles / f, decode_j=r.decode.energy_j,
                total_j=r.total.energy_j, qk_cycles_last=qk.latency_cycles,
                qk_pj_last=sum(qk.energy_pj.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="hardware/configs/omni_opt6.7b.yaml")
    ap.add_argument("--energy", default=None)
    ap.add_argument("--models", nargs="+", default=["llama2-7b", "opt-6.7b"])
    ap.add_argument("--inputs", nargs="+", type=int, default=[1024, 8192, 32768])
    ap.add_argument("--output-tokens", type=int, default=512)
    ap.add_argument("--kv", nargs="+", type=int, default=[3, 4])
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 16])
    ap.add_argument("--touched", type=float, default=1 - 0.75 ** 4)
    ap.add_argument("--weight-buffer-kb", type=float, default=256.0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    with open(a.config) as fh:
        base = yaml.safe_load(fh) or {}
    hw_base = dict(base.get("hardware") or {})
    energy = a.energy or base.get("energy", "hardware/configs/energy_pratyush.yaml")
    print(f"energy: {energy}\nnatural-order touched groups: {a.touched:.3f} (E5: 0.25)")
    hdr = (f"{'model':<10}{'in':>6}{'KV':>3}{'B':>4}  {'q.k cyc x':>9}{'decode t x':>11}"
           f"{'decode E x':>11}{'total E x':>10}")
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for m in a.models:
        for t in a.inputs:
            for kv in a.kv:
                for b in a.batches:
                    e5 = one(m, t, a.output_tokens, kv, b, "packed", None, hw_base, energy,
                             a.weight_buffer_kb)
                    nat = one(m, t, a.output_tokens, kv, b, "measured", a.touched, hw_base,
                              energy, a.weight_buffer_kb)
                    rows += [e5, nat]
                    print(f"{m:<10}{t:>6}{kv:>3}{b:>4}  "
                          f"{nat['qk_cycles_last'] / e5['qk_cycles_last']:>9.3f}"
                          f"{nat['decode_s'] / e5['decode_s']:>11.4f}"
                          f"{nat['decode_j'] / e5['decode_j']:>11.4f}"
                          f"{nat['total_j'] / e5['total_j']:>10.4f}")
    print("\n(x = natural order / E5; > 1 means E5 saves that much)")
    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        with open(a.json, "w") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
