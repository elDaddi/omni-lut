"""E2 + M5 check: head-parallel OS-V (E2) combined with batch-aware dataflow
selection (M5, from MxGLUT's reconfigurable OS/WS dataflow), in the Track B
simulator.

Rows per (model, context, KV bits):
  paper        batch 1, WS prefill / OS-V decode, broadcast OS-V   (the baseline)
  E2           batch 1, per_row_heads OS-V for decode attention
  B=n paper    n requests batched, the paper's dataflows (OS-V decode linears,
               which re-read the weights once per token when they don't fit on chip)
  B=n M5       n requests, every op picks its fastest dataflow (ws / os / osv)
  B=n E2+M5    the same with per_row_heads OS-V for decode attention

The batch-1 rows use no weight-buffer limit (the old model); every batched
row uses --weight-buffer-kb. Prints per-token decode latency and energy,
end-to-end energy per request, and the decode dataflow M5 chose.

    python hardware/scripts/e2_m5_batch_dataflow.py
    python hardware/scripts/e2_m5_batch_dataflow.py --energy hardware/configs/energy_synth_asap7_mem.yaml
"""
import argparse
import json
import os
import sys
from collections import Counter

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.config import load_config  # noqa: E402
from sim.models import get_model  # noqa: E402
from sim.simulate import run  # noqa: E402
from sim.workload import key_bits_per_vector, value_bits_per_vector  # noqa: E402

VARIANTS = {
    # name: (mapping, dataflow overrides, use weight buffer)
    "paper": ("broadcast", {}, False),
    "E2": ("per_row_heads", {}, False),
    "paper-batched": ("broadcast", {}, True),
    "M5": ("broadcast", {"decode_aw_dataflow": "auto", "prefill_aw_dataflow": "auto",
                         "prefill_aa_dataflow": "auto"}, True),
    "E2+M5": ("per_row_heads", {"decode_aw_dataflow": "auto", "prefill_aw_dataflow": "auto",
                                "prefill_aa_dataflow": "auto"}, True),
}


def kv_cache_gb(model, quant_kv, t_ctx, batch):
    m = get_model(model)
    q = load_config({"quant": {"k_bits": quant_kv, "v_bits": quant_kv}}).quant
    bits = key_bits_per_vector(m.head_dim, q) + value_bits_per_vector(m.head_dim, q)
    return batch * m.n_layers * m.n_kv_heads * t_ctx * bits / 8 / 1e9


def one(model, t_in, t_out, kv, batch, variant, hw_base, energy, wbuf_kb):
    mapping, dfs, use_buf = VARIANTS[variant]
    hw = {**hw_base, "osv_attention_mapping": mapping, **dfs}
    if use_buf:
        hw["weight_buffer_kb"] = wbuf_kb
    cfg = load_config({
        "model": model, "energy": energy,
        "workload": {"input_tokens": t_in, "output_tokens": t_out, "batch": batch},
        "quant": {"w_bits": 4, "k_bits": kv, "k_bits_high": kv + 1, "as_bit_frac": 0.25, "v_bits": kv},
        "hardware": hw,
    })
    r = run(cfg)
    f = cfg.hardware.freq_mhz * 1e6
    toks = batch * t_out
    dec_df = Counter(x.dataflow for x in r.decode_first_layer if x.kind == "AW")
    pre_df = Counter(x.dataflow for x in r.prefill_layer if x.kind == "AW")
    av = [x for x in r.decode_last_layer if x.name == "av"][0]
    aw_dec = [x for x in r.decode_first_layer if x.kind == "AW"]
    return dict(
        model=model, t_in=t_in, t_out=t_out, kv=kv, batch=batch, variant=variant,
        decode_s=r.decode.latency_cycles / f, prefill_s=r.prefill.latency_cycles / f,
        total_s=r.total.latency_cycles / f,
        decode_j=r.decode.energy_j, prefill_j=r.prefill.energy_j, total_j=r.total.energy_j,
        ms_per_token=1e3 * r.decode.latency_cycles / f / t_out,          # one decode step (all requests)
        tok_per_s=toks / (r.decode.latency_cycles / f),
        mj_per_token=1e3 * r.decode.energy_j / toks,
        j_per_request=r.total.energy_j / batch,
        decode_energy_split={k: v * 1e-12 / toks for k, v in r.decode.energy_pj.items()},
        decode_aw_dataflow=dict(dec_df), prefill_aw_dataflow=dict(pre_df),
        decode_aw_bound=dict(Counter(x.bound for x in aw_dec)),
        av_util_last=av.utilization, av_bound_last=av.bound,
        kv_cache_gb=kv_cache_gb(model, kv, t_in + t_out, batch),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="hardware/configs/omni_opt6.7b.yaml",
                    help="hardware block and energy file come from here")
    ap.add_argument("--energy", default=None)
    ap.add_argument("--models", nargs="+", default=["opt-6.7b", "llama2-7b"])
    ap.add_argument("--inputs", nargs="+", type=int, default=[1024, 8192])
    ap.add_argument("--output-tokens", type=int, default=512)
    ap.add_argument("--kv", nargs="+", type=int, default=[4])
    ap.add_argument("--batches", nargs="+", type=int, default=[4, 16, 64])
    ap.add_argument("--weight-buffer-kb", type=float, default=256.0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    with open(a.config) as fh:
        base = yaml.safe_load(fh) or {}
    hw_base = dict(base.get("hardware") or {})
    energy = a.energy or base.get("energy", "hardware/configs/energy_pratyush.yaml")
    print(f"energy: {energy}\nhardware: {hw_base}\nweight buffer (batched rows): {a.weight_buffer_kb} KB")
    hdr = (f"{'model':<10}{'in':>6}{'KV':>3}{'B':>4} {'variant':<14}{'ms/step':>9}{'tok/s':>9}{'x':>7}"
           f"{'mJ/tok':>9}{'x':>7}{'J/req':>8}{'x':>7}  {'decode AW dataflow':<22}{'av util':>8}{'KV GB':>7}")
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for m in a.models:
        for t in a.inputs:
            for kv in a.kv:
                runs = [(1, "paper"), (1, "E2")]
                for b in a.batches:
                    runs += [(b, "paper-batched"), (b, "M5"), (b, "E2+M5")]
                base_r = None
                for b, v in runs:
                    x = one(m, t, a.output_tokens, kv, b, v, hw_base, energy, a.weight_buffer_kb)
                    if base_r is None:
                        base_r = x
                    x["speedup_tok_s"] = x["tok_per_s"] / base_r["tok_per_s"]
                    x["energy_x_per_tok"] = base_r["mj_per_token"] / x["mj_per_token"]
                    x["energy_x_per_req"] = base_r["j_per_request"] / x["j_per_request"]
                    rows.append(x)
                    dfs = ",".join(f"{k}:{n}" for k, n in sorted(x["decode_aw_dataflow"].items()))
                    print(f"{m:<10}{t:>6}{kv:>3}{b:>4} {v:<14}{x['ms_per_token']:>9.2f}{x['tok_per_s']:>9.1f}"
                          f"{x['speedup_tok_s']:>7.2f}{x['mj_per_token']:>9.2f}{x['energy_x_per_tok']:>7.2f}"
                          f"{x['j_per_request']:>8.2f}{x['energy_x_per_req']:>7.2f}  {dfs:<22}"
                          f"{x['av_util_last']:>8.3f}{x['kv_cache_gb']:>7.1f}")
                print()
    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        with open(a.json, "w") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
