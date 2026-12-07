"""B2 check: Fig. 10 of the paper, throughput of WS vs OS vs OS-V.

Paper (OPT-6.7B, 4096 input tokens, 512 output tokens):
  prefill: WS ~1.3x OS
  decode:  OS-V ~1.49x OS and ~1.68x WS

Runs the whole model with each dataflow forced for both phases and prints
throughput twice: compute-only (array cycles) and roofline (max of
compute and DRAM time per op, as in Sec. V-C).

    python scripts/sim_fig10.py
    python scripts/sim_fig10.py --model llama2-7b --osv-attention-mapping per_row_heads
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sim.config import load_config  # noqa: E402
from sim.simulate import run, throughput_tops  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="opt-6.7b")
    ap.add_argument("--input-tokens", type=int, default=4096)
    ap.add_argument("--output-tokens", type=int, default=512)
    ap.add_argument("--k-bits", type=int, default=4)
    ap.add_argument("--v-bits", type=int, default=4)
    ap.add_argument("--osv-attention-mapping", default="broadcast", choices=["broadcast", "per_row_heads"])
    ap.add_argument("--energy", default="configs/sim/energy_pratyush.yaml")
    args = ap.parse_args()

    res = {}
    for df in ["ws", "os", "osv"]:
        cfg = load_config({
            "model": args.model,
            "energy": args.energy,
            "workload": {"input_tokens": args.input_tokens, "output_tokens": args.output_tokens},
            "quant": {"k_bits": args.k_bits, "v_bits": args.v_bits},
            "hardware": {"prefill_dataflow": df, "decode_dataflow": df,
                         "osv_attention_mapping": args.osv_attention_mapping},
        })
        r = run(cfg)
        hw = cfg.hardware
        res[df] = {
            "prefill_compute": throughput_tops(r.prefill, hw, use_latency=False),
            "prefill_roofline": throughput_tops(r.prefill, hw),
            "decode_compute": throughput_tops(r.decode, hw, use_latency=False),
            "decode_roofline": throughput_tops(r.decode, hw),
        }

    print(f"{args.model}, {args.input_tokens} in / {args.output_tokens} out, KV{args.k_bits}/{args.v_bits}, "
          f"OS-V attention mapping: {args.osv_attention_mapping}")
    print(f"{'dataflow':<10}{'prefill TOPS':>14}{'(roofline)':>12}{'decode TOPS':>14}{'(roofline)':>12}")
    for df, v in res.items():
        print(f"{df.upper():<10}{v['prefill_compute']:>14.3f}{v['prefill_roofline']:>12.3f}"
              f"{v['decode_compute']:>14.3f}{v['decode_roofline']:>12.3f}")

    def ratio(a, b, key):
        return res[a][key] / res[b][key]
    print("\nratio            compute  roofline  paper")
    print(f"prefill WS/OS    {ratio('ws', 'os', 'prefill_compute'):7.2f}  {ratio('ws', 'os', 'prefill_roofline'):8.2f}   1.30")
    print(f"decode OS-V/OS   {ratio('osv', 'os', 'decode_compute'):7.2f}  {ratio('osv', 'os', 'decode_roofline'):8.2f}   1.49")
    print(f"decode OS-V/WS   {ratio('osv', 'ws', 'decode_compute'):7.2f}  {ratio('osv', 'ws', 'decode_roofline'):8.2f}   1.68")


if __name__ == "__main__":
    main()
