"""Speed and energy of every combination of the extensions E1-E4.

    python hardware/scripts/sim_combinations.py                 # tables on screen, a few seconds
    python hardware/scripts/sim_combinations.py --json results/extensions/combinations.json

Simulator only. OPT-6.7B with W4 weights, 512 output tokens, 500 MHz, with the
calibrated cycle model. Every value is relative to the paper's design with KV4 at
batch 1; batched runs are counted per request.

  E1  KV3, 8 planes for the first token, 4 planes for the newest 64 tokens
  E2  tau = 8. Shares of skipped value rows and of key planes read, measured at 2048 tokens:
      with E1 on OPT-6.7B (hpc7_e1e3_opt6.7b_prajna.log), without E1 (KV4) on OPT-1.3B
      (e3_vskip_asbit50_opt1.3b.jsonl), because KV4 + E2 was not run on OPT-6.7B
  E3  energy tables of the 24-bit integer LUT datapath
  E4  16 requests together (--batch), the fastest dataflow for each operation

The logic that E1 and E2 add to the controller is not modelled.
"""
import argparse
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "hardware"))

from sim.config import load_config  # noqa: E402
from sim.simulate import run  # noqa: E402

ENERGY = {"assumed": "hardware/configs/energy_pratyush{}.yaml",
          "synthesis": "hardware/configs/energy_synth_asap7{}.yaml"}
CONTEXTS = (1024, 8192, 32768)
COMBOS = ["".join(c) for n in range(5) for c in itertools.combinations("1234", n)]


def make_config(combo, context, energy, batch):
    e1, e2, e3, e4 = (x in combo for x in "1234")
    bits = 3 if e1 else 4
    quant = dict(w_bits=4, k_bits=bits, v_bits=bits, as_bit_frac=0.25)
    if e1:
        quant.update(e1_sink_tokens=1, e1_sink_planes=8, e1_recent=[[64, 4]])
    if e2:
        quant.update(e3_v_skip=0.3327, e3_k_read_frac=0.9009) if e1 else \
            quant.update(e3_v_skip=0.541, e3_k_read_frac=0.8501)
    hw = dict(fold_pipelining=True, psum_drain_per_cycle=4)
    if e4:
        hw.update(weight_buffer_kb=256.0, decode_aw_dataflow="auto",
                  prefill_aw_dataflow="auto", prefill_aa_dataflow="auto")
    return dict(model="opt-6.7b", quant=quant, hardware=hw,
                energy=ENERGY[energy].format("_e4_eb24_ab32" if e3 else ""),
                workload=dict(input_tokens=context, output_tokens=512, batch=batch if e4 else 1))


def simulate(job):
    os.chdir(ROOT)   # the energy tables are given relative to the repository root
    combo, context, energy, batch = job
    r = run(load_config(make_config(*job)))
    n = r.config.workload.batch
    s = n * r.config.hardware.freq_mhz * 1e6
    return dict(prefill_s=r.prefill.latency_cycles / s, decode_s=r.decode.latency_cycles / s,
                total_s=r.total.latency_cycles / s, total_j=r.total.energy_j / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16, help="requests served together with E4")
    ap.add_argument("--json", help="also write all rows to this file")
    a = ap.parse_args()
    jobs = [(c, t, e, a.batch) for t in CONTEXTS for c in COMBOS for e in ENERGY]
    with ProcessPoolExecutor() as pool:
        res = dict(zip(jobs, pool.map(simulate, jobs)))
    rows = []
    for t in CONTEXTS:
        print(f"\n{t} input tokens, 512 output tokens")
        print(f"{'':<16}{'decode speed':>13}{'whole run':>11}{'energy, assumed':>17}{'energy, synthesis':>19}")
        for c in COMBOS:
            r = {e: res[c, t, e, a.batch] for e in ENERGY}
            b = {e: res["", t, e, a.batch] for e in ENERGY}
            row = dict(context=t, extensions=[f"E{x}" for x in c], batch=a.batch if "4" in c else 1,
                       **{k: round(v, 4) for k, v in r["assumed"].items() if k != "total_j"},
                       decode_speedup=round(b["assumed"]["decode_s"] / r["assumed"]["decode_s"], 5),
                       total_speedup=round(b["assumed"]["total_s"] / r["assumed"]["total_s"], 5))
            for e in ENERGY:
                row[f"total_j_{e}"] = round(r[e]["total_j"], 2)
                row[f"energy_change_{e}"] = round(r[e]["total_j"] / b[e]["total_j"] - 1, 4)
            rows.append(row)
            print(f"{' + '.join(row['extensions']) or 'paper, KV4':<16}{row['decode_speedup']:>12.2f}x"
                  f"{row['total_speedup']:>10.2f}x{row['energy_change_assumed']:>17.0%}"
                  f"{row['energy_change_synthesis']:>19.0%}")
    if a.json:
        with open(a.json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(rows, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
