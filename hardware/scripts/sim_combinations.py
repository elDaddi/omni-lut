"""Speed and energy of every combination of the extensions E1-E4.

    python hardware/scripts/sim_combinations.py                 # tables on screen, a few seconds
    python hardware/scripts/sim_combinations.py --json results/extensions/combinations.json

Simulator only. OPT-6.7B with W4 weights, 512 output tokens, 500 MHz, with the
calibrated cycle model (--model, with --skip-kv4 and --skip-e1, for another one). Every value is relative to the paper's design with KV4 at
batch 1; batched runs are counted per request.

  E1  KV3, 8 planes for the first token, 4 planes for the newest 64 tokens (the hand-set
      plan, "b3 s1x8 r64x4"). --e1-plan takes any plan in the notation of the plan search
      (software/scripts/s4_search.py), such as LLaMA2-7B's pick "b4 s4x8 r16x6 r64x5 o3":
      b = native planes, sNxP = first N tokens at P planes, rNxP = newest N at P, oP = the
      other tokens at P. Plans act in decode; prefill reads b planes of every token, or
      with pP only the first P planes ("b4 s4x8 r16x6 r64x5 o3 p3": a shorter step list).
      Give --skip-e1 the share measured with the same plan
  E2  tau = 8. Shares of skipped value rows and of key planes read, measured on OPT-6.7B at
      2048 tokens: with E1 in hpc7_e1e3_opt6.7b_prajna.log, without E1 (KV4) in
      hpc14_e1_e2_opt6.7b_prajna.log. --e2-rule final gives the E2 simple version (final
      scores, every key plane read); pass the shares measured with that rule
  E3  energy tables of the 24-bit integer LUT datapath
  E4  16 requests together (--batch), the fastest dataflow for each operation

E1 and E2 are simulated as the RTL builds them (quant.e12_hw, hardware/sim/e12.py):
every key plane is read (the RTL has no key-plane early exit, so the measured
key-plane share is not used), Q.K^T runs as a main and a ring pass, E2 reads the
tile out once per test plane, and the added logic costs energy and leakage
(hardware/syn/results_dc.json). --average gives the older model: E1 and E2 as
averages, key planes read as measured, logic not counted.

The synthesis table uses the DRAM and SRAM energies of hardware/memory/README.md, with
the standby power of as much memory as the weights and KV caches need (--memory).

Columns also give the decode KV-cache bytes and the core area relative to the
paper's design (synthesized core 0.8045 mm2; E3 0.4315 mm2; + E1 / E2 logic).
"""
import argparse
import itertools
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "hardware"))

from sim.config import load_config  # noqa: E402
from sim import e12  # noqa: E402
from sim.simulate import run  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "hardware", "scripts"))
from sim_extensions import decode_kv_bytes  # noqa: E402

ENERGY = {"assumed": "hardware/configs/energy_pratyush{}.yaml",
          "synthesis": "hardware/configs/energy_synth_asap7{}.yaml"}
MEMORY = {"assumed": "", "sourced": "_mem", "sourced-sram7": "_mem_sram7",
          "sourced-clock": "_mem_clk"}   # synthesis table only: hardware/memory, hardware/syn/clock_energy.md
CONTEXTS = (1024, 8192, 32768)
CORE, CORE_E3 = 0.8045, 0.4315     # mm2: hardware/syn/results_dc.json
COMBOS = ["".join(c) for n in range(5) for c in itertools.combinations("1234", n)]

HAND_PLAN = "b3 s1x8 r64x4"

# E2's (skipped value rows, key planes read) without E1 (KV4) and with E1, OPT-6.7B
SKIP_KV4, SKIP_E1 = (0.5399, 0.8527), (0.3327, 0.9009)


def plan_quant(plan):
    """E1 plan in the notation of the search (omnilut.s4 Candidate.name) -> quant fields."""
    q, recent = {}, []
    for part in plan.split():
        m = re.fullmatch(r"b(\d+)|s(\d+)x(\d+)|r(\d+)x(\d+)|o(\d+)|p(\d+)", part)
        if not m:
            raise ValueError(f"E1 plan {plan!r}: cannot read {part!r}")
        b, sn, sp, rn, rp, o, pf = (int(x) if x else None for x in m.groups())
        if b:
            q.update(k_bits=b, v_bits=b)
        elif sn:
            q.update(e1_sink_tokens=sn, e1_sink_planes=sp)
        elif rn:
            recent.append([rn, rp])
        elif o:
            q.update(e1_old_planes=o)
        else:
            q.update(e1_prefill_planes=pf)
    if "k_bits" not in q:
        raise ValueError(f"E1 plan {plan!r} has no native planes (b3, b4)")
    return dict(q, e1_recent=recent or None)


def make_config(combo, context, energy, batch, average=False, model="opt-6.7b",
                skip_kv4=SKIP_KV4, skip_e1=SKIP_E1, e1_plan=HAND_PLAN, memory="sourced", e2_rule="bound"):
    e1, e2, e3, e4 = (x in combo for x in "1234")
    quant = dict(w_bits=4, k_bits=4, v_bits=4, as_bit_frac=0.25)
    if e1:
        quant.update(plan_quant(e1_plan))
    if e2:
        skip, planes = skip_e1 if e1 else skip_kv4
        quant.update(e3_v_skip=skip, e3_k_read_frac=planes, e2_rule=e2_rule)
    if (e1 or e2) and not average:
        quant.update(e12_hw=True)
    hw = dict(fold_pipelining=True, psum_drain_per_cycle=4, e12_core_mm2=CORE_E3 if e3 else CORE)
    if e4:
        hw.update(weight_buffer_kb=256.0, decode_aw_dataflow="auto",
                  prefill_aw_dataflow="auto", prefill_aa_dataflow="auto")
    return dict(model=model, quant=quant, hardware=hw,
                energy=ENERGY[energy].format(
                    ("_e4_eb24_ab32" if e3 else "") + (MEMORY[memory] if energy == "synthesis" else "")),
                workload=dict(input_tokens=context, output_tokens=512, batch=batch if e4 else 1))


def simulate(job):
    os.chdir(ROOT)   # the energy tables are given relative to the repository root
    combo, context, energy, batch, average, *_ = job
    cfg = load_config(make_config(*job))
    r = run(cfg)
    n = r.config.workload.batch
    s = n * r.config.hardware.freq_mhz * 1e6
    area = (CORE_E3 if "3" in combo else CORE) + (e12.added_mm2(cfg.quant) if e12.enabled(cfg.quant) else 0.0)
    return dict(prefill_s=r.prefill.latency_cycles / s, decode_s=r.decode.latency_cycles / s,
                total_s=r.total.latency_cycles / s, total_j=r.total.energy_j / n,
                kv_bytes=decode_kv_bytes(r), core_mm2=area)   # per request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16, help="requests served together with E4")
    ap.add_argument("--json", help="also write all rows to this file")
    ap.add_argument("--average", action="store_true", help="E1 / E2 as averages, without the RTL's costs")
    ap.add_argument("--model", default="opt-6.7b", help="a preset of hardware/sim/models.py")
    ap.add_argument("--contexts", type=int, nargs="+", default=CONTEXTS)
    for name, d, what in (("--skip-kv4", SKIP_KV4, "without E1 (KV4)"), ("--skip-e1", SKIP_E1, "with E1")):
        ap.add_argument(name, type=float, nargs=2, default=d, metavar=("ROWS", "PLANES"),
                        help=f"E2 {what}: share of value rows skipped, share of key planes read; "
                             "pass the values measured on --model (default: OPT-6.7B's)")
    ap.add_argument("--e1-plan", default=HAND_PLAN, help="E1's bit-plane plan (default: %(default)s)")
    ap.add_argument("--e2-rule", choices=("bound", "final"), default="bound",
                    help="E2's skip rule: bound (default) or final (E2 simple version)")
    ap.add_argument("--memory", choices=MEMORY, default="sourced",
                    help="SRAM and DRAM energies used with the synthesis table: sourced (default, "
                         "hardware/memory/README.md), sourced-sram7 (the published 7 nm SRAM value) or assumed")
    a = ap.parse_args()
    if a.e2_rule == "final" and (a.skip_kv4 == SKIP_KV4 or a.skip_e1 == SKIP_E1):
        ap.error("--e2-rule final needs --skip-kv4 and --skip-e1: the defaults were measured with the bound rule")
    extra = (a.model, tuple(a.skip_kv4), tuple(a.skip_e1), a.e1_plan, a.memory, a.e2_rule)
    jobs = [(c, t, e, a.batch, a.average, *extra) for t in a.contexts for c in COMBOS for e in ENERGY]
    with ProcessPoolExecutor() as pool:
        res = dict(zip(jobs, pool.map(simulate, jobs)))
    rows = []
    for t in a.contexts:
        print(f"\n{t} input tokens, 512 output tokens")
        print(f"{'':<16}{'decode speed':>13}{'whole run':>11}{'energy, assumed':>17}{'energy, synthesis':>19}"
              f"{'KV bytes':>10}{'core mm2':>10}")
        for c in COMBOS:
            r = {e: res[(c, t, e, a.batch, a.average, *extra)] for e in ENERGY}
            b = {e: res[("", t, e, a.batch, a.average, *extra)] for e in ENERGY}
            row = dict(context=t, extensions=[f"E{x}" for x in c], batch=a.batch if "4" in c else 1,
                       **{k: round(v, 4) for k, v in r["assumed"].items() if k not in ("total_j", "kv_bytes", "core_mm2")},
                       decode_speedup=round(b["assumed"]["decode_s"] / r["assumed"]["decode_s"], 5),
                       total_speedup=round(b["assumed"]["total_s"] / r["assumed"]["total_s"], 5),
                       kv_bytes_rel=round(r["assumed"]["kv_bytes"] / b["assumed"]["kv_bytes"], 4),
                       core_mm2=round(r["assumed"]["core_mm2"], 4))
            for e in ENERGY:
                row[f"total_j_{e}"] = round(r[e]["total_j"], 2)
                row[f"energy_change_{e}"] = round(r[e]["total_j"] / b[e]["total_j"] - 1, 4)
            rows.append(row)
            print(f"{' + '.join(row['extensions']) or 'paper, KV4':<16}{row['decode_speedup']:>12.2f}x"
                  f"{row['total_speedup']:>10.2f}x{row['energy_change_assumed']:>17.0%}"
                  f"{row['energy_change_synthesis']:>19.0%}{row['kv_bytes_rel']:>9.2f}x{row['core_mm2']:>10.3f}")
    if a.json:
        with open(a.json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(rows, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
