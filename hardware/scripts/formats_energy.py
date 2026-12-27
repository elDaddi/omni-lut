"""E3 follow-up: simulator energy of the LUT entry formats (hardware/syn/results_formats.json),
open-source flow (Yosys, OpenSTA power estimates), relative to energy_synth_asap7_yosys.yaml.

    python hardware/scripts/formats_energy.py --json results/extensions/e3_formats_sim.json

For each format and both energy tables (synth_asap7, pratyush) it writes
hardware/configs/energy_<base>_fmt_<tag>.yaml and simulates OPT-6.7B W4 KV4:
batch 1 with 8K in / 512 out (paper setting) and batch 16 with M5 at 1K and 8K context
(energy per request). Prints the change vs the paper datapath and vs E3 EB24.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import yaml

HW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HW)

from scripts.e4_energy import ROOT  # noqa: E402  (chdir to repo root)
from sim.config import load_config  # noqa: E402
from sim.energy import load_energy_table  # noqa: E402
from sim.simulate import run  # noqa: E402
from scripts.e2_m5_batch_dataflow import one  # noqa: E402

BASES = ["hardware/configs/energy_synth_asap7_yosys.yaml", "hardware/configs/energy_pratyush.yaml"]
HWCFG = {"prefill_dataflow": "ws", "decode_dataflow": "osv", "fold_pipelining": True, "psum_drain_per_cycle": 4}


def e4_values(base_path, syn, row):
    b = syn["blocks"]
    period_ns = syn["period_ps"] / 1000.0
    pw = lambda n: b[n]["power_w_estimate"]["total"]
    lk = lambda n: b[n]["power_w_estimate"]["leakage"]
    t, lt, ab = row["tag"], f"eb{row['eb']}" + ("_pi" if row["preinv"] else ""), row["ab"]
    r_rac = pw(f"rac_e4_{t}") / pw("rac")
    r_lgu = pw(f"lgu_e4_{lt}") / pw("lgu")
    r_acc = pw(f"acc_bank_e4_ab{ab}") / pw("acc_bank")
    r_reg = (pw(f"pe_e4_{t}") - 32 * pw(f"rac_e4_{t}")) / (pw("pe") - 32 * pw("rac"))
    conv_pj = pw("fix_to_fp32") * period_ns * 1e3
    v = dict(load_energy_table(base_path).values)
    if "synth" in os.path.basename(base_path):
        v["rac_lookup"] = v["rac_lookup"] * r_rac
        v["lgu_lut_build"] = v["lgu_lut_build"] * r_lgu
        v["accum_add"] = v["accum_add"] * r_acc
        v["lut_entry_move"] = v["lut_entry_move"] * r_reg
        v["out_convert"] = conv_pj
        base = json.load(open(os.path.join(HW, "syn", "results.json")))["blocks"]
        fixed = 128 * base["fifo"]["power_w_estimate"]["leakage"] + base["bqu"]["power_w_estimate"]["leakage"]
        v["static_power_mw"] = 1e3 * (128 * lk(f"pe_e4_{t}") + 32 * lk(f"lgu_e4_{lt}") + 4 * lk(f"acc_bank_e4_ab{ab}")
                                      + 128 * lk("fix_to_fp32") + fixed)
        how = (f"rac_lookup x {r_rac:.3f}, lgu_lut_build x {r_lgu:.3f}, accum_add x {r_acc:.3f}, "
               f"lut_entry_move x {r_reg:.3f}, out_convert {conv_pj:.4f} pJ, static = E4 core leakage")
    else:
        fp16_add_syn = None
        sb = json.load(open(os.path.join(HW, "syn", "results.json")))["blocks"]
        fp16_add_syn = sb["fp16_add"]["power_w_estimate"]["total"]
        g = 4
        v["rac_lookup"] = (v["lut_read"] + v["fp16_add"]) * r_rac
        v["lgu_lut_build"] = (g * v["fp16_mul"] + 12 * v["fp16_add"]) * r_lgu
        v["lgu_zp_extra"] = (g * v["fp16_mul"] + (g - 1) * v["fp16_add"] + 8 * v["fp16_add"]) * r_lgu
        v["accum_add"] = v["fp16_add"] * r_acc
        v["lut_entry_move"] = v["lut_entry_move"] * row["eb"] / 16
        v["out_convert"] = v["fp16_add"] * pw("fix_to_fp32") / fp16_add_syn
        how = (f"rac_lookup = (lut_read + fp16_add) x {r_rac:.3f}, lgu x {r_lgu:.3f}, accum_add = fp16_add x {r_acc:.3f}, "
               f"lut_entry_move x {row['eb']}/16, out_convert = fp16_add x {pw('fix_to_fp32') / fp16_add_syn:.3f}")
    return {k: (round(x, 6) if isinstance(x, float) else x) for k, x in v.items()}, how


def as_e4(syn, label, rac, pe, lgu, acc, bits, lgu_extra=None):
    """Re-key one format's blocks under the names e4_values reads."""
    b = dict(syn["blocks"])
    b["rac_e4_X"], b["pe_e4_X"], b["acc_bank_e4_abX"] = b[rac], b[pe], b[acc]
    lg = json.loads(json.dumps(b[lgu]))
    if lgu_extra:                                  # mini-float: FP16 LGU + 16 rounders (estimate)
        c = b[lgu_extra]["power_w_estimate"]
        for k in ("total", "leakage"):
            lg["power_w_estimate"][k] += 16 * c[k]
    b[f"lgu_e4_eb{bits}"] = lg
    return dict(syn, blocks=b), dict(tag="X", eb=bits, ab="X", preinv=False)


def variants(syn):
    v = []
    for r in syn["variants"]:
        lab = r["label"]
        if lab.startswith("paper"):
            continue
        rac = r["rac"]
        t = rac[4:]
        if t.startswith("row_"):
            eb = int(t.split("_")[1][2:])
            v.append((f"row EB{eb}", rac, f"pe_{t}", f"lgu_row_eb{eb}", "acc_bank_ab32", eb, None))
        elif t.startswith("bfp_"):
            _, e, s, _ = t.split("_")
            v.append((f"BFP table EB{e[2:]} S{s[1:]}", rac, f"pe_{t}", f"lgu_bfp_{e}_{s}", "acc_bank_ab32",
                      int(e[2:]), None))
        elif t.startswith("mf_"):
            em = t.split("_")[1]
            w = 1 + int(em[1]) + int(em[3:])
            v.append((f"mini-float {em}", rac, f"pe_{t}", "lgu", "acc_bank_ab32", w, "fp16_to_fix_eb16"))
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=os.path.join(HW, "syn", "results_formats.json"))
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    syn = json.load(open(args.results))
    settings = [("B=1 8K/512", None, 8192), ("B=16 M5 1K/512", 16, 1024), ("B=16 M5 8K/512", 16, 8192)]

    def energy(table, bsz, t):
        if bsz is None:
            d = {"model": "opt-6.7b", "energy": table, "workload": {"input_tokens": t, "output_tokens": 512},
                 "quant": {"w_bits": 4, "k_bits": 4, "k_bits_high": 5, "as_bit_frac": 0.25, "v_bits": 4},
                 "hardware": HWCFG}
            return run(load_config(d)).total.energy_j
        return one("opt-6.7b", t, 512, 4, bsz, "M5", HWCFG, table, 256.0)["j_per_request"]

    res = {}
    for base in BASES:
        tb = os.path.basename(base)[7:-5]
        res[(tb, "paper FP16")] = [energy(base, b, t) for _, b, t in settings]
        for lab, rac, pe, lgu, acc, bits, extra in variants(syn):
            s2, row = as_e4(syn, lab, rac, pe, lgu, acc, bits, extra)
            vals, how = e4_values(base, s2, row)
            tag = lab.lower().replace(" ", "_").replace("-", "")
            out = base.replace(".yaml", f"_fmt_{tag}.yaml")
            with open(out, "w", newline="\n") as f:
                f.write(f"# LUT format {lab}: copy of {os.path.basename(base)} with\n# {how}.\n"
                        "# Generated by hardware/scripts/formats_energy.py from hardware/syn/results_formats.json.\n")
                yaml.safe_dump(vals, f, sort_keys=False)
            res[(tb, lab)] = [energy(out, b, t) for _, b, t in settings]
    rows = []
    for tb in [os.path.basename(b)[7:-5] for b in BASES]:
        print(f"\nenergy table {tb}: change vs paper datapath / vs E3 row EB24")
        print(f"{'format':<22}" + "".join(f"{n:>26}" for n, _, _ in settings))
        p, r24 = res[(tb, "paper FP16")], res[(tb, "row EB24")]
        for (t2, lab), e in res.items():
            if t2 != tb:
                continue
            print(f"{lab:<22}" + "".join(f"{100 * (x / a - 1):>+11.1f}% / {100 * (x / c - 1):>+6.1f}%    "
                                         for x, a, c in zip(e, p, r24)))
            rows.append(dict(table=tb, format=lab, energy_j=e, settings=[n for n, _, _ in settings],
                             vs_paper=[x / a - 1 for x, a in zip(e, p)], vs_eb24=[x / c - 1 for x, c in zip(e, r24)]))
    if args.json:
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        json.dump(rows, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
