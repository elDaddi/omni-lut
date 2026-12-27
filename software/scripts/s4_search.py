#!/usr/bin/env python
"""S4: dNLL-gated, simulator-scored search over E1 elastic bit-plane settings.

    python software/scripts/s4_search.py software/configs/s4_e1_opt1.3b.yaml
    python software/scripts/s4_search.py software/configs/s4_e1_opt1.3b.yaml --no-test   # stop after the gate

Stages (omnilut/s4.py has the method):
  1. calibration (cached, same as the E1 runs) and E1 key extension planes;
     proxy tables from a few FP windows of WikiText-2 train;
  2. every grid candidate: proxy, average K/V bits, simulator decode KV bytes
     and energy; with a `limits:` block also the time and energy of whole runs
     (prefill + decode) with long inputs. Candidates above the reference plan's
     time or energy there are left out;
  3. held-out NLL on WikiText-2 validation chunks for the shortlist (top by
     proxy per bit budget + cost/proxy Pareto front) and the references
     (FP16, KV3, KV4, the hand-set E1 rows of the budgets). `heldout: {prompt: N}`
     measures it as the hardware runs a generation: the first N tokens of a chunk
     are the prompt, read with the prefill's planes and not scored;
  4. picks: per budget the lowest held-out NLL; per eps the lowest simulator
     decode energy with dNLL <= eps. Only the picks run on the test split.

Lines to paste back start with "S4 " (grep "^S4 " in the log). Run from the
repository root. OPT and LLaMA2 (set key_rope: post in the defaults).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "software"))
sys.path.insert(0, os.path.join(ROOT, "hardware"))

import torch  # noqa: E402

from omnilut.calib.collect import CalibConfig, load_wikitext2_train, sample_windows  # noqa: E402
from omnilut.eval.perplexity import load_wikitext2_test, perplexity, tokenize_corpus  # noqa: E402
from omnilut.patch_attention import KVHook  # noqa: E402
from omnilut.runner import (default_device_dtype, get_calib_stats, key_quantizers_for,  # noqa: E402
                            load_model, slug)
from omnilut.s4 import (Candidate, ProxyTables, avg_kv_bits, collect_tables, grid,  # noqa: E402
                        pareto, shortlist, spearman, within)


# ---------------------------------------------------------------- simulator cost

def _sim_config(c: Candidate, spec: dict, inputs: int | None = None):
    from sim.config import load_config

    d = {k: copy.deepcopy(v) for k, v in spec.items() if k != "w_bits"}
    if inputs is not None:
        d["workload"]["input_tokens"] = inputs
    q = dict(w_bits=spec.get("w_bits", 4), k_bits=c.b, v_bits=c.b, as_bit_frac=c.as_bit_frac)
    if not c.plain:
        q.update(e1_sink_tokens=c.sink_tokens, e1_sink_planes=c.sink_planes,
                 e1_recent=[list(x) for x in c.recent],
                 e1_old_planes=c.old if c.old not in (None, c.b) else None,
                 e1_prefill_planes=c.prefill)
    d["quant"] = q
    return load_config(d)


def whole_run(c: Candidate, spec: dict, inputs) -> dict:
    """Simulated seconds and energy (J) of prefill + decode for each input length."""
    from sim.simulate import run
    out = {}
    for t in inputs:
        r = run(_sim_config(c, spec, t))
        out[str(t)] = [round(r.total.latency_cycles / (r.config.hardware.freq_mhz * 1e6), 4),
                       round(r.total.energy_j, 4)]
    return out


def sim_cost(c: Candidate, spec: dict) -> dict:
    """Decode KV bytes (GB), decode and total energy (J) from the Track B
    simulator for candidate c. spec: the YAML `sim:` block (model, energy,
    workload, hardware, w_bits)."""
    from sim.simulate import run
    from sim.workload import decode_layer_ops

    res = run(_sim_config(c, spec))
    cfg, model = res.config, res.model
    T_in, T_out = cfg.workload.input_tokens, cfg.workload.output_tokens
    kv = 0.0
    for s in range(T_out):
        for op in decode_layer_ops(model, cfg.quant, cfg.hardware, T_in + s + 1):
            if op.kind == "AA":
                qb = model.n_heads * model.head_dim * cfg.hardware.act_bits / 8
                kv += op.dram_read - (qb if (op.name == "qk" and cfg.hardware.activations_in_dram) else 0)
    return dict(sim_kv_gb=round(kv * model.n_layers / 1e9, 5),
                sim_dec_j=round(res.decode.energy_j, 5), sim_tot_j=round(res.total.energy_j, 5))


# ---------------------------------------------------------------- data

def load_split_ids(tok, split: str, data_file=None):
    if split == "test":
        return tokenize_corpus(tok, load_wikitext2_test(data_file))
    if data_file:
        with open(data_file, encoding="utf-8") as f:
            text = f.read()
    else:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
        text = "\n\n".join(ds["text"])
    return tokenize_corpus(tok, text)


# ---------------------------------------------------------------- main search

def candidate_from(d: dict, b_default: int = 3, frac_default: float = 0.25) -> Candidate:
    """YAML dict (e1-style field names) -> Candidate."""
    b = d.get("b", d.get("k_bits", b_default))
    return Candidate(b=b, as_bit_frac=float(d.get("as_bit_frac", frac_default)),
                     sink_tokens=d.get("sink_tokens", d.get("e1_sink_tokens", 0)),
                     sink_planes=d.get("sink_planes", d.get("e1_sink_planes", 8)),
                     recent=tuple(tuple(x) for x in d.get("recent", d.get("e1_recent", [])) or []),
                     old=d.get("old", d.get("e1_old_planes", b)),
                     prefill=d.get("prefill", d.get("e1_prefill_planes")))


def search(model, tok, y: dict, device: str, calib_cache=None, test: bool = True,
           val_ids=None, test_ids=None, train_ids=None, log=print):
    """Run S4. Returns dict(rows=all candidates, heldout=list, picks=list)."""
    model_name = y.get("model", "model")
    L = y.get("seqlen", 2048)
    defaults = y.get("defaults", {})
    out = y.get("out")

    def emit(kind, row):
        row = dict(kind=kind, model=model_name, **row)
        log("S4 " + json.dumps(row))
        if out:
            os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

    # calibration keys where the cache holds them: after RoPE with key_rope post
    calib_cfg = CalibConfig(**{"key_rope": defaults.get("key_rope", "pre"), **y.get("calib", {})})
    t0 = time.time()
    stats, fit_cache = None, {}
    probe = Candidate(3).kv_config(defaults)
    if probe.needs_calibration:
        stats = get_calib_stats(model, tok, model_name, calib_cfg, device, calib_cache) \
            if train_ids is None else _calib_from_ids(model, tok, calib_cfg, device, train_ids)

    # ---- candidates and references
    cands = grid(y.get("grid", {}))
    budgets = []
    refs = [Candidate(3), Candidate(4)]
    for bud in y.get("budgets", []):
        bud = dict(bud)
        if "ref" in bud:
            rc = candidate_from(bud["ref"])
            bud["ref_cand"] = rc
            refs.append(rc)
        budgets.append(bud)
    for r in y.get("extra_refs", []):
        refs.append(candidate_from(r))
    limits = y.get("limits")
    if limits:
        lim_ref = candidate_from(limits["ref"])
        refs.append(lim_ref)
    allc = list(dict.fromkeys(cands + refs))

    # ---- key quantizers per (b, frac), with E1 extension planes for the widest tier
    kq_cache = {}

    def kqs_for(b, frac):
        key = (b, frac)
        if key not in kq_cache:
            need = max([max(c.offsets()) for c in allc if (c.b, c.as_bit_frac) == key] + [0])
            cfg = Candidate(b, frac).kv_config(defaults)
            if need > 0:
                cfg = Candidate(b, frac, 1, b + need).kv_config(defaults)
            kqs, avg = key_quantizers_for(cfg, stats, fit_cache, device)
            kq_cache[key] = (kqs, avg)
        return kq_cache[key]

    # ---- stage 1: proxy tables, one set per (b, frac)
    pspec = y.get("proxy", {})
    S = int(pspec.get("sink_cols", max([c.sink_tokens for c in allc] + [1])))
    if train_ids is None:
        train_ids = tok(load_wikitext2_train(calib_cfg.data_file), return_tensors="pt").input_ids
    pw = sample_windows(train_ids, int(pspec.get("windows", 4)), int(pspec.get("seqlen", L)),
                        int(pspec.get("seed", 1234)))
    tables = {}
    for key in sorted({(c.b, c.as_bit_frac) for c in allc}):
        group = [c for c in allc if (c.b, c.as_bit_frac) == key]
        offs = set().union(*(c.offsets() for c in group))
        lo, hi = min(offs | {0}), max(offs | {0})
        path = None
        if calib_cache:
            path = os.path.join(calib_cache, f"s4_tables_{slug(model_name)}_b{key[0]}_as{key[1]}"
                                f"_d{lo}..{hi}_S{S}_w{len(pw)}x{pw[0].shape[1]}_s{pspec.get('seed', 1234)}"
                                f"{calib_cfg.tag()}.pt")
            if os.path.exists(path):
                tables[key] = ProxyTables.load(path)
                log(f"S4 tables: loaded {path}")
                continue
        kqs, _ = kqs_for(*key)
        cfg = Candidate(key[0], key[1], 1, key[0] + max(hi, 0)).kv_config(defaults)
        t1 = time.time()
        tables[key] = collect_tables(model, pw, cfg, kqs, range(lo, hi + 1), S=S,
                                     head_chunk=int(pspec.get("head_chunk", 4)), log=log)
        log(f"S4 tables b{key[0]} as{key[1]}: offsets {lo}..{hi}, {time.time() - t1:.0f}s")
        if path:
            os.makedirs(calib_cache, exist_ok=True)
            tables[key].save(path)

    # ---- stage 2: proxy, bits, simulator cost for every candidate
    sim_spec = y.get("sim")
    rows = []
    for c in allc:
        _kqs, avg_k = kqs_for(c.b, c.as_bit_frac)
        bits = avg_kv_bits(c, avg_k, L)
        tot, pk, pv = tables[(c.b, c.as_bit_frac)].proxy(c, parts=True)
        r = dict(name=c.name(), cand=c, bits_at_L=bits["at_L"], bits_chunk_mean=bits["chunk_mean"],
                 proxy=tot, proxy_k=pk, proxy_v=pv)
        if sim_spec:
            r.update(sim_cost(c, sim_spec))
        rows.append(r)
    log(f"S4 grid: {len(cands)} candidates + {len(refs)} references scored "
        f"({time.time() - t0:.0f}s so far)")
    by_name = {r["name"]: r for r in rows}
    if limits:
        top = whole_run(lim_ref, sim_spec, limits["inputs"])
        tol = 1 + float(limits.get("tolerance", 0.0))
        for r in rows:
            r["whole_run"] = whole_run(r["cand"], sim_spec, limits["inputs"])
            r["over_limit"] = any(v > m * tol for t in top for v, m in zip(r["whole_run"][t], top[t]))
        log(f"S4 limits: whole-run time and energy of {lim_ref.name()} at {limits['inputs']} input tokens: "
            f"{sum(not r['over_limit'] for r in rows)} of {len(rows)} settings stay within them")
    grid_rows = [r for r in rows if r["cand"] in set(cands)]
    for bud in budgets:
        if "ref_cand" in bud:
            rr = by_name[bud["ref_cand"].name()]
            bud.setdefault("at", rr["bits_at_L"])
            bud.setdefault("chunk", rr["bits_chunk_mean"])
        inb = sorted((r for r in grid_rows if within(r, bud)), key=lambda r: r["proxy"])
        log(f"S4 budget {bud.get('name', '')}: at <= {bud.get('at')}, chunk <= {bud.get('chunk')}: "
            f"{len(inb)} candidates; best by proxy:")
        for r in inb[:5]:
            log(f"    {r['name']:<28} proxy {r['proxy']:.5f}  bits {r['bits_at_L']:.3f}/"
                f"{r['bits_chunk_mean']:.3f}" + (f"  dec {r['sim_dec_j']:.3f} J" if sim_spec else ""))
    cost = "sim_dec_j" if sim_spec else "bits_at_L"
    front = pareto(grid_rows, cost, "proxy")
    log(f"S4 Pareto front ({cost} vs proxy): {len(front)} points")

    # ---- stage 3: held-out NLL (validation) for shortlist + references
    sl = y.get("shortlist", {})
    short = shortlist(grid_rows, budgets, int(sl.get("top_k", 4)), int(sl.get("front", 6)), cost)
    evals = list({r["name"]: r for r in [by_name[c.name()] for c in refs] + short}.values())
    ho = y.get("heldout", {})
    n_val = int(ho.get("chunks", 12))
    if val_ids is None:
        val_ids = load_split_ids(tok, ho.get("split", "validation"), ho.get("data_file"))
    prompt = int(ho.get("prompt", 0))

    def nll_of(c: Candidate | None, ids, chunks, prompt=0):
        if c is None:
            ppl, n = perplexity(model, ids, L, chunks, device, prompt=prompt)
            return math.log(ppl), n
        cfg = c.prompt_config(prompt, defaults) if prompt else c.kv_config(defaults)
        kqs, _ = kqs_for(c.b, c.as_bit_frac)
        with KVHook(model, cfg, kqs):
            ppl, n = perplexity(model, ids, L, chunks, device, prompt=prompt)
        return math.log(ppl), n

    nll_fp, nv = nll_of(None, val_ids, n_val, prompt)
    emit("heldout", dict(name="FP16", nll=round(nll_fp, 5), dnll=0.0, chunks=nv))
    for r in evals:
        t1 = time.time()
        r["nll"], _ = nll_of(r["cand"], val_ids, n_val, prompt)
        r["dnll"] = r["nll"] - nll_fp
        emit("heldout", dict(_public(r), nll=round(r["nll"], 5), dnll=round(r["dnll"], 5),
                             chunks=nv, seconds=round(time.time() - t1, 1)))
    e1_evals = [r for r in evals if not r["cand"].plain]
    rho = spearman([r["proxy"] for r in e1_evals], [r["dnll"] for r in e1_evals])
    emit("proxy_check", dict(spearman_proxy_vs_dnll=round(rho, 4), n=len(e1_evals)))

    # ---- stage 4: picks
    ref_d = {k: by_name[Candidate(b).name()]["dnll"] for k, b in (("kv3", 3), ("kv4", 4))}
    picks = []
    for bud in budgets:
        inb = [r for r in evals if within(r, bud) and not r["cand"].plain]
        if not inb:
            continue
        best = min(inb, key=lambda r: r["nll"])
        picks.append((f"budget {bud.get('name', '')}", best, bud))
    for eps in y.get("gate", {}).get("eps", ["kv4"]):
        e = ref_d[eps] if isinstance(eps, str) else float(eps)
        ok = [r for r in evals if r["dnll"] <= e + 1e-12 and not r["cand"].plain and not r.get("over_limit")]
        if ok:
            best = min(ok, key=lambda r: (r.get(cost, r["bits_at_L"]), r["nll"]))
            picks.append((f"eps {eps} (dNLL <= {e:.4f})", best, None))
        else:
            emit("pick", dict(pick=f"eps {eps}", name=None,
                              note=f"no evaluated E1 candidate has dNLL <= {e:.4f}"))

    # ---- stage 5: test perplexity of the picks
    tst = y.get("test", {})
    known = y.get("known_test_ppl", {})
    done = {}
    for label, r, bud in picks:
        row = dict(pick=label, **_public(r), dnll_val=round(r["dnll"], 5))
        if bud is not None and "ref_cand" in bud:
            row["handset"] = bud["ref_cand"].name()
            rr = by_name[bud["ref_cand"].name()]
            row["handset_dnll_val"] = round(rr["dnll"], 5)
            if sim_spec:
                row["handset_sim_dec_j"] = rr["sim_dec_j"]
        if test:
            if test_ids is None:
                test_ids = load_split_ids(tok, "test", tst.get("data_file"))
            if r["name"] not in done:
                t1 = time.time()
                nll, n = nll_of(r["cand"], test_ids, tst.get("chunks"))
                done[r["name"]] = (round(math.exp(nll), 4), n, round(time.time() - t1, 1))
            row.update(test_ppl=done[r["name"]][0], test_chunks=done[r["name"]][1],
                       seconds=done[r["name"]][2])
            for k, ref_name in (("kv3", "KV3"), ("kv4", "KV4"), ("handset", row.get("handset"))):
                if known.get(ref_name) is not None:
                    row[f"vs_{k}"] = round(row["test_ppl"] - known[ref_name], 4)
        emit("pick", row)
    # the same measure as the held-out gate, on the test split: picks and references
    if test and prompt:
        if test_ids is None:
            test_ids = load_split_ids(tok, "test", tst.get("data_file"))
        for c in dict.fromkeys([None, *refs, *(r["cand"] for _l, r, _b in picks)]):
            nll, n = nll_of(c, test_ids, tst.get("chunks"), prompt)
            emit("prompt_test", dict(name=c.name() if c else "FP16", prompt=prompt, ppl=round(math.exp(nll), 4),
                                     chunks=n, **({"whole_run": by_name[c.name()]["whole_run"]} if c and limits else {})))
    return dict(rows=rows, heldout=evals, picks=picks, nll_fp=nll_fp, spearman=rho)


def _public(r: dict) -> dict:
    c = r["cand"]
    d = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()
         if k not in ("cand", "nll", "dnll")}
    d["config"] = c.kv_dict()
    return d


def _calib_from_ids(model, tok, calib_cfg, device, ids):
    from omnilut.calib.collect import collect_calibration
    return collect_calibration(model, tok, calib_cfg, device, ids=ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None, choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--calib-cache", default="results/calib_cache")
    ap.add_argument("--no-test", action="store_true", help="stop after the held-out gate")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import yaml
    with open(a.config, encoding="utf-8") as f:
        y = yaml.safe_load(f)
    if a.out:
        y["out"] = a.out
    device, dtype = default_device_dtype(a.device, a.dtype)
    print(f"S4 start: model={y['model']} device={device} dtype={dtype}", flush=True)
    t0 = time.time()
    model, tok = load_model(y["model"], dtype, device)
    search(model, tok, y, device, a.calib_cache or None, test=not a.no_test,
           log=lambda s: print(s, flush=True))
    print(f"S4 done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
