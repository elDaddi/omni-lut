#!/usr/bin/env python
"""A6: zero-shot accuracy (PIQA, WinoGrande, HellaSwag) with the KV/weight hooks.

Uses EleutherAI lm-evaluation-harness (pip install "lm_eval[hf]", MIT) on the
same in-memory model the perplexity script uses: weights quantized first (if
the config asks), keys calibrated on WikiText-2 train, then the KV hook is
installed and lm-eval scores every task, 0-shot, with its default prompts.

Metrics reported (what the paper's FP16 rows match): PIQA acc_norm,
WinoGrande acc, HellaSwag acc_norm; acc and acc_norm are both kept in the
JSON row.

Examples
  # quick check, 50 examples per task
  python software/scripts/zeroshot.py --model facebook/opt-125m --limit 50
  # one Omni-LUT config from flags
  python software/scripts/zeroshot.py --model facebook/opt-1.3b --kv omni --k-quant bcuq \
      --k-bits 4 --v-bits 4 --as-bit-frac 0.25 --v-group-size 64
  # sweep
  python software/scripts/zeroshot.py --config software/configs/a6_zeroshot_opt6.7b.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from omnilut.calib.collect import CalibConfig  # noqa: E402
from omnilut.patch_attention import KVHook, KVQuantConfig  # noqa: E402
from omnilut.quant.weights import WeightQuantConfig  # noqa: E402
from omnilut.runner import (default_device_dtype, get_calib_stats, group_by_weights,  # noqa: E402
                            calib_for, key_quantizers_for, parse_entries, prepare_model)

DEFAULT_TASKS = ["piqa", "winogrande", "hellaswag"]
# Headline metric per task (the paper's FP16 numbers line up with these).
HEADLINE = {"piqa": "acc_norm", "winogrande": "acc", "hellaswag": "acc_norm"}


def make_lm(model, tok, batch_size, max_length=None):
    from lm_eval.models.huggingface import HFLM
    kw = dict(pretrained=model, tokenizer=tok, batch_size=batch_size)
    if max_length:
        kw["max_length"] = max_length
    return HFLM(**kw)


def evaluate(lm, tasks, limit=None, seed=0):
    import lm_eval
    res = lm_eval.simple_evaluate(model=lm, tasks=list(tasks), num_fewshot=0,
                                  limit=limit, log_samples=False, bootstrap_iters=0,
                                  random_seed=seed, numpy_random_seed=seed,
                                  torch_random_seed=seed, fewshot_random_seed=seed)
    out = {}
    for t in tasks:
        r = res["results"][t]
        m = {k.split(",")[0]: round(100 * v, 2) for k, v in r.items()
             if k.split(",")[0] in ("acc", "acc_norm") and isinstance(v, (int, float))}
        m["headline"] = m.get(HEADLINE.get(t, "acc"), m.get("acc"))
        out[t] = m
    return out


def run(model_name, pairs, tasks, batch_size=16, limit=None, dtype=None, device=None,
        out=None, calib_cfg=None, calib_cache=None):
    device, dtype = default_device_dtype(device, dtype)
    print(f"model={model_name} device={device} dtype={dtype} tasks={tasks}", flush=True)
    rows = []
    for wcfg, kv_cfgs in group_by_weights(pairs):
        model, tok, wsum = prepare_model(model_name, wcfg, dtype, device)
        calib = {}
        lm = make_lm(model, tok, batch_size)
        for cfg in kv_cfgs:
            t0 = time.time()
            stats, fit_cache = (calib_for(cfg, calib, model, tok, model_name,
                                          calib_cfg or CalibConfig(), device, calib_cache, wcfg)
                                if cfg.needs_calibration else (None, {}))
            kqs, avg_k_bits = key_quantizers_for(cfg, stats, fit_cache, device)
            with KVHook(model, cfg, kqs) as h:
                acc = evaluate(lm, tasks, limit)
            wtag = f"{wcfg.label()}_" if wcfg.enabled else ""
            row = dict(model=model_name, config=wtag + cfg.label(), mode=cfg.mode,
                       k_bits=cfg.k_bits, v_bits=cfg.v_bits,
                       w_bits=wcfg.w_bits, w_quant=wcfg.w_quant if wcfg.enabled else None,
                       w_group_size=wcfg.w_group_size if wcfg.enabled else None,
                       k_quant=cfg.k_quant if cfg.mode == "omni" else None,
                       as_bit_frac=cfg.as_bit_frac, avg_k_bits=avg_k_bits,
                       fp_first_tokens=cfg.fp_first_tokens,
                       hooked_blocks=h.n_blocks, limit=limit, dtype=dtype,
                       **{t: acc[t] for t in tasks},
                       avg=round(sum(acc[t]["headline"] for t in tasks) / len(tasks), 2),
                       seconds=round(time.time() - t0, 1))
            if cfg.mode == "omni" and (cfg.e5_report or cfg.as_bit_unit != "channel"):
                from omnilut.quant.e5_perm import layout_stats
                row.update(as_bit_unit=cfg.as_bit_unit,
                           e5=layout_stats(kqs, cfg.head_dim, cfg.key_rope == "post",
                                           cfg.as_bit_group) if kqs else None)
                print(f"E5 {row['config']}: {row['e5']}", flush=True)
            print("RESULT " + "  ".join(f"{t} {acc[t]['headline']:.2f}" for t in tasks)
                  + f"  | {row['config']}", flush=True)
            print(json.dumps(row), flush=True)
            rows.append(row)
            if out:
                os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
        del lm, model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", help="YAML sweep file (overrides the per-run flags)")
    p.add_argument("--model", default="facebook/opt-125m")
    p.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    p.add_argument("--batch-size", default="16", help="int or 'auto'")
    p.add_argument("--limit", type=float, default=None,
                   help="debug: examples per task (int) or fraction (<1)")
    p.add_argument("--kv", default="none", choices=["none", "identity", "uniform", "omni"])
    p.add_argument("--k-bits", type=int, default=16)
    p.add_argument("--v-bits", type=int, default=16)
    p.add_argument("--v-group-size", type=int, default=None)
    p.add_argument("--k-quant", default="bcq", choices=["uniform", "bcuq_dyn", "bcuq", "bcq"])
    p.add_argument("--v-quant", default="bcuq", choices=["uniform", "bcuq"])
    p.add_argument("--as-bit-frac", type=float, default=0.0)
    p.add_argument("--fp-first-tokens", type=int, default=0)
    p.add_argument("--w-bits", type=int, default=16)
    p.add_argument("--w-quant", default="bcq", choices=["bcq", "rtn"])
    p.add_argument("--w-group-size", type=int, default=128, help="0 = whole row")
    p.add_argument("--calib-cache", default="results/calib_cache")
    p.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args()

    y = {}
    if a.config:
        import yaml
        with open(a.config, encoding="utf-8") as f:
            y = yaml.safe_load(f)
        pairs = parse_entries(y["kv_configs"], y.get("defaults", {}))
        models = y.get("models", [a.model])
        tasks = y.get("tasks", a.tasks.split(","))
        out = a.out or y.get("out")
        batch = y.get("batch_size", a.batch_size)
        limit = a.limit if a.limit is not None else y.get("limit")
    else:
        pairs = [(WeightQuantConfig(a.w_bits, a.w_quant, a.w_group_size or None),
                  KVQuantConfig(a.kv, a.k_bits, a.v_bits, None, a.v_group_size,
                                k_quant=a.k_quant, v_quant=a.v_quant,
                                as_bit_frac=a.as_bit_frac, fp_first_tokens=a.fp_first_tokens))]
        models, tasks, out, batch, limit = [a.model], a.tasks.split(","), a.out, a.batch_size, a.limit
    if isinstance(batch, str) and batch.isdigit():
        batch = int(batch)
    if limit is not None and limit >= 1:
        limit = int(limit)
    calib = CalibConfig(**y.get("calib", {}))
    for m in models:
        run(m, pairs, tasks, batch, limit, a.dtype, a.device, out, calib, a.calib_cache or None)


if __name__ == "__main__":
    main()
