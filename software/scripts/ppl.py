#!/usr/bin/env python
"""WikiText-2 perplexity with optional K/V quantization hooks.

Examples
  python software/scripts/ppl.py --model facebook/opt-125m
  python software/scripts/ppl.py --model facebook/opt-125m --kv identity
  python software/scripts/ppl.py --model facebook/opt-125m --kv uniform --k-bits 4 --v-bits 4
  python software/scripts/ppl.py --config software/configs/a1_naive_uniform.yaml   # full sweep
  # Omni-LUT: BCQ keys (offline calibration on WikiText-2 train), BC-UQ values
  python software/scripts/ppl.py --model facebook/opt-125m --kv omni --k-quant bcq \
      --v-quant bcuq --k-bits 3 --v-bits 3 --as-bit-frac 0.25
  python software/scripts/ppl.py --config software/configs/a3_omni_opt125m.yaml
  # A6: 4-bit BCQ weights (group 128) + Omni-LUT KV4
  python software/scripts/ppl.py --model facebook/opt-125m --w-bits 4 --kv omni --k-quant bcuq \
      --k-bits 4 --v-bits 4 --as-bit-frac 0.25
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from omnilut.eval.perplexity import (load_c4_validation_ids, load_wikitext2_test,  # noqa: E402
                                     perplexity, tokenize_corpus)
from omnilut.patch_attention import KVHook, KVQuantConfig  # noqa: E402
from omnilut.calib.collect import CalibConfig  # noqa: E402
from omnilut.quant.weights import WeightQuantConfig  # noqa: E402
from omnilut.runner import (default_device_dtype, get_calib_stats, group_by_weights,  # noqa: E402
                            calib_for, key_quantizers_for, parse_entries, prepare_model)


def run(model_name, pairs, seqlen=2048, dtype=None, device=None,
        max_chunks=None, data_file=None, out=None, log_every=0,
        calib_cfg=None, calib_cache=None, save_params_dir=None, eval_data="wikitext2", split="test"):
    """pairs: list of (WeightQuantConfig, KVQuantConfig)."""
    device, dtype = default_device_dtype(device, dtype)
    print(f"model={model_name} device={device} dtype={dtype} seqlen={seqlen}", flush=True)
    rows = []
    ids = None
    for wcfg, kv_cfgs in group_by_weights(pairs):
        model, tok, wsum = prepare_model(model_name, wcfg, dtype, device,
                                         calib_cfg.data_file if calib_cfg else None)
        if ids is None and eval_data == "c4":
            # E6: off the calibration domain; 256 chunks of seqlen at most
            ids = load_c4_validation_ids(tok, (max_chunks or 256) * seqlen)
            print("corpus: C4 validation", flush=True)
        if ids is None:
            split = "validation" if eval_data == "wikitext2_val" else split
            ids = tokenize_corpus(tok, load_wikitext2_test(data_file, split))
            print(f"corpus tokens: {ids.shape[1]}  chunks: {ids.shape[1] // seqlen}", flush=True)
        calib = {}
        for cfg in kv_cfgs:
            t0 = time.time()
            stats, fit_cache = (calib_for(cfg, calib, model, tok, model_name,
                                          calib_cfg or CalibConfig(), device, calib_cache, wcfg)
                                if cfg.needs_calibration else (None, {}))
            wtag = f"{wcfg.label()}_" if wcfg.enabled else ""
            kqs, avg_k_bits = key_quantizers_for(cfg, stats, fit_cache, device,
                                                 save_params_dir, model_name, wtag)
            with KVHook(model, cfg, kqs) as h:
                ppl, n = perplexity(model, ids, seqlen, max_chunks, device, log_every,
                                    prompt=cfg.e1_prompt_tokens)
            row = dict(model=model_name, config=wtag + cfg.label(), mode=cfg.mode,
                       eval_data=eval_data,
                       k_bits=cfg.k_bits, v_bits=cfg.v_bits,
                       k_group_size=cfg.k_group_size, v_group_size=cfg.v_group_size,
                       ppl=round(ppl, 4), split=split if eval_data != "c4" else "validation", chunks=n, seqlen=seqlen, dtype=dtype,
                       device=device, hooked_blocks=h.n_blocks,
                       fp_first_tokens=cfg.fp_first_tokens,
                       seconds=round(time.time() - t0, 1))
            if wcfg.enabled:
                row.update(w_bits=wcfg.w_bits, w_quant=wcfg.w_quant,
                           w_group_size=wcfg.w_group_size, w_scale_dir=wcfg.w_scale_dir, w_fit=wcfg.w_fit,
                           w_bcq_init=wcfg.w_bcq_init, w_rel_mse=wsum["rel_mse"])
                if wcfg.w_fit == "comp":
                    row.update(w_nsamples=wcfg.w_nsamples, w_damp=wcfg.w_damp, w_refine=wcfg.w_refine,
                               w_tune=wcfg.w_tune, w_tune_lr=wcfg.w_tune_lr,
                               kl_first=wsum.get("kl_first"), kl_last=wsum.get("kl_last"),
                               w_rel_out_mse=wsum["rel_out_mse"], w_fit_seconds=wsum["seconds"])
            if cfg.mode == "omni":
                row.update(k_quant=cfg.k_quant, v_quant=cfg.v_quant, bcq_init=cfg.bcq_init,
                           bcq_offset=cfg.bcq_offset, bcq_rounds=cfg.bcq_rounds,
                           k_encoder=cfg.k_encoder if cfg.needs_calibration else None,
                           as_bit_frac=cfg.as_bit_frac, as_bit_score=cfg.as_bit_score,
                           avg_k_bits=avg_k_bits,
                           calib=dict(stats.config, n_key_tokens=next(iter(stats.keys.values())).shape[0])
                           if cfg.needs_calibration else None)
                if cfg.k_fit_weight != "none":
                    row.update(k_fit_weight=cfg.k_fit_weight, k_fit_mix=cfg.k_fit_mix)
                if cfg.k_drop_zp:
                    row.update(k_drop_zp=True)
                if cfg.e6_tokens is not None:
                    from omnilut.quant.e6_adapt import summary
                    row.update(e6=dict(tokens=cfg.e6_tokens, skip=cfg.e6_skip, stat=cfg.e6_stat,
                                       center=cfg.e6_center, pool=cfg.e6_pool,
                                       clamp=cfg.e6_clamp, ref=cfg.e6_ref, fixed=cfg.e6_fixed),
                               **summary(h.e6_log))
                if cfg.e3_tau is not None:
                    row.update(e3_tau=cfg.e3_tau, e3_mass_cap=cfg.e3_mass_cap, e3_rule=cfg.e3_rule,
                               **h.e3)
                if cfg.e4_lut is not None:
                    row.update(**h.e4)
                if cfg.e1:
                    from omnilut.elastic import avg_planes
                    pl = avg_planes(cfg, seqlen)
                    d_at, d_mean = pl["at_L"] - cfg.k_bits, pl["chunk_mean"] - cfg.k_bits
                    row.update(e1=dict(sink_tokens=cfg.e1_sink_tokens,
                                       sink_planes=cfg.e1_sink_planes, recent=cfg.e1_recent,
                                       old_planes=cfg.e1_old_planes,
                                       **(dict(prompt_tokens=cfg.e1_prompt_tokens,
                                               prefill_planes=cfg.e1_prefill_planes)
                                          if cfg.e1_prompt_tokens else {})),
                               # average stored planes per token at context = seqlen;
                               # K adds AS-Bit's extra planes on top
                               e1_avg_k_bits=round(avg_k_bits + d_at, 4),
                               e1_avg_v_bits=round(cfg.v_bits + d_at, 4),
                               e1_avg_kv_bits=round((avg_k_bits + cfg.v_bits) / 2 + d_at, 4),
                               e1_avg_kv_bits_chunk_mean=round(
                                   (avg_k_bits + cfg.v_bits) / 2 + d_mean, 4))
            print(json.dumps(row), flush=True)
            rows.append(row)
            if out:
                os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return rows


def cfgs_from_yaml(path):
    import yaml
    with open(path, encoding="utf-8") as f:
        y = yaml.safe_load(f)
    return y, parse_entries(y["kv_configs"], y.get("defaults", {}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", help="YAML sweep file (overrides the per-run flags)")
    p.add_argument("--model", default="facebook/opt-125m")
    p.add_argument("--kv", default="none", choices=["none", "identity", "uniform", "omni"])
    p.add_argument("--k-bits", type=int, default=16)
    p.add_argument("--v-bits", type=int, default=16)
    p.add_argument("--k-group-size", type=int, default=None)
    p.add_argument("--v-group-size", type=int, default=None)
    p.add_argument("--k-quant", default="bcq", choices=["uniform", "bcuq_dyn", "bcuq", "bcq", "bcq_range"])
    p.add_argument("--v-quant", default="bcuq", choices=["uniform", "bcuq", "none"])
    p.add_argument("--k-encoder", default="greedy", choices=["greedy", "optimal"])
    p.add_argument("--bcq-rounds", type=int, default=20)
    p.add_argument("--bcq-init", default="greedy", choices=["greedy", "uniform", "best", "best_bea"])
    p.add_argument("--bcq-offset", default="mid", choices=["joint", "mean", "mid"])
    p.add_argument("--as-bit-frac", type=float, default=0.0)
    p.add_argument("--as-bit-high", type=int, default=None)
    p.add_argument("--as-bit-score", default="attention", choices=["attention", "mse"])
    p.add_argument("--w-bits", type=int, default=16, help="A6: weight bits (16 = FP16)")
    p.add_argument("--w-quant", default="bcq", choices=["bcq", "rtn"])
    p.add_argument("--w-group-size", type=int, default=128,
                   help="input channels per weight group (0 = whole row)")
    p.add_argument("--fp-first-tokens", type=int, default=0,
                   help="keep the first n tokens' K/V in full precision (attention sink)")
    p.add_argument("--calib-nsamples", type=int, default=None)
    p.add_argument("--calib-tokens-per-sample", type=int, default=None)
    p.add_argument("--calib-seed", type=int, default=None)
    p.add_argument("--calib-keep-first", type=int, default=None,
                   help="always keep the first n positions of each calibration window")
    p.add_argument("--calib-window-start", default=None, choices=["random", "doc"],
                   help="calibration windows at random offsets or at article starts")
    p.add_argument("--calib-seqlen", type=int, default=None,
                   help="calibration window length (default: --seqlen)")
    p.add_argument("--calib-data-file", default=None, help="local wiki.train.raw")
    p.add_argument("--calib-cache", default="results/calib_cache",
                   help="dir to cache calibration keys ('' to disable)")
    p.add_argument("--save-params", default=None,
                   help="dir to save calibrated key parameters (zp, alpha, bits)")
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--max-chunks", type=int, default=None, help="debug: stop early")
    p.add_argument("--split", default="test", choices=["test", "validation"],
                   help="WikiText-2 split; validation is for choosing settings, never for reported rows")
    p.add_argument("--entry", type=int, default=None,
                   help="run only this entry (from 0) of the YAML's kv_configs")
    p.add_argument("--data-file", default=None, help="local wiki.test.raw instead of HF datasets")
    p.add_argument("--out", default=None, help="append JSON lines here")
    p.add_argument("--eval-data", default=None, choices=["wikitext2", "wikitext2_val", "c4"],
                   help="evaluation text: wikitext2 (test, default), wikitext2_val "
                        "(validation, for picking settings) or c4; calibration stays "
                        "WikiText-2 train")
    p.add_argument("--log-every", type=int, default=0)
    a = p.parse_args()

    y = {}
    if a.config:
        y, cfgs = cfgs_from_yaml(a.config)
        if a.entry is not None:
            cfgs = [cfgs[a.entry]]
        models = y.get("models", [a.model])
        seqlen, out = y.get("seqlen", a.seqlen), a.out or y.get("out")
        if a.max_chunks is None:
            a.max_chunks = y.get("max_chunks")
    else:
        wcfg = WeightQuantConfig(a.w_bits, a.w_quant, a.w_group_size or None)
        cfgs = [(wcfg, KVQuantConfig(a.kv, a.k_bits, a.v_bits, a.k_group_size, a.v_group_size,
                              k_quant=a.k_quant, v_quant=a.v_quant, k_encoder=a.k_encoder,
                              bcq_rounds=a.bcq_rounds, bcq_init=a.bcq_init,
                              bcq_offset=a.bcq_offset, as_bit_frac=a.as_bit_frac,
                              as_bit_high=a.as_bit_high, as_bit_score=a.as_bit_score,
                              fp_first_tokens=a.fp_first_tokens))]
        models, seqlen, out = [a.model], a.seqlen, a.out
    calib = CalibConfig(**y.get("calib", {}))
    if a.calib_seqlen:
        calib.seqlen = a.calib_seqlen
    elif "seqlen" not in y.get("calib", {}):
        calib.seqlen = seqlen      # calibration windows as long as eval chunks
    for k in ("nsamples", "tokens_per_sample", "seed", "keep_first", "window_start"):
        v = getattr(a, f"calib_{k}")
        if v is not None:
            setattr(calib, k, v)
    if a.calib_data_file:
        calib.data_file = a.calib_data_file
    eval_data = a.eval_data or y.get("eval_data", "wikitext2")
    for m in models:
        run(m, cfgs, seqlen, a.dtype, a.device, a.max_chunks, a.data_file, out,
            a.log_every, calib, a.calib_cache or None, a.save_params, eval_data, a.split)


if __name__ == "__main__":
    main()
