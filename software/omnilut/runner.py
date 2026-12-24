"""Shared setup for the evaluation scripts (ppl.py, zeroshot.py).

One evaluation "config" is a weight config (A6, omnilut.quant.weights) plus a
KV config (A1-A4, omnilut.patch_attention). Configs are grouped by weight
config: for each group the model is loaded fresh, its weights quantized once,
the key calibration run (or loaded from cache) on that weight-quantized
model, and then every KV config of the group is evaluated.
"""
from __future__ import annotations

import os
from itertools import groupby

import torch

from omnilut.calib.collect import CalibStats, collect_calibration
from omnilut.calib.keys import build_key_quantizers, save_key_quantizers
from omnilut.patch_attention import KVQuantConfig
from omnilut.quant.weights import WeightQuantConfig, quantize_model_weights, split_config


def default_device_dtype(device=None, dtype=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # FP16 matmuls on CPU are slow and partly unsupported; use FP32 there.
    dtype = dtype or ("fp16" if device.startswith("cuda") else "fp32")
    return device, dtype


def load_model(name: str, dtype: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    torch_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch_dtype)
    except TypeError:  # transformers < 4.56 only knows torch_dtype
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch_dtype)
    model.to(device).eval()
    return model, tok


def slug(model_name):
    return model_name.replace("/", "__")


def get_calib_stats(model, tok, model_name, calib_cfg, device, cache_dir,
                    wcfg: WeightQuantConfig | None = None):
    """Collect (or load from cache) the calibration keys and query energy.

    The keys depend on the weights (k_proj, and every layer before it), so a
    weight-quantized model gets its own cache file."""
    path = None
    if cache_dir:
        c = calib_cfg
        wtag = f"_{wcfg.label()}" if wcfg is not None and wcfg.enabled else ""
        path = os.path.join(cache_dir, f"{slug(model_name)}{wtag}_n{c.nsamples}_L{c.seqlen}"
                                       f"_t{c.tokens_per_sample}_s{c.seed}{c.tag()}.pt")
        if os.path.exists(path):
            print(f"calibration: loading {path}", flush=True)
            return CalibStats.load(path)
    print(f"calibration: {calib_cfg}", flush=True)
    stats = collect_calibration(model, tok, calib_cfg, device)
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        stats.save(path)
        print(f"calibration: saved {path}", flush=True)
    return stats


def calib_for(cfg: KVQuantConfig, cache: dict, model, tok, model_name, calib_cfg,
              device, calib_cache, wcfg):
    """Calibration stats for this KV config (pre- or post-RoPE keys), collected
    once per key_rope and memoised in `cache`, plus that variant's fit cache."""
    from dataclasses import replace
    rope = cfg.key_rope
    if rope not in cache:
        c = replace(calib_cfg, key_rope=rope)
        cache[rope] = (get_calib_stats(model, tok, model_name, c, device, calib_cache, wcfg), {})
    return cache[rope]


def key_quantizers_for(cfg: KVQuantConfig, stats, fit_cache, device,
                       save_dir=None, model_name="", tag=""):
    """Per-layer key quantizers for a calibrated config (or (None, None))."""
    if not cfg.needs_calibration:
        return None, None
    kqs = build_key_quantizers(stats, cfg, fit_cache=fit_cache)
    avg = round(sum(q.avg_bits() for q in kqs.values()) / len(kqs), 4)
    kqs = {n: q.to(device) for n, q in kqs.items()}
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        save_key_quantizers(kqs, os.path.join(save_dir, f"{slug(model_name)}_{tag}{cfg.label()}.pt"),
                            meta=dict(model=model_name, config=cfg.label(), calib=stats.config))
    return kqs, avg


def parse_entries(entries: list[dict], defaults: dict | None = None):
    """YAML entries -> list of (WeightQuantConfig, KVQuantConfig)."""
    out = []
    for e in entries:
        w, kv = split_config({**(defaults or {}), **e})
        out.append((WeightQuantConfig(**w), KVQuantConfig(**kv)))
    return out


def group_by_weights(pairs):
    """Consecutive runs of the same weight config, in first-seen order.

    Entries are stably sorted by weight label first, so each weight config is
    quantized (and the model loaded) only once."""
    order = {}
    for w, _ in pairs:
        order.setdefault(w.label(), len(order))
    pairs = sorted(pairs, key=lambda p: order[p[0].label()])
    for _, grp in groupby(pairs, key=lambda p: p[0].label()):
        grp = list(grp)
        yield grp[0][0], [kv for _, kv in grp]


def weight_calib_windows(tok, wcfg: WeightQuantConfig, data_file=None):
    """Token windows of WikiText-2 train for the compensated weight fit and for
    its optional scale tuning."""
    from omnilut.calib.collect import load_wikitext2_train, sample_windows
    ids = tok(load_wikitext2_train(data_file), return_tensors="pt").input_ids
    fit = sample_windows(ids, wcfg.w_nsamples, wcfg.w_seqlen, seed=0)
    tune = sample_windows(ids, wcfg.w_tune, wcfg.w_seqlen, seed=1) if wcfg.w_tune else None
    return fit, tune


def prepare_model(model_name, wcfg: WeightQuantConfig, dtype, device, calib_file=None):
    """Load the model and apply the weight config. Returns (model, tok, wsummary)."""
    model, tok = load_model(model_name, dtype, device)
    windows, tune = (weight_calib_windows(tok, wcfg, calib_file)
               if wcfg.enabled and wcfg.w_fit == "comp" else (None, None))
    wsum = quantize_model_weights(model, wcfg, windows=windows, tune_windows=tune) if wcfg.enabled else None
    return model, tok, wsum
