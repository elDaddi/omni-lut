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
    # E7: attention-weighted fits need the weights in the calibration pass
    # (own cache file, suffix _aw; its keys are the same rows as without).
    aw = calib_cfg.attn_weights or cfg.k_fit_weight == "attn"
    key = (rope, aw)
    if key not in cache:
        c = replace(calib_cfg, key_rope=rope, attn_weights=aw)
        cache[key] = (get_calib_stats(model, tok, model_name, c, device, calib_cache, wcfg), {})
    return cache[key]


def _s3_assign(cfg: KVQuantConfig, stats, kqs, fit_cache):
    """S3: give cfg.s3_hi_layers layers one more key and value plane.

    Ranking "score": per layer, the calibration score-error reduction from
    k_bits to k_bits+1 keys, sum_c E[q_c^2] (MSE_c(b) - MSE_c(b+1)), the
    AS-Bit criterion summed over a layer. Values follow the same layers."""
    from dataclasses import replace
    hi_cfg = replace(cfg, k_bits=cfg.k_bits + 1, v_bits=cfg.v_bits + 1,
                     as_bit_high=cfg.as_bit_high + 1 if cfg.as_bit_high else None,
                     s3_hi_layers=0, s3_names=None)
    kqs_hi = build_key_quantizers(stats, hi_cfg, fit_cache=fit_cache)
    names = list(kqs)
    if cfg.s3_unit == "head":
        return _s3_assign_heads(cfg, stats, kqs, kqs_hi, names)
    if cfg.s3_rank == "first":
        chosen = names[:cfg.s3_hi_layers]
        gains = {}
    else:
        gains = {}
        for n in names:
            k = stats.keys[n].float()
            e_lo = (kqs[n](k).float() - k).pow(2).mean(0)
            e_hi = (kqs_hi[n](k).float() - k).pow(2).mean(0)
            qe = stats.q_energy[n].float()
            gains[n] = float((qe * (e_lo - e_hi)).sum())
        chosen = sorted(names, key=lambda n: -gains[n])[:cfg.s3_hi_layers]
    cfg.s3_names = chosen
    out = {n: (kqs_hi[n] if n in chosen else q) for n, q in kqs.items()}
    idx = [names.index(n) for n in chosen]
    avg_k = sum(q.avg_bits() for q in out.values()) / len(out)
    avg_v = cfg.v_bits + len(chosen) / len(names)
    print(f"  S3: +1 plane on layers {sorted(idx)} ({cfg.s3_rank}); "
          f"avg K {avg_k:.4f}, V {avg_v:.4f}, K/V {(avg_k + avg_v) / 2:.4f} bits", flush=True)
    return out


def _s3_assign_heads(cfg, stats, kqs, kqs_hi, names):
    """S3 per head: the s3_hi_layers heads (over all layers) with the largest
    score-error gain get one more key and value plane."""
    from omnilut.quant.key_channel import ChannelBCQuant, _pad
    hd = cfg.head_dim or 64
    gains = []
    for n in names:
        k = stats.keys[n].float()
        e_lo = (kqs[n](k).float() - k).pow(2).mean(0)
        e_hi = (kqs_hi[n](k).float() - k).pow(2).mean(0)
        g = stats.q_energy[n].float() * (e_lo - e_hi)
        for h in range(g.numel() // hd):
            gains.append((float(g[h * hd:(h + 1) * hd].sum()), n, h))
    gains.sort(key=lambda t: -t[0])
    chosen = {}
    for _, n, h in (gains if cfg.s3_rank == "score"
                    else [(0, n, h) for n in names for h in range(stats.keys[n].shape[1] // hd)]
                    )[:cfg.s3_hi_layers]:
        chosen.setdefault(n, []).append(h)
    cfg.s3_names = chosen
    out = {}
    for n, q in kqs.items():
        if n not in chosen:
            out[n] = q
            continue
        hi = kqs_hi[n]
        m = torch.zeros(q.channels, dtype=torch.bool)
        for h in chosen[n]:
            m[h * hd:(h + 1) * hd] = True
        b = max(q.alpha.shape[1], hi.alpha.shape[1])
        out[n] = ChannelBCQuant(torch.where(m, hi.zp, q.zp),
                                torch.where(m[:, None], _pad(hi.alpha, b), _pad(q.alpha, b)),
                                torch.where(m, hi.bits, q.bits), q.encoder, q.method)
    nh = sum(stats.keys[n].shape[1] // hd for n in names)
    avg_k = sum(q.avg_bits() for q in out.values()) / len(out)
    avg_v = cfg.v_bits + cfg.s3_hi_layers / nh
    per_layer = {names.index(n): len(h) for n, h in chosen.items()}
    print(f"  S3 heads: +1 plane on {cfg.s3_hi_layers} of {nh} heads, per layer {dict(sorted(per_layer.items()))}; "
          f"avg K {avg_k:.4f}, V {avg_v:.4f}, K/V {(avg_k + avg_v) / 2:.4f} bits", flush=True)
    return out


def key_quantizers_for(cfg: KVQuantConfig, stats, fit_cache, device,
                       save_dir=None, model_name="", tag=""):
    """Per-layer key quantizers for a calibrated config (or (None, None))."""
    if not cfg.needs_calibration:
        return None, None
    kqs = build_key_quantizers(stats, cfg, fit_cache=fit_cache)
    if cfg.s3_hi_layers:
        kqs = _s3_assign(cfg, stats, kqs, fit_cache)
    avg = round(sum(q.avg_bits() for q in kqs.values()) / len(kqs), 4)
    kqs = {n: q.to(device) for n, q in kqs.items()}
    if cfg.e6_tokens is not None:
        # E6: calibration reference statistics (sink rows left out).
        from omnilut.quant.e6_adapt import calib_positions, calib_reference
        c = stats.config or {}
        pos, pr = None, None
        if cfg.e6_ref == "pos" and cfg.e6_tokens:
            pos = calib_positions(c)
            if pos is None:
                raise ValueError("e6_ref 'pos' needs keep_first calibration sampling")
            pr = (cfg.e6_skip, cfg.e6_skip + cfg.e6_tokens)
        for n, q in kqs.items():
            ref = calib_reference(stats.keys[n], c.get("tokens_per_sample"),
                                  c.get("keep_first", 0), cfg.e6_skip, pos, pr)
            q.e6_ref = {k: v.to(device) for k, v in ref.items()}
    if cfg.e1:
        # E1: extension planes below the native fit, from the calibration keys.
        from omnilut.elastic import key_extension, tier_offsets
        extra = max(0, max(tier_offsets(cfg).values()))
        for n, q in kqs.items():
            q.ext = key_extension(q, stats.keys[n], extra).to(device)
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
