"""Turn calibration statistics into per-layer Key quantizers (A3 + A4)."""
from __future__ import annotations

import time

import torch

from omnilut.calib.collect import CalibStats
from omnilut.patch_attention import KVQuantConfig
from omnilut.quant.key_channel import ChannelBCQuant, calibrate_key_quantizer


def build_key_quantizers(stats: CalibStats, cfg: KVQuantConfig, verbose: bool = True,
                         fit_cache: dict | None = None) -> dict[str, ChannelBCQuant]:
    """One ChannelBCQuant per layer. Pass the same fit_cache dict for every
    config of a model to reuse (zp, alpha) fits between configs."""
    out = {}
    t0 = time.time()
    from omnilut.quant.key_channel import fit_weights
    aw = getattr(cfg, "k_fit_weight", "none") == "attn"
    if aw and not stats.key_weights:
        raise ValueError("k_fit_weight 'attn' needs calibration with attn_weights=True")
    e9 = getattr(cfg, "e9_k_slots", 0)
    mant = getattr(cfg, "k_scale_mant", None)
    for name, k_cal in stats.keys.items():
        fw = fit_weights(stats.key_weights[name], cfg.k_fit_mix) if aw else None
        ckey = name
        if e9 or mant is not None:
            # E9: fit without each token's outlier slots; E10: rounded alphas
            ckey = (name, e9, cfg.e9_k_group if e9 else None, mant)
            if e9:
                from omnilut.quant.outliers import key_calib_outliers
                k_cal, w9, _ = key_calib_outliers(k_cal, e9, cfg.e9_k_group)
                fw = w9 if cfg.k_quant == "bcq" else None
        out[name] = calibrate_key_quantizer(
            k_cal, cfg.k_bits, cfg.k_quant, encoder=cfg.k_encoder,
            rounds=cfg.bcq_rounds, as_bit_frac=cfg.as_bit_frac,
            as_bit_high=cfg.as_bit_high, q_energy=stats.q_energy.get(name),
            as_bit_score=cfg.as_bit_score, fit_cache=fit_cache, cache_key=ckey,
            bcq_init=cfg.bcq_init, bcq_offset=cfg.bcq_offset,
            fit_w=fw, fit_w_tag=("attn", cfg.k_fit_mix) if aw else None,
            alpha_mant=mant, as_bit_unit=getattr(cfg, "as_bit_unit", "channel"),
            as_bit_group=getattr(cfg, "as_bit_group", 4))
    if verbose:
        avg = sum(q.avg_bits() for q in out.values()) / max(len(out), 1)
        print(f"  key quantizers ({cfg.k_quant}, {len(out)} layers): "
              f"avg key bits {avg:.3f}, {time.time()-t0:.1f}s", flush=True)
    return out


def save_key_quantizers(qs: dict[str, ChannelBCQuant], path: str, meta: dict | None = None):
    torch.save(dict(layers={n: q.state_dict() for n, q in qs.items()}, meta=meta or {}), path)


def load_key_quantizers(path: str) -> dict[str, ChannelBCQuant]:
    d = torch.load(path, map_location="cpu")
    return {n: ChannelBCQuant.from_state_dict(s) for n, s in d["layers"].items()}
