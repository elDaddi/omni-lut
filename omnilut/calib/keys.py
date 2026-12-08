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
    for name, k_cal in stats.keys.items():
        out[name] = calibrate_key_quantizer(
            k_cal, cfg.k_bits, cfg.k_quant, encoder=cfg.k_encoder,
            rounds=cfg.bcq_rounds, as_bit_frac=cfg.as_bit_frac,
            as_bit_high=cfg.as_bit_high, q_energy=stats.q_energy.get(name),
            as_bit_score=cfg.as_bit_score, fit_cache=fit_cache, cache_key=name,
            bcq_init=cfg.bcq_init, bcq_offset=cfg.bcq_offset)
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
