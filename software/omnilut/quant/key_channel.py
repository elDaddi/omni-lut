"""Per-channel, offline-calibrated Key quantizer (the BQU Key path).

Each channel c has a zero point zp[c] and up to b_max scaling factors
alpha[c, :], largest first. A channel that uses fewer bits (AS-Bit) has its
trailing alphas set to zero, which adds nothing whatever sign is chosen, so a
single (C, b_max) table serves mixed bit widths.

At runtime only the bit-planes are computed, online, against the stored
parameters: greedily (the BEA) or by nearest level (switch `encoder`).
Inputs outside the calibrated range saturate at the extreme level.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .bcq import bcq_fit, bcq_fit_range
from .bcuq import bcuq_params
from .binary_coding import decode, greedy_encode, optimal_encode


@dataclass
class ChannelBCQuant:
    zp: torch.Tensor        # (C,)
    alpha: torch.Tensor     # (C, b_max), non-negative, largest first
    bits: torch.Tensor      # (C,) int, bits actually used per channel
    encoder: str = "greedy"  # "greedy" (BEA) | "optimal" (nearest level)
    method: str = ""        # "bcuq" | "bcq", informational

    @property
    def channels(self) -> int:
        return self.zp.numel()

    def avg_bits(self) -> float:
        return self.bits.float().mean().item()

    def to(self, device):
        return ChannelBCQuant(self.zp.to(device), self.alpha.to(device),
                              self.bits.to(device), self.encoder, self.method)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., C) -> signs (..., C, b_max)."""
        x = x.float()
        zp, alpha = self.zp.to(x.device), self.alpha.to(x.device)
        if self.encoder == "greedy":
            return greedy_encode(x, zp, alpha)
        if self.encoder == "optimal":
            shape = x.shape
            xr = x.reshape(-1, shape[-1]).T                   # (C, N)
            s = optimal_encode(xr, zp, alpha)                 # (C, N, b)
            return s.permute(1, 0, 2).reshape(*shape, -1)
        raise ValueError(f"unknown encoder {self.encoder!r}")

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        signs = self.encode(x)
        y = decode(signs, self.zp.to(x.device), self.alpha.to(x.device))
        return y.to(x.dtype)

    def state_dict(self):
        return dict(zp=self.zp.cpu(), alpha=self.alpha.cpu(), bits=self.bits.cpu(),
                    encoder=self.encoder, method=self.method)

    @classmethod
    def from_state_dict(cls, d):
        return cls(d["zp"], d["alpha"], d["bits"], d.get("encoder", "greedy"),
                   d.get("method", ""))


def _pad(alpha: torch.Tensor, b_max: int) -> torch.Tensor:
    if alpha.shape[-1] == b_max:
        return alpha
    pad = torch.zeros(*alpha.shape[:-1], b_max - alpha.shape[-1], dtype=alpha.dtype,
                      device=alpha.device)
    return torch.cat([alpha, pad], -1)


def fit_weights(w: torch.Tensor, mix: float = 1.0) -> torch.Tensor:
    """E7: (N, C) attention weights -> per-channel normalised fit weights,
    blended with the plain fit: (1 - mix) + mix * w / mean_t(w)."""
    w = w.float().clamp(min=0)
    w = w / w.mean(0, keepdim=True).clamp(min=1e-30)
    return (1 - mix) + mix * w


def fit_channel_params(k_cal: torch.Tensor, bits: int, method: str, rounds: int = 20,
                       bcq_init: str = "greedy", bcq_offset: str = "mid",
                       weights: torch.Tensor | None = None,
                       alpha_mant: int | None = None):
    """Calibrate (zp, alpha) for every channel at one bit width.

    k_cal: (N, C) calibration keys (tokens x channels).
    method "bcuq": per-channel min/max over the calibration tokens, power-of-two
                   basis (paper Eq. 2).
    method "bcq":  Algorithm 1 (bcq_init / bcq_offset: see bcq.bcq_fit).
    method "bcq_range": Algorithm 1 with the outer levels pinned to the
                   calibration min/max (variant, see bcq.bcq_fit_range).
    weights (N, C): E7 attention-weighted BCQ fit (method "bcq" only).
    alpha_mant: E10, alphas on an n-bit mantissa grid (outliers.constrain_alpha).
    Returns (zp (C,), alpha (C, bits)).
    """
    if alpha_mant is not None:
        from .outliers import constrain_alpha
        zp, alpha = fit_channel_params(k_cal, bits, method, rounds, bcq_init, bcq_offset,
                                       weights)
        return zp, constrain_alpha(k_cal, zp, alpha, alpha_mant, refit=method == "bcq",
                                   weights=weights)
    k = k_cal.float()
    if method == "bcuq":
        zp, alpha = bcuq_params(k.amin(0), k.amax(0), bits)
        return zp, alpha
    if method == "bcq":
        fit = bcq_fit(k.T.contiguous(), bits, rounds, init=bcq_init, offset=bcq_offset,
                      weights=None if weights is None else weights.T.contiguous())
        return fit["zp"], fit["alpha"]
    if method == "bcq_range":
        fit = bcq_fit_range(k.T.contiguous(), bits, rounds)
        return fit["zp"], fit["alpha"]
    raise ValueError(f"unknown key method {method!r}")


def channel_mse(k_cal: torch.Tensor, zp: torch.Tensor, alpha: torch.Tensor,
                encoder: str, chunk: int = 4096) -> torch.Tensor:
    """Per-channel MSE of quantize-dequantize on k_cal (N, C) -> (C,)."""
    q = ChannelBCQuant(zp, alpha, torch.full_like(zp, alpha.shape[-1], dtype=torch.long),
                       encoder)
    tot = torch.zeros(k_cal.shape[1])
    for i in range(0, k_cal.shape[0], chunk):
        x = k_cal[i:i + chunk].float()
        tot += (q(x) - x).pow(2).sum(0).cpu()
    return tot / k_cal.shape[0]


def as_bit_allocate(q_energy: torch.Tensor, mse_low: torch.Tensor, mse_high: torch.Tensor,
                    frac: float, unit: str = "channel", group: int = 4) -> torch.Tensor:
    """AS-Bit (paper Sec. III-C, Eq. 3-5).

    dJ_d = E[Q^2]_d * (MSE_b[d] - MSE_bh[d]); the top `frac` of channels by
    dJ get the high bit width. Returns a bool mask (C,) of high-bit channels.
    unit "group" (E5 study, not in the paper): the top `frac` of LUT groups of
    `group` consecutive channels (natural order) by summed dJ instead.
    """
    if unit == "group":
        from .e5_perm import group_mask
        return group_mask(q_energy.float() * (mse_low - mse_high), frac, group)
    if unit != "channel":
        raise ValueError(f"unknown as_bit_unit {unit!r}")
    C = q_energy.numel()
    n_high = int(round(frac * C))
    mask = torch.zeros(C, dtype=torch.bool)
    if n_high <= 0:
        return mask
    dj = q_energy.float() * (mse_low - mse_high)
    mask[dj.topk(n_high).indices] = True
    return mask


def calibrate_key_quantizer(k_cal: torch.Tensor, bits: int, method: str,
                            encoder: str = "greedy", rounds: int = 20,
                            as_bit_frac: float = 0.0, as_bit_high: int | None = None,
                            q_energy: torch.Tensor | None = None,
                            as_bit_score: str = "attention",
                            fit_cache: dict | None = None,
                            cache_key=None, bcq_init: str = "greedy",
                            bcq_offset: str = "mid", fit_w: torch.Tensor | None = None,
                            fit_w_tag=None, alpha_mant: int | None = None,
                            as_bit_unit: str = "channel", as_bit_group: int = 4) -> ChannelBCQuant:
    """Build one layer's Key quantizer from calibration keys k_cal (N, C).

    With as_bit_frac > 0, channels chosen by AS-Bit use as_bit_high bits
    (default bits + 1). as_bit_score "attention" is the paper's E[Q^2]-weighted
    gain; "mse" ranks by Key MSE gain alone (the paper's ablation, Fig. 4a).
    fit_cache (with a cache_key naming the layer) reuses fits across configs:
    a K3 run with AS-Bit and a K4 run share the 4-bit fit.
    fit_w (N, C): E7 fit weights (see fit_weights); fit_w_tag names them in
    the cache key.
    """
    if fit_w is not None and method != "bcq":
        raise ValueError("fit weights apply to BCQ keys only")

    def fit(b):
        if fit_cache is None:
            return fit_channel_params(k_cal, b, method, rounds, bcq_init, bcq_offset, fit_w,
                                      alpha_mant)
        key = (cache_key, method, b, rounds if method != "bcuq" else None,
               (bcq_init, bcq_offset) if method == "bcq" else None)
        if fit_w is not None:
            key = key + (fit_w_tag,)
        if key not in fit_cache:
            fit_cache[key] = fit_channel_params(k_cal, b, method, rounds, bcq_init, bcq_offset,
                                                fit_w, alpha_mant)
        return fit_cache[key]

    zp, alpha = fit(bits)
    C = zp.numel()
    bit_vec = torch.full((C,), bits, dtype=torch.long)
    if as_bit_frac > 0:
        bh = as_bit_high or bits + 1
        zp_h, alpha_h = fit(bh)
        mse_l = channel_mse(k_cal, zp, alpha, encoder)
        mse_h = channel_mse(k_cal, zp_h, alpha_h, encoder)
        if as_bit_score == "attention":
            if q_energy is None:
                raise ValueError("AS-Bit needs the query energy E[Q^2]")
            weight = q_energy
        elif as_bit_score == "mse":
            weight = torch.ones(C)
        else:
            raise ValueError(f"unknown as_bit_score {as_bit_score!r}")
        high = as_bit_allocate(weight, mse_l, mse_h, as_bit_frac, as_bit_unit, as_bit_group)
        alpha = torch.where(high[:, None], alpha_h, _pad(alpha, bh))
        zp = torch.where(high, zp_h, zp)
        bit_vec[high] = bh
    return ChannelBCQuant(zp, alpha, bit_vec, encoder, method)
