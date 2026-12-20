"""E6: prompt-adapted key scales (extension study, off by default).

The offline BCQ / BC-UQ key quantizer keeps its shape per channel (the
ratios alpha_i,c / alpha_1,c); only its magnitude follows the prompt. During
prefill the BQU measures each channel's spread over the first `tokens`
tokens of the prompt (after `skip` sink positions), compares it with the
same statistic on the calibration keys, and multiplies that channel's alphas
by s_c = spread_prompt / spread_calib (clamped to [1/clamp, clamp]). In
hardware this is one multiplier per channel loaded once per request (or,
equivalently, q_c scaled by s_c before the LUT is built): the stored
bit-planes and the LGU/PE datapath do not change.

  stat   "std":   s_c = std_prompt / std_calib (robust to sample count)
         "range": s_c = (max - min)_prompt / mean over calibration windows
                  of (max - min); per-window ranges, so the sample counts
                  are close for tokens ~ tokens_per_sample (256)
  center "calib": keep the calibrated zero point (default)
         "prompt": also shift zp by (centre_prompt - centre_calib), centre =
                  mean (std) or midpoint (range): one adder per channel
  pool   "channel": one s_c per channel
         "head":    the median of s_c over each head, one multiplier per
                    head (can be folded into q of that head)
  tokens 0 = every token of the sequence (oracle: uses future tokens, like
         the dynamic per-channel baseline); otherwise the first n tokens.
         The first-chunk tokens are held in FP until the scales are set and
         then quantized with them, so the fake-quant applies the adapted
         quantizer to every token.

Calibration rows of each window start with the sink position when the
calibration used keep_first (default 1); those rows are left out of the
reference statistics, as the prompt's first `skip` positions are.
"""
from __future__ import annotations

import torch

from .binary_coding import decode, greedy_encode


def calib_positions(cfg: dict) -> torch.Tensor | None:
    """Token positions of the calibration key rows, rebuilt from the seeded
    sampler of omnilut.calib.collect (keep_first path). None if unknown."""
    from omnilut.calib.collect import keep_rows
    n, T, tps, kf = (cfg.get("nsamples"), cfg.get("seqlen"), cfg.get("tokens_per_sample"),
                     cfg.get("keep_first", 0))
    if not (n and T and tps and kf) or tps >= T:
        return None
    g = torch.Generator().manual_seed(cfg.get("seed", 0) + 1)
    return torch.cat([keep_rows(T, tps, kf, g) for _ in range(n)])


def calib_reference(k_cal: torch.Tensor, rows_per_window: int | None, keep_first: int,
                    skip: int = 1, positions: torch.Tensor | None = None,
                    pos_range: tuple | None = None) -> dict:
    """Per-channel reference statistics from calibration keys (N, C).

    positions (N,) + pos_range (lo, hi): use only rows whose token position
    is in [lo, hi), i.e. the same positions the prompt statistic sees. Key
    spread depends on position (OPT's learned position embeddings), so this
    removes the position bias from the ratio."""
    k = k_cal.float()
    N, C = k.shape
    if positions is not None and pos_range is not None and positions.numel() == N:
        lo, hi = pos_range
        m = (positions >= lo) & (positions < hi)
        if m.sum() >= 8:
            sel = k[m]
            if rows_per_window and N % rows_per_window == 0:
                win = torch.arange(N) // rows_per_window
                ws = [k[m & (win == w)] for w in range(N // rows_per_window)]
                ws = [x for x in ws if x.shape[0] >= 2]
                rng = torch.stack([x.amax(0) - x.amin(0) for x in ws]).mean(0)
                mid = torch.stack([(x.amax(0) + x.amin(0)) / 2 for x in ws]).mean(0)
            else:
                rng, mid = sel.amax(0) - sel.amin(0), (sel.amax(0) + sel.amin(0)) / 2
            return dict(std=sel.std(0).clamp(min=1e-6), mean=sel.mean(0),
                        range=rng.clamp(min=1e-6), mid=mid)
    if rows_per_window and N % rows_per_window == 0:
        kw = k.view(N // rows_per_window, rows_per_window, C)
        drop = min(keep_first, skip)
        kw = kw[:, drop:]
    else:
        kw = k[None]
    flat = kw.reshape(-1, C)
    mx, mn = kw.amax(1), kw.amin(1)                       # (W, C)
    return dict(std=flat.std(0).clamp(min=1e-6), mean=flat.mean(0),
                range=(mx - mn).mean(0).clamp(min=1e-6), mid=((mx + mn) / 2).mean(0))


class PromptAdaptedKey:
    """Wraps a ChannelBCQuant; x (B, T, C) -> fake-quantized keys with
    per-prompt (per batch row) adapted scales."""

    def __init__(self, q, ref: dict, tokens: int = 256, skip: int = 1, stat: str = "std",
                 center: str = "calib", pool: str = "channel", clamp: float | None = 2.0,
                 head_dim: int | None = None, log: list | None = None,
                 fixed: float | None = None):
        if stat not in ("std", "range") or center not in ("calib", "prompt") \
                or pool not in ("channel", "head"):
            raise ValueError("bad e6 option")
        self.q, self.ref = q, ref
        self.tokens, self.skip, self.stat = tokens, skip, stat
        self.center, self.pool, self.clamp = center, pool, clamp
        self.head_dim = head_dim
        self.log = log
        self.fixed = fixed      # control: the same scale for every channel and prompt
        self.zp = q.zp          # for code that reads .zp

    def scales(self, x: torch.Tensor):
        """x (T, C) one prompt -> (s (C,), dz (C,))."""
        if self.fixed is not None:
            C = x.shape[1]
            return (torch.full((C,), float(self.fixed), device=x.device),
                    torch.zeros(C, device=x.device))
        T = x.shape[0]
        lo = min(self.skip, max(T - 2, 0))
        hi = T if self.tokens <= 0 else min(T, lo + self.tokens)
        w = x[lo:hi].float()
        dev = x.device
        if w.shape[0] < 2:
            C = x.shape[1]
            return torch.ones(C, device=dev), torch.zeros(C, device=dev)
        if self.stat == "std":
            s = w.std(0) / self.ref["std"].to(dev)
            cen = w.mean(0) - self.ref["mean"].to(dev)
        else:
            mx, mn = w.amax(0), w.amin(0)
            s = (mx - mn) / self.ref["range"].to(dev)
            cen = (mx + mn) / 2 - self.ref["mid"].to(dev)
        s = torch.nan_to_num(s, nan=1.0, posinf=1.0, neginf=1.0)
        if self.pool == "head":
            d = self.head_dim or 64
            s = s.view(-1, d).median(1).values.repeat_interleave(d)
        if self.clamp:
            s = s.clamp(1 / self.clamp, self.clamp)
        dz = cen if self.center == "prompt" else torch.zeros_like(cen)
        return s, dz

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        squeeze = x.dim() == 2
        xb = x[None] if squeeze else x
        out = torch.empty_like(xb)
        zp0 = self.q.zp.to(xb.device).float()
        al0 = self.q.alpha.to(xb.device).float()
        for b in range(xb.shape[0]):
            s, dz = self.scales(xb[b])
            zp, al = zp0 + dz, al0 * s[:, None]
            xf = xb[b].float()
            if self.q.encoder == "greedy":
                signs = greedy_encode(xf, zp, al)
            else:
                from .binary_coding import optimal_encode
                signs = optimal_encode(xf.T, zp, al).permute(1, 0, 2)
            out[b] = decode(signs, zp, al).to(xb.dtype)
            if self.log is not None:
                ls = s.float().log2().abs()
                self.log.append((float(s.median()), float(ls.mean()),
                                 float(((s - 1).abs() > 0.1).float().mean())))
        return out[0] if squeeze else out


def summary(log: list) -> dict:
    """Averages over all (layer, prompt) entries of the scale log."""
    if not log:
        return {}
    t = torch.tensor(log)
    return dict(e6_s_median=round(float(t[:, 0].median()), 4),
                e6_mean_abs_log2_s=round(float(t[:, 1].mean()), 4),
                e6_frac_s_off_10pct=round(float(t[:, 2].mean()), 4))
