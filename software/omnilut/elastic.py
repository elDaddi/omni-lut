"""E1: elastic bit-planes per token (extension study, not in the paper).

Every cached token carries its own number of bit-planes, set by its position
relative to the query that reads it:

  sink    the first e1_sink_tokens positions          -> e1_sink_planes (e.g. 8)
  recent  age = t_query - t_key < W, for each [W, p]   -> p planes (e.g. b+1)
  old     everything else                              -> e1_old_planes (default b)

Why truncation is free: the BEA encodes greedily, largest alpha first, so the
first j planes of a token's code are exactly the code the BEA would give with
j planes and the same alphas. A token is written once with the most planes it
will ever need and loses its last plane(s) as it ages; nothing is re-encoded.

The plane ladder of one channel (keys) or one token group (values) is:

  planes 1..b      the native b-bit fit (the paper's quantizer, unchanged)
  planes b+1..     extension planes, continuing the greedy residual:
                     BC-UQ (values, bcuq keys): alpha halves each plane, so the
                       ladder stays a power-of-two (uniform) grid;
                     BCQ keys: alpha_j = mean |residual| of the calibration
                       keys after the BEA has used planes 1..j-1 (the greedy
                       BCQ init rule, applied below the native fit).
  fewer than b     a prefix of the native code (the truncated grid).

So with no sink/recent/old setting the result is the native b-bit quantizer.
Planes are counted relative to k_bits: a token tier of p planes gives every
key channel bits_c + (p - k_bits) planes (AS-Bit channels keep their extra
plane) and every value group v_bits + (p - k_bits) planes.

Prefill emulation. The plane count depends on the (query, key) pair, so the
K/V projection hooks of the other modes cannot express it. ElasticAttention
recomputes each attention block's output with a forward hook: it reads the
block's input, projects Q, K, V itself, builds K_hat and V_hat once per
distinct plane count, and per (query, key) pair uses the tier's copy:

    S[t, s] = q_t . K_hat_{p(t,s)}[s]          (causal)
    O[t]    = sum_s softmax(S)[t, s] V_hat_{p(t,s)}[s]

This is exact for OPT and for the Llama family without grouped K/V heads
(LLaMA2-7B/13B), batch 1 without padding, as in the perplexity script. It is
what a decode loop over a cache with these tiers would compute for each query
position. RoPE models need key_rope "post": the cache holds rotated keys, so the
planes are planes of the rotated key and dropping one never needs a new rotation.

E3 as V-row skipping (e3_tau set; native planes only, no E1 tiers): the same
hook scores the keys plane by plane, drops a token after plane j when
s^(j) + U_j < m_j - tau (omnilut.early_exit), and leaves dropped tokens out of
the softmax and of P.V. Each dropped token's weight is at most
exp(s^(j) + U_j - m_j) < e^-tau. With e3_mass_cap, a query keeps dropping only
while the sum of these bounds stays <= the cap (smallest bounds first), so the
dropped attention mass of every query is certified <= cap. The running max is
taken over the whole causal context (not per FlashAttention tile).
"""
from __future__ import annotations

import sys

import torch
import torch.nn as nn

from omnilut.quant.bcuq import bcuq_encode
from omnilut.quant.binary_coding import decode, greedy_encode
from omnilut.quant.uniform import _reshape_groups
from omnilut.rope_tap import btc


# ---------------------------------------------------------------- policy

def tier_offsets(cfg) -> dict:
    """Plane offsets d = planes - k_bits used by the config's tiers."""
    old = cfg.e1_old_planes if cfg.e1_old_planes is not None else cfg.k_bits
    out = {"old": old - cfg.k_bits}
    for w, p in (cfg.e1_recent or []):
        out[f"recent{w}"] = p - cfg.k_bits
    if cfg.e1_sink_tokens:
        out["sink"] = cfg.e1_sink_planes - cfg.k_bits
    return out


def tier_matrix(cfg, T: int, device=None) -> torch.Tensor:
    """(T, T) long: plane offset d for query t (row) and key s (column).
    Entries above the diagonal are unused (causal mask)."""
    old = cfg.e1_old_planes if cfg.e1_old_planes is not None else cfg.k_bits
    t = torch.arange(T, device=device)
    age = t[:, None] - t[None, :]
    d = torch.full((T, T), old - cfg.k_bits, dtype=torch.long, device=device)
    # Largest window first, so the smallest window containing the age wins.
    for w, p in sorted(cfg.e1_recent or [], key=lambda x: -x[0]):
        d = torch.where(age < w, torch.full_like(d, p - cfg.k_bits), d)
    if cfg.e1_sink_tokens:
        d[:, :cfg.e1_sink_tokens] = cfg.e1_sink_planes - cfg.k_bits
    return d


def planes_per_token(cfg, L: int) -> torch.Tensor:
    """Planes of each of the L cached tokens seen by the query at position L-1."""
    return tier_matrix(cfg, L)[L - 1] + cfg.k_bits


def avg_planes(cfg, L: int) -> dict:
    """Average planes per cached token (base k_bits, before AS-Bit) at context
    L ("at_L") and averaged over the query positions 1..L of one chunk
    ("chunk_mean", the average a perplexity chunk actually reads)."""
    d = tier_matrix(cfg, L).float() + cfg.k_bits
    causal = torch.tril(torch.ones(L, L, dtype=torch.bool))
    per_q = (d * causal).sum(1) / causal.sum(1)
    return dict(at_L=round(per_q[-1].item(), 4), chunk_mean=round(per_q.mean().item(), 4))


# ---------------------------------------------------------------- key ladder

def key_extension(q, k_cal: torch.Tensor, extra: int) -> torch.Tensor:
    """Extension alphas (C, extra) for a calibrated ChannelBCQuant q.

    bcuq: halve the last native alpha each plane (stays a uniform grid).
    bcq (and bcq_range): mean |greedy residual| of the calibration keys."""
    C = q.channels
    if extra <= 0:
        return torch.zeros(C, 0)
    zp, alpha, bits = q.zp.float().cpu(), q.alpha.float().cpu(), q.bits.cpu()
    last = alpha.gather(1, (bits - 1).clamp(min=0)[:, None]).squeeze(1)      # (C,)
    if q.method == "bcuq":
        return last[:, None] * torch.pow(2.0, -torch.arange(1, extra + 1).float())[None]
    x = k_cal.float().cpu()                                                  # (N, C)
    signs = greedy_encode(x, zp, alpha)                                     # (N, C, b_max)
    r = x - decode(signs, zp, alpha)
    ext = []
    for _ in range(extra):
        a = r.abs().mean(0)                                                  # (C,)
        s = torch.where(r >= 0, 1.0, -1.0)
        r = r - s * a
        ext.append(a)
    return torch.stack(ext, -1)


def key_ladder(q, ext: torch.Tensor):
    """Full per-channel alpha rows: native planes then extension planes.

    Returns alpha_full (C, W) and native bits (C,). A channel with fewer native
    bits than the widest one has its extension starting right after them."""
    alpha, bits = q.alpha.float(), q.bits.to(q.alpha.device)
    C, bmax = alpha.shape
    extra = ext.shape[1]
    W = bmax + extra
    full = torch.zeros(C, W, device=alpha.device)
    col = torch.arange(bmax, device=alpha.device)[None]
    full[:, :bmax] = torch.where(col < bits[:, None], alpha, torch.zeros_like(alpha))
    if extra:
        idx = bits[:, None] + torch.arange(extra, device=alpha.device)[None]     # (C, extra)
        full.scatter_(1, idx, ext.to(alpha.device).float())
    return full, bits


def decode_keys(x: torch.Tensor, q, ext: torch.Tensor, offsets, drop_zp=False) -> dict:
    """x (B, T, C) -> {d: K_hat with bits_c + d planes per channel}."""
    full, bits = key_ladder(q, ext)
    zp = q.zp.to(x.device).float()
    full, bits = full.to(x.device), bits.to(x.device)
    signs = greedy_encode(x.float(), zp, full)                    # (B, T, C, W)
    W = full.shape[1]
    out = {}
    for d in sorted(set(offsets)):
        n = (bits + d).clamp(1, W)                                # (C,)
        keep = (torch.arange(W, device=x.device)[None] < n[:, None]).float()
        y = (signs * (full * keep)).sum(-1)
        out[d] = y if drop_zp else y + zp
    return out


# ---------------------------------------------------------------- value ladder

def decode_values(x: torch.Tensor, bits: int, group_size, extra: int, offsets) -> dict:
    """Per-token BC-UQ values with `extra` halving extension planes.
    x (B, T, C) -> {d: V_hat with bits + d planes per token group}."""
    signs, zp, alpha, _delta, _xmin, restore = bcuq_encode(x, bits, -1, group_size)
    if extra > 0:
        # Residual after the native planes, then continue the greedy BEA.
        xgrp, _ = _reshape_groups(x.float(), -1, group_size)
        r = xgrp - decode(signs, zp, alpha)
        a_ext = alpha[..., -1:] * torch.pow(
            2.0, -torch.arange(1, extra + 1, device=x.device).float())
        s_ext = greedy_encode(r, torch.zeros_like(r), a_ext)
        signs = torch.cat([signs, s_ext], -1)
        alpha = torch.cat([alpha, a_ext], -1)
    W = alpha.shape[-1]
    out = {}
    for d in sorted(set(offsets)):
        n = max(1, min(W, bits + d))
        out[d] = restore(decode(signs[..., :n], zp, alpha[..., :n]))
    return out


# ---------------------------------------------------------------- attention blocks

def heads_of(mod) -> int:
    """Attention heads of a block (OPT keeps them on the module, Llama in its config)."""
    return getattr(mod, "num_heads", None) or mod.config.num_attention_heads


def out_projection(mod) -> nn.Module:
    return mod.out_proj if hasattr(mod, "out_proj") else mod.o_proj


def check_block(name: str, mod, key_rope: str):
    """Raise unless project_qkv below reproduces this block's attention."""
    if not all(hasattr(mod, a) for a in ("q_proj", "k_proj", "v_proj", "head_dim")) \
            or not (hasattr(mod, "out_proj") or hasattr(mod, "o_proj")):
        raise ValueError(f"E1/E2 emulation supports OPT- and Llama-style attention only ({name})")
    rope = hasattr(sys.modules[type(mod).__module__], "apply_rotary_pos_emb")
    if rope and key_rope != "post":
        raise ValueError(f"E1/E2 on a RoPE model needs key_rope 'post' ({name})")
    if not rope and key_rope == "post":
        raise ValueError(f"key_rope 'post' needs a RoPE model ({name})")
    if mod.k_proj.out_features != heads_of(mod) * mod.head_dim:
        raise ValueError(f"E1/E2 emulation has no grouped K/V heads ({name})")


def project_qkv(mod, h: torch.Tensor, kwargs: dict):
    """q (B, H, T, D) float and scaled; k, v (B, T, H*D) as the KV cache holds
    them (Llama: k after RoPE, rotated in the model's dtype like the model does)."""
    B, T, _ = h.shape
    H, D = heads_of(mod), mod.head_dim
    q, k, v = mod.q_proj(h), mod.k_proj(h), mod.v_proj(h)
    q = q.view(B, T, H, D).transpose(1, 2)
    apply = getattr(sys.modules[type(mod).__module__], "apply_rotary_pos_emb", None)
    if apply is not None:
        cos, sin = kwargs["position_embeddings"]
        q, k = apply(q, k.view(B, T, H, D).transpose(1, 2), cos, sin)
        k = btc(k)
    return q.float() * getattr(mod, "scaling", D ** -0.5), k, v


# ---------------------------------------------------------------- attention hook

class ElasticAttention:
    """Installs the E1 attention emulation on every attention block (OPT, Llama)."""

    def __init__(self, model: nn.Module, cfg, key_quantizers: dict, key_ext: dict,
                 head_chunk: int = 8):
        self.model, self.cfg = model, cfg
        self.kq, self.ext = key_quantizers, key_ext
        self.head_chunk = head_chunk
        self.handles = []
        self._tiers = {}
        self.e3_counts = dict(pairs=0, dropped=0, k_planes=0, max_planes=0, full_planes=0)

    def _tier(self, T, device):
        key = (T, str(device))
        if key not in self._tiers:
            self._tiers = {key: tier_matrix(self.cfg, T, device)}
        return self._tiers[key]

    def hook_fn(self, name):
        cfg = self.cfg

        @torch.no_grad()
        def hook(mod, args, kwargs, output):
            h = kwargs.get("hidden_states", args[0] if args else None)
            B, T, _ = h.shape
            H, D = heads_of(mod), mod.head_dim
            if cfg.e3_tau is not None:
                return self._e3(mod, name, h, kwargs, output)
            d_tab = self._tier(T, h.device)
            offs = sorted(set(d_tab.unique().tolist()))
            extra = max(0, max(offs))
            q, k, v = project_qkv(mod, h, kwargs)
            kh = decode_keys(k, self.kq[name], self.ext[name], offs,
                             drop_zp=cfg.k_drop_zp)
            vh = decode_values(v, cfg.v_bits, cfg.v_group_size, extra, offs)
            kh = {d: x.view(B, T, H, D).transpose(1, 2) for d, x in kh.items()}
            vh = {d: x.float().view(B, T, H, D).transpose(1, 2) for d, x in vh.items()}
            causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=h.device))
            masks = {d: (d_tab == d) & causal for d in offs}
            out = torch.empty(B, H, T, D, device=h.device)
            for h0 in range(0, H, self.head_chunk):
                sl = slice(h0, h0 + self.head_chunk)
                s = torch.full((B, min(H, h0 + self.head_chunk) - h0, T, T), float("-inf"),
                               device=h.device)
                for d in offs:
                    s = torch.where(masks[d], q[:, sl] @ kh[d][:, sl].transpose(-1, -2), s)
                p = torch.softmax(s, dim=-1)
                o = 0
                for d in offs:
                    o = o + (p * masks[d]) @ vh[d][:, sl]
                out[:, sl] = o
            attn = out.transpose(1, 2).reshape(B, T, H * D).to(h.dtype)
            new = out_projection(mod)(attn)
            if isinstance(output, tuple):
                return (new,) + tuple(output[1:])
            return new
        return hook

    @torch.no_grad()
    def _e3(self, mod, name, h, kwargs, output):
        """E3 V-row skipping, on the native planes or on E1's plane tiers.

        Plane-major scoring: plane j adds q . (s_j alpha_j) for every pair whose
        tier still has plane j (per channel: j < bits_c + d). U for a pair is the
        |q|-weighted alpha of the planes its tier has left. A pair is tested only
        while it has planes left; dropped pairs leave the softmax and P.V."""
        cfg, kq = self.cfg, self.kq[name]
        B, T, _ = h.shape
        H, D = heads_of(mod), mod.head_dim
        dev = h.device
        q, k, v = project_qkv(mod, h, kwargs)
        d_tab = self._tier(T, dev) if cfg.e1 else torch.zeros(T, T, dtype=torch.long, device=dev)
        offs = sorted(set(d_tab.unique().tolist()))
        extra = max(0, max(offs))
        ext = self.ext.get(name) if cfg.e1 else None
        if ext is None or ext.shape[1] < extra:
            ext = torch.zeros(kq.channels, extra)
        full, bits = key_ladder(kq, ext[:, :extra] if extra else torch.zeros(kq.channels, 0))
        full, bits = full.to(dev), bits.to(dev)
        W = full.shape[1]
        zp = kq.zp.to(dev).float()
        signs = greedy_encode(k.float(), zp, full)          # (B, T, C, W)
        vh = decode_values(v, cfg.v_bits, cfg.v_group_size, extra, offs)
        vh = {d: x.float().view(B, T, H, D).transpose(1, 2) for d, x in vh.items()}
        causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=dev))
        masks = {d: (d_tab == d) & causal for d in offs}
        col = torch.arange(W, device=dev)
        # per tier: alpha with the planes that tier does not have zeroed out
        a_t = {d: full * (col[None] < (bits + d).clamp(1, W)[:, None]) for d in offs}
        p_t = {d: int((bits.max() + d).clamp(1, W).item()) for d in offs}   # planes of the tier
        pair_planes = torch.zeros(T, T, dtype=torch.long, device=dev)
        for d in offs:
            pair_planes[masks[d]] = p_t[d]
        n_planes = max(p_t.values())
        out = torch.empty(B, H, T, D, device=dev)
        hc = max(1, self.head_chunk // 2)
        cnt = self.e3_counts
        for h0 in range(0, H, hc):
            h1 = min(H, h0 + hc)
            nh = h1 - h0
            qh = q[:, h0:h1]                                             # (B, h, T, D)
            sg = signs[:, :, h0 * D:h1 * D].view(B, T, nh, D, W).permute(0, 2, 1, 3, 4)
            ah = {d: a[h0 * D:h1 * D].view(nh, D, W) for d, a in a_t.items()}
            mag = {d: torch.einsum("bhtd,hdp->bhtp", qh.abs(), a) for d, a in ah.items()}
            s = torch.zeros(B, nh, T, T, device=dev)
            alive = causal.expand(B, nh, T, T).clone()
            dropped_at = torch.zeros(B, nh, T, T, dtype=torch.long, device=dev)
            bound = torch.full((B, nh, T, T), float("inf"), device=dev)
            for j in range(n_planes):
                u = torch.zeros(B, nh, T, T, device=dev)
                for d in offs:
                    if j >= p_t[d]:
                        continue
                    kj = sg[..., j] * ah[d][None, :, None, :, j]          # (B, h, T, D)
                    s = s + (qh @ kj.transpose(-1, -2)) * masks[d]
                    u = u + mag[d][..., j + 1:].sum(-1, keepdim=True) * masks[d]
                testable = alive & (pair_planes > j + 1)
                if not testable.any():
                    continue
                lower = (s - u).masked_fill(~alive, float("-inf"))
                m = lower.amax(-1, keepdim=True)
                drop = testable & (s + u < m - cfg.e3_tau)
                dropped_at[drop] = j + 1
                bound = torch.where(drop, torch.exp(s + u - m), bound)
                alive = alive & ~drop
            dropped = dropped_at > 0
            if cfg.e3_mass_cap is not None:
                srt, idx = bound.sort(-1)
                ok_sorted = srt.cumsum(-1) <= cfg.e3_mass_cap
                ok = torch.zeros_like(ok_sorted).scatter(-1, idx, ok_sorted)
                dropped = dropped & ok
            keep = causal & ~dropped
            p = torch.softmax(s.masked_fill(~keep, float("-inf")), -1)
            o = 0
            for d in offs:
                o = o + (p * masks[d]) @ vh[d][:, h0:h1]
            out[:, h0:h1] = o
            planes = torch.where(dropped, dropped_at, pair_planes.expand_as(dropped_at))
            cnt["pairs"] += int(causal.sum().item()) * B * nh
            cnt["dropped"] += int(dropped.sum().item())
            cnt["k_planes"] += int((planes * causal).sum().item())
            cnt["full_planes"] += int((pair_planes * causal).sum().item()) * B * nh
        cnt["max_planes"] = max(cnt["max_planes"], n_planes)
        attn = out.transpose(1, 2).reshape(B, T, H * D).to(h.dtype)
        new = out_projection(mod)(attn)
        if isinstance(output, tuple):
            return (new,) + tuple(output[1:])
        return new

    def e3_summary(self) -> dict:
        c = self.e3_counts
        n = max(c["pairs"], 1)
        return dict(e3_v_rows_skipped=round(c["dropped"] / n, 4),
                    e3_avg_k_planes=round(c["k_planes"] / n, 4),
                    # planes the pairs' tiers hold (no skipping); the ratio is the
                    # key-plane read fraction used by the simulator (e3_k_read_frac)
                    e3_full_k_planes=round(c["full_planes"] / n, 4),
                    e3_max_k_planes=c["max_planes"])

    def __enter__(self):
        mods = dict(self.model.named_modules())
        for name in self.kq:
            attn = mods[name]
            check_block(name, attn, self.cfg.key_rope)
            self.handles.append(attn.register_forward_hook(self.hook_fn(name), with_kwargs=True))
        return self

    def close(self):
        for hd in self.handles:
            hd.remove()
        self.handles.clear()

    def __exit__(self, *exc):
        self.close()
        return False
