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

With e1_prompt_tokens = N the first N queries are the prefill of a prompt, which the
hardware runs with one plane count for all tokens (e1_prefill_planes, no tiers, no
E2); a count below b reads the first planes of the stored code.

This is exact for OPT and for the Llama family (Llama, Mistral, Qwen3; grouped
K/V heads are read by every query head of their group), batch 1 without padding,
as in the perplexity script. It is what a decode loop over a cache with these
tiers would compute for each query position. Queries are processed in blocks of
rows and every tier only over the columns it covers, so 32K contexts fit. RoPE models need key_rope "post": the cache holds rotated keys, so the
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


QUERY_BLOCK = 2048      # queries per block


def causal_rows(a: int, b: int, device=None) -> torch.Tensor:
    """(b-a, b) bool: the keys 0..b-1 that the queries a..b-1 can see."""
    return torch.ones(b - a, b, dtype=torch.bool, device=device).tril(a)


def tier_matrix(cfg, T: int, device=None, rows=None) -> torch.Tensor:
    """(T, T) long: plane offset d for query t (row) and key s (column).
    Entries above the diagonal are unused (causal mask).
    rows = (a, b): only the queries a..b-1 and the keys they can see, (b-a, b)."""
    old = cfg.e1_old_planes if cfg.e1_old_planes is not None else cfg.k_bits
    a, b = rows or (0, T)
    age = torch.arange(a, b, device=device)[:, None] - torch.arange(b, device=device)[None, :]
    d = torch.full(age.shape, old - cfg.k_bits, dtype=torch.long, device=device)
    # Largest window first, so the smallest window containing the age wins.
    for w, p in sorted(cfg.e1_recent or [], key=lambda x: -x[0]):
        d = torch.where(age < w, torch.full_like(d, p - cfg.k_bits), d)
    if cfg.e1_sink_tokens:
        d[:, :cfg.e1_sink_tokens] = cfg.e1_sink_planes - cfg.k_bits
    if a < cfg.e1_prompt_tokens:                 # prefill queries: the same planes of every token
        pre = cfg.k_bits if cfg.e1_prefill_planes is None else cfg.e1_prefill_planes
        d[:cfg.e1_prompt_tokens - a] = pre - cfg.k_bits
    return d


def planes_per_token(cfg, L: int) -> torch.Tensor:
    """Planes of each of the L cached tokens seen by the query at position L-1."""
    return tier_matrix(cfg, L, rows=(L - 1, L))[0] + cfg.k_bits


def avg_planes(cfg, L: int) -> dict:
    """Average planes per cached token (base k_bits, before AS-Bit) at context
    L ("at_L") and averaged over the query positions 1..L of one chunk
    ("chunk_mean", the average a perplexity chunk actually reads)."""
    per_q = []
    for a in range(0, L, QUERY_BLOCK):
        b = min(L, a + QUERY_BLOCK)
        d = tier_matrix(cfg, L, rows=(a, b)).float() + cfg.k_bits
        causal = causal_rows(a, b)
        per_q.append((d * causal).sum(1) / causal.sum(1))
    per_q = torch.cat(per_q)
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

def encode_values(x: torch.Tensor, bits: int, group_size, extra: int):
    """Per-token BC-UQ values with `extra` halving extension planes, x (B, T, C):
    signs (B, T, groups, size, W), zp, alpha (B, T, groups, 1, W), restore."""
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
    return signs, zp, alpha, restore


def decode_values(x: torch.Tensor, bits: int, group_size, extra: int, offsets) -> dict:
    """x (B, T, C) -> {d: V_hat with bits + d planes per token group}."""
    signs, zp, alpha, restore = encode_values(x, bits, group_size, extra)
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


def kv_heads_of(mod) -> int:
    """K/V heads of a block (fewer than heads_of with grouped heads)."""
    return mod.k_proj.out_features // mod.head_dim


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
    if heads_of(mod) % kv_heads_of(mod):
        raise ValueError(f"query heads are not a multiple of the K/V heads ({name})")


def check_window(name: str, mod, T: int):
    """The emulation is fully causal: refuse a context a sliding window would cut."""
    # Llama's config has no sliding_window; Qwen3 sets it per block, None when unused.
    w = mod.sliding_window if hasattr(mod, "sliding_window") \
        else getattr(getattr(mod, "config", None), "sliding_window", None)
    if w is not None and T > w:
        raise ValueError(f"E1/E2 emulation has no sliding-window attention: {T} tokens, "
                         f"window {w} ({name})")


def project_qkv(mod, h: torch.Tensor, kwargs: dict):
    """q (B, H, T, D) float and scaled; k, v (B, T, KH*D) as the KV cache holds
    them, KH the K/V heads (Llama: k after RoPE, rotated in the model's dtype like
    the model does; Qwen3: q and k after their norms)."""
    B, T, _ = h.shape
    H, D = heads_of(mod), mod.head_dim
    q, k, v = mod.q_proj(h), mod.k_proj(h), mod.v_proj(h)
    if hasattr(mod, "q_norm"):
        q = mod.q_norm(q.view(B, T, H, D)).reshape(B, T, H * D)
        k = mod.k_norm(k.view(B, T, -1, D)).reshape(B, T, -1)
    q = q.view(B, T, H, D).transpose(1, 2)
    apply = getattr(sys.modules[type(mod).__module__], "apply_rotary_pos_emb", None)
    if apply is not None:
        cos, sin = kwargs["position_embeddings"]
        q, k = apply(q, k.view(B, T, -1, D).transpose(1, 2), cos, sin)
        k = btc(k)
    return q.float() * getattr(mod, "scaling", D ** -0.5), k, v


# ---------------------------------------------------------------- attention hook

class ElasticAttention:
    """Installs the E1 attention emulation on every attention block (OPT, Llama family)."""

    def __init__(self, model: nn.Module, cfg, key_quantizers: dict, key_ext: dict,
                 head_chunk: int = 8, query_block: int = QUERY_BLOCK):
        self.model, self.cfg = model, cfg
        self.kq, self.ext = key_quantizers, key_ext
        self.head_chunk, self.query_block = head_chunk, query_block
        self.handles = []
        self._blocks = {}
        self.e3_counts = dict(pairs=0, dropped=0, k_planes=0, max_planes=0, full_planes=0,
                              queries=0, mass_sum=0.0, mass_max=0.0)
        self.lut = self.linears = None
        if cfg.e4_lut is not None:
            from omnilut.lut.batched import LutLinears, LutMath
            self.lut = LutMath(cfg.e4_lut, cfg.e4_bits)
            self.linears = LutLinears(model, self.lut)

    def _query_blocks(self, T, device):
        """[(a, b, causal, tiers)] for the query rows a..b-1 against the keys 0..b-1;
        tiers = [(d, mask, lo, hi)]: the pairs with plane offset d and the column
        range they lie in, mask cut to that range."""
        key = (T, str(device))
        if key not in self._blocks:
            blocks = []
            n = min(T, self.cfg.e1_prompt_tokens)     # no block mixes prefill and decode queries
            edges = sorted({*range(0, T, self.query_block), n, T})
            for a, b in zip(edges, edges[1:]):
                causal = causal_rows(a, b, device)
                tab = tier_matrix(self.cfg, T, device, (a, b)) if self.cfg.e1 \
                    else torch.zeros(b - a, b, dtype=torch.long, device=device)
                tiers = []
                for d in sorted(set(tab.unique().tolist())):
                    m = (tab == d) & causal
                    cols = m.any(0).nonzero()
                    if len(cols):
                        lo, hi = int(cols[0]), int(cols[-1]) + 1
                        tiers.append((d, m[:, lo:hi].clone(), lo, hi))
                blocks.append((a, b, causal, tiers))
            self._blocks = {key: blocks}
        return self._blocks[key]

    def hook_fn(self, name):
        cfg = self.cfg

        @torch.no_grad()
        def hook(mod, args, kwargs, output):
            if self.linears is not None:
                self.linears.bypass = False
            h = kwargs.get("hidden_states", args[0] if args else None)
            B, T, _ = h.shape
            check_window(name, mod, T)
            H, D, KH = heads_of(mod), mod.head_dim, kv_heads_of(mod)
            q, k, v = project_qkv(mod, h, kwargs)
            blocks = self._query_blocks(T, h.device)
            offs = sorted({d for bl in blocks for d, *_ in bl[3]})
            extra = max(0, max(offs))
            if self.lut is not None:
                vh = self._value_planes(v, extra, KH, D)
            else:
                vh = decode_values(v, cfg.v_bits, cfg.v_group_size, extra, offs)
                vh = {d: x.float().view(B, T, KH, D).transpose(1, 2) for d, x in vh.items()}
            out = torch.empty(B, H, T, D, device=h.device)
            plain = blocks
            if cfg.e3_tau is not None or self.lut is not None:      # E2 only in decode
                plain = [bl for bl in blocks if bl[1] <= cfg.e1_prompt_tokens]
                self._e3(name, q, k, vh, [bl for bl in blocks if bl[1] > cfg.e1_prompt_tokens],
                         offs, extra, KH, out)
            if plain:
                kh = decode_keys(k, self.kq[name], self.ext[name], offs,
                                 drop_zp=cfg.k_drop_zp)
                kh = {d: x.view(B, T, KH, D).transpose(1, 2) for d, x in kh.items()}
                for h0 in range(0, H, self.head_chunk):
                    h1 = min(H, h0 + self.head_chunk)
                    kv = torch.arange(h0, h1, device=h.device) // (H // KH)  # K/V head of each query head
                    for a, b, _causal, tiers in plain:
                        s = torch.full((B, h1 - h0, b - a, b), float("-inf"), device=h.device)
                        for d, m, lo, hi in tiers:
                            s[..., lo:hi] = torch.where(
                                m, q[:, h0:h1, a:b] @ kh[d][:, kv, lo:hi].transpose(-1, -2),
                                s[..., lo:hi])
                        p = torch.softmax(s, dim=-1)
                        out[:, h0:h1, a:b] = sum((p[..., lo:hi] * m) @ vh[d][:, kv, lo:hi]
                                                 for d, m, lo, hi in tiers)
            attn = out.transpose(1, 2).reshape(B, T, H * D).to(h.dtype)
            new = out_projection(mod)(attn)
            if isinstance(output, tuple):
                return (new,) + tuple(output[1:])
            return new
        return hook

    def _value_planes(self, v, extra, KH, D):
        """Values as the LUT datapath reads them: signs (B, KH, T, D, W), zp (B, KH, T),
        alpha (B, KH, T, W) and the running table bound per query (B, KH, T)."""
        from omnilut.lut.batched import running_group_bound
        if self.cfg.v_group_size != D:
            raise ValueError(f"e4_lut needs one value scale set per head (v_group_size {D})")
        signs, zp, alpha, _ = encode_values(v, self.cfg.v_bits, D, extra)
        signs, alpha = signs.transpose(1, 2), alpha[..., 0, :].transpose(1, 2)
        zp = zp[..., 0].transpose(1, 2)
        return signs, zp, alpha, running_group_bound(alpha, zp)

    def _lut_pv(self, p, pair_planes, values, kv, a, b):
        """P.V through the lookup tables. p (B, h, Tq, Tk); a pair reads the value
        planes its tier has, so plane i sees p with the other pairs set to zero."""
        signs, zp, alpha, bound = values
        lsb = self.lut.grid(p.amax(-1), bound[:, kv, a:b])
        acc = 0
        for i in range(int(pair_planes.max())):
            acc = acc + self.lut.plane(p * (pair_planes > i), alpha[:, kv, :b, i], signs[:, kv, :b, :, i],
                                       lsb, zp[:, kv, :b] if i == 0 else None)
        return self.lut.finish(acc, lsb)

    def _e3(self, name, q, k, vh, blocks, offs, extra, KH, out):
        """E3 V-row skipping, on the native planes or on E1's plane tiers. Fills out.

        Plane-major scoring: plane j adds q . (s_j alpha_j) for every pair whose
        tier still has plane j (per channel: j < bits_c + d). U for a pair is the
        |q|-weighted alpha of the planes its tier has left. A pair is tested only
        while it has planes left; dropped pairs leave the softmax and P.V.
        e3_rule "final": no bound; all planes are scored, then a pair is dropped
        when its score is more than tau below the query's best score.
        e3_tau None (e4_lut only): all planes are scored and nothing is dropped.
        With e4_lut the scores and P.V go through the lookup-table arithmetic;
        partial scores are read out of the accumulators after each plane."""
        cfg, kq = self.cfg, self.kq[name]
        B, H, T, D = q.shape
        dev = q.device
        ext = self.ext.get(name) if cfg.e1 else None
        if ext is None or ext.shape[1] < extra:
            ext = torch.zeros(kq.channels, extra)
        full, bits = key_ladder(kq, ext[:, :extra] if extra else torch.zeros(kq.channels, 0))
        full, bits = full.to(dev), bits.to(dev)
        W = full.shape[1]
        zp = kq.zp.to(dev).float()
        signs = greedy_encode(k.float(), zp, full).view(B, T, KH, D, W)
        col = torch.arange(W, device=dev)
        # per tier: alpha with the planes that tier does not have zeroed out
        a_t = {d: (full * (col[None] < (bits + d).clamp(1, W)[:, None])).view(KH, D, W) for d in offs}
        p_t = {d: int((bits.max() + d).clamp(1, W).item()) for d in offs}   # planes of the tier
        n_planes = max(p_t.values())
        final = cfg.e3_rule == "final" or cfg.e3_tau is None
        lut = self.lut
        if lut is not None:
            from omnilut.lut.batched import group_bound
            order = torch.sort(-bits.view(KH, D), dim=-1, stable=True).indices   # AS-Bit packing
            zph = zp.view(KH, D)
            k_bound = torch.stack([group_bound(full.view(KH, D, W)[i], zph[i], order[i]) for i in range(KH)])
        hc = max(1, self.head_chunk // 2)
        cnt = self.e3_counts
        for a, b, causal, tiers in blocks:
            pair_planes = torch.zeros(b - a, b, dtype=torch.int8, device=dev)
            v_planes = torch.zeros_like(pair_planes)
            for d, m, lo, hi in tiers:
                pair_planes[:, lo:hi][m] = p_t[d]
                v_planes[:, lo:hi][m] = max(1, min(cfg.v_bits + extra, cfg.v_bits + d))
            for h0 in range(0, H, hc):
                h1 = min(H, h0 + hc)
                kv = torch.arange(h0, h1, device=dev) // (H // KH)           # K/V head of each query head
                shape = (B, h1 - h0, b - a, b)
                qh = q[:, h0:h1, a:b]                                        # (B, h, Tq, D)
                sg = signs[:, :b, kv].permute(0, 2, 1, 3, 4)                 # (B, h, Tk, D, W)
                ah = {d: x[kv] for d, x in a_t.items()}                      # (h, D, W)
                mag = {} if final else {d: torch.einsum("bhtd,hdp->bhtp", qh.abs(), x) for d, x in ah.items()}
                s = torch.zeros(shape, device=dev)
                if lut is not None:
                    lsb = lut.grid(qh.abs().amax(-1), k_bound[kv][None, :, None])
                    acc = {d: 0 for d in offs}

                    def add_plane(d, lo, hi, j):
                        acc[d] = acc[d] + torch.stack([lut.plane(
                            qh[:, i], ah[d][i, :, j], sg[:, i, lo:hi, :, j].transpose(-1, -2),
                            None if lsb is None else lsb[:, i], zph[kv[i]] if j == 0 else None, order[kv[i]])
                            for i in range(h1 - h0)], 1)
                alive = causal.expand(shape).clone()
                dropped_at = torch.zeros(shape, dtype=torch.int8, device=dev)
                bound = None if cfg.e3_mass_cap is None else torch.full(shape, float("inf"), device=dev)
                if final:
                    for d, m, lo, hi in tiers:                               # every plane of the tier
                        if lut is not None:
                            for j in range(p_t[d]):
                                add_plane(d, lo, hi, j)
                            s[..., lo:hi] += lut.finish(acc.pop(d), lsb) * m
                            continue
                        kd = torch.einsum("bhtdp,hdp->bhtd", sg[:, :, lo:hi], ah[d])
                        s[..., lo:hi] += (qh @ kd.transpose(-1, -2)) * m
                    best = s.masked_fill(~causal, float("-inf")).amax(-1, keepdim=True)
                    if cfg.e3_tau is not None:
                        dropped_at[causal & (s < best - cfg.e3_tau)] = n_planes  # only marks the pair as dropped
                for j in range(0 if final else n_planes):
                    u = torch.zeros(shape, device=dev)
                    for d, m, lo, hi in tiers:
                        if j >= p_t[d]:
                            continue
                        if lut is not None:
                            add_plane(d, lo, hi, j)
                            s[..., lo:hi] = torch.where(m, lut.finish(acc[d], lsb), s[..., lo:hi])
                        else:
                            kj = sg[:, :, lo:hi, :, j] * ah[d][None, :, None, :, j]    # (B, h, Tk, D)
                            s[..., lo:hi] += (qh @ kj.transpose(-1, -2)) * m
                        u[..., lo:hi] += mag[d][..., j + 1:].sum(-1, keepdim=True) * m
                    testable = alive & (pair_planes > j + 1)
                    if not testable.any():
                        continue
                    m_low = (s - u).masked_fill(~alive, float("-inf")).amax(-1, keepdim=True)
                    drop = testable & (s + u < m_low - cfg.e3_tau)
                    dropped_at[drop] = j + 1
                    if bound is not None:
                        bound = torch.where(drop, torch.exp(s + u - m_low), bound)
                    alive = alive & ~drop
                dropped = dropped_at > 0
                if bound is not None:
                    srt, idx = bound.sort(-1)
                    ok_sorted = srt.cumsum(-1) <= cfg.e3_mass_cap
                    ok = torch.zeros_like(ok_sorted).scatter(-1, idx, ok_sorted)
                    dropped = dropped & ok
                p = torch.softmax(s.masked_fill(~(causal & ~dropped), float("-inf")), -1)
                if lut is not None:
                    out[:, h0:h1, a:b] = self._lut_pv(p, v_planes, vh, kv, a, b)
                else:
                    out[:, h0:h1, a:b] = sum((p[..., lo:hi] * m) @ vh[d][:, kv, lo:hi]
                                             for d, m, lo, hi in tiers)
                if cfg.e3_tau is None:
                    continue                                                 # nothing dropped, nothing to count
                planes = pair_planes.expand_as(dropped_at)
                if not final:
                    planes = torch.where(dropped, dropped_at, planes)
                # attention share the dropped pairs would have had, per query
                mass = (torch.softmax(s.masked_fill(~causal, float("-inf")), -1) * dropped).sum(-1)
                cnt["queries"] += mass.numel()
                cnt["mass_sum"] += mass.sum().item()
                cnt["mass_max"] = max(cnt["mass_max"], mass.max().item())
                n = B * (h1 - h0)
                cnt["pairs"] += int(causal.sum().item()) * n
                cnt["dropped"] += int(dropped.sum().item())
                cnt["k_planes"] += int(planes.sum().item())
                cnt["full_planes"] += int(pair_planes.sum().item()) * n
        cnt["max_planes"] = max(cnt["max_planes"], n_planes)

    def e3_summary(self) -> dict:
        c = self.e3_counts
        n = max(c["pairs"], 1)
        return dict(e3_v_rows_skipped=round(c["dropped"] / n, 4),
                    e3_avg_k_planes=round(c["k_planes"] / n, 4),
                    # planes the pairs' tiers hold (no skipping); the ratio is the
                    # key-plane read fraction used by the simulator (e3_k_read_frac)
                    e3_full_k_planes=round(c["full_planes"] / n, 4),
                    e3_max_k_planes=c["max_planes"],
                    # dropped attention share per query (mean, worst query)
                    e3_dropped_mass_mean=round(c["mass_sum"] / max(c["queries"], 1), 6),
                    e3_dropped_mass_max=round(c["mass_max"], 4))

    def e4_summary(self) -> dict:
        if self.lut is None:
            return {}
        return dict(self.lut.summary(), lut_weight_layers=len(self.linears.mods))

    def __enter__(self):
        if self.linears is not None:
            self.linears.__enter__()

            def bypass(_m, _a):         # the block's own output is replaced: skip its lookups
                self.linears.bypass = True
        mods = dict(self.model.named_modules())
        for name in self.kq:
            attn = mods[name]
            check_block(name, attn, self.cfg.key_rope)
            if self.linears is not None:
                self.handles.append(attn.register_forward_pre_hook(bypass))
            self.handles.append(attn.register_forward_hook(self.hook_fn(name), with_kwargs=True))
        return self

    def close(self):
        for hd in self.handles:
            hd.remove()
        self.handles.clear()
        if self.linears is not None:
            self.linears.close()

    def __exit__(self, *exc):
        self.close()
        return False
