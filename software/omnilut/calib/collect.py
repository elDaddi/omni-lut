"""Offline calibration pass: collect Key samples and Query energy per layer.

Runs the FP model (no quantization) on `nsamples` random windows of
`seqlen` tokens from the calibration text (WikiText-2 train by default, as in
the paper), with forward hooks on each attention block's q_proj and k_proj:

  keys      a random subset of `tokens_per_sample` token rows per window is
            kept (float16 on CPU), giving N = nsamples * tokens_per_sample
            calibration tokens per channel without holding every key in RAM;
  q_energy  E[Q^2]_d = mean over *all* calibration tokens of q_d^2
            (paper Eq. 3), accumulated as a running sum.

Sampling options (the paper mentions "the proposed sampling method" in
Sec. VI-A but never defines it). keep_first=1 is the default: with it (and the
BCQ offset fixed at the midpoint) OPT-1.3B KV4-BCQ gives 14.73 vs the paper's
14.74; the old sampling (keep_first=0) gave 16.53.
  keep_first    always keep the first n positions of every window in the
                token subset, so the attention-sink position is represented
                in every window, not in ~1/8 of them;
  window_start  "random" (default): windows at random token offsets of the
                tokenized corpus; "doc": each window starts at a WikiText
                article heading and is tokenized on its own, so it begins with
                BOS + the article title, like a fresh prompt.

Keys and queries are taken at the projection outputs, i.e. what the A1 hook
quantizes (for OPT this is exactly what the KV cache holds; for Llama it is
before RoPE).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from omnilut.patch_attention import find_kv_projections


@dataclass
class CalibConfig:
    nsamples: int = 16
    seqlen: int = 2048
    tokens_per_sample: int = 256
    seed: int = 0
    data_file: str | None = None     # local wiki.train.raw instead of HF datasets
    keep_first: int = 1              # always keep positions [0, n) of each window (0 = old sampling)
    window_start: str = "random"     # "random" | "doc" (article starts)
    key_rope: str = "pre"            # "pre" (k_proj/q_proj outputs) | "post" (after RoPE)
    # E7 (extension study): also store, for every kept key row, the
    # attention-weighted query energy w[t, c] = sum_q p[q, t] (s q_c)^2 of the
    # FP model (p = causal softmax of the block, s = 1/sqrt(head_dim)).
    attn_weights: bool = False

    def tag(self) -> str:
        """Suffix for cache file names; empty for the default sampling."""
        s = ""
        if self.keep_first:
            s += f"_kf{self.keep_first}"      # default 1, so default caches end in _kf1
        if self.window_start != "random":
            s += f"_{self.window_start}"
        if self.key_rope == "post":
            s += "_postrope"
        if self.attn_weights:
            s += "_aw"
        return s


@dataclass
class CalibStats:
    keys: dict = field(default_factory=dict)       # layer name -> (N, C) float16
    q_energy: dict = field(default_factory=dict)   # layer name -> (C,) float32
    n_tokens: int = 0
    config: dict = field(default_factory=dict)
    key_weights: dict = field(default_factory=dict)  # E7: layer name -> (N, C) float32

    def save(self, path):
        torch.save(dict(keys=self.keys, q_energy=self.q_energy,
                        n_tokens=self.n_tokens, config=self.config,
                        key_weights=self.key_weights), path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, map_location="cpu")
        return cls(d["keys"], d["q_energy"], d["n_tokens"], d.get("config", {}),
                   d.get("key_weights", {}))


def load_wikitext2_train(data_file: str | None = None) -> str:
    if data_file:
        with open(data_file, encoding="utf-8") as f:
            return f.read()
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    return "\n\n".join(ds["text"])


def sample_windows(ids: torch.Tensor, nsamples: int, seqlen: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    n = ids.shape[1]
    if n <= seqlen:
        raise ValueError("calibration corpus shorter than one window")
    starts = torch.randint(0, n - seqlen, (nsamples,), generator=g)
    return [ids[:, s:s + seqlen] for s in starts.tolist()]


_HEADING = re.compile(r"\n = [^=\n][^\n]* = \n")


def doc_windows(text: str, tokenizer, nsamples: int, seqlen: int, seed: int):
    """nsamples windows that each start at a top-level WikiText article
    heading (" = Title = "), tokenized on their own (so with BOS when the
    tokenizer adds one), cut to seqlen tokens. Articles are drawn without
    replacement; a short article simply runs on into the next one."""
    starts = [m.start() + 1 for m in _HEADING.finditer(text)]
    if not starts:
        raise ValueError("no article headings found in the calibration text")
    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(starts), generator=g).tolist()
    out = []
    for i in order:
        chunk = text[starts[i]:starts[i] + seqlen * 12]
        ids = tokenizer(chunk, return_tensors="pt").input_ids[:, :seqlen]
        if ids.shape[1] == seqlen:
            out.append(ids)
        if len(out) == nsamples:
            return out
    raise ValueError(f"only {len(out)} article windows of {seqlen} tokens available")


def keep_rows(T: int, tokens_per_sample: int, keep_first: int, g: torch.Generator):
    """Sorted token positions to keep from one window of length T, or None
    for all. Positions [0, keep_first) are always kept; the rest of the
    budget is drawn at random from the other positions."""
    if not tokens_per_sample or tokens_per_sample >= T:
        return None
    kf = min(keep_first, tokens_per_sample)
    rest = torch.randperm(T - kf, generator=g)[:tokens_per_sample - kf] + kf
    return torch.cat([torch.arange(kf), rest]).sort().values


@torch.no_grad()
def collect_calibration(model: nn.Module, tokenizer, cfg: CalibConfig,
                        device=None, ids: torch.Tensor | None = None) -> CalibStats:
    """Run the calibration pass. `ids` (1, N) overrides loading the text."""
    device = device or next(model.parameters()).device
    if cfg.window_start == "doc":
        windows = doc_windows(load_wikitext2_train(cfg.data_file), tokenizer,
                              cfg.nsamples, cfg.seqlen, cfg.seed)
    elif cfg.window_start == "random":
        if ids is None:
            ids = tokenizer(load_wikitext2_train(cfg.data_file), return_tensors="pt").input_ids
        windows = sample_windows(ids, cfg.nsamples, cfg.seqlen, cfg.seed)
    else:
        raise ValueError(f"unknown window_start {cfg.window_start!r}")
    g = torch.Generator().manual_seed(cfg.seed + 1)

    stats = CalibStats(config=dict(vars(cfg)))
    key_chunks: dict[str, list] = {}
    q_sum: dict[str, torch.Tensor] = {}
    handles = []
    state = {"keep": None}

    def k_hook(name):
        def h(_m, _i, out):
            if cfg.attn_weights:
                state["k"] = out
            rows = out.reshape(-1, out.shape[-1])
            if state["keep"] is not None:
                rows = rows[state["keep"]]
            key_chunks.setdefault(name, []).append(rows.detach().to("cpu", torch.float16))
        return h

    def q_hook(name):
        def h(_m, _i, out):
            if cfg.attn_weights:
                state["q"] = out
            s = out.float().pow(2).reshape(-1, out.shape[-1]).sum(0).cpu()
            q_sum[name] = q_sum.get(name, 0) + s
        return h

    w_chunks: dict[str, list] = {}

    def attn_hook(name):
        def h(mod, _i, _o):
            w = attention_key_weights(state.pop("q"), state.pop("k"), mod)
            rows = w.reshape(-1, w.shape[-1])
            if state["keep"] is not None:
                rows = rows[state["keep"].to(rows.device)]
            w_chunks.setdefault(name, []).append(rows.cpu())
        return h

    if cfg.attn_weights and cfg.key_rope == "post":
        raise ValueError("attn_weights is implemented for pre-RoPE (OPT) keys only")
    tap = None
    if cfg.key_rope == "post":
        from omnilut.rope_tap import btc, rope_tap

        def tap_fn(name, q, k):
            k_hook(name)(None, None, btc(k))
            H = k.shape[1]
            B, Hq, T, D = q.shape
            q2 = q.float().pow(2).reshape(B, H, Hq // H, T, D).mean(2)   # GQA: mean over the group
            q_hook(name)(None, None, btc(q2).sqrt())
            return q, k
        tap = rope_tap(model, [n for n, _k, _v in find_kv_projections(model)], tap_fn)
        tap.__enter__()
    else:
        for name, k, _v in find_kv_projections(model):
            attn = dict(model.named_modules())[name]
            handles.append(k.register_forward_hook(k_hook(name)))
            q = getattr(attn, "q_proj", None)
            if isinstance(q, nn.Linear):
                handles.append(q.register_forward_hook(q_hook(name)))
            if cfg.attn_weights:
                handles.append(attn.register_forward_hook(attn_hook(name)))
    try:
        t0 = time.time()
        for i, w in enumerate(windows):
            T = w.shape[1]
            if cfg.keep_first:
                state["keep"] = keep_rows(T, cfg.tokens_per_sample, cfg.keep_first, g)
            elif cfg.tokens_per_sample and cfg.tokens_per_sample < T:
                # default path kept as before so existing calibration caches stay valid
                state["keep"] = torch.randperm(T, generator=g)[:cfg.tokens_per_sample].sort().values
            else:
                state["keep"] = None
            # the blocks only: calibration needs no logits, and those of a 32K window are huge
            getattr(model, "base_model", model)(w.to(device), use_cache=False)
            stats.n_tokens += T
            print(f"  calib window {i+1}/{len(windows)} ({time.time()-t0:.0f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()
        if tap is not None:
            tap.__exit__(None, None, None)
    for name, chunks in key_chunks.items():
        stats.keys[name] = torch.cat(chunks, 0)
        if name in q_sum:
            stats.q_energy[name] = q_sum[name] / stats.n_tokens
        if name in w_chunks:
            stats.key_weights[name] = torch.cat(w_chunks[name], 0)
    return stats


@torch.no_grad()
def attention_key_weights(q: torch.Tensor, k: torch.Tensor, mod, head_chunk: int = 8):
    """E7 weights for one block. q, k: (B, T, C) projection outputs (OPT).

    Returns w (B, T, C) float32 with w[t, c] = sum_{q >= t} p[q, t] (s q_c)^2,
    p the causal softmax of head(c), s = 1/sqrt(head_dim) (OPT's scaling)."""
    B, T, C = q.shape
    H = getattr(mod, "num_heads", None) or mod.config.num_attention_heads
    D = C // H
    s = getattr(mod, "scaling", D ** -0.5)
    qh = (q.float() * s).view(B, T, H, D).transpose(1, 2)
    kh = k.float().view(B, T, H, D).transpose(1, 2)
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))
    out = torch.empty(B, H, T, D, device=q.device)
    for h0 in range(0, H, head_chunk):
        sl = slice(h0, h0 + head_chunk)
        sc = (qh[:, sl] @ kh[:, sl].transpose(-1, -2)).masked_fill(~causal, float("-inf"))
        p = torch.softmax(sc, -1)                              # (B, h, Tq, Tk)
        out[:, sl] = p.transpose(-1, -2) @ qh[:, sl].pow(2)    # (B, h, Tk, D)
    return out.transpose(1, 2).reshape(B, T, C)
