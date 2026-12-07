"""Offline calibration pass: collect Key samples and Query energy per layer.

Runs the FP model (no quantization) on `nsamples` random windows of
`seqlen` tokens from the calibration text (WikiText-2 train by default, as in
the paper), with forward hooks on each attention block's q_proj and k_proj:

  keys      a random subset of `tokens_per_sample` token rows per window is
            kept (float16 on CPU), giving N = nsamples * tokens_per_sample
            calibration tokens per channel without holding every key in RAM;
  q_energy  E[Q^2]_d = mean over *all* calibration tokens of q_d^2
            (paper Eq. 3), accumulated as a running sum.

Keys and queries are taken at the projection outputs, i.e. what the A1 hook
quantizes (for OPT this is exactly what the KV cache holds; for Llama it is
before RoPE).
"""
from __future__ import annotations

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


@dataclass
class CalibStats:
    keys: dict = field(default_factory=dict)       # layer name -> (N, C) float16
    q_energy: dict = field(default_factory=dict)   # layer name -> (C,) float32
    n_tokens: int = 0
    config: dict = field(default_factory=dict)

    def save(self, path):
        torch.save(dict(keys=self.keys, q_energy=self.q_energy,
                        n_tokens=self.n_tokens, config=self.config), path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, map_location="cpu")
        return cls(d["keys"], d["q_energy"], d["n_tokens"], d.get("config", {}))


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


@torch.no_grad()
def collect_calibration(model: nn.Module, tokenizer, cfg: CalibConfig,
                        device=None, ids: torch.Tensor | None = None) -> CalibStats:
    """Run the calibration pass. `ids` (1, N) overrides loading the text."""
    device = device or next(model.parameters()).device
    if ids is None:
        ids = tokenizer(load_wikitext2_train(cfg.data_file), return_tensors="pt").input_ids
    windows = sample_windows(ids, cfg.nsamples, cfg.seqlen, cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed + 1)

    stats = CalibStats(config=dict(vars(cfg)))
    key_chunks: dict[str, list] = {}
    q_sum: dict[str, torch.Tensor] = {}
    handles = []
    state = {"keep": None}

    def k_hook(name):
        def h(_m, _i, out):
            rows = out.reshape(-1, out.shape[-1])
            if state["keep"] is not None:
                rows = rows[state["keep"]]
            key_chunks.setdefault(name, []).append(rows.detach().to("cpu", torch.float16))
        return h

    def q_hook(name):
        def h(_m, _i, out):
            s = out.float().pow(2).reshape(-1, out.shape[-1]).sum(0).cpu()
            q_sum[name] = q_sum.get(name, 0) + s
        return h

    for name, k, _v in find_kv_projections(model):
        attn = dict(model.named_modules())[name]
        handles.append(k.register_forward_hook(k_hook(name)))
        q = getattr(attn, "q_proj", None)
        if isinstance(q, nn.Linear):
            handles.append(q.register_forward_hook(q_hook(name)))
    try:
        t0 = time.time()
        for i, w in enumerate(windows):
            T = w.shape[1]
            if cfg.tokens_per_sample and cfg.tokens_per_sample < T:
                state["keep"] = torch.randperm(T, generator=g)[:cfg.tokens_per_sample].sort().values
            else:
                state["keep"] = None
            model(w.to(device), use_cache=False)
            stats.n_tokens += T
            print(f"  calib window {i+1}/{len(windows)} ({time.time()-t0:.0f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()
    for name, chunks in key_chunks.items():
        stats.keys[name] = torch.cat(chunks, 0)
        if name in q_sum:
            stats.q_energy[name] = q_sum[name] / stats.n_tokens
    return stats
