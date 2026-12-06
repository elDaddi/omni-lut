"""Hooks that intercept K and V right where they would enter the KV cache.

For OPT, K and V are the outputs of each attention block's k_proj and
v_proj linear layers, shape (batch, tokens, hidden). A forward hook on those
layers replaces the output with a (fake-)quantized copy, so attention reads
the quantized K/V exactly as it would from a quantized cache.

Granularity (KIVI-style, the naive A1 baseline):
  keys   -> per channel: min/max over the token axis, one scale per channel
            (per token-group if k_group_size is set)
  values -> per token:   min/max over the channel axis, one scale per token
            (per channel-group, e.g. per head, if v_group_size is set)

Note: per-channel key stats over the whole 2048-token sequence use future
tokens, which a real streaming cache cannot. It is the usual simplification
for prefill-only perplexity, and k_group_size bounds it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

from omnilut.quant.uniform import fake_quant_asym


@dataclass
class KVQuantConfig:
    mode: str = "none"            # "none" | "identity" | "uniform"
    k_bits: int = 16
    v_bits: int = 16
    k_group_size: int | None = None   # tokens per group for per-channel keys
    v_group_size: int | None = None   # channels per group for per-token values

    def label(self) -> str:
        if self.mode in ("none", "identity"):
            return self.mode
        return f"K{self.k_bits}V{self.v_bits}"


def _key_quantizer(cfg: KVQuantConfig) -> Callable[[torch.Tensor], torch.Tensor]:
    # x: (B, T, C). Per channel = stats over tokens = dim 1.
    return lambda x: fake_quant_asym(x, cfg.k_bits, dim=1, group_size=cfg.k_group_size)


def _value_quantizer(cfg: KVQuantConfig) -> Callable[[torch.Tensor], torch.Tensor]:
    # x: (B, T, C). Per token = stats over channels = dim -1.
    return lambda x: fake_quant_asym(x, cfg.v_bits, dim=-1, group_size=cfg.v_group_size)


def find_kv_projections(model: nn.Module):
    """Yield (name, k_proj, v_proj) for every attention block.

    Works for OPT and the Llama family, which both name the layers
    k_proj and v_proj inside each self-attention module.
    """
    for name, mod in model.named_modules():
        k = getattr(mod, "k_proj", None)
        v = getattr(mod, "v_proj", None)
        if isinstance(k, nn.Linear) and isinstance(v, nn.Linear):
            yield name, k, v


class KVHook:
    """Context manager that installs K/V forward hooks on a model."""

    def __init__(self, model: nn.Module, cfg: KVQuantConfig):
        self.model = model
        self.cfg = cfg
        self.handles = []
        self.n_blocks = 0

    def _wrap(self, fn):
        def hook(_module, _inputs, output):
            return fn(output)
        return hook

    def __enter__(self):
        if self.cfg.mode == "none":
            return self
        if self.cfg.mode == "identity":
            kq = vq = (lambda x: x)
        elif self.cfg.mode == "uniform":
            kq, vq = _key_quantizer(self.cfg), _value_quantizer(self.cfg)
        else:
            raise ValueError(f"unknown mode {self.cfg.mode!r}")
        for _, k, v in find_kv_projections(self.model):
            self.handles.append(k.register_forward_hook(self._wrap(kq)))
            self.handles.append(v.register_forward_hook(self._wrap(vq)))
            self.n_blocks += 1
        if self.n_blocks == 0:
            raise RuntimeError("no k_proj/v_proj pairs found in model")
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        return False
