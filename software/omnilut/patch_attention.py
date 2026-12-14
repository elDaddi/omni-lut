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

Omni-LUT (mode "omni", steps A2-A4) picks each path separately:
  k_quant  "uniform"   A1 dynamic per-channel min/max (baseline)
           "bcuq_dyn"  the same grid in binary-coded form (A2 equality check)
           "bcuq"      per-channel BC-UQ, range calibrated offline (paper KV-BCUQ)
           "bcq"       per-channel BCQ, Algorithm 1 offline (paper KV-BCQ)
           "bcq_range" BCQ with outer levels pinned to the calibrated min/max
                       (variant for study, not in the paper)
  v_quant  "uniform"   A1 per-token min/max
           "bcuq"      online per-token BC-UQ (TSE + greedy BEA)
           "none"      values not quantized (key-only studies)
The calibrated key paths need per-layer parameters: pass key_quantizers
(layer name -> callable) to KVHook; omnilut.calib.keys builds them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

from omnilut.quant.bcuq import fake_quant_bcuq
from omnilut.quant.uniform import fake_quant_asym

CALIBRATED_K = ("bcuq", "bcq", "bcq_range")


@dataclass
class KVQuantConfig:
    mode: str = "none"            # "none" | "identity" | "uniform" | "omni"
    k_bits: int = 16
    v_bits: int = 16
    k_group_size: int | None = None   # tokens per group for per-channel keys
    v_group_size: int | None = None   # channels per group for per-token values
    # --- Omni-LUT (mode "omni") ---
    k_quant: str = "bcq"          # "uniform" | "bcuq_dyn" | "bcuq" | "bcq"
    v_quant: str = "bcuq"         # "uniform" | "bcuq" | "none" (values in full precision)
    k_encoder: str = "greedy"     # calibrated keys: "greedy" (BEA) | "optimal"
    bcq_rounds: int = 20          # Algorithm 1 iteration cap
    bcq_init: str = "greedy"      # "greedy" (paper) | "uniform" | "best" (both, keep lower MSE)
    # BCQ key offset: "mid" fixes zp at the BC-UQ midpoint and Algorithm 1
    # updates alpha only (default; with keep_first=1 calibration this matches
    # the paper's Table II/III BCQ rows). "joint" solves zp with alpha; "mean".
    bcq_offset: str = "mid"
    as_bit_frac: float = 0.0      # A4 AS-Bit: fraction of key channels at high bits
    as_bit_high: int | None = None    # high bit width (default k_bits + 1)
    as_bit_score: str = "attention"   # "attention" (E[Q^2]-weighted) | "mse"
    # Keep the first n token positions of K and V in full precision (attention
    # sink). They are also left out of the dynamic min/max statistics.
    # Not in the paper; costs n FP16 K/V vectors per layer.
    fp_first_tokens: int = 0
    # Where keys are quantized: "pre" = k_proj output (default; for OPT this is
    # the cache content, for Llama it is before RoPE); "post" = after RoPE,
    # what a Llama KV cache holds (needs post-RoPE calibration, done
    # automatically). Not stated in the paper.
    key_rope: str = "pre"

    def __post_init__(self):
        if self.mode == "uniform":
            self.k_quant = self.v_quant = "uniform"

    @property
    def needs_calibration(self) -> bool:
        return self.mode == "omni" and self.k_quant in CALIBRATED_K

    def label(self) -> str:
        if self.mode in ("none", "identity"):
            return self.mode
        s = f"K{self.k_bits}V{self.v_bits}"
        if self.mode == "uniform":
            if self.k_group_size:
                s += f"-kg{self.k_group_size}"
            if self.v_group_size:
                s += f"-vg{self.v_group_size}"
            if self.fp_first_tokens:
                s += f"-fp{self.fp_first_tokens}"
            return s
        s += f"-k{self.k_quant}"
        if self.k_quant in CALIBRATED_K:
            s += f"-{self.k_encoder}"
        if self.k_quant == "bcq" and self.bcq_init != "greedy":
            s += f"-init{self.bcq_init}"
        if self.k_quant == "bcq" and self.bcq_offset != "joint":
            s += f"-zp{self.bcq_offset}"
        if self.k_quant in ("bcq", "bcq_range") and self.bcq_rounds != 20:
            s += f"-r{self.bcq_rounds}"
        if self.as_bit_frac:
            s += f"-as{round(self.as_bit_frac * 100)}"
            if self.as_bit_high and self.as_bit_high != self.k_bits + 1:
                s += f"h{self.as_bit_high}"
            if self.as_bit_score != "attention":
                s += f"{self.as_bit_score}"
        s += f"-v{self.v_quant}"
        if self.v_group_size and self.v_quant != "none":
            s += f"g{self.v_group_size}"
        if self.fp_first_tokens:
            s += f"-fp{self.fp_first_tokens}"
        if self.key_rope == "post":
            s += "-kpostrope"
        return s


def _key_quantizer(cfg: KVQuantConfig) -> Callable[[torch.Tensor], torch.Tensor]:
    # x: (B, T, C). Per channel = stats over tokens = dim 1.
    if cfg.k_quant == "uniform":
        return lambda x: fake_quant_asym(x, cfg.k_bits, dim=1, group_size=cfg.k_group_size)
    if cfg.k_quant == "bcuq_dyn":
        return lambda x: fake_quant_bcuq(x, cfg.k_bits, dim=1, group_size=cfg.k_group_size)
    raise ValueError(f"k_quant {cfg.k_quant!r} needs per-layer calibrated quantizers")


def _value_quantizer(cfg: KVQuantConfig) -> Callable[[torch.Tensor], torch.Tensor]:
    # x: (B, T, C). Per token = stats over channels = dim -1.
    if cfg.v_quant == "uniform":
        return lambda x: fake_quant_asym(x, cfg.v_bits, dim=-1, group_size=cfg.v_group_size)
    if cfg.v_quant == "bcuq":
        return lambda x: fake_quant_bcuq(x, cfg.v_bits, dim=-1, group_size=cfg.v_group_size)
    if cfg.v_quant == "none":       # values left in full precision (key-only studies, e.g. Fig. 4)
        return lambda x: x
    raise ValueError(f"unknown v_quant {cfg.v_quant!r}")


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

    def __init__(self, model: nn.Module, cfg: KVQuantConfig,
                 key_quantizers: dict | None = None):
        self.model = model
        self.cfg = cfg
        self.key_quantizers = key_quantizers
        self.handles = []
        self.n_blocks = 0
        self._stack = None

    def _wrap(self, fn):
        n = self.cfg.fp_first_tokens

        def hook(_module, _inputs, output):
            if n <= 0 or output.shape[1] <= n:
                return fn(output) if n <= 0 else output
            # (B, T, C): keep tokens [0, n) exact, quantize the rest.
            return torch.cat([output[:, :n], fn(output[:, n:])], dim=1)
        return hook

    def __enter__(self):
        if self.cfg.mode == "none":
            return self
        if self.cfg.mode == "identity":
            kq = vq = (lambda x: x)
        elif self.cfg.mode in ("uniform", "omni"):
            vq = _value_quantizer(self.cfg)
            if self.cfg.needs_calibration:
                if self.key_quantizers is None:
                    raise ValueError(f"k_quant {self.cfg.k_quant!r} needs key_quantizers")
                kq = None
            else:
                kq = _key_quantizer(self.cfg)
        else:
            raise ValueError(f"unknown mode {self.cfg.mode!r}")
        post = self.cfg.key_rope == "post"
        if self.cfg.key_rope not in ("pre", "post"):
            raise ValueError(f"unknown key_rope {self.cfg.key_rope!r}")
        k_hooks = {}
        for name, k, v in find_kv_projections(self.model):
            kq_layer = kq if kq is not None else self.key_quantizers[name]
            if post:
                k_hooks[name] = self._wrap(kq_layer)
            else:
                self.handles.append(k.register_forward_hook(self._wrap(kq_layer)))
            self.handles.append(v.register_forward_hook(self._wrap(vq)))
            self.n_blocks += 1
        if self.n_blocks == 0:
            raise RuntimeError("no k_proj/v_proj pairs found in model")
        if post:
            from contextlib import ExitStack
            from omnilut.rope_tap import btc, from_btc, rope_tap

            def fn(name, q, k):
                return q, from_btc(k_hooks[name](None, None, btc(k)), k.shape[1])
            self._stack = ExitStack()
            self._stack.enter_context(rope_tap(self.model, list(k_hooks), fn))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        if self._stack is not None:
            self._stack.close()
            self._stack = None
        return False
