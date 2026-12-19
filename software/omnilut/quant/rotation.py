"""Per-head orthogonal rotation of K or V before quantization (QuaRot-style).

Written from the math, not from any repository: an orthonormal R applied to
every head's channels leaves attention unchanged,

    q R (k R)^T = q k^T        (keys:   R folded into W_q and W_k, or applied
                                         online after RoPE on Llama)
    p (V R) R^T = p V          (values: R into W_v, R^T into W_o)

so quantizing in the rotated basis is simulated exactly by

    x  ->  Q(x R) R^T          per head,

and the hook never has to touch q or W_o. A Walsh-Hadamard R spreads a few
outlier channels over all channels of the head, which is what lets per-token
keys work (QuaRot, RotateKV). "rand_hadamard" multiplies by a fixed random
+-1 diagonal first, R = diag(s) H / sqrt(D), as QuaRot does.

In hardware the Hadamard is adds and subtracts only (D log2 D of them per
vector, the FWHT); for OPT it folds into the weights and costs nothing.
"""
from __future__ import annotations

from typing import Callable

import torch

ROTATIONS = ("none", "hadamard", "rand_hadamard")


def hadamard(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """Orthonormal Sylvester-Walsh-Hadamard matrix of size n (a power of 2)."""
    if n < 1 or n & (n - 1):
        raise ValueError(f"Hadamard size must be a power of 2, got {n}")
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / n ** 0.5).to(device=device, dtype=dtype)


def rotation_matrix(kind: str, head_dim: int, seed: int = 0, device=None,
                    dtype=torch.float32) -> torch.Tensor:
    if kind not in ROTATIONS or kind == "none":
        raise ValueError(f"unknown rotation {kind!r}")
    h = hadamard(head_dim, dtype=torch.float64)
    if kind == "rand_hadamard":
        g = torch.Generator().manual_seed(seed)
        s = torch.randint(0, 2, (head_dim,), generator=g).to(torch.float64) * 2 - 1
        h = s[:, None] * h
    return h.to(device=device, dtype=dtype)


def rotated(fn: Callable[[torch.Tensor], torch.Tensor], kind: str, head_dim: int,
            seed: int = 0) -> Callable[[torch.Tensor], torch.Tensor]:
    """Wrap a fake quantizer fn on (B, T, C) as x -> fn(x R) R^T, R per head."""
    if kind == "none":
        return fn
    cache = {}

    def wrapped(x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        if C % head_dim:
            raise ValueError(f"channels {C} not a multiple of head_dim {head_dim}")
        key = x.device
        if key not in cache:
            cache[key] = rotation_matrix(kind, head_dim, seed, x.device, torch.float32)
        r = cache[key]
        xh = x.float().reshape(B, T, C // head_dim, head_dim)
        y = fn((xh @ r).reshape(B, T, C))     # quantize in float32
        y = y.float().reshape(B, T, C // head_dim, head_dim) @ r.T
        return y.reshape(B, T, C).to(x.dtype).contiguous()
    return wrapped
