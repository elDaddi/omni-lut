"""Intercept Q and K right after RoPE (Llama family), for post-RoPE key quantization.

Llama-style attention calls the module-level function apply_rotary_pos_emb
of its own modeling file. rope_tap swaps that function for a wrapper while it
is active, and a forward pre-hook on every attention block records which block
is running, so fn(name, q, k) sees the rotated Q and K of that block and can
replace them. q, k: (B, heads, T, head_dim). OPT has no RoPE: rope_tap raises.

btc / from_btc convert K between (B, H, T, D) and the (B, T, H*D) layout of
the k_proj output, so channel h*D + d means the same in both places.
"""
from __future__ import annotations

import contextlib
import sys

import torch


def btc(x: torch.Tensor) -> torch.Tensor:
    B, H, T, D = x.shape
    return x.transpose(1, 2).reshape(B, T, H * D)


def from_btc(x: torch.Tensor, H: int) -> torch.Tensor:
    B, T, C = x.shape
    return x.reshape(B, T, H, C // H).transpose(1, 2)


@contextlib.contextmanager
def rope_tap(model, names, fn):
    mods = dict(model.named_modules())
    state = {"cur": None}
    handles, patched = [], {}
    try:
        for n in names:
            attn = mods[n]
            modname = type(attn).__module__
            m = sys.modules[modname]
            orig = getattr(m, "apply_rotary_pos_emb", None)
            if orig is None:
                raise ValueError(f"{type(attn).__name__} has no apply_rotary_pos_emb: "
                                 "key_rope 'post' needs a RoPE model (e.g. Llama)")
            if modname not in patched:
                def wrapper(*a, _orig=orig, **kw):
                    q, k = _orig(*a, **kw)
                    return (q, k) if state["cur"] is None else fn(state["cur"], q, k)
                patched[modname] = (m, orig)
                m.apply_rotary_pos_emb = wrapper
            handles.append(attn.register_forward_pre_hook(
                lambda _m, _i, n=n: state.__setitem__("cur", n)))
            handles.append(attn.register_forward_hook(
                lambda *_: state.__setitem__("cur", None)))
        yield
    finally:
        for h in handles:
            h.remove()
        for m, orig in patched.values():
            m.apply_rotary_pos_emb = orig
