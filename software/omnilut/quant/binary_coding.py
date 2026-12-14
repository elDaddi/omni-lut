"""Binary-coding (±1 bit-plane) representation shared by BC-UQ and BCQ.

A b-bit binary-coded value is

    x_hat = zp + sum_i s_i * alpha_i,      s_i in {-1, +1}

(paper Eq. 6-7). alpha is stored largest first, which is the order the BCQ
Encoder Array (BEA) visits the bit-planes.

Two encoders:
  greedy   the BEA's greedy residual algorithm (paper Eq. 8-9):
           r0 = x - zp;  s_i = sign(r_{i-1});  r_i = r_{i-1} - s_i * alpha_i
           with sign(0) = +1.
  optimal  nearest of the 2^b representable levels (exhaustive / BST search).

For a power-of-two basis (BC-UQ) the two are the same up to float ties.
For a learned BCQ basis greedy can be worse; the switch lets us measure that.

Shapes: alpha has shape (..., b) and zp shape (...), and both broadcast
against x[..., None] / x. Callers move the quantization axis so that the
leading dims of alpha/zp line up with x.
"""
from __future__ import annotations

import itertools

import torch


def sign_pm1(x: torch.Tensor) -> torch.Tensor:
    """sign with sign(0) = +1, as a hardware sign bit would give."""
    return torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))


def greedy_encode(x: torch.Tensor, zp: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """BEA greedy residual encoding.

    x: (...)   zp: broadcastable to x   alpha: (..., b), broadcastable to x[..., None].
    Returns signs s of shape x.shape + (b,), entries in {-1, +1}.
    """
    b = alpha.shape[-1]
    r = x - zp
    signs = []
    for i in range(b):
        s = sign_pm1(r)
        r = r - s * alpha[..., i]
        signs.append(s)
    return torch.stack(signs, dim=-1)


def decode(signs: torch.Tensor, zp: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """x_hat = zp + sum_i s_i alpha_i."""
    return zp + (signs * alpha).sum(-1)


def sign_table(b: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """All 2^b sign patterns, shape (2^b, b). Row k is the pattern whose bit i
    (0 = largest alpha) is +1 where bit (b-1-i) of k is set, so with a
    power-of-two basis row k is the uniform code k."""
    rows = list(itertools.product([-1.0, 1.0], repeat=b))
    return torch.tensor(rows, device=device, dtype=dtype)


def optimal_encode(x: torch.Tensor, zp: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Nearest-level encoding, per row.

    x: (R, N) with one row per parameter set; zp: (R,); alpha: (R, b).
    Returns signs of shape (R, N, b).
    """
    R, N = x.shape
    b = alpha.shape[-1]
    S = sign_table(b, x.device, x.dtype)                  # (L, b)
    levels = zp[:, None] + alpha @ S.T                    # (R, L)
    order = levels.argsort(dim=-1)
    lv = levels.gather(-1, order).contiguous()            # sorted levels
    idx = torch.searchsorted(lv, x.contiguous())          # (R, N) in [0, L]
    lo = (idx - 1).clamp(0, lv.shape[-1] - 1)
    hi = idx.clamp(0, lv.shape[-1] - 1)
    d_lo = (x - lv.gather(-1, lo)).abs()
    d_hi = (lv.gather(-1, hi) - x).abs()
    pick = torch.where(d_hi <= d_lo, hi, lo)              # ties go up, like sign(0)=+1
    k = order.gather(-1, pick)                            # index into S
    return S[k]                                           # (R, N, b)


def signs_to_codes(signs: torch.Tensor) -> torch.Tensor:
    """Map ±1 bit-planes (largest alpha first) to an unsigned integer code.

    With a power-of-two basis this is exactly the uniform quantization code.
    """
    b = signs.shape[-1]
    weights = 2 ** torch.arange(b - 1, -1, -1, device=signs.device)
    bits = (signs > 0).long()
    return (bits * weights).sum(-1)


def normalize_alpha(alpha: torch.Tensor, signs: torch.Tensor | None = None):
    """Make every alpha non-negative and sort largest first.

    A negative alpha_i with signs s_i is the same as -alpha_i with -s_i, so the
    represented values do not change. Returns (alpha, signs) (signs may be None).
    """
    neg = alpha < 0
    alpha = alpha.abs()
    if signs is not None:
        signs = torch.where(neg.unsqueeze(-2), -signs, signs)
    alpha, order = alpha.sort(dim=-1, descending=True)
    if signs is not None:
        signs = signs.gather(-1, order.unsqueeze(-2).expand_as(signs))
    return alpha, signs
