"""E5: RoPE-aware key channel permutation for LUT groups / AS-Bit (extension study).

The LGU builds one table per group of `group` (= 4) consecutive key channels,
and a key bit-plane is looked up for every group that has that plane. AS-Bit
gives the top `frac` of key channels one extra plane (paper Sec. III-C), but
says nothing about where those channels sit. In the natural channel order the
extra plane touches every group that holds at least one high-bit channel: up
to 4x frac of the groups instead of frac.

E5 reorders each head's key channels offline so the high-bit channels are
adjacent (and channels with similar alpha share a group). The permutation is
folded into the output rows of W_q and W_k, so q.k is unchanged. On RoPE
models (Llama, rotate_half layout: channel f pairs with f + D/2) the reorder
must commute with RoPE. Two moves do:
  * permute the frequencies f, the same way in both halves (cos/sin tables
    permuted with them);
  * swap the two members of a pair (f <-> f + D/2): RoPE then runs with -sin
    for that frequency (a sign in the table).
With the swap, any per-channel AS-Bit mask packs: per frequency put a high
member in the first half; order frequencies "both high", "one high", "none".
The first half then has |A u B| high channels in front, the second |A n B|,
so the touched groups are ceil(|A u B|/g) + ceil(|A n B|/g) per head, which
is n_high/g up to rounding. No run-time cost.

In fake quantization (per-channel key quantizers) a permutation changes
nothing: E5's accuracy is the paper's per-channel AS-Bit. What E5 buys is the
hardware cost. The fair "no E5" baseline at the same cost is AS-Bit chosen
per LUT group in the natural order (KVQuantConfig.as_bit_unit "group"), which
is what this module's group_mask provides.
"""
from __future__ import annotations

from math import ceil

import torch


def group_mask(score: torch.Tensor, frac: float, group: int = 4) -> torch.Tensor:
    """AS-Bit at LUT-group granularity, natural channel order: the top `frac`
    of groups of `group` consecutive channels by summed score get the high
    bit width. Returns a bool channel mask (C,) with frac*C channels set."""
    C = score.numel()
    if C % group:
        raise ValueError(f"{C} channels do not split into groups of {group}")
    n = C // group
    n_high = int(round(frac * n))
    mask = torch.zeros(n, dtype=torch.bool)
    if n_high > 0:
        mask[score.float().reshape(n, group).sum(1).topk(n_high).indices] = True
    return mask.repeat_interleave(group)


def groups_touched(mask: torch.Tensor, group: int = 4) -> float:
    """Fraction of LUT groups (consecutive channels) with >= 1 high-bit channel."""
    m = mask.reshape(-1, group)
    return m.any(1).float().mean().item()


def e5_permutation(mask: torch.Tensor, head_dim: int, rope: bool,
                   alpha: torch.Tensor | None = None):
    """Offline E5 reorder of one layer's key channels.

    mask (C,): high-bit channels; alpha (C,) optional, sorts channels with
    similar scales next to each other inside each class.
    Returns (perm, sin_sign): new channel j holds old channel perm[j]
    (perm is a permutation within each head), and sin_sign (C,) = +-1 is the
    sign RoPE's sin takes at new channel j (all +1 when rope is False). Apply
    as W_q[perm], W_k[perm] (rows of each head) and RoPE with cos[perm_f],
    sin_sign * sin[perm_f].
    """
    C = mask.numel()
    if C % head_dim:
        raise ValueError("channels must be a multiple of head_dim")
    a = torch.zeros(C) if alpha is None else alpha.float().cpu()
    m = mask.bool().cpu()
    perm, sign = [], []
    for h in range(C // head_dim):
        base = h * head_dim
        if not rope:
            idx = list(range(base, base + head_dim))
            idx.sort(key=lambda c: (not bool(m[c]), -float(a[c])))
            perm += idx
            sign += [1] * head_dim
            continue
        half = head_dim // 2
        if head_dim % 2:
            raise ValueError("RoPE needs an even head_dim")
        firsts, seconds, keys, swaps = [], [], [], []
        for f in range(half):
            c1, c2 = base + f, base + f + half
            h1, h2 = bool(m[c1]), bool(m[c2])
            swap = h2 and not h1          # put the single high member in the first half
            first, second = (c2, c1) if swap else (c1, c2)
            n_hi = int(h1) + int(h2)
            keys.append((-n_hi, -float(a[first])))
            firsts.append(first)
            seconds.append(second)
            swaps.append(swap)
        order = sorted(range(half), key=lambda f: keys[f])
        p1 = [firsts[f] for f in order]
        p2 = [seconds[f] for f in order]
        s = [-1 if swaps[f] else 1 for f in order]
        perm += p1 + p2
        sign += s + s
    return torch.tensor(perm, dtype=torch.long), torch.tensor(sign, dtype=torch.float32)


def e5_groups_touched(mask: torch.Tensor, head_dim: int, rope: bool, group: int = 4) -> float:
    """Touched-group fraction after the E5 reorder."""
    perm, _ = e5_permutation(mask, head_dim, rope)
    return groups_touched(mask.cpu()[perm], group)


def packed_groups_touched(mask: torch.Tensor, head_dim: int, rope: bool, group: int = 4) -> float:
    """Closed form of e5_groups_touched (see module docstring)."""
    m = mask.bool().cpu().reshape(-1, head_dim)
    tot = 0
    for row in m:
        if rope:
            half = head_dim // 2
            a, b = row[:half], row[half:]
            tot += ceil(int((a | b).sum()) / group) + ceil(int((a & b).sum()) / group)
        else:
            tot += ceil(int(row.sum()) / group)
    return tot / (m.numel() // group)


def rope_rotate_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """HF Llama RoPE: x * cos + rotate_half(x) * sin; cos/sin (..., D) with the
    frequency table repeated in both halves."""
    half = x.shape[-1] // 2
    rot = torch.cat([-x[..., half:], x[..., :half]], -1)
    return x * cos + rot * sin


def permuted_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                  perm_head: torch.Tensor, sign_head: torch.Tensor) -> torch.Tensor:
    """RoPE on a permuted head vector x (..., D) with the permuted tables.
    perm_head / sign_head: one head's slice of e5_permutation, minus its base."""
    return rope_rotate_half(x, cos[..., perm_head], sin[..., perm_head] * sign_head)


def layout_stats(kqs: dict, head_dim: int, rope: bool, group: int = 4) -> dict:
    """Mean over layers of the touched-group fraction of the key quantizers'
    AS-Bit masks: natural order, and after the E5 reorder."""
    nat, e5, hi = [], [], []
    for q in kqs.values():
        bits = q.bits.cpu()
        m = bits > bits.min()
        nat.append(groups_touched(m, group))
        e5.append(packed_groups_touched(m, head_dim, rope, group))
        hi.append(m.float().mean().item())
    n = max(len(nat), 1)
    return dict(groups_touched_natural=round(sum(nat) / n, 4),
                groups_touched_e5=round(sum(e5) / n, 4),
                high_channel_frac=round(sum(hi) / n, 4),
                group=group, rope=rope)
