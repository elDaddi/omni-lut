"""E3: certified bit-plane early exit, statistics only (extension study).

For one query q (scaled by 1/sqrt(d), so scores are logits) and a key coded
as zp + sum_i alpha_i,c B_i,t,c, the score after the first j planes is

    s_t^(j) = q.zp + sum_{i<=j} sum_c q_c alpha_i,c B_i,t,c

and what the remaining planes can still add is bounded, for every token, by

    U_j = sum_{i>j} sum_c alpha_i,c |q_c|

(on Omni-LUT: the largest-magnitude entry of each plane's LUT, summed). In a
plane-major decode, token t is dropped after plane j when

    s_t^(j) + U_j < m_j - tau,   m_j = max over surviving tokens of s^(j) - U_j

so its final softmax weight is provably below e^-tau times that of the best
token. q.zp is the same for every token and is left out (E7 part 4). A token
dropped after plane j reads j key planes and no value row.

exit_stats() measures, for one head, how many (query, key) pairs exit after
each plane, the average key planes read, the attention mass that was dropped
(against the full quantized scores) and how tight U_j is against the true
remainder |s - s^(j)|. Causal pairs only; queries with position < q_min are
skipped (to look at long-context queries only).
"""
from __future__ import annotations

import torch


@torch.no_grad()
def exit_stats(q: torch.Tensor, signs: torch.Tensor, alpha: torch.Tensor, taus,
               q_mins=(0,)) -> dict:
    """q: (T, D) scaled queries of one head; signs: (T, D, P) key codes (+-1);
    alpha: (D, P). Returns {q_min: {tau: dict of sums, "tight": ..., "planes": P}}
    for every q_min, to be aggregated with merge() and summarised with
    summarize()."""
    T, D, P = signs.shape
    q = q.float()
    a = alpha.float().to(q.device)
    contrib = [q @ (signs[:, :, j].float() * a[:, j]).T for j in range(P)]   # (Tq, Tk) each
    absq = q.abs()
    plane_mag = absq @ a                                                     # (Tq, P)
    # U[j] = what planes j+1..P can still add (j = 1..P; U[P] = 0)
    U = [plane_mag[:, j:].sum(-1) for j in range(1, P + 1)]                 # list of (Tq,)
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))
    cum, s = [], 0
    for c in contrib:
        s = s + c
        cum.append(s)
    full = cum[-1]
    p_full = torch.softmax(full.masked_fill(~causal, float("-inf")), -1)
    outs = {qm: {"planes": P} for qm in q_mins}
    sel = {}
    for qm in q_mins:
        rows = torch.arange(T, device=q.device) >= qm
        sel[qm] = (rows, causal & rows[:, None])
    for tau in taus:
        alive = causal.clone()
        exited_at = torch.zeros(T, T, dtype=torch.long, device=q.device)     # 0 = survived
        for j in range(P - 1):                                               # after plane j+1
            sj, uj = cum[j], U[j][:, None]
            lower = (sj - uj).masked_fill(~alive, float("-inf"))
            m = lower.amax(-1, keepdim=True)
            drop = alive & (sj + uj < m - tau)
            exited_at[drop] = j + 1
            alive = alive & ~drop
        planes = torch.where(exited_at > 0, exited_at, torch.full_like(exited_at, P))
        for qm, (rows, pair) in sel.items():
            ex = (exited_at > 0) & pair
            mass = (p_full * ex).sum(-1)[rows]
            d = dict(n_pairs=pair.sum().item(), planes_sum=(planes * pair).sum().item(),
                     exited=ex.sum().item(), mass_sum=mass.sum().item(),
                     mass_max=mass.max().item() if mass.numel() else 0.0,
                     n_queries=int(rows.sum().item()))
            for j in range(1, P):
                d[f"exit_by_{j}"] = ((exited_at > 0) & (exited_at <= j) & pair).sum().item()
            outs[qm][tau] = d
    for qm, (rows, pair) in sel.items():
        tight = {}
        for j in range(1, min(P, 3)):
            rem = (full - cum[j - 1]).abs()
            u = U[j - 1][:, None].expand_as(rem)
            ok = pair & (u > 0)
            tight[f"ratio_{j}"] = (rem[ok] / u[ok]).sum().item()
            tight[f"n_{j}"] = ok.sum().item()
            tight[f"viol_{j}"] = (pair & (rem > u * (1 + 1e-4) + 1e-5)).sum().item()
        outs[qm]["tight"] = tight
    return outs


def merge(acc: dict | None, new: dict) -> dict:
    """Sum two exit_stats results (max for mass_max)."""
    if acc is None:
        return {k: (dict(v) if isinstance(v, dict) else v) for k, v in new.items()}
    for k, v in new.items():
        if not isinstance(v, dict):
            continue
        for kk, vv in v.items():
            if kk == "mass_max":
                acc[k][kk] = max(acc[k][kk], vv)
            else:
                acc[k][kk] = acc[k].get(kk, 0) + vv
    return acc


def summarize(acc: dict) -> dict:
    """Shares and means from merged sums."""
    P = acc["planes"]
    out = {"planes": P}
    for tau, d in acc.items():
        if not isinstance(tau, (int, float)):
            continue
        n = max(d["n_pairs"], 1)
        r = dict(avg_k_planes=d["planes_sum"] / n, v_rows_skipped=d["exited"] / n,
                 dropped_mass_mean=d["mass_sum"] / max(d["n_queries"], 1),
                 dropped_mass_max=d["mass_max"])
        for j in range(1, P):
            r[f"exit_by_plane{j}"] = d[f"exit_by_{j}"] / n
        out[tau] = r
    t = acc["tight"]
    for j in (1, 2):
        if f"n_{j}" in t:
            out[f"remainder_over_U{j}"] = t[f"ratio_{j}"] / max(t[f"n_{j}"], 1)
            out[f"bound_violations_{j}"] = t[f"viol_{j}"]
    return out
