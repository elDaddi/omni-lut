"""BCQ with offset: Algorithm 1 of the paper (alternating optimization, after [70]).

Fits, for every row r (a Key channel), a zero point zp_r and b scaling factors
alpha_r so that  k ≈ zp_r + sum_i s_i alpha_r,i  over the calibration tokens.

    1  alpha, B <- GREEDY_INIT(K_cal, b)
    2  for r = 1..R:
    3      alpha <- LEAST_SQUARES(B, K_cal)      # alpha = (B^T B)^-1 B^T k
    4      B     <- BST(K_cal, alpha)            # nearest representable level
    5  return alpha, B

The zero point is the "offset" the paper adds to plain BCQ: we solve it
jointly with alpha in the least-squares step by appending a column of ones
to B. GREEDY_INIT starts from zp = mean(k) and peels off one bit-plane at a
time with alpha_i = mean |residual| (the closed-form optimum for a single
plane). The loop stops early once no code changes.

Written from the paper's description and the standard alternating-BCQ
formulation; no code was copied from unlicensed repositories.
"""
from __future__ import annotations

import torch

from .binary_coding import decode, normalize_alpha, optimal_encode, sign_pm1


def greedy_init(k: torch.Tensor, bits: int):
    """k: (R, N). Returns zp (R,), alpha (R, b), signs (R, N, b)."""
    zp = k.mean(dim=1)
    r = k - zp[:, None]
    alphas, signs = [], []
    for _ in range(bits):
        s = sign_pm1(r)
        a = r.abs().mean(dim=1)
        r = r - s * a[:, None]
        alphas.append(a)
        signs.append(s)
    return zp, torch.stack(alphas, -1), torch.stack(signs, -1)


def least_squares(k: torch.Tensor, signs: torch.Tensor, ridge: float = 1e-6):
    """Solve [zp, alpha] = argmin || k - [1, B] [zp; alpha] ||^2 per row.

    k: (R, N), signs: (R, N, b). Returns zp (R,), alpha (R, b).
    A tiny ridge keeps rank-deficient rows (e.g. a bit-plane that is constant
    over the calibration set) solvable.
    """
    R, N, b = signs.shape
    # Normal equations for A = [1, B] without materialising A.
    ssum = signs.sum(1)                                           # (R, b)
    G = torch.empty(R, b + 1, b + 1, dtype=torch.float64, device=k.device)
    G[:, 0, 0] = N
    G[:, 0, 1:] = ssum
    G[:, 1:, 0] = ssum
    G[:, 1:, 1:] = (signs.transpose(1, 2) @ signs).double()
    G = G + ridge * N * torch.eye(b + 1, dtype=G.dtype, device=k.device)
    rhs = torch.empty(R, b + 1, dtype=torch.float64, device=k.device)
    rhs[:, 0] = k.double().sum(1)
    rhs[:, 1:] = (signs.transpose(1, 2) @ k.unsqueeze(-1)).squeeze(-1).double()
    sol = torch.linalg.solve(G, rhs.unsqueeze(-1)).squeeze(-1).to(k.dtype)
    return sol[:, 0], sol[:, 1:]


def bcq_fit(k: torch.Tensor, bits: int, rounds: int = 20, verbose: bool = False):
    """Algorithm 1 on calibration data k of shape (R, N) (rows = channels).

    Returns dict(zp (R,), alpha (R, b) non-negative and sorted largest first,
    rounds_run, mse (R,) of the final optimal encoding).
    The normal equations are solved in float64.
    """
    k = k.float()
    zp, alpha, signs = greedy_init(k, bits)
    alpha, signs = normalize_alpha(alpha, signs)
    ran = 0
    for ran in range(1, rounds + 1):
        zp, alpha = least_squares(k, signs)
        alpha, _ = normalize_alpha(alpha)
        new = optimal_encode(k, zp, alpha)
        changed = (new != signs).any(-1).sum().item()
        signs = new
        if verbose:
            err = (k - decode(signs, zp[:, None], alpha[:, None, :])).pow(2).mean().item()
            print(f"    round {ran}: mse {err:.6g}  changed codes {changed}")
        if changed == 0:
            break
    # One more least-squares step so alpha is optimal for the final codes.
    zp, alpha = least_squares(k, signs)
    alpha, signs = normalize_alpha(alpha, signs)
    mse = (k - decode(signs, zp[:, None], alpha[:, None, :])).pow(2).mean(1)
    return dict(zp=zp.float(), alpha=alpha.float(), rounds_run=ran, mse=mse.float())
