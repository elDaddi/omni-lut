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

from .binary_coding import decode, greedy_encode, normalize_alpha, optimal_encode, sign_pm1


OFFSETS = ("joint", "mean", "mid")


def fixed_offset(k: torch.Tensor, offset: str) -> torch.Tensor:
    """Per-row offset that Algorithm 1 then keeps fixed (offset != "joint").

    "mean" is GREEDY_INIT's zero point; "mid" is the BC-UQ midpoint
    (max + min) / 2 of the calibration data (paper Eq. 2).
    """
    if offset == "mean":
        return k.mean(dim=1)
    if offset == "mid":
        return (k.amax(1) + k.amin(1)) / 2
    raise ValueError(f"unknown fixed offset {offset!r}")


def greedy_init(k: torch.Tensor, bits: int, zp: torch.Tensor | None = None,
                weights: torch.Tensor | None = None):
    """k: (R, N). Returns zp (R,), alpha (R, b), signs (R, N, b).
    zp defaults to the row mean. weights (R, N) >= 0 (E7) make every mean a
    weighted mean (the weighted single-plane optimum)."""
    def mean(x):
        return x.mean(dim=1) if weights is None else (x * weights).sum(1) / weights.sum(1)
    zp = mean(k) if zp is None else zp
    r = k - zp[:, None]
    alphas, signs = [], []
    for _ in range(bits):
        s = sign_pm1(r)
        a = mean(r.abs())
        r = r - s * a[:, None]
        alphas.append(a)
        signs.append(s)
    return zp, torch.stack(alphas, -1), torch.stack(signs, -1)


def least_squares(k: torch.Tensor, signs: torch.Tensor, ridge: float = 1e-6,
                  weights: torch.Tensor | None = None):
    """Solve [zp, alpha] = argmin || k - [1, B] [zp; alpha] ||^2 per row.

    k: (R, N), signs: (R, N, b). Returns zp (R,), alpha (R, b).
    A tiny ridge keeps rank-deficient rows (e.g. a bit-plane that is constant
    over the calibration set) solvable. weights (R, N): weighted least squares.
    """
    R, N, b = signs.shape
    if weights is not None:
        A = torch.cat([torch.ones(R, N, 1, device=k.device), signs], -1).double()
        w = weights.double()
        G = A.transpose(1, 2) @ (A * w[..., None])
        G = G + ridge * w.sum(1)[:, None, None] * torch.eye(b + 1, dtype=G.dtype, device=k.device)
        rhs = A.transpose(1, 2) @ (w * k.double()).unsqueeze(-1)
        sol = torch.linalg.solve(G, rhs).squeeze(-1).to(k.dtype)
        return sol[:, 0], sol[:, 1:]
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


def least_squares_alpha(y: torch.Tensor, signs: torch.Tensor, ridge: float = 1e-6,
                        weights: torch.Tensor | None = None):
    """alpha = argmin || y - B alpha ||^2 per row, offset already removed
    (y = k - zp). y: (R, N), signs: (R, N, b). Returns alpha (R, b).
    weights (R, N): minimise sum_n w_n (y_n - B_n alpha)^2 instead (E7)."""
    R, N, b = signs.shape
    S = signs.double()
    if weights is None:
        G = S.transpose(1, 2) @ S + ridge * N * torch.eye(b, dtype=torch.float64, device=y.device)
        rhs = S.transpose(1, 2) @ y.double().unsqueeze(-1)
        return torch.linalg.solve(G, rhs).squeeze(-1).to(y.dtype)
    w = weights.double()
    G = S.transpose(1, 2) @ (S * w[..., None])
    G = G + ridge * w.sum(1)[:, None, None] * torch.eye(b, dtype=torch.float64, device=y.device)
    rhs = S.transpose(1, 2) @ (w * y.double()).unsqueeze(-1)
    return torch.linalg.solve(G, rhs).squeeze(-1).to(y.dtype)


def uniform_init(k: torch.Tensor, bits: int):
    """BC-UQ starting point: min/max range, power-of-two basis, nearest codes."""
    from .bcuq import pow2_basis
    kmin, kmax = k.amin(1), k.amax(1)
    zp = (kmax + kmin) / 2
    delta = (kmax - kmin).clamp(min=1e-8) / (2 ** bits - 1)
    alpha = delta[:, None] * pow2_basis(bits, k.device)[None, :]
    return zp, alpha, optimal_encode(k, zp, alpha)


def bcq_fit(k: torch.Tensor, bits: int, rounds: int = 20, verbose: bool = False,
            init: str = "greedy", offset: str = "joint",
            weights: torch.Tensor | None = None):
    """Algorithm 1 on calibration data k of shape (R, N) (rows = channels).

    init "greedy" is the paper's GREEDY_INIT. Alternating minimisation only
    finds a local optimum, so "uniform" starts from the BC-UQ solution instead
    and "best" runs both and keeps, per channel, the one with lower MSE.
    "best_bea" also runs both, but compares them the way keys are encoded at
    run time, with the greedy encoder (BEA), which can miss the nearest level.

    offset "joint" solves the zero point together with alpha in every
    least-squares step (bcq_fit's default, used for weights). "mean" / "mid" fix it once
    (row mean, or BC-UQ midpoint) and Algorithm 1 then updates alpha only,
    which is another reading of LEAST_SQUARES(B, K_cal, alpha). The key path
    uses "mid" (see key_channel.fit_channel_params).
    rounds = 0 returns the init with one alpha least-squares step.

    Returns dict(zp (R,), alpha (R, b) non-negative and sorted largest first,
    rounds_run, mse (R,) of the final optimal encoding).
    The normal equations are solved in float64.

    weights (R, N), non-negative (E7, extension study): every alpha step
    becomes a weighted least squares, and GREEDY_INIT uses weighted means. The
    code step (nearest level per element) is unchanged, since a positive
    per-element weight does not move the nearest level. mse stays unweighted.
    """
    k = k.float()
    if offset not in OFFSETS:
        raise ValueError(f"unknown offset {offset!r}")
    if weights is not None:
        weights = weights.float().to(k.device)
    if init in ("best", "best_bea"):
        a = bcq_fit(k, bits, rounds, verbose, "greedy", offset, weights)
        b = bcq_fit(k, bits, rounds, verbose, "uniform", offset, weights)
        if init == "best_bea":
            for f in (a, b):
                zp, al = f["zp"][:, None], f["alpha"][:, None, :]
                f["mse"] = (k - decode(greedy_encode(k, zp, al), zp, al)).pow(2).mean(1)
        pick_b = b["mse"] < a["mse"]
        return dict(zp=torch.where(pick_b, b["zp"], a["zp"]),
                    alpha=torch.where(pick_b[:, None], b["alpha"], a["alpha"]),
                    rounds_run=max(a["rounds_run"], b["rounds_run"]),
                    mse=torch.minimum(a["mse"], b["mse"]))
    zp_fixed = None if offset == "joint" else fixed_offset(k, offset)
    if init == "greedy":
        zp, alpha, signs = greedy_init(k, bits, zp_fixed, weights)
    elif init == "uniform":
        zp, alpha, signs = uniform_init(k, bits)
        if zp_fixed is not None:
            zp = zp_fixed
            signs = optimal_encode(k, zp, alpha)
    else:
        raise ValueError(f"unknown init {init!r}")
    alpha, signs = normalize_alpha(alpha, signs)

    def ls(signs):
        if zp_fixed is None:
            return least_squares(k, signs, weights=weights)
        return zp_fixed, least_squares_alpha(k - zp_fixed[:, None], signs, weights=weights)

    ran = 0
    for ran in range(1, rounds + 1):
        zp, alpha = ls(signs)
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
    zp, alpha = ls(signs)
    alpha, signs = normalize_alpha(alpha, signs)
    mse = (k - decode(signs, zp[:, None], alpha[:, None, :])).pow(2).mean(1)
    return dict(zp=zp.float(), alpha=alpha.float(), rounds_run=ran, mse=mse.float())


def bcq_fit_range(k: torch.Tensor, bits: int, rounds: int = 20, ridge: float = 1e-6):
    """Range-preserving BCQ variant (not in the paper; an option for study).

    Like Algorithm 1, but the outermost levels are pinned to the calibration
    min and max: zp = (max + min)/2 and sum(alpha) = (max - min)/2, so no
    calibration key is clipped. Only the inner levels move. Starts from the
    BC-UQ (power-of-two) basis. The alpha step is least squares with the
    linear constraint 1^T alpha = R (closed form via a Lagrange multiplier).

    k: (R_rows, N). Returns the same dict as bcq_fit.
    """
    from .bcuq import pow2_basis

    k = k.float()
    kmin, kmax = k.amin(1), k.amax(1)
    zp = (kmax + kmin) / 2
    half = ((kmax - kmin) / 2).clamp(min=1e-8).double()
    delta = (kmax - kmin).clamp(min=1e-8) / (2 ** bits - 1)
    alpha = delta[:, None] * pow2_basis(bits, k.device)[None, :]
    signs = optimal_encode(k, zp, alpha)
    y = (k - zp[:, None]).double()
    ones = torch.ones(bits, dtype=torch.float64, device=k.device)
    ran = 0
    for ran in range(1, rounds + 1):
        S = signs.double()
        G = S.transpose(1, 2) @ S + ridge * k.shape[1] * torch.eye(bits, dtype=torch.float64,
                                                                    device=k.device)
        b = (S.transpose(1, 2) @ y.unsqueeze(-1)).squeeze(-1)           # (R, b)
        Gi_b = torch.linalg.solve(G, b.unsqueeze(-1)).squeeze(-1)
        Gi_1 = torch.linalg.solve(G, ones.expand_as(b).unsqueeze(-1)).squeeze(-1)
        lam = (Gi_b.sum(-1) - half) / Gi_1.sum(-1)
        a = (Gi_b - lam[:, None] * Gi_1).float()
        # Keep alpha valid (non-negative, sorted); if the solve went negative,
        # fall back to the previous alpha for that row.
        bad = (a < 0).any(-1)
        a[bad] = alpha[bad]
        alpha, _ = normalize_alpha(a)
        new = optimal_encode(k, zp, alpha)
        changed = (new != signs).any(-1).sum().item()
        signs = new
        if changed == 0:
            break
    mse = (k - decode(signs, zp[:, None], alpha[:, None, :])).pow(2).mean(1)
    return dict(zp=zp, alpha=alpha, rounds_run=ran, mse=mse)
