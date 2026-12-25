"""Error-compensated weight fit (OPTQ / ShiftAddLLM style) for BCQ weights.

Why: the paper's weight scheme gives every input channel one set of scales
(zp, alpha) shared by the outputs it feeds (Sec. III-C, "row-wise", after
ShiftAddLLM [73]). With one set for all outputs a column of W is matched much
less closely than with many small groups. The plain fit in weights.py
minimises the weight error ||W - Q||^2 and leaves it there. ShiftAddLLM
instead minimises the error of the layer OUTPUT on calibration inputs,

    || X W^T - X Q^T ||^2 = tr( (W - Q) H (W - Q)^T ),   H = X^T X,

by quantizing one input channel at a time and correcting the channels not yet
quantized so that they cancel the error just made (the OPTQ/GPTQ update).

One input channel j is one step here, so its scales can be fitted right when
it is quantized, on the already corrected weights:

    for j in order of falling H_jj:
        (zp, alpha), codes <- Algorithm 1 on W[:, j]      (per output block)
        e          <- (W[:, j] - Q[:, j]) / Hinv_jj
        W[:, j+1:] <- W[:, j+1:] - e * Hinv[j, j+1:]

Given j, every output contributes to the objective with the same weight
1 / Hinv_jj, so the unweighted least squares of Algorithm 1 is the right fit.
The order of the input channels is free: each has its own scales and the
hardware sees the same layout whatever order they were fitted in.

The result has exactly the format of w_scale_dir "in" in weights.py (same
bits, same number of scales); only the values differ, so the hardware is not
affected.

Written from the equations in the OPTQ and ShiftAddLLM papers; no code copied.
"""
from __future__ import annotations

import time

import torch
import torch.nn as nn

from .bcq import bcq_fit, least_squares, uniform_init
from .binary_coding import decode, normalize_alpha, optimal_encode


def _decode_rows(x, zp, alpha):
    return decode(optimal_encode(x, zp, alpha), zp[:, None], alpha[:, None, :]), zp, alpha


def fit_channel(x: torch.Tensor, bits: int, w_quant: str, start, rounds: int):
    """Quantize one input channel; x (S, G): S output blocks of G outputs.
    Returns (dequantized x, zp (S,), alpha (S, bits)).

    BCQ: `rounds` rounds of Algorithm 1 from the scales `start`, which were
    fitted on this channel at the start of its block of channels.
    "rtn": min/max uniform scales (BC-UQ), no iterations."""
    if w_quant == "rtn":
        zp, alpha, _ = uniform_init(x, bits)
        return _decode_rows(x, zp, alpha)
    zp, alpha = start
    for _ in range(rounds):
        zp, alpha = least_squares(x, optimal_encode(x, zp, alpha))
        alpha, _ = normalize_alpha(alpha)
    return _decode_rows(x, zp, alpha)


def inverse_factor(H: torch.Tensor, damp: float) -> torch.Tensor:
    """Upper Cholesky factor U of (H + damping)^-1 = U^T U."""
    K = H.shape[0]
    d = torch.arange(K, device=H.device)
    mean = H.diagonal().mean()
    for tries in range(8):
        A = H.clone()
        A[d, d] += damp * 10 ** tries * mean
        L, bad = torch.linalg.cholesky_ex(A)
        if bad.item() == 0:
            U, bad = torch.linalg.cholesky_ex(torch.cholesky_inverse(L), upper=True)
            if bad.item() == 0:
                return U
    raise RuntimeError("Hessian is not positive definite even with strong damping")


@torch.no_grad()
def compensated_quantize(w: torch.Tensor, H: torch.Tensor, cfg, block: int = 64,
                         rounds: int = 1, scales: dict | None = None) -> torch.Tensor:
    """Fake-quantize w (outputs, inputs) given H = X^T X (inputs, inputs).

    cfg: WeightQuantConfig with w_scale_dir "in".
    scales: a dict that receives the final zp (K, S) and alpha (K, S, bits)."""
    if cfg.w_scale_dir != "in":
        raise ValueError("the compensated fit needs w_scale_dir 'in' "
                         "(one scale set per input channel)")
    N, K = w.shape
    G = N if not cfg.w_group_size or cfg.w_group_size >= N else cfg.w_group_size
    if N % G:
        raise ValueError(f"out_features {N} not a multiple of group size {G}")
    S = N // G
    H = H.float().clone()
    dead = H.diagonal() <= 0              # input channel never active in calibration
    H.diagonal()[dead] = 1.0
    order = H.diagonal().argsort(descending=True)
    W = w.float()[:, order]
    U = inverse_factor(H[order][:, order], cfg.w_damp)
    Q = torch.empty_like(W)
    zps, alphas = [], []
    for s in range(0, K, block):
        e = min(s + block, K)
        B = e - s
        W1 = W[:, s:e].clone()
        U1 = U[s:e, s:e]
        E = torch.empty_like(W1)
        zp = alpha = None
        if cfg.w_quant == "bcq":
            fit = bcq_fit(W1.T.reshape(B * S, G), cfg.w_bits, cfg.w_bcq_rounds,
                          init=cfg.w_bcq_init)
            zp = fit["zp"].reshape(B, S)
            alpha = fit["alpha"].reshape(B, S, -1)
        for i in range(B):
            start = None if zp is None else (zp[i], alpha[i])
            q, zp_i, alpha_i = fit_channel(W1[:, i].reshape(S, G), cfg.w_bits, cfg.w_quant,
                            start, rounds)
            q = q.reshape(N)
            zps.append(zp_i)
            alphas.append(alpha_i)
            err = (W1[:, i] - q) / U1[i, i]
            Q[:, s + i] = q
            E[:, i] = err
            W1[:, i + 1:] -= err[:, None] * U1[i, i + 1:][None, :]
        W[:, e:] -= E @ U[s:e, e:]
    out = torch.empty_like(Q)
    out[:, order] = Q
    if scales is not None:
        back = order.argsort()
        scales.update(zp=torch.stack(zps)[back], alpha=torch.stack(alphas)[back])
    return out.to(w.dtype)


class _Stop(Exception):
    pass


def _first_block_inputs(model, blocks, windows, device):
    """Inputs of the first transformer block for every calibration window."""
    got = []

    def hook(_m, args, kwargs):
        hidden = args[0] if args else kwargs["hidden_states"]
        rest = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        got.append((hidden.detach().cpu(), args[1:], rest))
        raise _Stop

    h = blocks[0].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        for ids in windows:
            try:
                model(ids.to(device), use_cache=False)
            except _Stop:
                pass
    finally:
        h.remove()
    return got


def _run_block(block, item, device):
    hidden, args, kwargs = item
    out = block(hidden.to(device), *args, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def find_blocks(model: nn.Module) -> tuple[str, nn.ModuleList]:
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and name.split(".")[-1] == "layers":
            return name, mod
    raise RuntimeError("no transformer block list ('...layers') found")


def _input_stages(block, item, device):
    """The block's linears in execution order, grouped by shared input
    (q/k/v see the same tensor, so one Hessian serves all three)."""
    calls, handles = [], []
    for name, m in block.named_modules():
        if isinstance(m, nn.Linear):
            handles.append(m.register_forward_pre_hook(
                lambda _m, a, name=name: calls.append((name, a[0].detach()))))
    try:
        _run_block(block, item, device)
    finally:
        for h in handles:
            h.remove()
    stages = []
    for name, x in calls:
        for names, x0 in stages:
            if x0.shape == x.shape and torch.equal(x0, x):
                names.append(name)
                break
        else:
            stages.append(([name], x))
    return [names for names, _ in stages]


@torch.no_grad()
def compensate_model(model: nn.Module, cfg, windows, verbose: bool = True) -> dict:
    """Quantize the linears of every transformer block, first block to last.

    windows: list of (1, T) token tensors. H of a linear is measured with
    everything before it already quantized, so later layers also see (and
    partly absorb) the error of earlier ones."""
    t0 = time.time()
    device = next(model.parameters()).device
    prefix, blocks = find_blocks(model)
    items = _first_block_inputs(model, blocks, windows, device)
    n, werr, wtot, oerr, otot = 0, 0.0, 0.0, 0.0, 0.0
    for bi, block in enumerate(blocks):
        mods = dict(block.named_modules())
        for names in _input_stages(block, items[0], device):
            K = mods[names[0]].in_features
            H = torch.zeros(K, K, device=device)

            def add(_m, a):
                x = a[0].reshape(-1, K).float()
                H.addmm_(x.T, x)

            h = mods[names[0]].register_forward_pre_hook(add)
            try:
                for it in items:
                    _run_block(block, it, device)
            finally:
                h.remove()
            for name in names:
                w = mods[name].weight.data
                sc = {}
                q = compensated_quantize(w, H, cfg, scales=sc)
                if sc["zp"].shape[1] == 1:      # one set for all outputs: what the LUT datapath reads
                    mods[name].lut_scales = (sc["zp"][:, 0], sc["alpha"][:, 0])
                d, wf = q.float() - w.float(), w.float()
                werr += d.pow(2).sum().item()
                wtot += wf.pow(2).sum().item()
                oerr += ((d @ H) * d).sum().item()
                otot += ((wf @ H) * wf).sum().item()
                mods[name].weight.data.copy_(q)
                n += 1
            del H
        items = [(_run_block(block, it, device).cpu(), it[1], it[2]) for it in items]
        if verbose:
            print(f"  weights: block {bi + 1}/{len(blocks)} done "
                  f"({time.time() - t0:.0f}s)", flush=True)
    summary = dict(n_layers=n, rel_mse=werr / max(wtot, 1e-30),
                   rel_out_mse=oerr / max(otot, 1e-30),
                   seconds=round(time.time() - t0, 1))
    if verbose:
        print(f"weights: {cfg.label()} on {n} linears, relative weight MSE "
              f"{summary['rel_mse']:.3e}, relative output MSE "
              f"{summary['rel_out_mse']:.3e} ({summary['seconds']}s)", flush=True)
    return summary
