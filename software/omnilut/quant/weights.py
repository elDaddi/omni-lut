"""A6: 4-bit weight quantization of the linear layers (fake quant, offline).

Omni-LUT runs the linear layers (AW-GEMM) with BCQ weights, row-wise scaled
(paper Sec. III, Fig. 7(b)), and evaluates W4 + KV4/KV3 in Table III. The
paper only says "a BCQ-based weight quantization strategy"; it gives no group
size or solver. Choices here (each one a config field):

  w_quant       "bcq"  BCQ with offset, Algorithm 1 (the same solver as the
                       keys: greedy init, alternating least squares / nearest
                       level), fitted on the weights themselves, so no
                       calibration data is needed.
                "rtn"  asymmetric min/max uniform (round to nearest). In
                       binary-coding form this is BC-UQ (A2 showed the two are
                       identical), so it is also the "BC-UQ weights" ablation.
  w_group_size  input channels that share one (zp, alpha) set per output row.
                128 is the usual choice for LUT-GEMM-style BCQ weights;
                None = one set per whole row (per-channel).
                With w_scale_dir "in": output channels that share one set per
                input channel (None = all of them).
  w_scale_dir   which axis the (zp, alpha) sets belong to.
                "out" (default, all paper-row configs so far): one set per
                       OUTPUT channel and group of input channels. That is the
                       LUT-GEMM / FIGLUT direction ("column-wise" in the
                       paper's A x W terms, Fig. 7(a)); it needs a multiply
                       after the lookup, which the Omni-LUT LGU does not have.
                "in":  one set per INPUT channel (a row of the reduction
                       axis) and block of w_group_size output channels: the
                       paper's "row-wise" direction (Fig. 7(b), Sec. IV-C),
                       the layout the LGU can fold into the table. A block of
                       128 output columns is what one PE row serves (in
                       OS-V each row then uses its own LGU). None is one
                       set per input channel over all outputs.

Each weight row W[o, :] is cut into groups of w_group_size consecutive input
channels; every group is one "row" for bcq_fit. Only nn.Linear layers inside
the transformer blocks (".layers." in the name) are quantized: embeddings,
the LM head and OPT's project_in/out stay FP16, as is usual for W4 results.

The fit runs in float32 on the weight's device, a chunk of rows at a time
(exact: a converged row is a fixed point of Algorithm 1, so chunking does not
change the result), and writes the dequantized weight back in place.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn as nn

from .bcq import bcq_fit
from .binary_coding import decode, optimal_encode
from .uniform import fake_quant_asym


@dataclass
class WeightQuantConfig:
    w_bits: int = 16                  # 16 = weights left in FP16
    w_quant: str = "bcq"              # "bcq" | "rtn"
    w_group_size: int | None = 128    # None = per output channel (whole row)
    w_bcq_rounds: int = 20
    w_bcq_init: str = "greedy"        # "greedy" (Algorithm 1) | "uniform" (start from BC-UQ) | "best"
    w_scale_dir: str = "out"          # "out" (per output row, groups of inputs) | "in" (per input row, LGU-compatible)
    w_scale_mant: int | None = None   # E10 (extension): BCQ alphas on an n-bit mantissa grid (None = off)
    w_fit: str = "plain"              # "plain" (weight error) | "comp" (output error, compensated)
    w_nsamples: int = 128             # comp: calibration windows
    w_seqlen: int = 2048              # comp: tokens per window
    w_damp: float = 0.01              # comp: Hessian damping, fraction of the mean diagonal
    w_refine: int = 0                 # comp: extra passes that refit every channel given all others
    w_tune: int = 0                   # comp: windows for the final end-to-end tuning of the scales
    w_tune_lr: float = 0.001          # comp: its step size, relative to the scales

    @property
    def enabled(self) -> bool:
        return self.w_bits < 16

    def label(self) -> str:
        if not self.enabled:
            return "W16"
        g = f"g{self.w_group_size}" if self.w_group_size else "gch"
        s = f"W{self.w_bits}-{self.w_quant}-{g}"
        if self.w_scale_dir != "out":
            s += f"-{self.w_scale_dir}"
        if self.w_quant == "bcq" and self.w_bcq_init != "greedy":
            s += f"-init{self.w_bcq_init}"
        if self.w_quant == "bcq" and self.w_bcq_rounds != 20:
            s += f"-r{self.w_bcq_rounds}"
        if self.w_scale_mant is not None:
            s += f"-wm{self.w_scale_mant}"
        if self.w_fit != "plain":
            s += f"-{self.w_fit}{self.w_nsamples}"
            if self.w_damp != 0.01:
                s += f"-d{self.w_damp:g}"
            if self.w_refine:
                s += f"-ref{self.w_refine}"
            if self.w_tune:
                s += f"-tune{self.w_tune}"
                if self.w_tune_lr != 0.001:
                    s += f"-lr{self.w_tune_lr:g}"
        return s


WEIGHT_FIELDS = tuple(WeightQuantConfig.__dataclass_fields__)


def split_config(d: dict):
    """Split a YAML/CLI entry into (weight-config kwargs, the rest)."""
    w = {k: v for k, v in d.items() if k in WEIGHT_FIELDS}
    rest = {k: v for k, v in d.items() if k not in WEIGHT_FIELDS}
    return w, rest


def target_linears(model: nn.Module):
    """(name, module) of every nn.Linear inside the transformer blocks."""
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and ".layers." in f".{name}.":
            yield name, mod


def _rows(w: torch.Tensor, group_size: int | None) -> torch.Tensor:
    out_f, in_f = w.shape
    g = in_f if not group_size or group_size >= in_f else group_size
    if in_f % g:
        raise ValueError(f"in_features {in_f} not a multiple of group size {g}")
    return w.reshape(out_f * (in_f // g), g)


def bcq_quantize_rows(x: torch.Tensor, bits: int, rounds: int = 20,
                      chunk_elems: int = 1 << 22, init: str = "greedy",
                      mant: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """BCQ (Algorithm 1, with offset) on every row of x (R, N), in chunks.

    mant (E10, extension): alphas on an n-bit mantissa grid, refit as for
    the keys (outliers.constrain_alpha: encode -> LS -> round, keep best).
    Returns (dequantized rows, per-row MSE)."""
    out = torch.empty_like(x)
    mse = torch.empty(x.shape[0], device=x.device)
    step = max(1, chunk_elems // x.shape[1])
    for s in range(0, x.shape[0], step):
        xs = x[s:s + step]
        fit = bcq_fit(xs, bits, rounds=rounds, init=init)
        alpha = fit["alpha"]
        if mant is not None:
            from .outliers import constrain_alpha
            alpha = constrain_alpha(xs.T, fit["zp"], alpha, mant, refit=True)
        signs = optimal_encode(xs, fit["zp"], alpha)
        y = decode(signs, fit["zp"][:, None], alpha[:, None, :])
        out[s:s + step] = y
        mse[s:s + step] = fit["mse"] if mant is None else (xs - y).pow(2).mean(1)
    return out, mse


def _out_dir(cfg: WeightQuantConfig) -> WeightQuantConfig:
    from dataclasses import replace
    return replace(cfg, w_scale_dir="out")


@torch.no_grad()
def quantize_weight(w: torch.Tensor, cfg: WeightQuantConfig) -> torch.Tensor:
    """Fake-quantize one weight matrix (out, in); returns a new tensor."""
    if cfg.w_scale_dir == "in":
        # Quantize W^T (in, out): every input channel is a row, cut into
        # blocks of w_group_size output channels.
        return quantize_weight(w.T.contiguous(), _out_dir(cfg)).T.contiguous()
    if cfg.w_scale_dir != "out":
        raise ValueError(f"unknown w_scale_dir {cfg.w_scale_dir!r}")
    x = _rows(w.float(), cfg.w_group_size)
    if cfg.w_quant == "rtn":
        if cfg.w_scale_mant is not None:
            raise ValueError("w_scale_mant (E10) needs w_quant bcq")
        q = fake_quant_asym(x, cfg.w_bits, dim=-1)
    elif cfg.w_quant == "bcq":
        q, _ = bcq_quantize_rows(x, cfg.w_bits, cfg.w_bcq_rounds, init=cfg.w_bcq_init,
                                 mant=cfg.w_scale_mant)
    else:
        raise ValueError(f"unknown w_quant {cfg.w_quant!r}")
    return q.reshape(w.shape).to(w.dtype)


@torch.no_grad()
def quantize_model_weights(model: nn.Module, cfg: WeightQuantConfig,
                           verbose: bool = True, windows=None,
                           tune_windows=None) -> dict:
    """Quantize all target linears in place. Returns a small summary.

    windows: calibration token windows, needed for w_fit "comp" only;
    tune_windows: further ones, needed for w_tune only."""
    if not cfg.enabled:
        return dict(n_layers=0)
    if cfg.w_fit == "comp":
        if cfg.w_scale_mant is not None:
            raise ValueError("w_scale_mant (E10) works with w_fit 'plain' only")
        from .compensate import compensate_model
        if windows is None:
            raise ValueError("w_fit 'comp' needs calibration windows")
        return compensate_model(model, cfg, windows, verbose, tune_windows)
    if cfg.w_fit != "plain":
        raise ValueError(f"unknown w_fit {cfg.w_fit!r}")
    t0 = time.time()
    n, err, tot = 0, 0.0, 0.0
    for name, lin in target_linears(model):
        w = lin.weight.data
        q = quantize_weight(w, cfg)
        err += (q.float() - w.float()).pow(2).sum().item()
        tot += w.float().pow(2).sum().item()
        lin.weight.data.copy_(q)
        n += 1
        if verbose and n % 24 == 0:
            print(f"  weights: {n} layers quantized ({time.time() - t0:.0f}s)", flush=True)
    if n == 0:
        raise RuntimeError("no linear layers found to quantize")
    summary = dict(n_layers=n, rel_mse=err / max(tot, 1e-30),
                   seconds=round(time.time() - t0, 1))
    if verbose:
        print(f"weights: {cfg.label()} on {n} linears, relative MSE "
              f"{summary['rel_mse']:.3e} ({summary['seconds']}s)", flush=True)
    return summary
