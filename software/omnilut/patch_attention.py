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
Swapped split (study, not in the paper; mode "omni"): scales that stay
constant along each matmul's reduction, so the LUT can be built from q or p
alone and every scale applied after the lookup:
  k_quant  "bcuq_tok"  online per-token BC-UQ keys, one (zp, delta) per token
                       and group of k_group_size channels (default: one head)
  v_quant  "bcuq_chan" per-channel BC-UQ values over blocks of v_group_size
                       tokens (default 128); the last T mod block tokens stay
                       FP16 (the V-tail of KIVI/SALUT) when v_tail_fp is set
  k_rotate / v_rotate  "hadamard" | "rand_hadamard": quantize x R per head and
                       rotate back (omnilut.quant.rotation). Exact for
                       attention; R folds into W_q/W_k (OPT) or W_v/W_o.
Prefill caveat: a streaming cache would hold the newest (< block) tokens in
FP16 for every query; this fake-quant quantizes all full blocks of the 2048
sequence, which is pessimistic for values.

The calibrated key paths need per-layer parameters: pass key_quantizers
(layer name -> callable) to KVHook; omnilut.calib.keys builds them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

from omnilut.quant.bcuq import fake_quant_bcuq
from omnilut.quant.rotation import ROTATIONS, rotated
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
    bcq_init: str = "greedy"      # "greedy" (paper) | "uniform" | "best" (both, keep lower MSE) | "best_bea" (same, MSE through the BEA)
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
    # --- swapped split + rotation (study, see module docstring) ---
    k_rotate: str = "none"        # "none" | "hadamard" | "rand_hadamard"
    v_rotate: str = "none"
    rot_seed: int = 0             # random signs for rand_hadamard
    v_tail_fp: bool = True        # bcuq_chan: keep the last T mod block tokens FP16
    head_dim: int | None = None   # inferred from the model when None
    # --- extension go/no-go studies (not in the paper; all off by default) ---
    # E1 elastic bit-planes per token (omnilut.elastic). Planes are absolute,
    # counted against k_bits (k_bits == v_bits): a tier of p planes gives keys
    # bits_c + (p - k_bits) and values v_bits + (p - k_bits) planes.
    e1: bool = False
    e1_sink_tokens: int = 0       # first n positions get e1_sink_planes
    e1_sink_planes: int = 8
    e1_recent: list | None = None     # [[window, planes], ...]: age < window -> planes
    e1_old_planes: int | None = None  # tokens older than every window (default k_bits)
    # Generation with a prompt, as the hardware runs it: the first e1_prompt_tokens
    # queries are the prefill and read e1_prefill_planes (default k_bits) planes of
    # every key and value; the tiers above (and E2) start with the decode queries after
    # them. 0 = every query is a decode query (the reported perplexity rows).
    e1_prompt_tokens: int = 0
    e1_prefill_planes: int | None = None
    # E3 as V-row skipping (omnilut.elastic): drop a token after key plane j
    # when its certified upper score is tau below the best lower score; it then
    # leaves the softmax and P.V. e3_mass_cap: certified dropped mass per query.
    e3_tau: float | None = None
    e3_mass_cap: float | None = None
    # Which scores the drop test compares. "bound": partial scores and what the
    # unread planes can still add, as above. "final": every key plane is read
    # first, then a token is dropped when score < best score - e3_tau.
    e3_rule: str = "bound"
    # E7 part 4: drop the key zero-point from QK^T (q.zp is the same for every
    # token, so softmax cancels it exactly; perplexity must not change).
    k_drop_zp: bool = False
    # E7 part 1 (level-2 objective, diagonal): fit the BCQ key alphas with
    # per-token, per-channel weights w[t,c] = sum_q p[q,t] q_c^2 from the FP
    # calibration pass (needs calibration with attention weights, done
    # automatically). k_fit_mix blends with the plain fit: w' = (1-m) + m w/mean(w).
    k_fit_weight: str = "none"    # "none" | "attn"
    k_fit_mix: float = 1.0
    # E9 dense-and-sparse KV (omnilut.quant.outliers): per token, this many
    # elements of each group stay exact (FP16 residual + index, corrected on
    # the LGU/RAC); the dense code is fitted over the range without them.
    e9_v_slots: int = 0           # per v_group_size channels (v_quant bcuq)
    e9_k_slots: int = 0           # per e9_k_group channels (calibrated keys)
    e9_k_group: int = 64          # 64 = one OPT head
    # E10 multiplier-light LGU: scales limited to n mantissa bits (0 = power
    # of two). Keys: alphas rounded offline (BCQ re-encodes and refits);
    # values: the BQU rounds each token's step before encoding.
    k_scale_mant: int | None = None
    v_scale_mant: int | None = None
    # E7 part 3 (omnilut.quant.vclip): value range shrunk by v_clip around the
    # midpoint (one constant in the TSE); "mse" = per-token best of a grid
    # (ceiling for any offline per-head clip). None = off.
    v_clip: float | str | None = None
    # S3 static mixed-plane baseline for E1: s3_hi_layers layers get one more
    # plane for keys and values (k_bits+1, v_bits+1). s3_rank picks them:
    # "score" = largest calibration score-error reduction sum_c E[q_c^2] dMSE_c
    # (AS-Bit's rule at layer level), "first" = the first layers. s3_names is
    # filled in by the runner (not part of the label).
    s3_hi_layers: int = 0
    s3_rank: str = "score"
    s3_unit: str = "layer"        # "layer" | "head": s3_hi_layers counts heads then
    s3_names: list | None = None  # layer names, or {layer name: [head, ...]} for heads
    # E6 prompt-adapted key scales (omnilut.quant.e6_adapt): keep the offline
    # key shape, rescale each channel's alphas by the prompt's spread over its
    # first e6_tokens tokens (0 = whole sequence, oracle) after e6_skip sink
    # positions, relative to calibration. None = off.
    e6_tokens: int | None = None
    e6_skip: int = 1
    e6_stat: str = "std"          # "std" | "range"
    e6_center: str = "calib"      # "calib" (keep zp) | "prompt" (shift zp too)
    e6_pool: str = "channel"      # "channel" | "head" (median scale per head)
    e6_clamp: float | None = 2.0  # scales limited to [1/clamp, clamp]
    # reference: "all" calibration rows, or "pos" = only calibration rows at
    # the prompt window's positions [e6_skip, e6_skip + e6_tokens)
    e6_ref: str = "all"
    # control: one static scale for all channels and prompts (no adaptation;
    # tests whether a gain is just a wider offline range)
    e6_fixed: float | None = None
    # E3 in the READMEs (code E4): arithmetic of the lookup tables, simulated for
    # every Q.K^T and P.V, and for the weight layers when the weights are 4-bit
    # with one scale set per input channel (omnilut.lut.batched).
    # "int": integer entries of e4_bits bits, 32-bit integer accumulators;
    # "fp16": the paper's FP16 entries, FP32 accumulators; "exact": the same
    # code path without datapath rounding. None: ordinary matmuls.
    e4_lut: str | None = None
    e4_bits: int = 24

    def __post_init__(self):
        if self.mode == "uniform":
            self.k_quant = self.v_quant = "uniform"
        for r in (self.k_rotate, self.v_rotate):
            if r not in ROTATIONS:
                raise ValueError(f"unknown rotation {r!r}")
        if self.k_rotate != "none" and self.k_quant in CALIBRATED_K:
            raise ValueError("k_rotate needs an online key quantizer "
                             "(calibration is done on unrotated keys)")
        if self.k_fit_weight not in ("none", "attn"):
            raise ValueError(f"unknown k_fit_weight {self.k_fit_weight!r}")
        if self.k_fit_weight != "none" and self.k_quant != "bcq":
            raise ValueError("k_fit_weight applies to BCQ keys only")
        if self.k_drop_zp and not self.needs_calibration:
            raise ValueError("k_drop_zp needs calibrated keys")
        if self.e1 or self.e3_tau is not None:
            if self.mode != "omni" or not self.needs_calibration or self.v_quant != "bcuq":
                raise ValueError("e1/e3 need mode omni, calibrated keys and v_quant bcuq")
            if self.k_bits != self.v_bits:
                raise ValueError("e1 needs k_bits == v_bits")
            if self.fp_first_tokens or self.v_rotate != "none":
                raise ValueError("e1 does not combine with fp_first_tokens or rotation")
            self.e1_recent = [list(map(int, x)) for x in (self.e1_recent or [])]
        if self.e1_prompt_tokens and not self.e1:
            raise ValueError("e1_prompt_tokens needs e1")
        if self.e1_prompt_tokens and self.e4_lut is not None:
            raise ValueError("e1_prompt_tokens does not combine with e4_lut")
        if self.e3_rule not in ("bound", "final"):
            raise ValueError(f"unknown e3_rule {self.e3_rule!r}")
        if self.e3_rule == "final" and (self.e3_tau is None or self.e3_mass_cap is not None):
            raise ValueError("e3_rule final needs e3_tau and takes no e3_mass_cap")
        if self.e9_v_slots or self.v_scale_mant is not None:
            if self.mode != "omni" or self.v_quant != "bcuq":
                raise ValueError("e9_v_slots / v_scale_mant need mode omni, v_quant bcuq")
        if self.e9_k_slots or self.k_scale_mant is not None:
            if not self.needs_calibration:
                raise ValueError("e9_k_slots / k_scale_mant need calibrated keys")
            if self.k_fit_weight != "none" or self.k_drop_zp:
                raise ValueError("e9/e10 keys do not combine with k_fit_weight or k_drop_zp")
        if self.v_clip is not None:
            if self.mode != "omni" or self.v_quant != "bcuq":
                raise ValueError("v_clip needs mode omni, v_quant bcuq")
            if (self.e1 or self.e3_tau is not None or self.e9_v_slots
                    or self.v_scale_mant is not None):
                raise ValueError("v_clip does not combine with e1/e3/e9/v_scale_mant yet")
            if self.v_clip != "mse" and not 0 < float(self.v_clip) <= 1:
                raise ValueError("v_clip must be in (0, 1] or 'mse'")
        if self.s3_hi_layers:
            if not self.needs_calibration or self.v_quant != "bcuq":
                raise ValueError("s3 needs calibrated keys and v_quant bcuq")
            if self.s3_unit not in ("layer", "head"):
                raise ValueError(f"unknown s3_unit {self.s3_unit!r}")
            if self.s3_rank not in ("score", "first"):
                raise ValueError(f"unknown s3_rank {self.s3_rank!r}")
            if (self.e1 or self.e3_tau is not None or self.e9_v_slots or self.e9_k_slots
                    or self.k_scale_mant is not None or self.v_scale_mant is not None
                    or self.v_clip is not None or self.k_fit_weight != "none"):
                raise ValueError("s3 does not combine with e1/e3/e9/e10/v_clip/k_fit_weight")
        if self.e6_tokens is not None:
            if not self.needs_calibration:
                raise ValueError("e6 needs calibrated keys")
            if (self.e1 or self.e3_tau is not None or self.e9_k_slots
                    or self.k_scale_mant is not None or self.k_drop_zp
                    or self.k_fit_weight != "none"):
                raise ValueError("e6 does not combine with e1/e3/e9 keys/e10 keys/"
                                 "k_drop_zp/k_fit_weight")
            if (self.e6_stat not in ("std", "range") or self.e6_center not in ("calib", "prompt")
                    or self.e6_pool not in ("channel", "head") or self.e6_ref not in ("all", "pos")):
                raise ValueError("unknown e6_stat / e6_center / e6_pool")
        if self.e4_lut is not None:
            if self.e4_lut not in ("exact", "fp16", "int"):
                raise ValueError(f"unknown e4_lut {self.e4_lut!r}")
            if self.mode != "omni" or not self.needs_calibration or self.v_quant != "bcuq":
                raise ValueError("e4_lut needs mode omni, calibrated keys and v_quant bcuq")
            if (self.fp_first_tokens or self.v_rotate != "none" or self.e9_v_slots or self.e9_k_slots
                    or self.k_scale_mant is not None or self.v_scale_mant is not None
                    or self.v_clip is not None or self.s3_hi_layers or self.k_drop_zp
                    or self.e6_tokens is not None):
                raise ValueError("e4_lut combines with e1 and e3 only")
        if (self.e9_v_slots or self.e9_k_slots or self.k_scale_mant is not None
                or self.v_scale_mant is not None) and (self.e1 or self.e3_tau is not None):
            raise ValueError("e9/e10 do not combine with e1/e3 yet")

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
        if self.k_quant == "bcuq_tok":
            s += f"g{self.k_group_size or 'head'}"
        if self.k_rotate != "none":
            s += "-rotK" if self.k_rotate == "hadamard" else "-rrotK"
        if self.k_quant in CALIBRATED_K:
            s += f"-{self.k_encoder}"
        if self.k_quant == "bcq" and self.bcq_init != "greedy":
            s += f"-init{self.bcq_init}"
        if self.k_quant == "bcq" and self.bcq_offset != "joint":
            s += f"-zp{self.bcq_offset}"
        if self.k_quant in ("bcq", "bcq_range") and self.bcq_rounds != 20:
            s += f"-r{self.bcq_rounds}"
        if self.as_bit_frac and self.k_quant in CALIBRATED_K:
            s += f"-as{round(self.as_bit_frac * 100)}"
            if self.as_bit_high and self.as_bit_high != self.k_bits + 1:
                s += f"h{self.as_bit_high}"
            if self.as_bit_score != "attention":
                s += f"{self.as_bit_score}"
        s += f"-v{self.v_quant}"
        if self.v_quant == "bcuq_chan":
            s += f"b{self.v_group_size or 128}" + ("" if self.v_tail_fp else "-notail")
        elif self.v_group_size and self.v_quant != "none":
            s += f"g{self.v_group_size}"
        if self.v_rotate != "none":
            s += "-rotV" if self.v_rotate == "hadamard" else "-rrotV"
        if self.fp_first_tokens:
            s += f"-fp{self.fp_first_tokens}"
        if self.key_rope == "post":
            s += "-kpostrope"
        if self.k_fit_weight == "attn":
            s += "-aw" + ("" if self.k_fit_mix == 1.0 else f"{self.k_fit_mix:g}")
        if self.k_drop_zp:
            s += "-nozp"
        if self.e9_k_slots:
            s += f"-e9k{self.e9_k_slots}" + ("" if self.e9_k_group == 64
                                             else f"g{self.e9_k_group}")
        if self.e9_v_slots:
            s += f"-e9v{self.e9_v_slots}"
        if self.k_scale_mant is not None:
            s += f"-km{self.k_scale_mant}"
        if self.v_scale_mant is not None:
            s += f"-vm{self.v_scale_mant}"
        if self.s3_hi_layers:
            s += f"-s3{self.s3_rank}{self.s3_hi_layers}" + ("h" if self.s3_unit == "head" else "")
        if self.v_clip is not None:
            s += "-vclip" + (self.v_clip if self.v_clip == "mse" else f"{float(self.v_clip):g}")
        if self.e6_tokens is not None:
            if self.e6_fixed is not None:
                return s + f"-e6fix{self.e6_fixed:g}"
            s += f"-e6{self.e6_stat}{self.e6_tokens or 'all'}"
            s += "c" if self.e6_center == "prompt" else ""
            s += "h" if self.e6_pool == "head" else ""
            s += "p" if self.e6_ref == "pos" else ""
            s += "" if self.e6_skip == 1 else f"-sk{self.e6_skip}"
            s += "" if self.e6_clamp == 2.0 else f"-cl{self.e6_clamp or 0:g}"
        if self.e3_tau is not None:
            s += f"-e3t{self.e3_tau:g}" + ("" if self.e3_mass_cap is None
                                           else f"c{self.e3_mass_cap:g}")
            s += "final" if self.e3_rule == "final" else ""
        if self.e1:
            s += "-e1"
            if self.e1_sink_tokens:
                s += f"-s{self.e1_sink_tokens}x{self.e1_sink_planes}"
            for w, p in self.e1_recent or []:
                s += f"-r{w}x{p}"
            if self.e1_old_planes is not None and self.e1_old_planes != self.k_bits:
                s += f"-o{self.e1_old_planes}"
            if self.e1_prefill_planes not in (None, self.k_bits):
                s += f"-p{self.e1_prefill_planes}"
            if self.e1_prompt_tokens:
                s += f"-prompt{self.e1_prompt_tokens}"
        if self.e4_lut is not None:
            s += f"-lut{self.e4_lut}" + (str(self.e4_bits) if self.e4_lut == "int" else "")
        return s


def _key_quantizer(cfg: KVQuantConfig) -> Callable[[torch.Tensor], torch.Tensor]:
    # x: (B, T, C). Per channel = stats over tokens = dim 1.
    if cfg.k_quant == "uniform":
        return lambda x: fake_quant_asym(x, cfg.k_bits, dim=1, group_size=cfg.k_group_size)
    if cfg.k_quant == "bcuq_dyn":
        return lambda x: fake_quant_bcuq(x, cfg.k_bits, dim=1, group_size=cfg.k_group_size)
    if cfg.k_quant == "bcuq_tok":     # per token: stats over channels, one group per head
        g = cfg.k_group_size or cfg.head_dim
        return lambda x: fake_quant_bcuq(x, cfg.k_bits, dim=-1, group_size=g)
    raise ValueError(f"k_quant {cfg.k_quant!r} needs per-layer calibrated quantizers")


def _value_quantizer(cfg: KVQuantConfig) -> Callable[[torch.Tensor], torch.Tensor]:
    # x: (B, T, C). Per token = stats over channels = dim -1.
    if cfg.v_quant == "uniform":
        return lambda x: fake_quant_asym(x, cfg.v_bits, dim=-1, group_size=cfg.v_group_size)
    if cfg.v_quant == "bcuq" and (cfg.e9_v_slots or cfg.v_scale_mant is not None):
        from omnilut.quant.outliers import fake_quant_bcuq_ext
        return lambda x: fake_quant_bcuq_ext(x, cfg.v_bits, cfg.v_group_size,
                                             cfg.e9_v_slots, cfg.v_scale_mant)
    if cfg.v_quant == "bcuq" and cfg.v_clip is not None:
        from omnilut.quant.vclip import fake_quant_bcuq_clip
        return lambda x: fake_quant_bcuq_clip(x, cfg.v_bits, cfg.v_group_size, cfg.v_clip)
    if cfg.v_quant == "bcuq":
        return lambda x: fake_quant_bcuq(x, cfg.v_bits, dim=-1, group_size=cfg.v_group_size)
    if cfg.v_quant == "bcuq_chan":
        blk = cfg.v_group_size or 128

        def vq(x):
            # Per channel over blocks of blk tokens; dim 1 is tokens.
            n = x.shape[1] - x.shape[1] % blk if cfg.v_tail_fp else x.shape[1]
            if n <= 0:
                return x
            q = fake_quant_bcuq(x[:, :n], cfg.v_bits, dim=1, group_size=blk)
            return torch.cat([q, x[:, n:]], dim=1) if n < x.shape[1] else q
        return vq
    if cfg.v_quant == "none":       # values left in full precision (key-only studies, e.g. Fig. 4)
        return lambda x: x
    raise ValueError(f"unknown v_quant {cfg.v_quant!r}")


def _drop_zp(q):
    """E7 part 4: keys without their zero point. Every score loses q.zp, the
    same for all tokens of a query, so softmax (and the model) is unchanged."""
    def f(x):
        return (q(x).float() - q.zp.to(x.device).float()).to(x.dtype)
    return f


def _mix_heads(q_lo, q_hi, heads, head_dim):
    """S3 per head: channels of the listed heads use q_hi, the rest q_lo
    (per-token value groups must not span heads)."""
    def f(x):
        m = torch.zeros(x.shape[-1], dtype=torch.bool, device=x.device)
        for h in heads:
            m[h * head_dim:(h + 1) * head_dim] = True
        return torch.where(m, q_hi(x), q_lo(x))
    return f


def infer_head_dim(model: nn.Module) -> int | None:
    c = getattr(model, "config", None)
    if c is None:
        return None
    d = getattr(c, "head_dim", None)
    if d:
        return int(d)
    h, n = getattr(c, "hidden_size", None), getattr(c, "num_attention_heads", None)
    return h // n if h and n else None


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
                 key_quantizers: dict | None = None, key_ext: dict | None = None):
        self.model = model
        self.cfg = cfg
        self.key_quantizers = key_quantizers
        self.key_ext = key_ext          # E1: per-layer key extension alphas
        self.handles = []
        self.n_blocks = 0
        self._stack = None
        self.e6_log = []                # E6: per (layer, prompt) scale statistics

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
        if self.cfg.head_dim is None:
            self.cfg.head_dim = infer_head_dim(self.model)
        if self.cfg.e1 or self.cfg.e3_tau is not None or self.cfg.e4_lut is not None:
            from omnilut.elastic import ElasticAttention, tier_offsets
            if self.key_quantizers is None:
                raise ValueError("e1 needs key_quantizers")
            ext = self.key_ext or {n: getattr(q, "ext", None)
                                   for n, q in self.key_quantizers.items()}
            need = max(0, max(tier_offsets(self.cfg).values()))
            for n, q in self.key_quantizers.items():
                if ext.get(n) is None:
                    if need:
                        raise ValueError("e1 with extra planes needs key extension "
                                         "alphas (omnilut.elastic.key_extension)")
                    ext[n] = torch.zeros(q.channels, 0)
                elif ext[n].shape[1] < need:
                    raise ValueError(f"key extension has {ext[n].shape[1]} planes, need {need}")
            self._stack = ElasticAttention(self.model, self.cfg, self.key_quantizers, ext)
            self._stack.__enter__()
            self.n_blocks = len(self._stack.handles)
            return self
        if self.cfg.mode == "identity":
            kq = vq = (lambda x: x)
        elif self.cfg.mode in ("uniform", "omni"):
            vq = rotated(_value_quantizer(self.cfg), self.cfg.v_rotate,
                         self.cfg.head_dim, self.cfg.rot_seed + 1)
            if self.cfg.needs_calibration:
                if self.key_quantizers is None:
                    raise ValueError(f"k_quant {self.cfg.k_quant!r} needs key_quantizers")
                kq = None
            else:
                kq = rotated(_key_quantizer(self.cfg), self.cfg.k_rotate,
                             self.cfg.head_dim, self.cfg.rot_seed)
        else:
            raise ValueError(f"unknown mode {self.cfg.mode!r}")
        post = self.cfg.key_rope == "post"
        if self.cfg.key_rope not in ("pre", "post"):
            raise ValueError(f"unknown key_rope {self.cfg.key_rope!r}")
        k_hooks = {}
        for name, k, v in find_kv_projections(self.model):
            kq_layer = kq if kq is not None else self.key_quantizers[name]
            if kq is None and self.cfg.k_drop_zp:
                kq_layer = _drop_zp(kq_layer)
            if kq is None and self.cfg.e6_tokens is not None:
                from omnilut.quant.e6_adapt import PromptAdaptedKey
                if getattr(kq_layer, "e6_ref", None) is None:
                    raise ValueError("e6 needs reference stats on the key quantizers "
                                     "(runner.key_quantizers_for)")
                c = self.cfg
                kq_layer = PromptAdaptedKey(kq_layer, kq_layer.e6_ref, c.e6_tokens, c.e6_skip,
                                            c.e6_stat, c.e6_center, c.e6_pool, c.e6_clamp,
                                            c.head_dim, self.e6_log, c.e6_fixed)
            if kq is None and self.cfg.e9_k_slots:
                from omnilut.quant.outliers import with_key_outliers
                kq_layer = with_key_outliers(kq_layer, self.cfg.e9_k_slots,
                                             self.cfg.e9_k_group)
            if post:
                k_hooks[name] = self._wrap(kq_layer)
            else:
                self.handles.append(k.register_forward_hook(self._wrap(kq_layer)))
            vq_layer = vq
            if self.cfg.s3_hi_layers and name in (self.cfg.s3_names or []):
                from dataclasses import replace as _replace
                vq_hi = _value_quantizer(_replace(self.cfg, v_bits=self.cfg.v_bits + 1,
                                                  s3_hi_layers=0, s3_names=None))
                if self.cfg.s3_unit == "head":
                    vq_layer = _mix_heads(vq, vq_hi, self.cfg.s3_names[name], self.cfg.head_dim)
                else:
                    vq_layer = vq_hi
            self.handles.append(v.register_forward_hook(self._wrap(vq_layer)))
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
            if hasattr(self._stack, "e3_summary"):
                self.e3 = self._stack.e3_summary()
                self.e4 = self._stack.e4_summary()
            self._stack.close()
            self._stack = None
        return False
