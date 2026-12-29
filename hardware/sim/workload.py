"""B1: workload generator.

Turns (model shape, sequence lengths, bit widths) into the list of GEMMs
one decoder layer runs, for prefill and for one decode step, together
with the DRAM bytes each GEMM moves.

Vocabulary used everywhere in hardware/sim/:
  y[M x N] = a[M x K] @ w[K x N]
  a  = FP16 activations: they go through the LGU and become LUTs
  w  = binary-coded operand: weights (AW-GEMM), or K^T / V from the
       KV cache (AA-GEMM). It is stored as bit-planes.
  The reduction K is cut into groups of 4 (one LUT each). A group with
  b bit-planes needs b LUTs, so the reduction costs
      steps = sum over groups of (bit-planes of that group)
  "steps" is the unit the PE array works in: one step = one LUT
  consumed by a PE = 4 elements x 1 bit-plane.

All layers of a model are identical, so ops are generated for one layer
and the simulator multiplies by n_layers.
"""
from collections import Counter
from dataclasses import dataclass, replace
from math import ceil

from . import e12
from .models import FFN_NAMES


@dataclass
class GemmOp:
    name: str          # q_proj, fc1, qk, av, ...
    kind: str          # "AW" (activation x weight) or "AA" (activation x activation, i.e. attention)
    phase: str         # "prefill" or "decode"
    M: int             # activation rows (tokens; 1 in decode)
    K: int             # reduction length in elements
    N: int             # output columns
    steps: int         # LUT steps along the reduction (see module docstring)
    n_groups: int      # 4-element groups along K (= LUTs that need the zero-point term)
    count: int = 1     # identical instances (heads x tile pairs)
    dram_read: float = 0.0   # bytes, all instances together
    dram_write: float = 0.0  # bytes, all instances together
    scale_sets: int = 1        # sets of scales over the N outputs (1 unless quant.w_scale_group is set)
    bqu_key_vectors: int = 0   # head vectors the BQU quantizes on the key path
    bqu_value_vectors: int = 0  # ... and on the value path
    w_bytes: float = 0.0       # AW: DRAM bytes of the binary-coded weights of ONE instance (M5 re-fetch model)
    seg_extra: int = 0         # E1/E2 RTL (quant.e12_hw): extra OS-V read-outs per tile (segments - 1)
    fifo_scale: float = 1.0    # E1/E2 RTL: FIFO entry width / 4 bits per RAC
    logic_pj: float = 0.0      # E1/E2 RTL: energy of the added logic, all instances
    write_wait: float = 0.0    # E1 RTL: cycles the cache write takes longer (hardware/sim/e12.py write_cost)

    @property
    def macs(self):
        """Full-precision multiply-accumulates this op stands for (for TOPS)."""
        return self.M * self.K * self.N * self.count


# --- bit-plane bookkeeping --------------------------------------------------

def key_high_channels(head_dim, quant):
    return int(round(quant.as_bit_frac * head_dim))


def key_steps(head_dim, quant, g=4):
    """LUT steps for one q.k dot product over head_dim channels with AS-Bit."""
    n_groups = ceil(head_dim / g)
    n_high = key_high_channels(head_dim, quant)
    if quant.as_bit_layout == "packed":
        high_groups = ceil(n_high / g)
    elif quant.as_bit_layout == "scattered":
        high_groups = min(n_high, n_groups)
    else:
        raise ValueError(f"as_bit_layout must be packed or scattered, got {quant.as_bit_layout}")
    return high_groups * quant.k_bits_high + (n_groups - high_groups) * quant.k_bits


def key_bits_per_vector(head_dim, quant):
    """Stored bits of one key head vector (storage does not depend on layout)."""
    if quant.kv_fp16:
        return head_dim * 16
    n_high = key_high_channels(head_dim, quant)
    return n_high * quant.k_bits_high + (head_dim - n_high) * quant.k_bits


def value_bits_per_vector(head_dim, quant, scale_bits=16):
    """One value head vector: bit-planes + per-token zero point and step size.
    The alphas are delta x powers of two (Sec. IV-B), so only zp and delta are stored."""
    if quant.kv_fp16:
        return head_dim * 16
    return head_dim * quant.v_bits + 2 * scale_bits


def key_static_bits(head_dim, quant, scale_bits=16):
    """Offline per-channel key parameters of one KV head: alpha per bit-plane + zero point."""
    if quant.kv_fp16:
        return 0
    return head_dim * (quant.k_bits_high + 1) * scale_bits


def weight_scale_sets(N, quant):
    """Sets of weight scales over N outputs. The baselines (kv_fp16) scale after
    the multiplication or lookup and are charged one set."""
    if quant.kv_fp16 or not quant.w_scale_group:
        return 1
    return ceil(N / quant.w_scale_group)


def weight_bytes(K, N, quant, scale_bits=16):
    """BCQ weights: bit-planes + per input row and scale set one alpha per plane and a zero point."""
    return (K * N * quant.w_bits + weight_scale_sets(N, quant) * K * (quant.w_bits + 1) * scale_bits) / 8


# --- one decoder layer ------------------------------------------------------

def moe_expert_load(model, M):
    """MoE, batch 1: (experts that run, tokens per expert) for M tokens.
    Routing is assumed balanced: the M x top_k token-expert pairs spread
    evenly over the experts (ASSUMPTION; real routing is skewed)."""
    pairs = M * model.top_k
    used = min(model.n_experts, pairs)
    return used, ceil(pairs / used)


def _linear_ops(model, quant, hw, phase, M, kv_bytes_written, batch=1):
    g = hw.group_size
    ops = []
    for name, K, N in model.linear_layers():
        Mi, count = M, 1
        if model.is_moe and name in FFN_NAMES:
            count, Mi = moe_expert_load(model, M)   # one instance per expert that runs
        op = GemmOp(name, "AW", phase, Mi, K, N,
                    steps=ceil(K / g) * quant.w_bits, n_groups=ceil(K / g), count=count,
                    scale_sets=weight_scale_sets(N, quant))
        op.w_bytes = weight_bytes(K, N, quant, hw.weights_scale_bits)
        op.dram_read = count * op.w_bytes
        if hw.activations_in_dram:
            op.dram_read += count * Mi * K * hw.act_bits / 8
        if name in ("k_proj", "v_proj") and quant.kv_fp16:
            op.dram_write = kv_bytes_written[name]
        elif name in ("k_proj", "v_proj"):
            # Output goes through the BQU and is written to the KV cache quantized.
            op.dram_write = kv_bytes_written[name]
            vecs = M * model.n_kv_heads          # M already counts every request of the batch
            if name == "k_proj":
                op.bqu_key_vectors = vecs
            else:
                op.bqu_value_vectors = vecs
        elif hw.activations_in_dram:
            op.dram_write = count * Mi * N * hw.act_bits / 8
        ops.append(op)
    return ops


def _e1_write(ops, model, quant, hw, T, batch, decode):
    """E1 RTL: second BQU rounds and the longer cache writes, charged to k_proj and v_proj."""
    if e12.enabled(quant):
        for op in ops:
            if op.name in ("k_proj", "v_proj"):
                pj, cycles = e12.write_cost(hw, quant, op.name[0], T, decode)
                op.logic_pj += batch * model.n_kv_heads * pj
                op.write_wait += batch * model.n_kv_heads * cycles


def prefill_layer_ops(model, quant, hw, T, batch=1):
    """GEMMs of one decoder layer while prefilling T prompt tokens for each of
    `batch` requests (M5). The linear layers see all batch*T tokens at once and
    read their weights once; attention runs per request (count x batch)."""
    g, hd = hw.group_size, model.head_dim
    B = batch
    plan = quant                    # E1's plan as decode uses it
    extra = 0.0                     # planes written per token beyond the ones the prefill reads
    if quant.e1_prefill_planes is not None and not quant.kv_fp16:
        p = quant.e1_prefill_planes
        extra = max(0.0, quant.k_bits + e1_mean_plane_offset(quant, T) - p)
        quant = replace(quant, k_bits=p, v_bits=p, k_bits_high=p + quant.k_bits_high - quant.k_bits)
    k_vec = key_bits_per_vector(hd, quant)
    v_vec = value_bits_per_vector(hd, quant, hw.weights_scale_bits)
    kv_written = {
        "k_proj": B * T * model.n_kv_heads * (k_vec + hd * extra) / 8,
        "v_proj": B * T * model.n_kv_heads * (v_vec + hd * extra) / 8,
    }
    ops = _linear_ops(model, quant, hw, "prefill", B * T, kv_written)
    _e1_write(ops, model, plan, hw, T, B, decode=False)

    # FlashAttention: query tiles i x key/value tiles j, tile = 256 (Sec. V-C).
    tile = hw.flash_tile
    nt = ceil(T / tile)
    sizes = [min(tile, T - i * tile) for i in range(nt)]
    pairs = Counter()
    for i in range(nt):
        for j in range(nt):
            if hw.causal and j > i:
                continue
            pairs[(sizes[i], sizes[j])] += 1
    # Bytes of K and V the attention reads, per KV head (GQA: query heads of a
    # group are processed together, so K/V are fetched once per KV head).
    k_read = model.n_kv_heads * (key_static_bits(hd, quant, hw.weights_scale_bits) / 8)
    v_read = 0.0
    if hw.kv_tile_reuse_on_chip:
        k_read += model.n_kv_heads * T * k_vec / 8
        v_read += model.n_kv_heads * T * v_vec / 8
    else:
        for (mi, nj), c in pairs.items():
            k_read += model.n_kv_heads * c * nj * k_vec / 8
            v_read += model.n_kv_heads * c * nj * v_vec / 8

    q_bytes = T * model.n_heads * hd * hw.act_bits / 8
    first_qk = first_av = True
    for (mi, nj), c in sorted(pairs.items()):
        qk = GemmOp("qk", "AA", "prefill", mi, hd, nj,
                    steps=key_steps(hd, quant, g), n_groups=ceil(hd / g),
                    count=c * model.n_heads * B)
        av = GemmOp("av", "AA", "prefill", mi, nj, hd,
                    steps=ceil(nj / g) * quant.v_bits, n_groups=ceil(nj / g),
                    count=c * model.n_heads * B)
        if first_qk:  # attach the layer's attention traffic to the first op of each kind
            qk.dram_read = B * (k_read + (q_bytes if hw.activations_in_dram else 0))
            first_qk = False
        if first_av:
            av.dram_read = B * v_read
            av.dram_write = B * q_bytes if hw.activations_in_dram else 0  # attention output O
            first_av = False
        ops += [qk, av]
    return ops


def e1_mean_plane_offset(quant, T_ctx):
    """E1: mean extra planes (vs k_bits) over the T_ctx cached tokens seen by
    the newest query: sink tokens, recent windows (age < W), the rest old."""
    if not (quant.e1_sink_tokens or quant.e1_recent or quant.e1_old_planes is not None):
        return 0.0
    old = quant.e1_old_planes if quant.e1_old_planes is not None else quant.k_bits
    n_sink = min(quant.e1_sink_tokens, T_ctx)
    tot = n_sink * (quant.e1_sink_planes - quant.k_bits)
    rest = T_ctx - n_sink
    prev = 0
    for w, p in sorted(quant.e1_recent or [], key=lambda x: x[0]):
        n = max(0, min(w, rest) - prev)          # tokens with age in [prev, w)
        tot += n * (p - quant.k_bits)
        prev = max(prev, min(w, rest))
    tot += (rest - prev) * (old - quant.k_bits)
    return tot / T_ctx


def memory_footprint_bytes(model, quant, tokens, batch=1, scale_bits=16):
    """DRAM a run needs: the weights of every layer (all experts) and the KV cache of
    `batch` requests of `tokens` tokens. Embeddings and activations are left out."""
    w = sum(weight_bytes(K, N, quant, scale_bits) * (model.n_experts if model.is_moe and name in FFN_NAMES else 1)
            for name, K, N in model.linear_layers())
    hd = model.head_dim
    extra = 0.0 if quant.kv_fp16 else 2 * hd * e1_mean_plane_offset(quant, tokens)
    kv = tokens * model.n_kv_heads * (key_bits_per_vector(hd, quant)
                                      + value_bits_per_vector(hd, quant, scale_bits) + extra) / 8
    return model.n_layers * (w + batch * kv)


def decode_layer_ops(model, quant, hw, T_ctx, batch=1):
    """GEMMs of one decoder layer for one decode step. T_ctx = tokens in the
    KV cache after this step's token was appended. With batch > 1 (M5) the
    linear layers run M = batch tokens against one weight read; each request
    has its own KV cache, so attention is `batch` x the per-request work."""
    g, hd = hw.group_size, model.head_dim
    B = batch
    k_vec = key_bits_per_vector(hd, quant)
    v_vec = value_bits_per_vector(hd, quant, hw.weights_scale_bits)
    kv_written = {
        "k_proj": B * model.n_kv_heads * k_vec / 8,
        "v_proj": B * model.n_kv_heads * v_vec / 8,
    }
    ops = _linear_ops(model, quant, hw, "decode", B, kv_written)
    _e1_write(ops, model, quant, hw, 1, B, decode=True)
    q_bytes = model.n_heads * hd * hw.act_bits / 8
    qk = GemmOp("qk", "AA", "decode", 1, hd, T_ctx,
                steps=key_steps(hd, quant, g), n_groups=ceil(hd / g),
                count=model.n_heads)
    qk.dram_read = model.n_kv_heads * (T_ctx * k_vec + key_static_bits(hd, quant, hw.weights_scale_bits)) / 8
    av = GemmOp("av", "AA", "decode", 1, T_ctx, hd,
                steps=ceil(T_ctx / g) * quant.v_bits, n_groups=ceil(T_ctx / g),
                count=model.n_heads)
    av.dram_read = model.n_kv_heads * T_ctx * v_vec / 8
    d = e1_mean_plane_offset(quant, T_ctx) if not quant.kv_fp16 else 0.0
    if not quant.kv_fp16 and (d or quant.e3_v_skip or quant.e3_k_read_frac != 1.0):
        # E1 changes the planes per token; E3 reads only a fraction of the key
        # planes and skips V rows (planes and their per-token scales).
        k_planes = (k_vec + hd * d) * quant.e3_k_read_frac
        v_keep = 1.0 - quant.e3_v_skip
        qk.dram_read = model.n_kv_heads * (T_ctx * k_planes + key_static_bits(hd, quant, hw.weights_scale_bits)) / 8
        av.dram_read = model.n_kv_heads * T_ctx * (v_vec + hd * d) * v_keep / 8
        qk.steps = max(1, round((key_steps(hd, quant, g) + ceil(hd / g) * d) * quant.e3_k_read_frac))
        av.steps = max(1, round(ceil(T_ctx / g) * (quant.v_bits + d) * v_keep))
    att = [qk, av]
    if e12.enabled(quant):
        att = _e12_attention(model, quant, hw, T_ctx, qk, av)
    if hw.activations_in_dram:
        att[0].dram_read += q_bytes
        av.dram_write = q_bytes
    if B > 1:
        for op in att:
            op.count *= B
            op.dram_read *= B
            op.dram_write *= B
            op.logic_pj *= B
    return ops + att


def _e12_attention(model, quant, hw, T_ctx, qk, av):
    """E1 / E2 as the RTL does it (hardware/sim/e12.py): Q.K^T as a MAIN and a RING
    pass with every key plane read, segment read-outs, wider FIFO entries, and
    the energy of the added logic. qk / av come from decode_layer_ops."""
    g, hd = hw.group_size, model.head_dim
    d = e1_mean_plane_offset(quant, T_ctx)
    k_vec = key_bits_per_vector(hd, quant)
    qk.dram_read = model.n_kv_heads * (T_ctx * (k_vec + hd * d)
                                       + key_static_bits(hd, quant, hw.weights_scale_bits)) / 8
    out, steps_tot, cyc = [], 0, 0
    tile = hw.rows * hw.cols * hw.rac_per_pe
    for k, (n, steps, segs) in enumerate(e12.passes(hd, quant, T_ctx, g, key_steps)):
        op = GemmOp("qk" if k == 0 else "qk_ring", "AA", "decode", 1, hd, n, steps=steps,
                    n_groups=ceil(hd / g), count=model.n_heads, seg_extra=segs - 1,
                    fifo_scale=e12.FIFO_WIDTH)
        out.append(op)
        tiles = ceil(n / tile)
        steps_tot += tiles * steps
        cyc += tiles * (steps + segs * (hw.cols + hw.rac_per_pe + 5))
    out[0].dram_read = qk.dram_read
    av.fifo_scale = e12.FIFO_WIDTH
    kept = round(T_ctx * (1.0 - quant.e3_v_skip))
    out[0].logic_pj = model.n_heads * e12.logic_pj(hw, quant, T_ctx, kept, steps_tot, cyc, av.steps)
    return out + [av]
