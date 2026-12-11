"""Non-GEMM operators on the vector processing unit (VPU), for end-to-end
latency and energy (paper Sec. VI-C, Fig. 14).

The paper only says that Softmax, LayerNorm, RoPE etc. run on "a common
VPU that is identical across all designs". It gives no VPU width, clock or
energy, so everything here is an ASSUMPTION, kept simple and the same for
every design (FPE, FIGLUT, Omni-LUT), as in the paper:

  * vpu_lanes FP16 element-ops per cycle at the array clock (500 MHz);
  * per element, a fixed number of element-ops (table below);
  * each element is read from and written back to the on-chip buffer once
    per operator (SRAM energy), nothing goes to DRAM (the operators are
    fused with the GEMM that produces or consumes their data);
  * the VPU does not overlap with the GEMM engine: its time adds to the
    end-to-end latency.

Element-ops per element (exp counted as one op on a special-function lane):
  softmax       5   max, subtract, exp, sum, scale   (over all attention scores)
  layernorm     5   mean, variance, normalize, scale, shift   (2 per layer)
  residual add  1                                    (2 per layer)
  activation    1   ReLU (OPT);  5 for SiLU(gate) * up (LLaMA-style)
  rope          3   per Q and K element (models with rotary embeddings)
"""
from dataclasses import dataclass

OPS = {"softmax": 5, "layernorm": 5, "residual": 1, "relu": 1, "silu_mul": 5, "rope": 3}


@dataclass
class VpuWork:
    elements: float = 0.0   # elements touched (one SRAM read + write each)
    ops: float = 0.0        # element-ops

    def add(self, elements, ops_per_element):
        self.elements += elements
        self.ops += elements * ops_per_element


def _token_ops(model, M, w):
    """Per-token operators of one layer for M tokens."""
    d = model.d_model
    w.add(2 * M * d, OPS["layernorm"])
    w.add(2 * M * d, OPS["residual"])
    ffn = model.d_ffn * (model.top_k if model.is_moe else 1)
    w.add(M * ffn, OPS["silu_mul"] if model.ffn_gated else OPS["relu"])
    if model.has_rope:
        w.add(M * (model.n_heads + model.n_kv_heads) * model.head_dim, OPS["rope"])


def prefill_layer(model, T, causal=True):
    w = VpuWork()
    _token_ops(model, T, w)
    scores = T * (T + 1) / 2 if causal else T * T
    w.add(model.n_heads * scores, OPS["softmax"])
    return w


def decode_layer(model, T_ctx):
    w = VpuWork()
    _token_ops(model, 1, w)
    w.add(model.n_heads * T_ctx, OPS["softmax"])
    return w


def cycles(work, hw):
    return work.ops / hw.vpu_lanes


def energy_pj(work, e):
    """Element-ops at the vpu_op energy (default: one FP16 multiply + add),
    plus one SRAM read and write of each FP16 element."""
    per_op = e.get("vpu_op", e["fp16_mul"] + e["fp16_add"])
    sram = work.elements * 16 * (e["sram_read_bit"] + e["sram_write_bit"])
    return work.ops * per_op, sram
