"""Model shapes (B1 input).

Only the numbers the simulator needs: layer count, hidden size, heads,
head dimension and the feed-forward layout. Values are the public
Hugging Face config.json values of each model.
"""
from dataclasses import dataclass

# Linear layers of the feed-forward block (per expert in an MoE layer).
FFN_NAMES = ("gate_proj", "up_proj", "down_proj", "fc1", "fc2")


@dataclass(frozen=True)
class ModelShape:
    name: str
    n_layers: int
    d_model: int
    n_heads: int           # query heads
    n_kv_heads: int        # key/value heads (== n_heads for MHA, fewer for GQA)
    head_dim: int
    d_ffn: int
    ffn_gated: bool        # True: LLaMA-style gate/up/down (3 matrices); False: OPT fc1/fc2
    n_experts: int = 0     # MoE: routed experts per layer (0 = dense FFN); d_ffn is then ONE expert's width
    top_k: int = 0         # MoE: experts each token is routed to
    rope: bool = None      # rotary embedding on Q/K (non-GEMM work on the VPU); default: gated-FFN models

    @property
    def is_moe(self):
        return self.n_experts > 0

    @property
    def has_rope(self):
        return self.ffn_gated if self.rope is None else self.rope

    def linear_layers(self):
        """The weight GEMMs (AW-GEMM) of one decoder layer, as (name, K, N):
        y[M x N] = x[M x K] @ W[K x N]."""
        q_out = self.n_heads * self.head_dim
        kv_out = self.n_kv_heads * self.head_dim
        layers = [
            ("q_proj", self.d_model, q_out),
            ("k_proj", self.d_model, kv_out),
            ("v_proj", self.d_model, kv_out),
            ("o_proj", q_out, self.d_model),
        ]
        if self.ffn_gated:
            layers += [
                ("gate_proj", self.d_model, self.d_ffn),
                ("up_proj", self.d_model, self.d_ffn),
                ("down_proj", self.d_ffn, self.d_model),
            ]
        else:
            layers += [
                ("fc1", self.d_model, self.d_ffn),
                ("fc2", self.d_ffn, self.d_model),
            ]
        if self.is_moe:
            layers.insert(4, ("router", self.d_model, self.n_experts))
        return layers


PRESETS = {
    "opt-125m": ModelShape("opt-125m", 12, 768, 12, 12, 64, 3072, False),
    "opt-1.3b": ModelShape("opt-1.3b", 24, 2048, 32, 32, 64, 8192, False),
    "opt-6.7b": ModelShape("opt-6.7b", 32, 4096, 32, 32, 128, 16384, False),
    "opt-13b": ModelShape("opt-13b", 40, 5120, 40, 40, 128, 20480, False),
    "opt-30b": ModelShape("opt-30b", 48, 7168, 56, 56, 128, 28672, False),
    "llama2-7b": ModelShape("llama2-7b", 32, 4096, 32, 32, 128, 11008, True),
    "llama2-13b": ModelShape("llama2-13b", 40, 5120, 40, 40, 128, 13824, True),
    "llama3-8b": ModelShape("llama3-8b", 32, 4096, 32, 8, 128, 14336, True),
    "llama3.1-8b": ModelShape("llama3.1-8b", 32, 4096, 32, 8, 128, 14336, True),
    "mistral-7b": ModelShape("mistral-7b", 32, 4096, 32, 8, 128, 14336, True),
    "qwen3-4b": ModelShape("qwen3-4b", 36, 2560, 32, 8, 128, 9728, True),
    "qwen3-8b": ModelShape("qwen3-8b", 36, 4096, 32, 8, 128, 12288, True),
    # MoE: 128 experts of width 768, 8 active per token (Qwen3-30B-A3B config.json)
    "qwen3-30b-a3b": ModelShape("qwen3-30b-a3b", 48, 2048, 32, 4, 128, 768, True, n_experts=128, top_k=8),
}


def get_model(spec):
    """spec is a preset name, or a dict with the ModelShape fields."""
    if isinstance(spec, str):
        try:
            return PRESETS[spec.lower()]
        except KeyError:
            raise KeyError(f"unknown model '{spec}'; presets: {sorted(PRESETS)}")
    return ModelShape(**spec)
