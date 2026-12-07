"""Model shapes (B1 input).

Only the numbers the simulator needs: layer count, hidden size, heads,
head dimension and the feed-forward layout. Values are the public
Hugging Face config.json values of each model.
"""
from dataclasses import dataclass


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
    "mistral-7b": ModelShape("mistral-7b", 32, 4096, 32, 8, 128, 14336, True),
}


def get_model(spec):
    """spec is a preset name, or a dict with the ModelShape fields."""
    if isinstance(spec, str):
        try:
            return PRESETS[spec.lower()]
        except KeyError:
            raise KeyError(f"unknown model '{spec}'; presets: {sorted(PRESETS)}")
    return ModelShape(**spec)
