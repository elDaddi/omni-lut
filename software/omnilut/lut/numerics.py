"""Number formats of the LUT datapath.

Every arithmetic step of the golden model rounds its result to a named
format, one operation at a time, so the RTL can reproduce it bit for bit:

    lut_dtype  format of the activations entering the LGU, of the scaling
               factors / zero points, of the LGU multipliers and adders, and
               so of every LUT entry (paper: FP16 activations, "W4KV4A16").
    acc_dtype  format of the RAC accumulators / partial sums (not stated in
               the paper; FP32 is our assumption).

A single IEEE add or multiply in float16 done by PyTorch on CPU is computed
in float32 and rounded once to float16. Because float32 has more than
2*11+2 significand bits, that double rounding gives exactly the correctly
rounded (round-to-nearest-even) float16 result, which is what a standard
FP16 adder or multiplier produces. Never use torch.sum / matmul inside the
golden model: they may reorder or accumulate in a wider type.

Numerics(torch.float64, torch.float64) is the "exact" mode used by the tests
to check the algebra against the fake-quant reference to ~1e-12.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

_NAMES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32,
          "fp64": torch.float64}


def dtype_of(name) -> torch.dtype:
    if isinstance(name, torch.dtype):
        return name
    return _NAMES[name]


def dtype_name(dt: torch.dtype) -> str:
    return {v: k for k, v in _NAMES.items()}[dt]


@dataclass(frozen=True)
class Numerics:
    lut_dtype: torch.dtype = torch.float16
    acc_dtype: torch.dtype = torch.float32

    @classmethod
    def make(cls, lut="fp16", acc="fp32") -> "Numerics":
        return cls(dtype_of(lut), dtype_of(acc))

    @classmethod
    def exact(cls) -> "Numerics":
        return cls(torch.float64, torch.float64)

    def label(self) -> str:
        return f"lut{dtype_name(self.lut_dtype)}-acc{dtype_name(self.acc_dtype)}"


HW = Numerics()            # FP16 LUT entries, FP32 accumulation
EXACT = Numerics.exact()
