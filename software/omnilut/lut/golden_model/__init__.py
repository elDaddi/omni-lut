"""Bit-exact golden model of the Omni-LUT LUT datapath (step A5)."""
from .attention import pv_golden, pv_reference, qk_golden, qk_reference
from .bitplanes import BitPlaneMatrix, key_quantizer_head
from .golden import LutStats, lut_gemm, lut_gemm_folded, lut_gemm_scalar, lut_gemm_sets

__all__ = ["BitPlaneMatrix", "LutStats", "key_quantizer_head", "lut_gemm",
           "lut_gemm_folded", "lut_gemm_scalar", "lut_gemm_sets", "pv_golden", "pv_reference", "qk_golden", "qk_reference"]
