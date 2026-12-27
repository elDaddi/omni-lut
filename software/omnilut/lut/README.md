# software/omnilut/lut: golden model of the LUT datapath

A bit-exact Python model of the part of Omni-LUT that performs the multiplications:
the **LGU** (LUT Generation Unit, paper Sec. IV-C, Fig. 8), the **PE / RAC** units
(Sec. IV-D, Fig. 9) and the **BQU** (Sec. IV-B). It is the reference the RTL in
`hardware/rtl/` is verified against bit for bit, and it generates the RTL test vectors.

## The idea in one example

Take one output of Q·Kᵀ: `score = Σ_c q[c]·k[c]` over a head's channels. Each
quantized key value is stored as bit-planes:

    k[c] = zp[c] + s1[c]·α1[c] + s2[c]·α2[c] + ...     s = +1 or −1

Substituting and regrouping:

    score = Σ_c q[c]·zp[c]                        (zero-point term)
          + Σ_i Σ_c (q[c]·α_i[c]) · s_i[c]         (one term per bit-plane)

Take 4 channels at a time (a *group*). For bit-plane i the 4 numbers
`c_j = q[j]·α_i[j]` are fixed, and only the 4 signs change from key to key. There
are only 16 sign patterns, so all 16 sums `±c0 ±c1 ±c2 ±c3` are precomputed once
(the **LUT**), and every key then costs one table read and one add instead of 4
multiplies. One query meets thousands of keys, so each table is reused thousands
of times.

| Component | Location | Function |
|---|---|---|
| Scaling stage | `lgu/lgu.py: scale_stage` | `c_j = a_j·α_j`, 4 FP16 multipliers. The scale is applied *before* the table, so each of the 4 rows can have its own scale (paper Fig. 7(b), "row-wise"). |
| Table stage | `lgu/lgu.py: table_stage` | Builds the 8 entries `c0 ±c1 ±c2 ±c3` as `(c0±c1) ± (c2±c3)`: 6 adders and 6 subtractors, as in the paper. Only half the table is stored; the other half is its negation. |
| Zero point | `lgu/lgu.py: zero_point_term` | `z = (a0·zp0 + a1·zp1) + (a2·zp2 + a3·zp3)`, added once per group on plane 0. |
| LGU output | `lgu/lgu.py: hw_table` | What the hardware LGU emits: on plane 0 the full 16-entry LUT with `z` folded into every entry (`fold_zero_point`), otherwise the half-LUT. |
| RAC read | `pe_rac/pe_rac.py: lut_read_hw` | 4 sign bits select an entry (plane 0: direct; other planes: half-LUT, negated when the first sign is −). `lut_read` adds `z` after a half-LUT read instead; the two are bit-identical (tested). |
| RAC accumulate | `pe_rac/pe_rac.py: rac_accumulate` | `acc = acc + v` in FP32. |
| Whole GEMM | `golden_model/golden.py: lut_gemm` | Loops over groups and planes in a fixed order. `lut_gemm_scalar` is the same computation one number at a time; `lut_gemm_folded` reproduces the WS fold order of the array. |
| Operands | `golden_model/bitplanes.py` | `BitPlaneMatrix`: signs, alphas, zero points, bits per row, built from the real quantizers: `from_keys` (BC-UQ or BCQ keys, AS-Bit) and `from_values_bcuq` (values). |
| BQU | `golden_model/bqu.py` | FP16 model of the online K/V encoder: min/max tree, zp, step and α for values; calibrated zp/α for keys; greedy BEA. |
| Attention | `golden_model/attention.py` | `qk_golden` / `pv_golden` and the fake-quant references `qk_reference` / `pv_reference`. |
| Formats | `numerics.py` | `HW` = FP16 LUT, FP32 accumulator (default). `EXACT` = float64 throughout, for checking the algebra. |

The same datapath computes Q·Kᵀ and P·V. The rows of the quantized matrix are key
channels for Q·Kᵀ (per-channel key scales) and tokens for P·V (per-token value
scales), so both are row-wise and fit the LGU. Nothing in it is specific to BC-UQ:
BCQ keys simply bring arbitrary α instead of powers of two.

**AS-Bit.** Channels with fewer bits get `α = 0` on the missing plane. By default
(`pack_as_bit=True`) the high-bit channels are permuted next to each other, so the
extra plane only costs LUT steps for their groups: 3-bit keys with 25 % at 4 bits on
d = 128 take 32·3 + 8 = 104 steps instead of 128.

## Bit-exactness

Every add and multiply is rounded to its format individually, in a fixed order
(see the docstring of `golden.py`). FP16 arithmetic in PyTorch on CPU gives the
correctly rounded IEEE result, the same as a standard FP16 adder, so RTL that
performs the same operations in the same order produces the same bits. The
reduction order (groups in order, planes in order within a group) matches the RTL.

## Extension E3: integer LUT entries (this branch, off by default)

`fixed.py` is the golden model of the integer datapath (code name E4). The scaled activations become
integers on one grid per activation row, 2^lsb. The table, the zero-point fold and the accumulation are
then integer additions, and the final sum is rounded to FP32 once. `choose_lsb` picks the grid so that
nothing overflows. With 24-bit entries the error on OPT-1.3B tensors is 0.56–1.17× that of the FP16
entries. The RTL (`INT_LUT = 1`) must match this model bit for bit
([hardware/rtl/README.md](../../../hardware/rtl/README.md#e3-integer-lut-entries-int_lut--1)).

`lut_formats.py` models other formats for the entries, for accuracy only; none was adopted
([results](../../../results/extensions/E3_lut_formats.md)).

`batched.py` runs whole models on this arithmetic (option `e4_lut`: `int`, `fp16` or `exact`), one
matrix product per bit-plane; its integer results equal `fixed.py` bit for bit. Larger products, such as
weight layers, are cut into blocks of 8192 rows, so that the partial sums stay exact in FP32.

Tests: `software/tests/test_e4_fixed.py`, `software/tests/test_lut_batched.py`, `software/tests/test_lut_formats.py`.

## Tests (`software/tests/test_golden_model.py`, `software/tests/test_bqu.py`)

1. In float64 the LUT path equals dequantize-then-matmul to about 1e-12, for every
   bit width, odd K (padding) and AS-Bit, packed or not.
2. The vectorized model equals the scalar model bit for bit in FP16/FP32, FP16/FP16
   and BF16/FP32.
3. Q·Kᵀ (BC-UQ and BCQ keys, with AS-Bit) and P·V (BC-UQ values) equal the fake-quant
   reference in float64. In FP16/FP32 they are within about 0.05–0.2 % relative error,
   compared with about 0.03 % for an ordinary FP16 GEMM on the same data, and far
   below the quantization error itself (several percent).
4. The FP16 BQU is at most one level away from the FP32 software quantizer, for
   under 0.3 % of elements.

## Design choices where the paper is silent

* Accumulator format: FP32 (configurable).
* Zero point with a half-LUT: the paper adds `z` "to every entry", but a stored
  half-LUT with sign flip cannot hold it. On plane 0 the LGU therefore emits the
  full 16-entry LUT with `z` folded in (`hw_table`), bit-identical to adding `z`
  after a half-LUT read.
* The zero-point dot product needs 4 multiplies in addition to the 4 scaling
  multipliers; these are placed in the LGU.
* Value quantization is per token **per head** (the BQU is one head vector wide).

## Usage

    python -m pytest -q software/tests/test_golden_model.py software/tests/test_bqu.py
    python hardware/scripts/export_test_vectors.py        # -> results/test_vectors/<case>/

File formats are described at the top of `hardware/scripts/export_test_vectors.py` and in each
case's `meta.json`.
