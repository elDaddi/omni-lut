# A5: golden model of the LUT datapath

`omnilut/lut` is a bit-exact Python model of the part of Omni-LUT that does
the multiplications: the **LGU** (LUT Generation Unit, paper Sec. IV-C,
Fig. 8) and the **PE / RAC** units (paper Sec. IV-D, Fig. 9). It is the
reference the RTL (Track C) must match bit for bit, and it writes the test
vectors for it.

## The idea in one example

Take one output of Q·Kᵀ: `score = sum_c q[c] * k[c]` over the head's channels.
Each quantized key value is stored as bit-planes (A2-A4):

    k[c] = zp[c] + s1[c]*alpha1[c] + s2[c]*alpha2[c] + ...     s = +1 or -1

Put that in the sum and regroup:

    score = sum_c q[c]*zp[c]                       (zero-point term)
          + sum_i sum_c (q[c]*alpha_i[c]) * s_i[c]  (one term per bit-plane)

Look at 4 channels at a time (a *group*). For bit-plane i, the 4 numbers
`c_j = q[j]*alpha_i[j]` are fixed, and the only thing that changes from key
to key is the 4 signs. There are only 16 sign patterns, so precompute all 16
sums `±c0 ±c1 ±c2 ±c3` once (the **LUT**), and then every key costs one
table read and one add instead of 4 multiplies. One query is compared with
thousands of keys, so the table is reused thousands of times.

That is the whole trick. The pieces:

| Piece | File | What it does |
|---|---|---|
| Scaling stage | `lgu/lgu.py: scale_stage` | `c_j = a_j * alpha_j`, 4 FP16 multipliers. The scale is applied *before* the table, so each of the 4 rows can have its own scale (paper Fig. 7(b), "row-wise"). |
| Table stage | `lgu/lgu.py: table_stage` | builds 8 entries `c0 ±c1 ±c2 ±c3` as `(c0±c1) ± (c2±c3)`: 6 adders + 6 subtractors, as in the paper. Only half the table is stored; the other half is the negative (`-c0 ∓ ...`). |
| Zero point | `lgu/lgu.py: zero_point_term` | `z = (a0*zp0 + a1*zp1) + (a2*zp2 + a3*zp3)`, added once per group, with plane 0. |
| LGU output | `lgu/lgu.py: hw_table` | What the RTL LGU sends: on plane 0 the full 16-entry LUT with `z` folded into every entry (`fold_zero_point`), else the half-LUT. |
| RAC read | `pe_rac/pe_rac.py: lut_read_hw` | 4 sign bits → entry of the LGU output (plane 0: direct; else half-LUT, negated when the first sign is −). `lut_read` is the same with `z` added after a half-LUT read (bit-identical, tested). |
| RAC accumulate | `pe_rac/pe_rac.py: rac_accumulate` | `acc = acc + v` in FP32. |
| Whole GEMM | `golden_model/golden.py: lut_gemm` | loops over groups and planes in a fixed order and calls the above. `lut_gemm_scalar` is the same thing written one number at a time, for reading and for checking. |
| Operands | `golden_model/bitplanes.py` | `BitPlaneMatrix`: signs, alphas, zero points, bits per row. Built from the real quantizers: `from_keys` (Key path, BC-UQ or BCQ, AS-Bit) and `from_values_bcuq` (Value path). |
| Attention | `golden_model/attention.py` | `qk_golden` / `pv_golden` and the fake-quant references `qk_reference` / `pv_reference`. |
| Formats | `numerics.py` | `HW` = FP16 LUT, FP32 accumulator (default). `EXACT` = float64 everywhere, for checking the algebra. |

The same datapath does Q·Kᵀ and P·V. The "rows" of the quantized matrix are
Key channels for Q·Kᵀ (per-channel Key scales) and tokens for P·V (per-token
Value scales), so both are row-wise and fit the LGU. Nothing in it is
specific to BC-UQ: BCQ keys just bring arbitrary alphas instead of powers of
two.

**AS-Bit.** Channels with fewer bits get `alpha = 0` on the missing plane. By
default (`pack_as_bit=True`) the high-bit channels are moved next to each
other first, so the extra plane only costs LUT steps for their groups: 3-bit
keys with 25% at 4 bits on d=128 take 32·3 + 8 = 104 steps instead of 128.

## What "bit-exact" means here

Every add and multiply is rounded to its format one at a time, in a fixed
order (see the docstring of `golden.py`). An FP16 add/multiply in PyTorch on
CPU gives the correctly rounded IEEE result, the same as a standard FP16
adder. So an RTL that does the same operations in the same order must give
the same bits. The order of the reduction across PEs is not in the paper;
`lut_gemm` uses "groups in order, planes in order" and that loop is the one
place to change once the RTL's order is fixed.

## Checks (tests/test_golden_model.py)

1. In float64 the LUT path equals dequantize-then-matmul to ~1e-12, for
   every bit width, odd K (padding), AS-Bit, packed or not.
2. The vectorized model equals the scalar model bit for bit in FP16/FP32,
   FP16/FP16 and BF16/FP32.
3. Q·Kᵀ (BC-UQ and BCQ keys, with AS-Bit) and P·V (BC-UQ values) equal the
   A2-A4 fake-quant reference in float64; in FP16/FP32 they are within
   ~0.05-0.2% (relative). For comparison, an ordinary FP16 GEMM on the same
   data is ~0.03%: rounding each LUT entry to FP16 costs a few times more, but
   it is far below the quantization error itself (several %).

## Points the paper does not pin down (our choices)

* Accumulator format: FP32 (configurable).
* Where `z` is added with a half-LUT: the paper adds it "to every entry",
  but a stored half-LUT plus sign flip cannot hold it. So on plane 0 the LGU
  sends the full 16-entry LUT with `z` inside (`hw_table`), as the RTL does;
  bit-identical to adding `z` after a half-LUT read (tested).
* The zero-point dot product needs 4 multiplies beyond the 4 scaling
  multipliers; the paper does not say which hardware does them.
* Reduction order across PEs / accumulator: see above.
* Value quantization is per token **per head** (the BQU is one head vector
  wide). In the perplexity runs that is `v_group_size = head_dim`.

## Commands

    python -m pytest -q tests/test_golden_model.py
    python scripts/export_test_vectors.py        # -> results/test_vectors/<case>/

The file formats are described at the top of `scripts/export_test_vectors.py`
and in each case's `meta.json`.
