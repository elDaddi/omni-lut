# E3 follow-up: which number format for the LUT entries? (21 Dec 2026)

**Decision (Ravi, 21 Dec): keep E3 at EB 24 / AB 32 (bound rule).** The best alternative found was
20-bit entries with a "gsum" row exponent. On real OPT-1.3B tensors gsum matched the oracle's
accuracy: QK 0.56×, PV 0.73×, AW 0.75× the FP16-LUT error, against PV 1.17× for EB 24 (log
`e3_gsum_opt1.3b.log`). Once its exponent unit was counted, though, the gain was only -2.8 % core
area, -0.7 % core power and -0.2 to -0.5 % system energy. Both formats sit about 100× below the
quantization error, so EB 24 stays. The gsum option was removed from the code; its numbers are kept
here as a record. 16-bit entries are not enough with any row rule (PV 4.7×).

For the record, the gsum rule computed, per group of 4 rows of the quantized matrix,
g = Σ_j |a_j|·max_i |α_j,i| + |Σ_j a_j zp_j| in FP16, and took the max over the row's groups. It ran
before the row's tables were built (for P·V, in the softmax pass). Its unit had 8 FP16 multipliers,
7 adders and a max: 1214 µm² in ASAP7, bit-exact against the golden model. Ten units were needed to
keep up with the 32 LGUs, adding 0.012 mm² and 11 mW.

Every other format loses to it:
- Block floating point (one exponent per table) needs a shifter in every RAC, which costs more than it saves.
- Sink split and per-group bounds are not accurate enough at 20 bits.
- Mini-floats and power-of-two entries are far worse on accuracy and also cost more hardware.

Why the room is small anyway: in the E3 core the LUT register and the entry mux are the only parts that
scale with the entry width; the 32-bit accumulator stays the same in every format.

## Accuracy, real OPT-1.3B tensors (KV4 BCQ AS25, W4; 6 layers, 192 QK / 192 PV / 18 AW samples)
Error relative to the exact sum of the same quantized operands, as a multiple of the paper's FP16-LUT
datapath error (QK 3.9e-4, PV 3.2e-4, AW 4.5e-4; quantization error itself is 4.5e-2 / 5.1e-2 /
7.9e-2). Log: `e3_lut_formats_opt1.3b.log`.

| Format | stored bits | QK | PV | AW |
|---|---:|---:|---:|---:|
| FP16 entries + FP32 RAC (paper) | 16 | 1.00 | 1.00 | 1.00 |
| **E3 row grid, bound rule, EB 24** | 24 | 0.56 | 1.17 | 0.75 |
| **row grid, gsum rule, EB 20** (separate run) | 20 | 0.56 | 0.73 | 0.75 |
| row grid, oracle rule, EB 20 | 20 | 0.56 | 0.73 | 0.75 |
| row grid, gsum rule, EB 16 (separate run) | 16 | 1.28 | 4.67 | 2.09 |
| row grid, bound rule, EB 20 | 20 | 0.57 | 13.7 | 1.17 |
| row grid, tight rule (per-group bound), EB 20 | 20 | 0.57 | 7.3 | 0.98 |
| sink split (sink group own grid) + tight, EB 20 | 20 | 0.57 | 3.4 | 0.98 |
| row grid, oracle rule, EB 16 | 16 | 1.28 | 4.7 | 2.09 |
| block FP, one exponent per table, EB 16, shift 0..8 | 16 | 0.87 | 1.58 | 1.01 |
| block FP per table, EB 16, shift 0..12 | 16 | 0.87 | 1.18 | 1.01 |
| block FP per table, EB 16, shift 0..4 | 16 | 0.88 | 13.8 | 1.31 |
| block FP, one exponent per group (all planes) | 16 | 1.27 | 2.18 | 1.35 |
| block FP, one exponent per 8 groups | 16 | 2.02 | 4.18 | 2.22 |
| block FP per table, EB 12, shift 0..8 | 12 | 9.97 | 23.8 | 12.0 |
| mini-float e4m7 (FP12) | 12 | 3.97 | 4.31 | 4.28 |
| mini-float e4m3 (FP8) | 8 | 60 | 64 | 68 |
| mini-float e5m2 (FP8) | 8 | 122 | 125 | 138 |
| power-of-two (log) entries, e5m0 | 6 | 446 | 470 | 513 |

No overflow in any format. Block FP with shift range S has the accumulator grid of a row grid with EB + S
bits, so it can never beat a row grid of EB + S bits; it only narrows the stored entry.

## Hardware (ASAP7, 500 MHz, `hardware/syn/results_formats.md`) and simulator (OPT-6.7B W4 KV4, synth energy table)

| Format | RAC µm² | core mm² | vs EB24 | core mW | vs EB24 | energy vs EB24: B=1 8K / B=16 1K / B=16 8K |
|---|---:|---:|---:|---:|---:|---|
| paper FP16 + FP32 | 167.9 | 0.943 | +95 % | 969 | +107 % | +17 / +28 / +43 % |
| **E3 row EB 24** | 66.4 | 0.483 | 0 | 467 | 0 | 0 |
| row EB 20 + 10 gsum units (removed option, record) | 62.1 | 0.470 | -2.8 % | 464 | -0.7 % | -0.2 / -0.3 / -0.5 % |
| row EB 20 (datapath only; oracle / tight / split rules need their own exponent logic) | 62.1 | 0.458 | -5.3 % | 453 | -3.1 % | -0.5 / -0.8 / -1.2 % |
| row EB 16 | 57.9 | 0.434 | -10.2 % | 445 | -4.9 % | -0.8 / -1.3 / -1.9 % |
| block FP per table EB 16 S 8 | 71.0 | 0.487 | +0.9 % | 498 | +6.5 % | +1.1 / +1.7 / +2.6 % |
| block FP per table EB 16 S 4 | 66.8 | 0.471 | -2.4 % | 479 | +2.4 % | +0.4 / +0.6 / +0.9 % |
| block FP per table EB 12 S 8 | 64.2 | 0.455 | -5.7 % | 472 | +1.0 % | +0.2 / +0.3 / +0.4 % |
| mini-float e4m3 (LGU estimated) | 55.9 | 0.471 | -2.5 % | 497 | +6.4 % | +0.9 / +1.6 / +2.5 % |
| mini-float e4m7 (LGU estimated) | 61.8 | 0.499 | +3.3 % | 518 | +10.9 % | +1.7 / +2.8 / +4.3 % |

With the placeholder (pratyush) table every format is within ±1.3 % of EB 24.

The row-grid rules change only how the controller picks the exponent, not the datapath:
- tight: a stored per-group bound (B_g) and a max over groups.
- split: a second pass and one FP32 add per output.
- oracle: the largest table entry of the row, which needs the tables (or a second LGU pass) before the
  grid is known.
- gsum (removed): per group, Σ_j |a_j|·max_i α_j,i + |Σ_j a_j zp_j|. This is
  one multiply-add per token for P·V, done in the softmax pass from the per-token scales already stored.
  It is always ≥ the oracle, and on real tensors it picked the same grid.

The block FP RTL (`BFP_S` on lgu/rac/pe) is bit-exact against the golden model (one PE row, OS-V + WS;
EB 16/S 8 and EB 12/S 4). It loses because the shifter sits in every RAC, and that costs more than the
narrower LUT register saves.

## Ranking (accuracy at or near FP16, then hardware)
1. **Row grid EB 24, bound rule** (E3 as committed on 20 Dec): no exponent pass, P·V 1.17× FP16.
2. Row grid EB 20, gsum rule: ≤ FP16 error everywhere; with its exponent units -2.8 % area, -0.7 % power,
   energy within ±0.5 %. Not worth the extra unit; removed from the code (Ravi, 21 Dec).
3. Block FP per table, EB 16, S 8–12: FP16-level accuracy but +1 to +7 % hardware vs EB 24.
4. Sink split / tight rule at EB 20: cheap but PV error 3–7× FP16 (still 15× below the quantization
   error, so a PPL run could clear it, but the gain is only the EB 20 row above).
5. Group / block-shared exponents: worse than per table on both counts.
6. Mini-float (FP8, FP12) and power-of-two entries: 4–500× FP16 error and more hardware (per-entry
   shifter in every RAC). Out.
7. Dual width (narrow AW entries): out, as before (EB 12 saves only 2.5 %, and AW needs EB ≥ 20 here).
