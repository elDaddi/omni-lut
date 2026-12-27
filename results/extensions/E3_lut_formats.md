# E3 follow-up: which number format for the LUT entries? (21 Dec 2026)

**Decision (Ravi, 21 Dec): keep E3 at EB 24 / AB 32 (bound rule).** The best alternative found was
20-bit entries with a "gsum" row exponent. On real OPT-1.3B tensors gsum matched the oracle's
accuracy: QK 0.56×, PV 0.73×, AW 0.75× the FP16-LUT error, against PV 1.17× for EB 24 (log
`e3_gsum_opt1.3b.log`). Once its exponent unit was counted, though, the gain was only -2.7 % core
area, -0.7 % core power and less than 0.5 % system energy. Both formats sit about 100× below the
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

All values in this section come from the open-source flow (Yosys, power estimates) and its energy table
`energy_synth_asap7_yosys.yaml`, so the formats can be compared with each other. Only the FP16 and the 24-bit
design were also run with Design Compiler and PrimeTime ([results_dc.md](../../hardware/syn/results_dc.md)):
core −46 % area and −61 % power there.

| Format | RAC µm² | core mm² | vs EB24 | core mW | vs EB24 | energy vs EB24: B=1 8K / B=16 1K / B=16 8K |
|---|---:|---:|---:|---:|---:|---|
| paper FP16 + FP32 | 167.9 | 0.963 | +91 % | 957 | +110 % | +17 / +27 / +40 % |
| **E3 row EB 24** | 66.4 | 0.504 | 0 | 455 | 0 | 0 |
| row EB 20 + 10 gsum units (removed option, record) | 62.1 | 0.490 | -2.7 % | 452 | -0.7 % | saves less than 0.5 % |
| row EB 20 (datapath only; oracle / tight / split rules need their own exponent logic) | 62.1 | 0.478 | -5.1 % | 441 | -3.1 % | -0.5 / -0.8 / -1.1 % |
| row EB 16 | 57.9 | 0.454 | -9.8 % | 432 | -5.0 % | -0.7 / -1.2 / -1.8 % |
| block FP per table EB 16 S 8 | 71.0 | 0.508 | +0.8 % | 485 | +6.6 % | +1.0 / +1.6 / +2.4 % |
| block FP per table EB 16 S 4 | 66.8 | 0.492 | -2.3 % | 466 | +2.4 % | +0.4 / +0.6 / +0.9 % |
| block FP per table EB 12 S 8 | 64.2 | 0.476 | -5.5 % | 460 | +1.0 % | +0.2 / +0.2 / +0.4 % |
| mini-float e4m3 (LGU estimated) | 55.9 | 0.491 | -2.4 % | 485 | +6.5 % | +0.9 / +1.6 / +2.3 % |
| mini-float e4m7 (LGU estimated) | 61.8 | 0.520 | +3.2 % | 506 | +11.2 % | +1.6 / +2.7 / +4.0 % |

With the placeholder (pratyush) table every format is within ±1.1 % of EB 24.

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
2. Row grid EB 20, gsum rule: ≤ FP16 error everywhere; with its exponent units -2.7 % area, -0.7 % power,
   energy within ±0.5 %. Not worth the extra unit; removed from the code (Ravi, 21 Dec).
3. Block FP per table, EB 16, S 8–12: FP16-level accuracy but +1 % area and +7 % power vs EB 24.
4. Sink split / tight rule at EB 20: cheap but PV error 3–7× FP16 (still 15× below the quantization
   error, so a PPL run could clear it, but the gain is only the EB 20 row above).
5. Group / block-shared exponents: worse than per table on both counts.
6. Mini-float (FP8, FP12) and power-of-two entries: 4–500× FP16 error and more hardware (per-entry
   shifter in every RAC). Out.
7. Dual width (narrow AW entries): out, as before (EB 12 saves only 2.5 %, and AW needs EB ≥ 20 here).

## LUT entry statistics and the formats they suggest (added 21 Dec 2026)

Script `software/scripts/e3_lut_stats.py` (real OPT-1.3B, same samples as above; log
`e3_lut_stats_opt1.3b.log`, figure `figures/fig_e3_lut_stats.png`). Percentiles p1/p10/p50/p90/p99, log2:

| | QK | P·V | AW |
|---|---|---|---|
| entry / row max | −11.6 / −8.1 / −5.1 / −2.4 / −0.6 | −21.4 / −17.9 / −10.4 / −4.4 / −2.1 | −12.1 / −8.9 / −5.6 / −3.1 / −1.6 |
| table max / row max | −8.4 / −6.1 / −3.9 / −1.4 / +0.1 | −20.9 / −16.9 / −9.4 / −3.4 / −1.1 | −9.6 / −7.1 / −4.6 / −2.4 / −1.1 |
| range inside a table | +0.4 / +1.9 / +3.9 / +6.6 / +10.1 | +0.1 / +0.4 / +3.1 / +6.1 / +9.1 | |
| bound-rule slack (bits) | +0.1 / +0.6 / +1.1 / +1.6 / +2.1 | +1.1 / +1.6 / +4.1 / +6.9 / +8.1 | +0.9 / +1.4 / +2.6 / +3.6 / +4.6 |

- P·V tables span about 20 binades within a row, but the sink sets the row max in only 9% of P·V rows,
  so a grid of its own for the sink (split) cannot fix it. 47% of P·V tables are below 2^-12 of the row
  max and carry 0.16% of the output.
- The bound rule wastes a median 4.1 bits on P·V (oracle grid would be that much finer).
- AW: 57.5% of tables are all zero (OPT fc2 input after ReLU).

Two formats follow from this, both in `lut_formats.py`:

1. **pclass** (magnitude-class grids): groups sorted into C classes by max|a_g| / max|a| (D binades per
   class), each class on its own row grid, classes added once per output in FP32. Needs C accumulators
   per RAC: `hardware/syn/results_pclass.md` gives +9% area / +17% power (EB16, 2 classes) up to +46% / +57%
   (4 classes) vs EB24. **Rejected on hardware**, whatever its accuracy.
2. **expb** (exponent-add row bound): bound = max_j 2^(E(a_j) + max(E(α_j), E(zp_j)) + 3) from FP16
   exponent fields, min with the bound rule. Targets the P·V slack directly. Unit `syn/wrappers/lsb_expb.v`:
   63 µm², 0.04 mW; one per LGU = +0.4% area, +0.3% power. EB16 + expb: −9.4% area, −4.7% power vs EB24;
   EB20 + expb: −4.7% / −2.8%. Synthetic (× FP16 error, QK/PV/AW): EB16 5.07 / 3.31 / 6.47 (bound 5.07 / 25.2 / 6.47),
   EB20 0.73 / 0.45 / 0.82 (EB24 bound 0.67 / 0.45 / 0.69).

**Real OPT-1.3B** (`e3_expb_opt1.3b.log`, × FP16 error QK / PV / AW):

| Format | QK | PV | AW |
|---|---:|---:|---:|
| row bound EB24 (current E3) | 0.56 | 1.17 | 0.75 |
| row bound EB20 | 0.57 | 13.66 | 1.17 |
| row oracle EB20 | 0.56 | 0.73 | 0.75 |
| row expb EB16 | 2.48 | 30.0 | 10.0 |
| row expb EB20 | 0.57 | 2.07 | 1.05 |
| pclass 4×4 bound EB16 | 2.48 | 9.14 | 4.24 |
| pclass 4×4 expb EB16 | 2.48 | 4.06 | 3.89 |

expb recovers most of the P·V gap (EB20: 13.7× → 2.1×) but stays above FP16 on P·V and AW, so it does not
replace EB24; pclass is better still but costs far more than it saves. **Verdict unchanged: keep E3 at EB24.**
