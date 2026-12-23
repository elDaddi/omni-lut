# E10 synthesis (Yosys + ASAP7 RVT TT, hardware/scripts/run_synth_e10.py)

Clock 500 MHz. Area = sum of cell areas. Power = ESTIMATE (OpenSTA, input activity 0.1). Crit = arrival time of the worst path (unsized netlist, no wires: optimistic).

## Blocks

| Block | What | Area (um²) | Cells | WNS (ps) | Power est. (mW) |
|---|---|---:|---:|---:|---:|
| fp16_mul | FP16 multiplier, full 11x11 significands | 102.2 | 1176 | 0.0 | 0.078 |
| lgu | LGU, full FP16 scale multipliers (baseline) | 2684.8 | 31126 | -2627.84 | 2.738 |
| fp16_mul_m3 | FP16 x (FP16 with 3 mantissa bits): 11x4 shift-add | 54.0 | 634 | 0.0 | 0.042 |
| lgu_e10_m3 | LGU, E10 scale multipliers with 3 mantissa bits | 2474.8 | 28748 | -2601.6 | 2.665 |
| fp16_mul_m2 | FP16 x (FP16 with 2 mantissa bits): 11x3 shift-add | 47.9 | 559 | 0.0 | 0.037 |
| lgu_e10_m2 | LGU, E10 scale multipliers with 2 mantissa bits | 2450.8 | 28408 | -2601.6 | 2.645 |
| fp16_mul_m1 | FP16 x (FP16 with 1 mantissa bits): 11x2 shift-add | 42.0 | 495 | 0.0 | 0.032 |
| lgu_e10_m1 | LGU, E10 scale multipliers with 1 mantissa bits | 2428.7 | 28180 | -2601.6 | 2.614 |

## Deltas vs baseline

| m | Scale mul area | mul power | mul crit (ps) | LGU area (um²) | LGU Δarea | LGU Δpower | 32×4 core Δarea | core Δpower |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 102.2 um² | 0.078 mW | 1896.7 | 2684.8 | | | 0.9633 mm² | 956.7 mW |
| 3 | 54.0 um² (-47%) | 0.042 mW (-46%) | 1598.3 | 2474.8 | -210.0 um² (-7.8%) | -0.072 mW (-2.6%) | -0.0067 mm² (-0.70%) | -2.3 mW (-0.24%) |
| 2 | 47.9 um² (-53%) | 0.037 mW (-53%) | 1607.2 | 2450.8 | -233.9 um² (-8.7%) | -0.093 mW (-3.4%) | -0.0075 mm² (-0.78%) | -3.0 mW (-0.31%) |
| 1 | 42.0 um² (-59%) | 0.032 mW (-60%) | 1551.0 | 2428.7 | -256.0 um² (-9.5%) | -0.124 mW (-4.5%) | -0.0082 mm² (-0.85%) | -4.0 mW (-0.41%) |

Core reference = hardware/syn/results.json (32 LGUs there: 2655.7 um² each; the baseline LGU re-synthesized here: 2684.8 um²).
