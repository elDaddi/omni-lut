# LUT entry formats: synthesis (Yosys + ASAP7 RVT TT, hardware/scripts/run_synth_formats.py)

Clock 500 MHz. Area = sum of cell areas. Power = ESTIMATE (OpenSTA, input activity 0.1). Crit = arrival time of the worst path (unsized, no wires).

## Blocks

| Block | What | Area (um²) | Cells | Crit (ps) | Power est. (mW) |
|---|---|---:|---:|---:|---:|
| rac | RAC, FP16 LUT + FP32 accumulate (paper) | 167.9 | 2055 | 4701.2 | 0.1422 |
| pe | PE, 32 FP RACs (paper) | 5795.8 | 70955 | 5156.1 | 5.3384 |
| lgu | LGU, FP16 table (paper) | 2653.6 | 30723 | 4571.0 | 2.6916 |
| acc_bank | accumulator bank, 32 FP32 adders (paper) | 4017.1 | 48256 | 3630.7 | 3.1601 |
| fix_to_fp32 | int32 -> FP32 output converter (one lane) | 39.5 | 462 | 1862.1 | 0.0212 |
| fp16_to_fix_eb16 | FP16 -> 16-bit fixed converter | 26.4 | 325 | 1063.8 | 0.0115 |
| rac_row_eb16_ab32 | E3 RAC, 16-bit int entries, 32-bit acc | 57.9 | 603 | 998.7 | 0.0418 |
| pe_row_eb16_ab32 | E3 PE, LUT reg 16x16 | 2178.5 | 22795 | 2409.1 | 1.6375 |
| lgu_row_eb16 | E3 LGU, 16-bit | 1441.8 | 15722 | 2170.4 | 1.2889 |
| rac_row_eb20_ab32 | E3 RAC, 20-bit int entries, 32-bit acc | 62.1 | 644 | 1034.4 | 0.0432 |
| pe_row_eb20_ab32 | E3 PE, LUT reg 16x20 | 2334.8 | 24395 | 2250.9 | 1.6747 |
| lgu_row_eb20 | E3 LGU, 20-bit | 1561.8 | 16942 | 2337.4 | 1.4080 |
| rac_row_eb24_ab32 | E3 RAC, 24-bit int entries, 32-bit acc | 66.4 | 688 | 1100.6 | 0.0442 |
| pe_row_eb24_ab32 | E3 PE, LUT reg 16x24 | 2501.9 | 26187 | 2352.4 | 1.7484 |
| lgu_row_eb24 | E3 LGU, 24-bit | 1689.6 | 18095 | 2889.6 | 1.5597 |
| rac_bfp_eb16_s8_ab32 | BFP RAC, 16-bit entries, shift 0..8, 32-bit acc | 71.0 | 794 | 1379.0 | 0.0459 |
| pe_bfp_eb16_s8_ab32 | BFP PE, LUT reg 16x16 + shift reg | 2595.2 | 28603 | 3255.7 | 2.0479 |
| lgu_bfp_eb16_s8 | BFP LGU, exponent detect + 16-bit table | 1449.1 | 15700 | 2650.7 | 1.3068 |
| rac_bfp_eb16_s4_ab32 | BFP RAC, 16-bit entries, shift 0..4, 32-bit acc | 66.8 | 729 | 1333.6 | 0.0451 |
| pe_bfp_eb16_s4_ab32 | BFP PE, LUT reg 16x16 + shift reg | 2470.1 | 26903 | 3114.0 | 1.8989 |
| lgu_bfp_eb16_s4 | BFP LGU, exponent detect + 16-bit table | 1447.8 | 15690 | 2486.6 | 1.3056 |
| rac_bfp_eb12_s8_ab32 | BFP RAC, 12-bit entries, shift 0..8, 32-bit acc | 64.2 | 695 | 1411.1 | 0.0446 |
| pe_bfp_eb12_s8_ab32 | BFP PE, LUT reg 16x12 + shift reg | 2370.3 | 25755 | 2928.7 | 1.8718 |
| lgu_bfp_eb12_s8 | BFP LGU, exponent detect + 12-bit table | 1351.8 | 14686 | 2495.1 | 1.2070 |
| rac_mf_e4m3_ab32 | mini-float RAC e4m3, per-entry shift, 32-bit acc | 55.9 | 590 | 1349.5 | 0.0475 |
| pe_mf_e4m3_ab32 | mini-float PE, LUT reg 16x8 | 2060.4 | 22058 | 2600.5 | 1.6525 |
| rac_mf_e4m7_ab32 | mini-float RAC e4m7, per-entry shift, 32-bit acc | 61.8 | 662 | 1410.9 | 0.0510 |
| pe_mf_e4m7_ab32 | mini-float PE, LUT reg 16x12 | 2279.7 | 24618 | 2629.2 | 1.8164 |
| acc_bank_ab32 | accumulator bank, 32 x 32-bit int adders | 939.4 | 9786 | 6535.3 | 1.0606 |

## 32×4 core

| Variant | RAC µm² | RAC crit ps | PE µm² | LGU µm² | Core mm² | vs paper | vs E3 EB24 | Core mW | vs paper | vs E3 EB24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| paper FP16 LUT + FP32 RAC | 167.9 | 4701 | 5796 | 2654 | 0.9633 | +0.0% | +91.3% | 956.5 | +0.0% | +110.2% |
| E3 row grid EB16 AB32 | 57.9 | 999 | 2179 | 1442 | 0.4542 | -52.8% | -9.8% | 432.3 | -54.8% | -5.0% |
| E3 row grid EB20 AB32 | 62.1 | 1034 | 2335 | 1562 | 0.4781 | -50.4% | -5.1% | 440.8 | -53.9% | -3.1% |
| E3 row grid EB24 AB32 | 66.4 | 1101 | 2502 | 1690 | 0.5035 | -47.7% | +0.0% | 455.1 | -52.4% | +0.0% |
| BFP per table EB16 S8 AB32 | 71.0 | 1379 | 2595 | 1449 | 0.5078 | -47.3% | +0.8% | 485.4 | -49.3% | +6.6% |
| BFP per table EB16 S4 AB32 | 66.8 | 1334 | 2470 | 1448 | 0.4917 | -49.0% | -2.3% | 466.2 | -51.3% | +2.4% |
| BFP per table EB12 S8 AB32 | 64.2 | 1411 | 2370 | 1352 | 0.4759 | -50.6% | -5.5% | 459.6 | -51.9% | +1.0% |
| mini-float e4m3 (8 bit) AB32 [LGU est.] | 55.9 | 1350 | 2060 | 3076 | 0.4914 | -49.0% | -2.4% | 484.9 | -49.3% | +6.5% |
| mini-float e4m7 (12 bit) AB32 [LGU est.] | 61.8 | 1411 | 2280 | 3076 | 0.5195 | -46.1% | +3.2% | 505.9 | -47.1% | +11.2% |
