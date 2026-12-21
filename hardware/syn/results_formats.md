# LUT entry formats: synthesis (Yosys + ASAP7 RVT TT, hardware/scripts/run_synth_formats.py)

Clock 500 MHz. Area = sum of cell areas. Power = ESTIMATE (OpenSTA, input activity 0.1). Crit = arrival time of the worst path (unsized, no wires).

## Blocks

| Block | What | Area (um²) | Cells | Crit (ps) | Power est. (mW) |
|---|---|---:|---:|---:|---:|
| rac | RAC, FP16 LUT + FP32 accumulate (paper) | 167.9 | 2055 | 4701.2 | 0.1422 |
| pe | PE, 32 FP RACs (paper) | 5665.6 | 69066 | 5156.1 | 5.3216 |
| lgu | LGU, FP16 table (paper) | 2653.6 | 30723 | 4571.0 | 2.6916 |
| acc_bank | accumulator bank, 32 FP32 adders (paper) | 4017.1 | 48256 | 3630.7 | 3.1601 |
| fix_to_fp32 | int32 -> FP32 output converter (one lane) | 39.5 | 462 | 1862.1 | 0.0212 |
| fp16_to_fix_eb16 | FP16 -> 16-bit fixed converter | 26.4 | 325 | 1063.8 | 0.0115 |
| rac_row_eb16_ab32 | E3 RAC, 16-bit int entries, 32-bit acc | 57.9 | 603 | 998.7 | 0.0418 |
| pe_row_eb16_ab32 | E3 PE, LUT reg 16x16 | 2048.3 | 20906 | 2409.1 | 1.6230 |
| lgu_row_eb16 | E3 LGU, 16-bit | 1441.8 | 15722 | 2170.4 | 1.2889 |
| rac_row_eb20_ab32 | E3 RAC, 20-bit int entries, 32-bit acc | 62.1 | 644 | 1034.4 | 0.0432 |
| pe_row_eb20_ab32 | E3 PE, LUT reg 16x20 | 2204.6 | 22506 | 2250.9 | 1.6603 |
| lgu_row_eb20 | E3 LGU, 20-bit | 1561.8 | 16942 | 2337.4 | 1.4080 |
| rac_row_eb24_ab32 | E3 RAC, 24-bit int entries, 32-bit acc | 66.4 | 688 | 1100.6 | 0.0442 |
| pe_row_eb24_ab32 | E3 PE, LUT reg 16x24 | 2371.6 | 24298 | 2352.4 | 1.7341 |
| lgu_row_eb24 | E3 LGU, 24-bit | 1689.6 | 18095 | 2889.6 | 1.5597 |
| rac_bfp_eb16_s8_ab32 | BFP RAC, 16-bit entries, shift 0..8, 32-bit acc | 71.0 | 794 | 1379.0 | 0.0459 |
| pe_bfp_eb16_s8_ab32 | BFP PE, LUT reg 16x16 + shift reg | 2464.9 | 26713 | 3255.7 | 2.0334 |
| lgu_bfp_eb16_s8 | BFP LGU, exponent detect + 16-bit table | 1449.1 | 15700 | 2650.7 | 1.3068 |
| rac_bfp_eb16_s4_ab32 | BFP RAC, 16-bit entries, shift 0..4, 32-bit acc | 66.8 | 729 | 1333.6 | 0.0451 |
| pe_bfp_eb16_s4_ab32 | BFP PE, LUT reg 16x16 + shift reg | 2339.9 | 25013 | 3114.0 | 1.8844 |
| lgu_bfp_eb16_s4 | BFP LGU, exponent detect + 16-bit table | 1447.8 | 15690 | 2486.6 | 1.3056 |
| rac_bfp_eb12_s8_ab32 | BFP RAC, 12-bit entries, shift 0..8, 32-bit acc | 64.2 | 695 | 1411.1 | 0.0446 |
| pe_bfp_eb12_s8_ab32 | BFP PE, LUT reg 16x12 + shift reg | 2240.0 | 23865 | 2928.7 | 1.8574 |
| lgu_bfp_eb12_s8 | BFP LGU, exponent detect + 12-bit table | 1351.8 | 14686 | 2495.1 | 1.2070 |
| rac_mf_e4m3_ab32 | mini-float RAC e4m3, per-entry shift, 32-bit acc | 55.9 | 590 | 1349.5 | 0.0475 |
| pe_mf_e4m3_ab32 | mini-float PE, LUT reg 16x8 | 1930.2 | 20169 | 2600.5 | 1.6381 |
| rac_mf_e4m7_ab32 | mini-float RAC e4m7, per-entry shift, 32-bit acc | 61.8 | 662 | 1410.9 | 0.0510 |
| pe_mf_e4m7_ab32 | mini-float PE, LUT reg 16x12 | 2149.5 | 22729 | 2629.2 | 1.8019 |
| acc_bank_ab32 | accumulator bank, 32 x 32-bit int adders | 939.4 | 9786 | 6535.3 | 1.0606 |

## 32×4 core

| Variant | RAC µm² | RAC crit ps | PE µm² | LGU µm² | Core mm² | vs paper | vs E3 EB24 | Core mW | vs paper | vs E3 EB24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| paper FP16 LUT + FP32 RAC | 167.9 | 4701 | 5666 | 2654 | 0.9427 | +0.0% | +95.2% | 968.5 | +0.0% | +107.2% |
| E3 row grid EB16 AB32 | 57.9 | 999 | 2048 | 1442 | 0.4337 | -54.0% | -10.2% | 444.5 | -54.1% | -4.9% |
| E3 row grid EB20 AB32 | 62.1 | 1034 | 2205 | 1562 | 0.4575 | -51.5% | -5.3% | 453.1 | -53.2% | -3.1% |
| E3 row grid EB24 AB32 | 66.4 | 1101 | 2372 | 1690 | 0.4830 | -48.8% | +0.0% | 467.4 | -51.7% | +0.0% |
| BFP per table EB16 S8 AB32 | 71.0 | 1379 | 2465 | 1449 | 0.4872 | -48.3% | +0.9% | 497.6 | -48.6% | +6.5% |
| BFP per table EB16 S4 AB32 | 66.8 | 1334 | 2340 | 1448 | 0.4712 | -50.0% | -2.4% | 478.5 | -50.6% | +2.4% |
| BFP per table EB12 S8 AB32 | 64.2 | 1411 | 2240 | 1352 | 0.4553 | -51.7% | -5.7% | 471.9 | -51.3% | +1.0% |
| mini-float e4m3 (8 bit) AB32 [LGU est.] | 55.9 | 1350 | 1930 | 3076 | 0.4708 | -50.1% | -2.5% | 497.2 | -48.7% | +6.4% |
| mini-float e4m7 (12 bit) AB32 [LGU est.] | 61.8 | 1411 | 2150 | 3076 | 0.4989 | -47.1% | +3.3% | 518.2 | -46.5% | +10.9% |
