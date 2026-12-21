# Magnitude-class row grids: synthesis (hardware/scripts/run_synth_pclass.py)

Clock 500 MHz, power = OpenSTA estimate (activity 0.1). pclass rows add 128 FP32 adders (one per output lane) to sum the drained classes; expb rows add one lsb_expb unit per LGU.

| Variant | RAC µm² | RAC crit ps | PE µm² | Core mm² | vs EB24 | Core mW | vs EB24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E3 row grid EB24 (current) | 66.4 | 1101 | 2372 | 0.4830 | +0.0% | 467.4 | +0.0% |
| E3 row grid EB16 | 57.9 | 999 | 2048 | 0.4337 | -10.2% | 444.5 | -4.9% |
| E3 row grid EB20 | 62.1 | 1034 | 2205 | 0.4575 | -5.3% | 453.1 | -3.1% |
| E3 row grid EB16 + expb units (32) | 57.9 | 999 | 2048 | 0.4357 | -9.8% | 445.9 | -4.6% |
| E3 row grid EB20 + expb units (32) | 62.1 | 1034 | 2205 | 0.4595 | -4.9% | 454.5 | -2.8% |
| pclass EB16, 2 classes | 76.6 | 1108 | 2654 | 0.5273 | +9.2% | 543.8 | +16.4% |
| pclass EB16, 4 classes | 122.4 | 1661 | 4104 | 0.7129 | +47.6% | 726.7 | +55.5% |
| pclass EB20, 2 classes | 80.7 | 987 | 2818 | 0.5521 | +14.3% | 552.8 | +18.3% |
| pclass EB20, 3 classes | 118.9 | 1058 | 4046 | 0.7093 | +46.9% | 743.8 | +59.1% |

| Block | Area (µm²) | Crit (ps) | Power est. (mW) |
|---|---:|---:|---:|
| rac_pc_eb16_c2 | 76.6 | 1108 | 0.0666 |
| pe_pc_eb16_c2 | 2654.3 | 2247 | 2.3003 |
| rac_pc_eb16_c4 | 122.4 | 1661 | 0.1139 |
| pe_pc_eb16_c4 | 4104.4 | 2456 | 3.7289 |
| rac_pc_eb20_c2 | 80.7 | 987 | 0.0653 |
| pe_pc_eb20_c2 | 2817.6 | 8141 | 2.3402 |
| rac_pc_eb20_c3 | 118.9 | 1058 | 0.1192 |
| pe_pc_eb20_c3 | 4046.1 | 2354 | 3.8327 |
| lsb_expb_eb16 | 63.2 | 1452 | 0.0430 |
| lsb_expb_eb20 | 63.1 | 1452 | 0.0430 |
