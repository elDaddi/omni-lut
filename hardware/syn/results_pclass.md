# Magnitude-class row grids: synthesis (hardware/scripts/run_synth_pclass.py)

Clock 500 MHz, power = OpenSTA estimate (activity 0.1). pclass rows add 128 FP32 adders (one per output lane) to sum the drained classes; expb rows add one lsb_expb unit per LGU.

| Variant | RAC µm² | RAC crit ps | PE µm² | Core mm² | vs EB24 | Core mW | vs EB24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E3 row grid EB24 (current) | 66.4 | 1101 | 2502 | 0.5035 | +0.0% | 455.1 | +0.0% |
| E3 row grid EB16 | 57.9 | 999 | 2179 | 0.4542 | -9.8% | 432.3 | -5.0% |
| E3 row grid EB20 | 62.1 | 1034 | 2335 | 0.4781 | -5.1% | 440.8 | -3.1% |
| E3 row grid EB16 + expb units (32) | 57.9 | 999 | 2179 | 0.4563 | -9.4% | 433.6 | -4.7% |
| E3 row grid EB20 + expb units (32) | 62.1 | 1034 | 2335 | 0.4801 | -4.7% | 442.2 | -2.8% |
| pclass EB16, 2 classes | 76.6 | 1108 | 2785 | 0.5479 | +8.8% | 531.0 | +16.7% |
| pclass EB16, 4 classes | 122.4 | 1661 | 4235 | 0.7335 | +45.7% | 715.3 | +57.2% |
| pclass EB20, 2 classes | 80.7 | 987 | 2948 | 0.5726 | +13.7% | 539.9 | +18.6% |
| pclass EB20, 3 classes | 118.9 | 1058 | 4176 | 0.7299 | +44.9% | 733.6 | +61.2% |

| Block | Area (µm²) | Crit (ps) | Power est. (mW) |
|---|---:|---:|---:|
| lsb_expb_eb16 | 63.2 | 1452 | 0.0430 |
| lsb_expb_eb20 | 63.1 | 1452 | 0.0430 |
| rac_pc_eb16_c2 | 76.6 | 1108 | 0.0666 |
| pe_pc_eb16_c2 | 2784.6 | 2247 | 2.3102 |
| rac_pc_eb16_c4 | 122.4 | 1661 | 0.1139 |
| pe_pc_eb16_c4 | 4234.6 | 2456 | 3.7501 |
| rac_pc_eb20_c2 | 80.7 | 987 | 0.0653 |
| pe_pc_eb20_c2 | 2947.9 | 8141 | 2.3500 |
| rac_pc_eb20_c3 | 118.9 | 1058 | 0.1192 |
| pe_pc_eb20_c3 | 4176.3 | 2354 | 3.8630 |
