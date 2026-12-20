# E4 synthesis (Yosys + ASAP7 RVT TT, hardware/scripts/run_synth_e4.py)

Clock 500 MHz. Area = sum of cell areas. Power = ESTIMATE (OpenSTA, input activity 0.1). Crit = arrival time of the worst path (unsized, no wires).

## Blocks

| Block | What | Area (um²) | Cells | Crit (ps) | Power est. (mW) |
|---|---|---:|---:|---:|---:|
| rac | RAC, FP16 LUT + FP32 accumulate (baseline) | 167.9 | 2055 | 4701.2 | 0.1422 |
| pe | PE, 32 FP RACs (baseline) | 5665.5 | 69065 | 5156.1 | 5.3216 |
| lgu | LGU, FP16 table (baseline) | 2653.6 | 30722 | 4571.0 | 2.6916 |
| acc_bank | accumulator bank, 32 FP32 adders (baseline) | 4017.1 | 48256 | 3630.7 | 3.1601 |
| fix_to_fp32 | E4: int32 -> FP32 output converter (one lane) | 39.5 | 462 | 1862.1 | 0.0212 |
| fp16_to_fix_eb16 | E4: FP16 -> 16-bit fixed converter | 26.4 | 325 | 1063.8 | 0.0115 |
| rac_e4_eb16_ab32 | E4 RAC, 16-bit entries, 32-bit int acc | 57.9 | 603 | 998.7 | 0.0418 |
| pe_e4_eb16_ab32 | E4 PE, LUT reg 16x16 bit, 32 int RACs | 2048.3 | 20905 | 2409.1 | 1.6230 |
| lgu_e4_eb16 | E4 LGU, 8 converters + 16-bit integer table/fold | 1442.5 | 15722 | 2170.4 | 1.2899 |
| acc_bank_e4_ab32 | E4 accumulator bank, 32 x 32-bit int adders | 939.4 | 9786 | 6535.3 | 1.0606 |
| rac_e4_eb16_ab28 | E4 RAC, 16-bit entries, 28-bit int acc | 55.8 | 580 | 906.3 | 0.0407 |
| pe_e4_eb16_ab28 | E4 PE, LUT reg 16x16 bit, 32 int RACs | 1993.2 | 20521 | 2346.7 | 1.5606 |
| acc_bank_e4_ab28 | E4 accumulator bank, 32 x 28-bit int adders | 814.3 | 8383 | 5712.7 | 0.9076 |
| rac_e4_eb12_ab32 | E4 RAC, 12-bit entries, 32-bit int acc | 53.4 | 560 | 1050.4 | 0.0405 |
| pe_e4_eb12_ab32 | E4 PE, LUT reg 16x12 bit, 32 int RACs | 1891.5 | 19657 | 2396.6 | 1.5278 |
| lgu_e4_eb12 | E4 LGU, 8 converters + 12-bit integer table/fold | 1336.7 | 14568 | 2170.4 | 1.1838 |
| rac_e4_eb20_ab32 | E4 RAC, 20-bit entries, 32-bit int acc | 62.1 | 644 | 1034.4 | 0.0432 |
| pe_e4_eb20_ab32 | E4 PE, LUT reg 16x20 bit, 32 int RACs | 2204.6 | 22505 | 2250.9 | 1.6603 |
| lgu_e4_eb20 | E4 LGU, 8 converters + 20-bit integer table/fold | 1560.9 | 16916 | 2339.9 | 1.4065 |
| rac_e4_eb24_ab32 | E4 RAC, 24-bit entries, 32-bit int acc | 66.4 | 688 | 1100.6 | 0.0442 |
| pe_e4_eb24_ab32 | E4 PE, LUT reg 16x24 bit, 32 int RACs | 2371.6 | 24297 | 2352.4 | 1.7341 |
| lgu_e4_eb24 | E4 LGU, 8 converters + 24-bit integer table/fold | 1690.4 | 18112 | 2884.6 | 1.5588 |
| rac_e4_eb16_ab32_pi | E4 RAC, 16-bit entries, 32-bit int acc, pre-inverted index | 55.4 | 570 | 1038.3 | 0.0397 |
| pe_e4_eb16_ab32_pi | E4 PE, LUT reg 16x16 bit, 32 int RACs | 1970.8 | 19945 | 1458.7 | 1.5239 |
| lgu_e4_eb16_pi | E4 LGU, 8 converters + 16-bit integer table/fold | 1442.5 | 15731 | 2170.4 | 1.2891 |

## 32×4 core (PE array + LGUs + accumulator adders [+ output converters]; BQU + FIFOs unchanged)

| Variant | RAC area | RAC power | PE array mm² | LGUs mm² | Acc+conv mm² | Core mm² | Core Δarea | Core power mW | Core Δpower |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FP16 LUT + FP32 RAC (paper) | 167.9 um² | 0.1422 mW | 0.7252 | 0.0849 | 0.0161 | 0.9427 | | 968.5 | |
| E4 EB=16 AB=32 | 57.9 um² (-66%) | 0.0418 mW (-71%) | 0.2622 | 0.0462 | 0.0088 | 0.4337 | -54.0% | 444.5 | -54.1% |
| E4 EB=16 AB=28 | 55.8 um² (-67%) | 0.0407 mW (-71%) | 0.2551 | 0.0462 | 0.0083 | 0.4261 | -54.8% | 435.9 | -55.0% |
| E4 EB=12 AB=32 | 53.4 um² (-68%) | 0.0405 mW (-72%) | 0.2421 | 0.0428 | 0.0088 | 0.4102 | -56.5% | 429.0 | -55.7% |
| E4 EB=20 AB=32 | 62.1 um² (-63%) | 0.0432 mW (-70%) | 0.2822 | 0.0499 | 0.0088 | 0.4575 | -51.5% | 453.1 | -53.2% |
| E4 EB=24 AB=32 | 66.4 um² (-60%) | 0.0442 mW (-69%) | 0.3036 | 0.0541 | 0.0088 | 0.4830 | -48.8% | 467.4 | -51.7% |
| E4 EB=16 AB=32 preinv | 55.4 um² (-67%) | 0.0397 mW (-72%) | 0.2523 | 0.0462 | 0.0088 | 0.4238 | -55.0% | 431.8 | -55.4% |
