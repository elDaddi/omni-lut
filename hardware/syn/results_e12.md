# E1 / E2 synthesis (Yosys + ASAP7 RVT TT, hardware/scripts/run_synth_e12.py)

Clock 500 MHz. Area = sum of cell areas. Power = ESTIMATE (OpenSTA, input activity 0.1, every block busy every cycle: an upper bound for blocks that work only in decode attention).

## Blocks

| Block | What | Area (um²) | Cells | WNS (ps) | Power est. (mW) |
|---|---|---:|---:|---:|---:|
| fifo | OS-V Weight FIFO of one PE (baseline) | 564.9 | 5048 | -322.06 | 0.863 |
| fifo_e12 | OS-V Weight FIFO + 6-bit lane count | 591.0 | 5282 | -423.49 | 0.906 |
| e1_lane_gate | LANE_EN: lane count -> read enables, one PE | 4.0 | 52 | 0.0 | 0.001 |
| e1_lane_count | lane counts of one step, all PEs | 575.3 | 6749 | 0.0 | 0.268 |
| fp16_exp_shift | FP16 a * 2^-k, RNE | 15.4 | 202 | 0.0 | 0.007 |
| sideband_fifo | bound side band FIFO | 59.2 | 524 | 0.0 | 0.083 |
| e2_bound | E2 bound unit | 1957.8 | 17449 | -9040.38 | 2.408 |
| e2_skip | E2 skip unit, one lane, 8-slot table | 1959.1 | 20828 | -17125.15 | 2.231 |
| e2_skip_1slot | E2 skip unit, one lane, 1 slot | 1327.0 | 15266 | -17108.92 | 1.268 |
| e12_walk | E1/E2 address generator | 166.2 | 1845 | 0.0 | 0.131 |
| bqu_e12 | BQU, D = 128, 9 planes, VEXT | 80206.4 | 882405 | -7162.1 | 105.940 |

## Added to the 32×4 core (0.963 mm², 957 mW estimate)

| Part | Count | Area (mm²) | Power est. (mW) |
|---|---:|---:|---:|
| Weight FIFOs: + 6-bit lane count | 128 | 0.0033 | 5.42 |
| LANE_EN: lane count -> read enables, one PE | 128 | 0.0005 | 0.12 |
| lane counts of one step, all PEs | 1 | 0.0006 | 0.27 |
| FP16 a * 2^-k, RNE | 4 | 0.0001 | 0.03 |
| bound side band FIFO | 1 | 0.0001 | 0.08 |
| E2 bound unit | 1 | 0.0020 | 2.41 |
| E2 skip unit: shared 8-slot configuration table | 1 | 0.0006 | 0.96 |
| E2 skip unit, one lane, 1 slot | 32 | 0.0425 | 40.59 |
| E1/E2 address generator | 1 | 0.0002 | 0.13 |
| BQU: 9 planes + VEXT instead of 5 | 1 | 0.0321 | 41.98 |
| **Total** | | **0.0819 (+8.5%)** | **92.0 (+9.6%)** |
| Total without the BQU change | | 0.0498 (+5.2%) | 50.0 (+5.2%) |

Skip unit: 32 lanes with one slot's configuration each, plus one shared 8-slot table (the RTL has one lane). The lane counts are combinational here (WNS above); they can be registered, they go into the FIFO. Buffers (SRAM) are not counted, like in results.json.
