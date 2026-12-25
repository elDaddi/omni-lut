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
| e2_bound | E2 bound unit | 2080.7 | 18761 | -3550.08 | 2.446 |
| e2_skip | E2 skip unit, one lane, 8-slot table | 2200.3 | 21398 | -3208.15 | 3.101 |
| e2_skip_1slot | E2 skip unit, one lane, 1 slot | 1700.5 | 17610 | -3244.59 | 1.904 |
| e12_walk | E1/E2 address generator | 166.2 | 1845 | 0.0 | 0.131 |
| bqu_e12 | BQU, D = 128, 9 planes, VEXT | 80206.4 | 882405 | -7162.1 | 105.940 |
| e2_final | E2 skip unit, final-score rule, all 32 lanes | 1656.8 | 14812 | -1794.41 | 1.831 |
| e2_final_extmax | the same, maximum from the VPU | 771.8 | 6294 | -1713.03 | 0.933 |

## Added to the 32×4 core (0.963 mm², 957 mW estimate)

| Part | Count | Area (mm²) | Power est. (mW) |
|---|---:|---:|---:|
| Weight FIFOs: + 6-bit lane count | 128 | 0.0033 | 5.42 |
| LANE_EN: lane count -> read enables, one PE | 128 | 0.0005 | 0.12 |
| lane counts of one step, all PEs | 1 | 0.0006 | 0.27 |
| FP16 a * 2^-k, RNE | 4 | 0.0001 | 0.03 |
| bound side band FIFO | 1 | 0.0001 | 0.08 |
| E2 bound unit | 1 | 0.0021 | 2.45 |
| E2 skip unit: shared 8-slot configuration table | 1 | 0.0005 | 1.20 |
| E2 skip unit, one lane, 1 slot | 32 | 0.0544 | 60.94 |
| E1/E2 address generator | 1 | 0.0002 | 0.13 |
| BQU: 9 planes + VEXT instead of 5 | 1 | 0.0321 | 41.98 |
| **Total** | | **0.0938 (+9.7%)** | **112.6 (+11.8%)** |
| Total without the BQU change | | 0.0617 (+6.4%) | 70.6 (+7.4%) |

## Alternative E2 rule (tested, not used)

Drop a token when its final score is more than tau below the best score (`rtl/e12/e2_final.v`). It replaces the bound unit, its side band FIFO and the skip unit.

| E2 decision logic | Area (mm²) | Power est. (mW) |
|---|---:|---:|
| Bound rule (used) | 0.0571 (+5.9%) | 64.7 |
| E2 skip unit, final-score rule, all 32 lanes | 0.0017 (+0.2%) | 1.8 |
| the same, maximum from the VPU | 0.0008 (+0.1%) | 0.9 |

E1 + E2 with the final-score rule: 0.0384 mm² (+4.0%) instead of 0.0938 mm² (+9.7%).

Skip unit: 32 lanes with one slot's configuration each, plus one shared 8-slot table (the RTL has one lane). The lane counts are combinational here (WNS above); they can be registered, they go into the FIFO. Buffers (SRAM) are not counted, like in results.json.

Timing: the bound and skip units are pipelined to at most one FP32 add per stage. Their remaining negative slack is that add plus unbuffered fan-out of the stage's select bits, the same as the array's own PE and RAC in results.md (this flow does no gate sizing or buffering; DC is needed to close 500 MHz).
