# Design Compiler and PrimeTime results

Written by `hardware/scripts/dc_report.py` from `results_dc.json`. These are the area, timing, power and energy
values the repository uses. The older open-source flow ([results.md](results.md)) is kept as a cross-check.

Clock 500 MHz, ASAP7 RVT TT NLDM (202 cells). Area = sum of cell areas, no wires, no SRAM.

## Blocks

| Block | What | Area (µm²) | Slack (ns) | Power (mW) | Power without gate delays (mW) | Energy per operation |
|---|---|---:|---:|---:|---:|---|
| pe | PE: LUT register + 32 RACs + weight register + output select | 4894.3 | +0.000 | 11.9561 | 4.1341 | 33.6 pJ (128 accumulate cycles in 180 cycles) |
| lgu | LUT Generation Unit, 3 stages (z folded in) | 1963.7 | +0.000 | 3.6711 | 1.3764 | 10.3 pJ (128 LUTs built in 180 cycles) |
| fifo | Weight FIFO of one PE (32 x 4 bit x 8) | 452.4 | +1.317 | 0.6902 | 0.6735 | 1.94 pJ (128 entries stored and read in 180 cycles) |
| acc_bank | accumulator adders of one column (32 FP32) | 3631.8 | +0.000 | 11.2535 | 3.6331 | 22.5 pJ (64 accumulate cycles in 64 cycles) |
| bqu | BQU, D = 128, 5 planes, pipelined | 42784.9 | +0.000 | 120.9706 | 48.6444 | 310 pJ (39 head vectors in 50 cycles) |
| rac | one RAC: LUT read + FP32 accumulate | 137.5 | +0.001 | 0.2885 | 0.0971 | 0.811 pJ (128 lookups in 180 cycles) |
| fp16_add | FP16 adder | 42.6 | +0.008 | 0.1575 | 0.0420 | 0.315 pJ (180 additions in 180 cycles) |
| fp16_mul | FP16 multiplier | 68.8 | +0.001 | 0.1798 | 0.0790 | 0.36 pJ (180 multiplications in 180 cycles) |
| fp32_add | FP32 adder | 97.5 | +0.001 | – | – | – |
| fpe_pe | baseline: FPE PE, FP16 multiply + FP32 accumulate | 274.8 | +0.001 | 0.7944 | 0.2637 | 1.6 pJ (179 MACs in 180 cycles) |
| figlut_lgu | baseline: FIGLUT LUT generator, 14 FP16 adds, 3 stages | 564.9 | +0.000 | 2.2153 | 0.7366 | 4.43 pJ (180 LUTs built in 180 cycles) |
| pe_e3 | E3 PE: 24-bit entries, 32 integer RACs | 2186.5 | +0.070 | 3.4585 | 2.5734 | 9.73 pJ (128 accumulate cycles in 180 cycles) |
| lgu_e3 | E3 LGU: 8 converters + 24-bit integer table | 1319.9 | +0.000 | 2.1114 | 1.1268 | 5.94 pJ (128 LUTs built in 180 cycles) |
| acc_bank_e3 | E3 accumulator adders of one column (32 x 32-bit integer) | 870.5 | +0.565 | 1.9411 | 1.6054 | 3.88 pJ (64 accumulate cycles in 64 cycles) |
| fix_to_fp32 | E3 output converter, one lane | 40.4 | +0.164 | 0.0711 | 0.0297 | 0.142 pJ (256 conversions in 256 cycles) |
| rac_e3 | one E3 RAC | 56.5 | +0.466 | – | – | – |
| fifo_e12 | E1 Weight FIFO with a 6-bit lane count | 473.2 | +1.273 | 0.6861 | 0.6727 | 2.68 pJ (184 entries stored and read in 360 cycles) |
| e1_lane_gate | E1 read enables of one PE | 4.4 | +1.778 | – | – | – |
| e1_lane_count | E1 lane counts of one step | 421.4 | +0.852 | – | – | – |
| fp16_exp_shift | E1 exponent shifter | 11.3 | +1.232 | – | – | – |
| bqu_e12 | E1 BQU with 9 encoder stages (earlier version, not used) | 72162.6 | +0.000 | 201.2570 | 71.5496 | 557 pJ (39 head vectors in 54 cycles) |
| bqu_loop | E1 BQU, D = 128, 5 encoder stages used twice, version with joined outputs (JOIN = 1, for the power recordings); few tokens need round 2 | 51053.5 | +0.000 | 122.0230 | – | 394 pJ (39 head vectors in 63 cycles) |
| bqu_loop_2r | the same block, every token needs round 2 | 51053.5 | +0.000 | 135.3330 | – | 673 pJ (39 head vectors in 97 cycles) |
| bqu_loop_e1 | E1 BQU as used, in front of the cache writer (JOIN = 0) | 49551.4 | +0.000 | – | – | – |
| kvw_base | cache writer without second parts (HI = 0), one Key group (KG = 1) | 2295.0 | +0.747 | – | – | – |
| kvw_e1 | E1 cache writer (HI = 3), one Key group (KG = 1) | 3185.0 | +0.649 | – | – | – |
| bqu_feed | E1 issue rule in front of the BQU | 6.3 | +1.638 | – | – | – |
| sideband_fifo | E2 side FIFO (12 bit x 8) | 47.8 | +1.661 | 0.0689 | 0.0674 | 0.264 pJ (184 entries stored and read in 353 cycles) |
| e2_bound | E2 bound unit | 1721.9 | +0.000 | 1.8867 | 1.7833 | 8.51 pJ (184 steps in 415 cycles) |
| e2_skip | E2 skip unit, one lane with the table | 2011.7 | +0.000 | 2.7314 | 2.1029 | 5.94 pJ (560 tokens in 609 cycles) |
| e2_skip_1slot | E2 skip unit, one lane without the table | 1568.9 | +0.000 | 2.0411 | 1.4348 | 5.1 pJ (560 tokens in 700 cycles) |
| e12_walk | E1 / E2 address generator | 112.4 | +0.044 | – | – | – |
| e2_final | E2 simple version, 32 lanes | 1578.0 | +0.001 | 2.0727 | 1.9518 | 9.1 pJ (36 cycles with up to 32 scores in 79 cycles) |

–: no recorded inputs for this block, so no power, or not measured without gate delays.

## 32×4 core (sum of blocks)

| Part | Area (mm²) | Paper (mm², Table VII) | Power (mW) |
|---|---:|---:|---:|
| PE array (128 PEs x 32 RACs) | 0.6265 | 0.459 | 1530.4 |
| LGUs (32) | 0.0628 | 0.017 | 117.5 |
| BQU | 0.0428 | 0.014 | 121.0 |
| Weight FIFOs (128) | 0.0579 | 0.03 | 88.3 |
| Accumulator adders (4 x 32 FP32) | 0.0145 | – | 45.0 |
| Total | 0.8045 | 0.532 (incl. control) | 1902.2 |

The area is 1.5× the paper's (open-source flow: 1.8×).

## 32×4 core with E3 (24-bit integer LUT entries)

| Part | Area (mm²) | Power (mW) |
|---|---:|---:|
| PE array (128 PEs x 32 RACs) | 0.2799 | 442.7 |
| LGUs (32) | 0.0422 | 67.6 |
| BQU | 0.0428 | 121.0 |
| Weight FIFOs (128) | 0.0579 | 88.3 |
| Accumulator adders (4 x 32) | 0.0035 | 7.8 |
| Output converters (128) | 0.0052 | 9.1 |
| Total | 0.4315 | 736.4 |

Against the base core: area −46 %, power −61 %.

## Logic added by E1 and E2

| Part | Block | Count | Area (mm²) | Power while working (mW) |
|---|---|---:|---:|---:|
| Weight FIFOs: + 6-bit lane count | fifo_e12 | 128 | 0.00266 | -0.52 |
| read enables, one per PE | e1_lane_gate | 128 | 0.00056 | 0.12 ¹ |
| lane counts of one step | e1_lane_count | 1 | 0.00042 | 0.27 ¹ |
| exponent shifters | fp16_exp_shift | 4 | 0.00005 | 0.03 ¹ |
| BQU: 5 encoder stages used twice | bqu_loop_e1 | 1 | 0.00677 | 1.05 |
| cache writer: second parts | kv_writer_e1 | 1 | 0.00090 | 0.93 ¹ ² |
| E2 side FIFO | sideband_fifo | 1 | 0.00005 | 0.07 |
| E2 bound unit | e2_bound | 1 | 0.00172 | 1.89 |
| E2 skip unit: shared table | e2_skip | 1 | 0.00044 | 0.69 |
| E2 skip unit, one per lane | e2_skip_1slot | 32 | 0.05020 | 65.32 |
| address generator | e12_walk | 1 | 0.00011 | 0.13 ¹ |
| Total | | | 0.0639 | 70.0 |

Area +7.9 % of the base core. With the E2 simple version (`e2_final`, 0.0016 mm²) in place of the bound unit, the side FIFO and the skip units: +0.0130 mm² (+1.6 %).

¹ No recorded inputs for this small block: power estimate of the open-source flow (results_e12.json).

² Area: `kvw_e1` - `kvw_base` + `bqu_feed`. Both writers were built with one Key group instead of 33, because the Key
permutation is the same in both. Power: clock energy of the added registers. The writer itself is not in the core area.

The area of the E1 quantizer is that of `bqu_loop_e1`. Its power was recorded with `bqu_loop` (JOIN = 1), which has more
registers. `bqu_loop_2r` is the same block as `bqu_loop`. `bqu_e12` is the earlier E1 quantizer with 9 stages and is not in the sum.
PrimeTime gives `bqu_loop` and `bqu_loop_e1` a slack of -0.003 ns on the way back from the last stage to the first one.

The FIFO and BQU rows are differences to the base blocks. A negative FIFO power means the recordings differ: the E1
FIFO was recorded with more idle cycles (184 entries in 360 cycles, base 128 in 180). The simulator uses energy per entry.

## Verilog change for VCS

VCS rejects a part-select with a variable index in a net assignment, so `rac.v` reads the LUT through an array of
16 entries. The behaviour is the same (bit-exact tests, formal equivalence), but Yosys maps it to fewer gates. The
open-source results (`results.md`) use the earlier Verilog. With the current one Yosys gives 0.925 mm² for the core
instead of 0.963 mm², a RAC of 158.7 µm² instead of 167.9 µm² and a PE of 5493.9 µm² instead of 5795.8 µm².

## Method

* Tools: Design Compiler R-2020.09-SP3, VCS U-2023.03, PrimeTime PX T-2022.03-SP2. Library Compiler converts the official ASAP7 Liberty files to `.db`.
* Synthesis: `compile_ultra`, 2 ns clock, zero input and output delay. Every block meets the clock. `compile_ultra` of
  Design Compiler T-2022.03-SP5 stopped with an internal error on the RAC, so the older version is used.
* Inputs: recorded from the bit-exact RTL testbenches (one decode pass for the PE, LGU and FIFO; one prefill pass for the
  accumulator; the baselines and FP16 units get operands from the same activations and scales).
* Simulation: VCS runs the netlist with the gate delays PrimeTime calculates (SDF) and compares every output bit with the
  RTL. The simulation clock is 1.3 times slower so that every path settles; the dynamic power is scaled back to 2 ns.
* Power: PrimeTime PX, averaged over the whole recording including its idle cycles.
* Energy per operation = power × recorded time / operations. `synth_to_energy.py` writes these values into
  `hardware/configs/energy_synth_asap7.yaml`.

## Limits

* Without gate delays the power is up to 3.7 times lower, because glitches inside the adders are missed. The FP32 adders
  have the most. Very short glitches count as full swings, which probably overstates the power of deep logic somewhat.
* No wires, clock tree, SRAM or control logic. These would raise area and power.
* Half and full adder cells use one delay per input and output instead of delays that depend on the other inputs.
* The recorded PE, LGU and FIFO passes work in 128 of 180 cycles. The clock energy of the idle cycles is counted, which
  slightly overstates the energy per operation.
