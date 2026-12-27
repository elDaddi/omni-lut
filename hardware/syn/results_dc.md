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

–: no recorded inputs for this block, so no power.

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
