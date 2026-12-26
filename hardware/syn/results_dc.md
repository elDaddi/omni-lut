# Design Compiler and PrimeTime results

Status: 26 Dec 2026. Only the RAC has been run so far. The other blocks follow, and the core
totals, the energy table and the simulator results are replaced together once all of them are done.
Until then every other number in this repository comes from the open-source flow
([results.md](results.md)).

## RAC (LUT read + FP32 accumulate, 500 MHz)

| | Yosys + OpenSTA | Design Compiler + PrimeTime |
|---|---:|---:|
| Cell area, same Verilog | 158.7 µm² | 137.5 µm² (−13 %) |
| Worst slack at 2 ns | −2.72 ns ² | +0.001 ns (met) |
| Power | 0.142 mW (assumed 10 % input activity) ² | 0.089 mW (switching activity from gate-level simulation) ¹ |
| of which leakage | | 0.0001 mW |
| Netlist against the golden test vectors | not run | bit-exact (180 cycles, 5728 output bits) ¹ |

¹ Taken on a first netlist of the same RTL, compiled with a CCS version of the same ASAP7 cells
(135.0 µm², slack +0.001 ns). It is measured again on the 137.5 µm² netlist in the full run.

² From the earlier Verilog of the table read, before the change described below.

The two power values are not a like-for-like comparison: the first assumes an activity, the
second uses the activity of the recorded test inputs.

## Verilog change and its effect on the older numbers

VCS rejects a part-select with a variable index in a net assignment, so `rac.v` now reads the LUT
through an array of 16 entries. The behaviour is the same (bit-exact tests, formal equivalence), but
Yosys maps the array read to fewer gates. Rerun with Yosys, area only:

| | Earlier Verilog (used in results.md) | Current Verilog |
|---|---:|---:|
| RAC | 167.9 µm² | 158.7 µm² |
| PE (32 RACs) | 5795.8 µm² | 5493.9 µm² |
| 32×4 core | 0.963 mm² | 0.925 mm² (1.7× the paper) |

`results.md`, the energy table and every figure still use the earlier Verilog (0.963 mm²).

## Setup

* Library: ASAP7 RVT TT, the same official NLDM Liberty files as the open-source flow
  (`get_asap7.py`), converted to `.db` with Synopsys Library Compiler. 202 cells.
* Synthesis: Design Compiler R-2020.09-SP3, `compile_ultra`, 2 ns clock, zero input and output
  delay, no wires, no SRAM. (T-2022.03-SP5 stopped with an internal error in `compile_ultra` on
  this block.)
* Simulation: VCS U-2023.03, zero-delay gate-level replay of inputs recorded from the bit-exact
  RTL testbenches.
* Power: PrimeTime PX T-2022.03-SP2, averaged, switching activity from that simulation (VCD).
