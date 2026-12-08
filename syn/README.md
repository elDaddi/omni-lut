# C4–C5: synthesis

Open flow: **Yosys 0.33 + ABC** mapping to **ASAP7** (7 nm predictive PDK,
7.5-track RVT cells, typical corner, 0.7 V; BSD-3, Arizona State Univ./ARM),
**OpenSTA** for timing and a power estimate. 500 MHz like the paper (Table I).

    python scripts/get_asap7.py        # once: syn/lib/asap7_rvt_tt.lib (needs git + 7z)
    python scripts/run_synth.py        # ~4 min: syn/build/<block>/, syn/results.md/.json
    python scripts/run_synth.py --emit-dc   # Synopsys DC + PrimeTime scripts in syn/dc/

Runs on Linux / WSL (Yosys, 7z, OpenSTA `sta` on PATH; without `sta` you get
area only). The tools are not needed for the RTL simulations.

## How the core number is built

The 32×4 core is not synthesized flat (4096 RACs is ~10 M cells for
Yosys). Each block is synthesized once and the core is the sum:
128 × PE (32 RACs each) + 32 × LGU + 1 × BQU + 32 × Weight FIFO + 4 × accumulator
adder bank. Not included: on-chip buffers / accumulator storage (SRAM macros
in the paper), the controller, wires. `syn/wrappers/acc_adders.v` is the
accumulator's arithmetic without its storage.

## Results (500 MHz, see results.md)

Zero point folded into the LGU, as in the paper (2026-12-08): on the first
bit-plane the LGU sends the full 16-entry LUT with z added to every entry
(16 FP16 adders in a third LGU stage); the RACs only read. Bit-identical to
the first version, which added z in every RAC.

| Part | Ours (mm²) | z in RAC (first run) | Paper Table VII (mm²) | Ratio |
|---|---:|---:|---:|---:|
| PE array | 0.725 | 0.888 | 0.459 | 1.6× |
| LGUs | 0.085 | 0.055 | 0.017 | 5.0× |
| BQU | 0.047 | 0.047 | 0.014 | 3.3× |
| Weight FIFOs | 0.070 | 0.070 | 0.030 | 2.3× |
| Accumulator adders | 0.016 | 0.016 | (in control?) | |
| Total | 0.943 | 1.075 | 0.532 | 1.8× |

Per unit: FP16 adder 52 µm², FP16 multiplier 102 µm², FP32 adder 107 µm²,
RAC 168 µm² (was 208; paper: 0.459 mm² / 4096 ≈ 112 µm² per RAC incl. its
PE share). The PE's LUT register is 256 bits now (16 entries).

Where the remaining gap comes from (in order of size):

1. **FP adders not optimized.** Ours are written for clarity (loop-based
   leading-zero count and alignment); DC with DesignWare would give smaller
   and much faster ones. The FP32 accumulator adder is most of a RAC.
2. **BQU fully parallel.** 128 channels × (1 + 4 planes) FP16 adders,
   one token per cycle. One plane per cycle (4 cycles per token, reusing
   128 adders) would be roughly 3–4× smaller, about the paper's size.
3. **FIFO depth 8**; 4 is enough for the timing we have (halves the FIFOs).
4. **LGU zero-point hardware**: 4 multipliers + 3 adders for the dot
   product and 16 fold adders (our choice; the paper does not say how it is
   built). Sharing the 12 table adders over two cycles on plane 0, or
   computing z once per (token, group) outside the LGU, would shrink it.

## Timing and power: read with care

* **Timing.** ABC maps for the 2 ns target, but nothing sizes gates or
  buffers high-fanout nets after mapping (no placement, no
  `repair_design`), so wide fanouts (FIFO read pointers, LUT select bits)
  get huge delays: FIFO −21 ns, RAC −2.7 ns. As logic depth: FP16 add
  ~2.2 ns, FP32 add ~3.5 ns, FP16 mul ~0.9 ns in this flow, so the RAC
  (read + FP32 add in one cycle) needs faster adders or a pipeline register
  to reach 500 MHz. A real answer needs DC (or OpenROAD).
* **Power** is an **estimate**: OpenSTA `report_power` with an assumed 10%
  toggle rate on every input, ideal clock (no clock tree), no wires.
  ~0.97 W for the core this way (1.1 W with z in the RACs). The paper uses PrimeTime PX with switching
  activity from gate-level simulation of real tensors; `syn/dc/*_pt.tcl`
  is set up for that.

## Synopsys flow (when the lab has it)

`python scripts/run_synth.py --emit-dc` writes, per block,
`syn/dc/<block>.tcl` (DC: analyze, elaborate with the same parameters,
500 MHz clock, `compile_ultra`, area/timing/power reports, netlist, SDC,
SDF) and `syn/dc/<block>_pt.tcl` (PrimeTime PX with a VCD/SAIF). Set
`RTL=<repo>/rtl` and `TARGET_DB=<your .db>`. The gate-level VCD can come
from the existing testbenches run on the DC netlist + SDF.
