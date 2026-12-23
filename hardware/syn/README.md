# syn: synthesis

Open-source flow: **Yosys 0.33 + ABC** mapping to **ASAP7** (7 nm predictive PDK,
7.5-track RVT cells, typical corner, 0.7 V; BSD-3, Arizona State University / ARM),
and **OpenSTA** for timing and a power estimate. Target clock 500 MHz, as in the
paper (Table I).

    python hardware/scripts/get_asap7.py        # once: hardware/syn/lib/asap7_rvt_tt.lib (needs git and 7z)
    python hardware/scripts/run_synth.py        # about 4 min: hardware/syn/build/<block>/, hardware/syn/results.md / .json
    python hardware/scripts/run_synth.py --emit-dc   # Synopsys DC + PrimeTime scripts in hardware/syn/dc/

Requires Linux or WSL with `yosys`, `7z` and OpenSTA's `sta` on the PATH (without
`sta` only area is reported). None of these tools are needed for RTL simulation.

## How the core area is computed

The 32×4 core is not synthesized flat (4096 RACs is about 10 M cells for Yosys).
Each block is synthesized once and the core is the sum: 128 × PE (32 RACs each) +
32 × LGU + 1 × BQU + 32 × Weight FIFO + 4 × accumulator adder bank. Not included:
on-chip buffers and accumulator storage (SRAM macros in the paper), the controller
and wiring. `hardware/syn/wrappers/acc_adders.v` is the accumulator's arithmetic without its
storage.

The baseline blocks in `hardware/rtl/baseline/` (one FPE PE, FIGLUT's LUT generator) are
synthesized in the same flow for the simulator's energy comparison.

## Results (500 MHz; see `results.md`)

The zero point is folded into the LGU, as in the paper: on the first bit-plane the
LGU emits the full 16-entry LUT with z added to every entry (16 FP16 adders in a
third LGU stage), and the RACs only read.

| Block | Ours (mm²) | Paper Table VII (mm²) | Ratio |
|---|---:|---:|---:|
| PE array | 0.725 | 0.459 | 1.6× |
| LGUs | 0.085 | 0.017 | 5.0× |
| BQU | 0.052 | 0.014 | 3.7× |
| Weight FIFOs | 0.070 | 0.030 | 2.3× |
| Accumulator adders | 0.016 | – | |
| Total | 0.948 | 0.532 | 1.8× |

Per unit: FP16 adder 52 µm², FP16 multiplier 102 µm², FP32 adder 107 µm², RAC 168 µm²
(paper: 0.459 mm² / 4096 ≈ 112 µm² per RAC including its PE share). The PE's LUT
register is 256 bits (16 entries). Adding z in every RAC instead of in
the LGU would cost about 0.13 mm² more.

The BQU's min/max tree is a pipelined reduction tree, as in the paper (Sec. IV-B), with
one register level per tree level:

| BQU (D = 128, 4 planes) | Area (µm²) | Power est. (mW) | Slowest tree stage | Slowest stage overall |
|---|---:|---:|---:|---:|
| Tree in one cycle (before) | 46801 | 66.3 | 2.83 ns | 9.15 ns |
| Pipelined tree (now) | 51930 | 76.9 | 0.40 ns | 9.15 ns |
| Pipelined tree, Key constants carried through it too | 68398 | 107.9 | 0.40 ns | 9.15 ns |

The added registers are the tree levels and the token waiting for its min and max. The
Key constants are instead read from their buffer when the token leaves the tree
(`key_req`), which avoids the cost in the last row.

Sources of the remaining gap, largest first:

1. **FP adders are not optimized.** They are written for clarity (loop-based
   leading-zero count and alignment); DC with DesignWare would give smaller and
   faster ones. The FP32 accumulator adder is most of a RAC.
2. **The BQU is fully parallel**: 128 channels × (1 + 4 planes) FP16 adders, one
   token per cycle. A plane-serial design (4 cycles per token, reusing 128 adders)
   would be roughly 3–4× smaller, close to the paper's size.
3. **FIFO depth 8**; depth 4 suffices for the current timing and would halve the FIFOs.
4. **LGU zero-point hardware**: 4 multipliers and 3 adders for the dot product plus
   16 fold adders (the paper does not specify this hardware). Sharing the 12 table
   adders over two cycles on plane 0, or computing z once per (token, group) outside
   the LGU, would reduce it.

## Timing and power caveats

* **Timing.** ABC maps for the 2 ns target, but no gate sizing or buffering is done
  after mapping (no placement, no `repair_design`), so high-fanout nets (FIFO read
  pointers, LUT select bits) show large negative slack (FIFO −21 ns, RAC −2.7 ns).
  Logic depth in this flow: FP16 add about 2.2 ns, FP32 add about 3.5 ns, FP16
  multiply about 0.9 ns. The BQU's slowest path is in the encoder, not the min/max tree:
  the Key/Value select bit of a plane stage drives about 2000 gates without buffers
  (7.0 of the 9.15 ns), then one FP16 adder. The RAC (read + FP32 add in one cycle) therefore needs faster
  adders or a pipeline register to reach 500 MHz. Closing timing requires DC or
  OpenROAD.
* **Power** is an estimate: OpenSTA `report_power` with an assumed 10 % toggle rate on
  every input, an ideal clock (no clock tree) and no wires, giving about 0.97 W for the
  core. The paper uses PrimeTime PX with switching activity from gate-level simulation
  of real tensors; `hardware/syn/dc/*_pt.tcl` is set up for that.

## Synopsys flow (optional)

`python hardware/scripts/run_synth.py --emit-dc` writes, per block, `hardware/syn/dc/<block>.tcl`
(DC: analyze, elaborate with the same parameters, 500 MHz clock, `compile_ultra`,
area / timing / power reports, netlist, SDC, SDF) and `hardware/syn/dc/<block>_pt.tcl`
(PrimeTime PX with a VCD or SAIF). Set `RTL=<repo>/rtl` and `TARGET_DB=<your .db>`.
The gate-level VCD can be produced by running the existing testbenches on the DC
netlist with the SDF.
