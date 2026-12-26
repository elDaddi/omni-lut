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
32 × LGU + 1 × BQU + 128 × Weight FIFO (one part per PE) + 4 × accumulator adder bank. Not included:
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
| PE array | 0.742 | 0.459 | 1.6× |
| LGUs | 0.085 | 0.017 | 5.0× |
| BQU | 0.048 | 0.014 | 3.4× |
| Weight FIFOs | 0.072 | 0.030 | 2.4× |
| Accumulator adders | 0.016 | – | |
| Total | 0.963 | 0.532 | 1.8× |

Per unit: FP16 adder 52 µm², FP16 multiplier 102 µm², FP32 adder 107 µm², RAC 168 µm²
(paper: 0.459 mm² / 4096 ≈ 112 µm² per RAC including its PE share). The PE's LUT
register is 256 bits (16 entries). Adding z in every RAC instead of in
the LGU would cost about 0.13 mm² more.

The BQU is synthesized for the largest case in the evaluation, 4-bit keys with AS-Bit on
OPT-6.7B: 128 channels and 5 bit-planes. Its min/max tree is a pipelined reduction tree, as in
the paper (Sec. IV-B), with one register level per tree level; the slowest tree stage takes
0.40 ns. The calibrated Key constants stay in their buffer and each stage reads the ones it needs
(`key_req`), as in the paper's Fig. 6, so the BQU has no registers for them.

Sources of the remaining gap, largest first:

1. **FP adders are not optimized.** They are written for clarity (loop-based
   leading-zero count and alignment); DC with DesignWare would give smaller and
   faster ones. The FP32 accumulator adder is most of a RAC.
2. **The BQU is fully parallel**: 128 channels × (1 + 5 planes) FP16 adders, one
   token per cycle. A plane-serial design (5 cycles per token, reusing 128 adders)
   would be roughly 3–4× smaller, close to the paper's size.
3. **Weight FIFOs** have 8 entries, built from flip-flops. Up to 8 entries are in use, because the
   weights of a step wait until the LUT reaches the last PE of the row.
4. **LGU zero-point hardware**: 4 multipliers and 3 adders for the dot product plus
   16 fold adders (the paper does not specify this hardware). Sharing the 12 table
   adders over two cycles on plane 0, or computing z once per (token, group) outside
   the LGU, would reduce it.

## Timing and power caveats

* **Timing.** ABC maps for the 2 ns target, but no gate sizing or buffering is done
  after mapping (no placement, no `repair_design`), so high-fanout nets (LUT select bits)
  show large negative slack (RAC −2.7 ns; Weight FIFO −0.3 ns).
  Logic depth in this flow: FP16 add about 2.2 ns, FP32 add about 3.5 ns, FP16
  multiply about 0.9 ns. The BQU's slowest path is in the encoder, not the min/max tree:
  the Key/Value select bit of a plane stage drives about 2000 gates without buffers
  (7.0 of the 9.15 ns), then one FP16 adder. The RAC (read + FP32 add in one cycle) misses
  2 ns in this flow, but **Design Compiler closes it at 500 MHz without an extra pipeline
  register** ([results_dc.md](results_dc.md)). The other blocks have not been run there yet.
* **Power** is an estimate: OpenSTA `report_power` with an assumed 10 % toggle rate on
  every input, an ideal clock (no clock tree) and no wires, giving about 0.96 W for the
  core. The paper uses PrimeTime PX with switching activity from gate-level simulation
  of real tensors. That is done for the RAC so far: 0.089 mW, against 0.142 mW estimated here.

## Extensions (this branch)

Same flow and same clock as above. Every table compares with the paper's FP16-entry design.

| Script | Blocks | Result file | Outcome |
|---|---|---|---|
| `run_synth_e4.py` | E3 integer LUT entries: converters, LGU, RAC, PE, accumulator adders, for several entry widths | `results_e4.md` | 24-bit entries: core 0.963 → 0.504 mm² (−48 %), power −52 %. Used. |
| `run_synth_formats.py` | other formats for the entries: narrower integers, block floating point, mini-floats | `results_formats.md` | none clearly better than 24-bit integers |
| `run_synth_pclass.py` | several accumulators per RAC, split by magnitude; a unit that finds the grid from exponents | `results_pclass.md` | several accumulators make the core 9 to 46 % larger. Not used. |
| `run_synth_e10.py` | LGU with mantissa-limited scale multipliers | `results_e10.md` | core −0.7 %. Not used. |
| `run_synth_e12.py` | E1 + E2 logic: lane counts in the FIFOs, lane enables, bound unit, skip unit (32 lanes), address generator, exponent shifters, BQU with 9 planes | `results_e12.md` | core +0.094 mm² (+9.7 %), power estimate +11.8 %. Most of it: the 32 skip-unit lanes (+5.6 %) and the BQU's 4 extra planes (+3.3 %). The bound and skip units are pipelined to one FP32 add per stage (worst slack −3.6 ns, like the array's PE in this unsized flow). With the E2 simple version (`--only-final` runs just its unit) the total is +0.038 mm² (+4.0 %). |

The scripts are in `hardware/scripts/`; the wrappers in `wrappers/` other than `acc_adders.v` belong to
them. Each script says at the top how long it takes. What the formats mean and how accurate they are:
[E3_lut_formats.md](../../results/extensions/E3_lut_formats.md).

The baseline in these tables is the core with the earlier Verilog of the LUT read (0.963 mm²). The
E3 blocks already used the array read that `rac.v` now has everywhere ([results_dc.md](results_dc.md)).
With the same read in the baseline (0.925 mm²), E3's area saving is 45 % instead of 48 %. Its power
saving has not been recomputed. All of these tables are replaced after the Design Compiler run.

## Synopsys flow

Results so far: [results_dc.md](results_dc.md). RAC: 137.5 µm² (Yosys 158.7 µm² for the same Verilog), 500 MHz met.
The core total above stays on the Yosys numbers until every block has been run, so that the two
flows are not mixed. It also still uses the Verilog from before the LUT read in `rac.v` was rewritten
for VCS; with the current Verilog, Yosys gives 0.925 mm² instead of 0.963 mm².

`python hardware/scripts/run_synth.py --emit-dc` writes, per block, `hardware/syn/dc/<block>.tcl`
(DC: analyze, elaborate with the same parameters, 500 MHz clock, `compile_ultra`,
area / timing / power reports, netlist, SDC, SDF) and `hardware/syn/dc/<block>_pt.tcl`
(PrimeTime PX with a VCD or SAIF). Set `RTL=<repo>/hardware/rtl`, `TARGET_DB=<your .db files>`
and, for a library in ns, `LIB_TIME=ns` (ASAP7 uses ps). ASAP7 comes as Liberty text; Library
Compiler turns it into `.db`. The power script needs a VCD from a gate-level simulation of the
netlist, with the netlist as instance `dut` in a testbench `tb`. The scripts use the settings that
worked for the RAC; these generated files themselves have not been run on every block.
