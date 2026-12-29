# syn: synthesis

Two flows, both on **ASAP7** (7 nm predictive PDK, 7.5-track RVT cells, typical corner, 0.7 V;
BSD-3, Arizona State University / ARM) at 500 MHz, the paper's clock (Table I):

* **Design Compiler, VCS and PrimeTime PX**, the paper's tools. All area, power and energy values in
  this repository come from here: [results_dc.md](results_dc.md), `results_dc.json`.
* **Yosys 0.33 + ABC** with **OpenSTA** for timing and a power estimate. It needs no licence and is
  kept as a cross-check: [results.md](results.md), `results.json`.

Commands of the open-source flow:

    python hardware/scripts/get_asap7.py        # once: hardware/syn/lib/asap7_rvt_tt.lib (needs git and 7z)
    python hardware/scripts/run_synth.py        # about 4 min: hardware/syn/build/<block>/, hardware/syn/results.md / .json
    python hardware/scripts/run_synth.py --emit-dc   # Synopsys DC + PrimeTime scripts in hardware/syn/dc/

Requires Linux or WSL with `yosys`, `7z` and OpenSTA's `sta` on the PATH (without
`sta` only area is reported). None of these tools are needed for RTL simulation.

## How the core area is computed

The 32×4 core is not synthesized flat (4096 RACs is about 10 M cells).
Each block is synthesized once and the core is the sum: 128 × PE (32 RACs each) +
32 × LGU + 1 × BQU + 128 × Weight FIFO (one part per PE) + 4 × accumulator adder bank. Not included:
on-chip buffers and accumulator storage (SRAM macros in the paper), the controller and KV writer,
the second weight register of `WS_OVERLAP` (about 1 %) and wiring. `hardware/syn/wrappers/acc_adders.v` is the accumulator's arithmetic without its
storage.

The baseline blocks in `hardware/rtl/baseline/` (one FPE PE, FIGLUT's LUT generator) are
synthesized in the same flows for the simulator's energy comparison.

## Results

The zero point is folded into the LGU, as in the paper: on the first bit-plane the
LGU emits the full 16-entry LUT with z added to every entry (16 FP16 adders in a
third LGU stage), and the RACs only read.

| Block | Design Compiler (mm²) | Paper Table VII (mm²) | Ratio | Yosys (mm²) |
|---|---:|---:|---:|---:|
| PE array | 0.627 | 0.459 | 1.4× | 0.742 |
| LGUs | 0.063 | 0.017 | 3.7× | 0.085 |
| BQU | 0.043 | 0.014 | 3.1× | 0.048 |
| Weight FIFOs | 0.058 | 0.030 | 1.9× | 0.072 |
| Accumulator adders | 0.015 | – | | 0.016 |
| Total | 0.805 | 0.532 | 1.5× | 0.963 |

Per unit: FP16 adder 43 µm², FP16 multiplier 69 µm², FP32 adder 98 µm², RAC 138 µm²
(paper: 0.459 mm² / 4096 ≈ 112 µm² per RAC including its PE share). The PE's LUT
register is 256 bits (16 entries). Adding z in every RAC instead of in
the LGU would cost about 0.13 mm² more (Yosys).

The BQU is synthesized for the largest case in the evaluation, 4-bit keys with AS-Bit on
OPT-6.7B: 128 channels and 5 bit-planes. Its min/max tree is a pipelined reduction tree, as in
the paper (Sec. IV-B), with one register level per tree level. The calibrated Key constants stay in their buffer and each stage reads the ones it needs
(`key_req`), as in the paper's Fig. 6, so the BQU has no registers for them.

Sources of the remaining gap. Points 2 to 4 and the accumulator adders are about 35 % of it, the rest is larger FP arithmetic:

1. **FP32 running sums.** The FP32 adder is most of a RAC. A restructured adder with the same results saves
   only 8 % of its area (Yosys), and the FP32 adder of Synopsys DesignWare only 4 %. The paper does not state the
   precision of its sums, nor whether its PEs have a register before the adder
   ([below](#check-a-register-before-the-fp32-adder)).
2. **The BQU is fully parallel**: 128 channels × (1 + 5 planes) FP16 adders, one
   token per cycle. A plane-serial design (5 cycles per token, reusing 128 adders)
   would be roughly 3–4× smaller, close to the paper's size.
3. **Weight FIFOs** have 8 entries, built from flip-flops. Up to 8 entries are in use, because the
   weights of a step wait until the LUT reaches the last PE of the row.
4. **LGU zero-point hardware**: 4 multipliers and 3 adders for the dot product plus
   16 fold adders (the paper does not specify this hardware). Sharing the 12 table
   adders over two cycles on plane 0, or computing z once per (token, group) outside
   the LGU, would reduce it.
5. **The library.** The paper uses TSMC 7 nm, we use the open ASAP7. Its cell footprint is 0.76 to 1.07× TSMC's;
   small gates may be up to 1.4× larger. The effect is not separated. Our FPE PE is 1.76× the paper's and our LUT PE 1.36×;
   with a register before the FP32 adder they would be about 1.29× and 1.41×, so the library could explain much of the PE part.

## Timing and power

* **Timing.** With Design Compiler every block meets 2 ns, including the RAC's LUT read and FP32 add in
  one cycle. Wires and the clock tree are not included. Each block is synthesized alone, with inputs that arrive
  at the start of the cycle. The RTL therefore keeps other blocks out of the FP32 adder's cycle: the PE stores
  the Weight FIFO's output in its weight register before use, and the accumulator has registers between its
  memory and its adders.
* **Changed after these runs.** The two register stages above are newer than the Synopsys results. In the PE, the
  selection between prefill and decode patterns moved from behind the weight register to in front of it, with the
  same number of registers. The accumulator's memory registers (3,072 data bits per column) are not in the area, and
  that change has not been synthesized.
* **Decode path in one netlist.** One Weight FIFO and one PE, synthesized together at 2 ns without the read-out multiplexer:

  | | Area (µm²) | Slack, Design Compiler | Slack, PrimeTime | Worst path |
  |---|---:|---:|---:|---|
  | Before the change | 5,569 | 0.000 ns | −0.002 ns | FIFO → table read → FP32 adder |
  | Now | 5,249 (−5.7 %) | 0.000 ns | −0.003 ns | table register → table read → FP32 adder; paths from the FIFO have 1.25 ns left |

  Both reach 2 ns without wires. The 2 to 3 ps in PrimeTime (0.15 % of the clock) come from the slightly different delay
  calculation of the two tools. Design Compiler stops improving a path once it meets the clock, so a slack of zero is
  no measure of the highest speed, but it leaves no margin: wires and clock uncertainty would need a slower clock or a
  further register. The PE and the FIFO synthesized separately add up to 5,347 µm² with the multiplexer (about 130 µm² with
  Yosys), so the core area of 0.80 mm² stays valid for the current Verilog to about 1 %.
* **Yosys.** The flow does no gate sizing or
  buffering, so its large negative slacks (RAC −2.7 ns) say nothing about the design.
* **Power.** PrimeTime PX with recorded inputs and gate delays: 1.90 W for the core, the average over
  the test recordings, in which the PEs work 128 of 180 cycles. At full load it is 2.36 W in prefill and 2.28 W in decode.
  Without gate delays the average is 0.72 W, because glitches in the FP adders are missed. The Yosys
  flow's estimate (10 % toggle rate on every input) is 0.96 W.

## Extensions (this branch)

E1, E2 and E3 were run with Design Compiler and PrimeTime, like the base core:

| | Area (mm²) | Power, blocks busy (W) |
|---|---:|---:|
| Base core | 0.805 | 1.90 |
| Core with E3 (24-bit integer entries) | 0.431 (−46 %) | 0.74 (−61 %) |
| Added by E1 | +0.013 (+1.6 %) | below +0.01 |
| Added by E1 and E2 | +0.065 (+8.1 %) | +0.07 |
| Added by E1 and the E2 simple version | +0.015 (+1.8 %) | – |

Block by block: [results_dc.md](results_dc.md). The largest E1 + E2 parts are the 32 skip-unit lanes
(+6.2 %) and the BQU that uses its 5 encoder stages twice (+1.0 %; 9 stages: +3.7 %). The change in the cache writer
(+0.1 %) was only measured with the open-source flow.

The tables below come from the open-source flow. They also cover the variants that were not used,
which have not been run with Design Compiler. Compare them only with the open-source base core
(0.963 mm², or 0.925 mm² with the current Verilog of the LUT read).

| Script | Blocks | Result file | Outcome |
|---|---|---|---|
| `run_synth_e4.py` | E3 integer LUT entries: converters, LGU, RAC, PE, accumulator adders, for several entry widths | `results_e4.md` | 24-bit entries: core 0.963 → 0.504 mm² (−48 %), power −52 %. Used. |
| `run_synth_formats.py` | other formats for the entries: narrower integers, block floating point, mini-floats | `results_formats.md` | none clearly better than 24-bit integers |
| `run_synth_pclass.py` | several accumulators per RAC, split by magnitude; a unit that finds the grid from exponents | `results_pclass.md` | several accumulators make the core 9 to 46 % larger. Not used. |
| `run_synth_e10.py` | LGU with mantissa-limited scale multipliers | `results_e10.md` | core −0.7 %. Not used. |
| `run_synth_e12.py` | E1 + E2 logic: lane counts in the FIFOs, lane enables, bound unit, skip unit (32 lanes), address generator, exponent shifters, BQU with 9 encoder stages (the earlier version) | `results_e12.md` | core +0.094 mm² (+9.7 %), power estimate +11.8 %. Most of it: the 32 skip-unit lanes (+5.6 %) and the BQU's 4 extra planes (+3.3 %). The bound and skip units are pipelined to one FP32 add per stage (worst slack −3.6 ns, like the array's PE in this unsized flow). With the E2 simple version (`--only-final` runs just its unit) the total is +0.038 mm² (+4.0 %). |

The scripts are in `hardware/scripts/`; the wrappers in `wrappers/` other than `acc_adders.v` belong to
them. Each script says at the top how long it takes. What the formats mean and how accurate they are:
[E3_lut_formats.md](../../results/extensions/E3_lut_formats.md).

## Check: a register before the FP32 adder

In both PEs the multiplier or the table read and the FP32 adder work in the same cycle, so the adder sees many glitches.
We tested a register between them (Synopsys, with gate delays, same results one cycle later). **The design and all other
numbers of this repository do not use it**, because the paper does not say whether its PEs have one.

| | Without (this repository) | With the register |
|---|---:|---:|
| FPE, one multiply-accumulate | 1.60 pJ | 0.83 pJ (−48 %) |
| RAC, one lookup and add | 0.81 pJ | 0.56 pJ (−31 %) |
| Area of one FPE PE | 274.8 µm² | 201.4 µm² |
| Area of one RAC | 137.5 µm² | 143.4 µm² |
| Total energy FPE / FIGLUT / Omni-LUT KV4 | 326 / 266 / 183 J | 282 / 248 / 166 J |
| Omni-LUT against FPE / FIGLUT | −44 % / −31 % | −41 % / −33 % |

Totals: simulated, OPT-6.7B, 8,192 input and 512 output tokens, idle energies from Synopsys ([clock_energy.md](clock_energy.md)).
With the register only in the PEs of the FP16 array, the savings would be −35 % and −30 %.

## Check: energy without glitches

All our logic energies come from a gate simulation with gate delays, so they include glitches. The paper names gate-level simulation with VCS and
PrimeTime PX (Sec. V-C), but not whether gate delays were used. This table repeats the comparison with the power that Synopsys gives without gate
delays. Clock of idle units, SRAM and DRAM stay the same. **The main numbers of this repository include glitches**, because real chips have them.

| OPT-6.7B, 8,192 input and 512 output tokens | With glitches (this repository) | Without | Paper |
|---|---:|---:|---:|
| Compute energy FPE | 142.0 J | 69.4 J | 163.3 J |
| Compute energy FIGLUT | 92.1 J | 41.0 J | 93.4 J |
| Compute energy Omni-LUT KV4 | 78.2 J | 28.3 J | 64.0 J |
| Compute ratio FPE / Omni-LUT | 1.82× | 2.46× | 2.55× |
| Compute ratio FIGLUT / Omni-LUT | 1.18× | 1.45× | 1.46× |
| Total energy against FPE / FIGLUT | −44 % / −31 % | −48 % / −38 % | −50 % / −38 % |
| The same at 32,768 input tokens | −47 % / −40 % | −55 % / −51 % | −46 % / −41 % |

* **For the paper leaving glitches out:** at 8,192 tokens the ratios and savings nearly match without them. The operations of all designs become
  about 3 times cheaper, but the clock and weight shifting of the baselines' arrays stay (38 of FPE's 69 J), so they weigh more.
* **Against:** without glitches the joules are only 0.42 to 0.44 of the paper's, for all three designs. With glitches FIGLUT agrees and the other two are
  within 13 to 22 %. At 32,768 tokens the savings match with glitches and are too large without them.
* So the check does not show what the paper did. It shows that glitches could explain most of why our saving is smaller at 8,192 tokens.

Reproduce: `python hardware/scripts/sim_compare.py --energy hardware/configs/energy_synth_asap7_mem_clk_noglitch.yaml` (add `--fig11` for other lengths).
`hardware/scripts/clock_energy.py` writes this energy table from `results_dc.json`.

## Synopsys flow

Method, tool versions and limits: [results_dc.md](results_dc.md). `results_dc.json` holds the values the tools
reported; `hardware/scripts/dc_report.py` formats them and `hardware/scripts/synth_to_energy.py` turns them
into the simulator's energy table.

`python hardware/scripts/run_synth.py --emit-dc` writes, per block, `hardware/syn/dc/<block>.tcl`
(DC: analyze, elaborate with the same parameters, 500 MHz clock, `compile_ultra`,
area / timing / power reports, netlist, SDC, SDF) and `hardware/syn/dc/<block>_pt.tcl`
(PrimeTime PX with a VCD or SAIF). Set `RTL=<repo>/hardware/rtl`, `TARGET_DB=<your .db files>`
and, for a library in ns, `LIB_TIME=ns` (ASAP7 uses ps). ASAP7 comes as Liberty text; Library
Compiler turns it into `.db`. The power script needs a VCD from a gate-level simulation of the
netlist, with the netlist as instance `dut` in a testbench `tb`. The scripts use the settings
of the full run; these generated files themselves have not been run on every block. For power with
glitches, annotate the simulation with the SDF file PrimeTime writes.
