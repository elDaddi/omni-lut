# Hardware reference

One place to look up every hardware number in this repository: what each block does, how many cycles it
takes, how large it is, how much energy one operation costs, and **where the number comes from**.

Contents: [1 How to read](#1-how-to-read-this-document) · [2 All blocks in one table](#2-all-blocks-in-one-table) ·
[3 Adder and multiplier](#3-inside-one-addition-and-one-multiplication) · [4 Blocks](#4-each-block-cycle-by-cycle) ·
[5 Cost of a table](#5-what-a-lookup-table-costs-build-move-read) · [6 Cycles of an operation](#6-cycles-of-a-whole-operation) ·
[7 Simulator](#7-the-simulator) · [8 Memory](#8-memory-energy) · [9 Deriving a saving](#9-how-an-energy-saving-is-derived) ·
[10 The 8×8 example](#10-the-88-example-start-to-finish) · [11 Paper claims checked](#11-claims-of-the-paper-checked) ·
[12 Limits](#12-limits) · [13 Questions](#13-questions-and-answers) ·
[14 Extensions E1–E4](#14-what-the-extensions-e1-to-e4-add-in-hardware)

## 1. How to read this document

Every value has one of five sources.

| Label | Meaning | File |
|---|---|---|
| **Synopsys** | Area and timing from Design Compiler, energy from PrimeTime with a gate-level simulation in VCS. Open 7 nm library ASAP7, 500 MHz. | [syn/results_dc.md](syn/results_dc.md) |
| **Verilog** | Counted or checked by running our Verilog (Icarus or Verilator) | [latency_check.md](../results/latency/latency_check.md) |
| **Simulated** | Computed by our Python simulator from event counts and cycle formulas | [sim/](sim/README.md) |
| **Sourced** | DRAM and SRAM only: DRAMPower with a Micron datasheet, and CACTI | [memory/README.md](memory/README.md) |
| **Assumed** | Taken from the literature or chosen by us | named where it is used |

Units: 1 cycle = 2 ns (500 MHz). 1 pJ = 10⁻¹² J. 1 mm² = 10⁶ µm².

Terms:

* **Bit-plane.** A quantized number is written `zp + s₁·α₁ + s₂·α₂ + …`, where every sign s is +1 or −1.
  One plane holds one sign bit of every number. A 4-bit number has 4 planes.
* **Step.** The array works on 4 channels at one bit-plane at a time. That is one step, and it uses one table.
* **Table (LUT).** All sums ±c₀ ± c₁ ± c₂ ± c₃ of four scaled inputs. Four sign bits select one entry.
* **RAC** (read-accumulate unit). Reads one entry and adds it to a running sum.
* **Glitch.** While a long adder settles, its internal wires flip several times before the final value. Each flip
  costs energy. All energies here include glitches; this is our choice, the paper does not say ([check](syn/README.md#check-energy-without-glitches)).

## 2. All blocks in one table

Area and energy: **Synopsys**. Cycles: **Verilog**.

| Block | One operation | Cycles | New operation every | Area (µm²) | Energy per operation |
|---|---|---:|---:|---:|---:|
| FP16 adder | one addition | within 1 | cycle | 42.6 | 0.315 pJ |
| FP16 multiplier | one multiplication | within 1 | cycle | 68.8 | 0.360 pJ |
| FP32 adder | one addition | within 1 | cycle | 97.5 | not measured alone (0.703 pJ in the accumulator) |
| RAC | read one entry, add it to the sum | 1 | cycle | 137.5 | 0.811 pJ |
| PE (32 RACs + registers) | hold one table, 32 lookups | 1 to load, 1 to read and add | cycle | 4,894 | 33.6 pJ |
| LGU | build one table | 3 | cycle | 1,964 | 10.3 pJ |
| Weight FIFO of one PE | store and read 128 sign bits | 1 in, 1 out | cycle | 452 | 1.94 pJ |
| Accumulator bank (32 FP32 adders) | add 32 partial sums | 1 to read, 1 to add, 1 to write | cycle | 3,632 | 22.5 pJ |
| BQU | quantize one key or value vector (128 numbers) | 15 | cycle | 42,785 | 310 pJ |
| *Baseline:* FP16 PE (FPE) | one multiply-accumulate | 1 | cycle | 274.8 | 1.60 pJ |
| *Baseline:* FIGLUT table generator | build one table | 3 | cycle | 564.9 | 4.43 pJ |

The whole core:

| Part | Number of blocks | Area (mm²) | Share | Power, average over the test recordings (mW) |
|---|---:|---:|---:|---:|
| PE array | 128 PEs = 4,096 RACs | 0.6265 | 78 % | 1,530 |
| LGUs | 32 | 0.0628 | 8 % | 117 |
| Weight FIFOs | 128 | 0.0579 | 7 % | 88 |
| BQU | 1 | 0.0428 | 5 % | 121 |
| Accumulator adders | 4 banks of 32 | 0.0145 | 2 % | 45 |
| **Total** | | **0.8045** (paper 0.532) | | **1,902** |

The PEs work in 128 of the 180 recorded cycles. At full load the core needs 2.36 W in prefill and 2.28 W in decode.

The memories (SRAM buffers, DRAM), the controller, the wires and the clock tree are not in this area.

## 3. Inside one addition and one multiplication

**Both take less than one cycle.** `rtl/fp/fp_add.v` and `rtl/fp/fp_mul.v` contain no registers: the operands go
in after a clock edge and the result is ready before the next one, 2 ns later. They have no cycle count
of their own. The stages below happen one after another inside those 2 ns.

| | Bits | Area | Time left in the 2 ns cycle | Energy |
|---|---|---:|---:|---:|
| FP16 adder | 1 sign, 5 exponent, 10 fraction | 42.6 µm² | 0.008 ns | 0.315 pJ |
| FP16 multiplier | same | 68.8 µm² | 0.001 ns | 0.360 pJ |
| FP32 adder | 1 sign, 8 exponent, 23 fraction | 97.5 µm² | 0.001 ns | 0.703 pJ, in the accumulator |

The time left is close to zero because the synthesis tool stops speeding a block up once it meets the clock.
It does not mean that 500 MHz is the limit.

An FP16 number is `(−1)^sign × 2^(exponent − 15) × 1.fraction`. The leading 1 is not stored, so the 10 stored
bits give an 11-bit integer M between 1024 and 2047, and the value is `M / 1024 × 2^(exponent − 15)`.

### Multiplication: 1.8 × 0.685

This is input 2 of the [8×8 example](#10-the-88-example-start-to-finish) times its first scale.

| Stage | What the circuit does | Value here |
|---|---|---|
| Operands | round to FP16 | 1.8 → `0 01111 1100110011` = 1.7998, M = 1843; 0.685 → `0 01110 0101111011` = 0.68506, M = 1403 |
| 1. Sign | XOR of the two signs | 0, positive |
| 2. Multiply | 11 × 11 bits → 22 bits | 1843 × 1403 = 2,585,729 |
| 3. Exponent | add, subtract the bias 15, add 1 because the product has its top bit set | 15 + 14 − 15 + 1 = 15 |
| 4. Normalize | shift the leading 1 to the top | already there, no shift |
| 5. Round | keep 11 bits: 2,585,729 / 2,048 = 1262.56, to the nearest integer | 1263 |
| 6. Pack | sign, exponent, fraction (1263 − 1024 = 239) | `0 01111 0011101111` = **1.2334** |

### Addition: −0.4226 + 1.2334

This is the first addition when the LGU builds table 1.

| Stage | What the circuit does | Value here |
|---|---|---|
| Operands | | −0.4226 = `1 01101 1011000011`, M = 1731; 1.2334 = `0 01111 0011101111`, M = 1263 |
| 1. Order | put the larger magnitude first | 1.2334 |
| 2. Align | shift the smaller one right by the exponent difference, 15 − 13 = 2 | 1731 / 4 = 432.75 |
| 3. Add or subtract | the signs differ, so subtract | 1263 − 432.75 = 830.25 |
| 4. Normalize | count the leading zeros (1), shift left, lower the exponent to 14 | 1660.5 |
| 5. Round | nearest; an exact tie goes to the even number | 1660 |
| 6. Pack | fraction 1660 − 1024 = 636 | `0 01110 1001111100` = **0.8105** (exact: 0.8108) |

The align and normalize shifters are what make an adder expensive. A multiplier needs no align step, but its
11 × 11 multiplication is larger. The FP32 adder has the same stages with 24-bit mantissas.

Both units were checked on about 240,000 input pairs each, including rounding ties, infinities, NaN and very small numbers
(**Verilog**, `tb/tb_fp.v`).

## 4. Each block, cycle by cycle

### LGU (table builder): 3 cycles, one table per cycle

| Cycle | What happens | Hardware |
|---:|---|---|
| 1 | multiply the 4 inputs by their scales: cⱼ = aⱼ·αⱼ. On the first plane also aⱼ·zpⱼ. | 8 FP16 multipliers |
| 2 | 8 entries c₀ ± c₁ ± c₂ ± c₃; on the first plane also z = Σ aⱼ·zpⱼ | 6 adders and 6 subtractors for the entries, 3 adders for z |
| 3 | first plane only: 16 entries (± entry) + z | 16 FP16 adders |

* **In:** 4 activations, 4 scales, 4 zero points (FP16). **Out:** 16 entries of 16 bits = 256 bits.
* 3 cycles is the delay of one table. A new table can start every cycle, so 6 tables need 8 cycles, not 18.
* The other 8 of the 16 sign patterns are the negatives of the first 8. They are read with a sign flip and not stored.
  The first plane is the exception, because it carries the zero point (see [section 11](#11-claims-of-the-paper-checked)).
* 1,963.7 µm², 10.3 pJ per table (average over the planes).

### RAC (read and accumulate): 1 cycle

Inside one cycle: a 16-to-1 selector picks the entry, the sign is flipped if needed, FP16 is widened to FP32
(exact, almost free), an FP32 adder adds it to the running sum, and the sum is stored at the clock edge.

* **In:** the 256-bit table, 4 sign bits, the old sum. **Out:** the new sum (32 bits).
* 137.5 µm², of which the FP32 adder is 97.5 (71 %). 0.811 pJ per lookup, mostly the adder.

### PE: 1 cycle to load a table, 1 cycle to use it

One 256-bit table register feeds 32 RACs, so one table serves 32 outputs. The PE also passes the table on to
the next PE of its row, one PE per cycle.

* 4,894 µm²: 32 RACs take 4,400, the registers and the output selector 494.
* 33.6 pJ per working cycle: 32 lookups × 0.811 = 26.0 pJ, and 7.7 pJ for the table and weight registers and their wiring to the RACs.
* An average table has 10 entries (16 on the first of 4 planes, 8 on the others), so moving **one entry into one PE costs
  7.7 / 10 = 0.766 pJ**. A table costs 6.1 pJ (8 entries) or 12.3 pJ (16 entries) per PE.

### Weight FIFO: decode only

A short queue of 8 places × 128 bits per PE. In decode the sign bits wait there until the table arrives at the PE.
The PE stores them in its weight register in the same cycle as the table, and uses both in the next cycle. So the
queue is not read in the cycle of the FP32 addition, which needs almost all of the 2 ns itself.
452.4 µm² and 1.94 pJ per 128-bit entry, written and read (0.0152 pJ per bit).

### Accumulator: prefill only

In prefill the array holds 32 steps at a time. Longer sums need several passes ("folds"), and the accumulator adds
their partial sums: 32 FP32 adders per array column. 3,631.8 µm² per column and 0.703 pJ per addition. Its storage is SRAM
and is counted there. Reading the storage, adding and writing back take one cycle each, with registers in between,
and a new sum starts every cycle. These registers (2,048 bits for the old and new sums and 1,024 for the arriving ones, per column)
are not in the 0.8045 mm².

### BQU (quantizes new keys and values): 15 cycles, one vector per cycle

| Cycles | What happens |
|---:|---|
| 7 | values: smallest and largest of 128 numbers, a tree with log₂(128) = 7 levels, one level per cycle |
| 3 | values: zero point (max + min)/2, step size and scales; subtract the zero point |
| 5 | one plane per cycle: take the sign of the remainder, then subtract sign × scale |

* Keys use zero points and scales prepared offline. They pass through the same pipeline.
* **In:** 128 FP16 numbers. **Out:** 128 signs per plane, and for values one zero point and one set of scales.
* 42,785 µm² and 310 pJ per vector. It works rarely: 1.8·10⁷ vectors in the whole run of section 9 cost 0.006 J.

## 5. What a lookup table costs: build, move, read

Building a table is expensive and reading it is cheap. The table pays off only if enough outputs share it.

| Cost | Energy (Synopsys) | Shared by |
|---|---:|---|
| Build in the LGU | 10.3 pJ per table | all outputs that use the table |
| Move into a PE | 7.7 pJ per table and PE | 32 RACs, 0.24 pJ per lookup |
| Read and add | 0.811 pJ per lookup | nobody |

One 4-bit multiply-accumulate (MAC) needs exactly one lookup on average: a lookup covers 4 channels but only one of 4 planes.

| Where | Outputs per table | Build | Move | Read and add | Total per MAC |
|---|---:|---:|---:|---:|---:|
| Prefill (one array row) | 128 | 0.081 | 0.24 | 0.811 | **1.13 pJ** |
| Decode, linear layer (the whole array) | 4,096 | 0.003 | 0.24 | 0.811 | **1.05 pJ** |
| FP16 multiply-accumulate (FPE baseline) | – | – | – | – | **1.60 pJ** |

**Break-even.** With N ≤ 32 outputs per table the cost is (10.3 + 7.7) / N + 0.811 pJ per MAC. It falls below 1.60 pJ
from **N = 23** outputs. The 8×8 example has only 8, so there the table loses: 153 pJ against 64 MACs × 1.60 = 102 pJ.

**Time.** Building and moving do not slow the array. Tables arrive one per cycle, as fast as the PEs use them.
The delay (3 cycles in the LGU, 1 per PE) is paid once per pass.

## 6. Cycles of a whole operation

An array of 32 rows × 4 PEs × 32 RACs = 4,096 RACs. Number of steps = channels / 4 × planes. The formulas give exactly the cycles
that the Verilog needs, from start to done, in all 18 of 18 test runs (**Verilog**).

| Mode | Used in | What stays in the array | Cycles |
|---|---|---|---|
| **OS-V** (output-stationary) | decode | the running sums; steps stream through | tokens × passes × (steps + 41) + 3 |
| **WS** (weight-stationary) | prefill | the sign bits of 32 steps; tokens stream through | folds × (tokens + 78) + 3 |
| **WS, overlapped folds** (option) | prefill | same | (folds − 1) × max(tokens, 32) + tokens + 75 |

* passes = outputs / 4,096, rounded up. folds = (steps / 32, rounded up) × (outputs / 128, rounded up).
* **41** = 5 pipeline cycles + 4 for the table to pass the 4 PEs + 32 to read out the 32 sums of each PE.
* **78** = 32 to load the sign bits + 46 to fill and empty the array, of which 2 are the registers around the accumulator's memory. **3** = start and finish.

| Example | Calculation | Cycles | Time |
|---|---|---:|---:|
| 8×8 example, one query | 1 × 1 × (6 + 41) + 3 | 50 | 0.1 µs |
| Decode Q·Kᵀ, one head, 8,192 keys (136 steps) | 1 × 2 × (136 + 41) + 3 | 357 | 0.7 µs |
| Decode P·V, one head, 8,192 values | 1 × 1 × (8,192 + 41) + 3 | 8,236 | 16.5 µs |
| Decode q_proj, 4,096 × 4,096 | 1 × 1 × (4,096 + 41) + 3 | 4,140 | 8.3 µs |

Peak rate: 4,096 lookups × 4 channels / 4 planes = 4,096 MACs per cycle, times 500 MHz and 2 operations per MAC = **4.1 TOPS** (paper 4.1).

## 7. The simulator

**Why one is needed.** A whole run (OPT-6.7B, 8,192 input and 512 output tokens) takes 39 billion cycles, far too many to simulate in Verilog.
The paper also uses a simulator (Sec. V-C). Ours is `hardware/sim/`:

1. **List the operations.** Every matrix product of every layer and output token, with its size (`workload.py`).
2. **Count events.** For each one: tables built, entries moved, lookups, FIFO bits, SRAM bits, DRAM bytes (`array.py`).
   The counts follow from the sizes. For example, lookups = tokens × steps × outputs.
3. **Cycles.** Array cycles come from a formula. DRAM cycles = bytes / 102.4, because 51.2 GB/s at 500 MHz is 102.4 bytes per cycle.
   The operation takes the **longer** of the two.
4. **Energy** = Σ (count × energy per event). The energies are read from a table (`configs/energy_*.yaml`).

**How far it is checked.** The array cycles are the exact Verilog formulas of section 6 ([latency_check.md](../results/latency/latency_check.md)):
overlapped folds in prefill, and 128 sums read out per cycle in decode. The overlap is an option of the Verilog that needs a second weight register
in every PE. Without it the total is 79.7 s instead of 78.1 s. The simulator's earlier formulas, with two settings tuned to the paper's Fig. 10, gave the same 78.1 s.

**Energy tables**

| File | Logic | SRAM and DRAM |
|---|---|---|
| **`energy_synth_asap7_mem.yaml`** (the main table) | Synopsys | DRAMPower, a Micron datasheet and CACTI (section 8) |
| `energy_synth_asap7_mem_clk.yaml` (comparison with FPE and FIGLUT) | Synopsys, plus the clock of idle registers from the open-source flow (confirmed with Synopsys) | same |
| `energy_synth_asap7.yaml` | Synopsys | assumed |
| `energy_pratyush.yaml` ("assumed") | literature, 45 nm | assumed |

**How a pJ value is obtained.** Record the inputs of a block in the Verilog test, replay them on its synthesized netlist with real gate delays,
let PrimeTime compute the average power, and divide: energy = power × time / operations. Example RAC:
0.2885 mW × 360 ns / 128 lookups = 0.811 pJ.

## 8. Memory energy

Synthesis covers only the logic. The memory energies come from named outside sources (label **sourced**). An earlier assumed set is
kept for comparison.

| | Sourced (main values) | Assumed | Source |
|---|---:|---:|---|
| DRAM read | 4.00 pJ/bit | 4.5 pJ/bit | DRAMPower with Micron LPDDR5-6400 currents |
| DRAM write | 2.84 pJ/bit | 4.5 pJ/bit | same |
| DRAM standby and refresh | 287 mW for the whole run | 0 | same, 8 GB; 138 mW more for every further 8 GB that weights and KV cache need |
| SRAM read / write | 0.038 / 0.032 pJ/bit | 0.02 / 0.025 pJ/bit | CACTI 7, 32 KB, 22 nm, not scaled to 7 nm |

They are calculated for standard memories, not measured on our design. The SRAM value is the weaker one: a published 7 nm SRAM
is at 0.133 pJ/bit. Details and a check against the paper's Fig. 11(b): [memory/README.md](memory/README.md).

**Fetching a key costs far more than using it.** One key of one head in OPT-6.7B has 96 channels × 4 bits + 32 channels × 5 bits = 544 bits:

| Step | Energy | Time |
|---|---:|---:|
| Read it from DRAM | 2,178 pJ | 68 bytes, 0.66 cycles |
| Write it into SRAM and read it back | 38 pJ | overlaps with the DRAM transfer |
| Its 136 lookups | 110 pJ | with up to 4,096 keys side by side |

## 9. How an energy saving is derived

OPT-6.7B, 4-bit weights, 8,192 input and 512 output tokens, one request (**simulated**, main energy table).

**Step 1: count × energy per event, for Omni-LUT KV4**

| Event | Count | × energy | = J |
|---|---:|---:|---:|
| Lookups | 6.660·10¹³ | 0.8114 pJ | 54.04 |
| Table entries moved into PEs | 2.088·10¹³ | 0.7662 pJ | 16.00 |
| Tables built | 4.909·10¹¹ | 10.32 pJ | 5.07 |
| Accumulator additions | 1.905·10¹² | 0.7033 pJ | 1.34 |
| FIFO bits | 1.787·10¹³ | 0.01517 pJ | 0.27 |
| Vectors quantized in the BQU | 1.783·10⁷ | 310.2 pJ | 0.006 |
| **Logic ("compute energy")** | | | **76.7** |
| SRAM bits read | 1.498·10¹⁴ | 0.0381 pJ | 5.71 |
| SRAM bits written | 8.049·10¹³ | 0.0316 pJ | 2.54 |
| DRAM bits read | 1.843·10¹³ | 4.003 pJ | 73.76 |
| DRAM bits written | 1.557·10¹¹ | 2.843 pJ | 0.44 |
| DRAM standby and refresh | 78.1 s | 287.3 mW | 22.43 |
| Leakage of the core | 78.1 s | 0.627 mW | 0.05 |
| **Total** | | | **181.7** |

**Step 2: the same for the baselines**

| J | FP array or lookups | Table building | Other logic | SRAM | DRAM | Total | Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| FPE (64×64 FP16 array) | 108.1 | – | 0.9 | 5.1 | 180.4 | 294.5 | 178.0 s |
| FIGLUT | 72.6 | 1.9 | 3.3 | 8.9 | 165.6 | 252.3 | 126.5 s |
| **Omni-LUT KV4** | 70.0 | 5.1 | 1.7 | 8.2 | 96.6 | **181.7** | **78.1 s** |

**Step 3: add the clock.** Steps 1 and 2 charge only finished operations. In decode the baselines' arrays are 1.6 to 3 % used, but their
registers are clocked every cycle and new weights shift through them. Values and rules: [syn/clock_energy.md](syn/clock_energy.md).

| J | Compute, operations only | + clock and weight shift | Compute | Total |
|---|---:|---:|---:|---:|
| FPE | 108.9 | 33.1 | 142.0 (paper 163.3) | **327.6** |
| FIGLUT | 77.7 | 14.4 | 92.1 (paper 93.4) | **266.7** |
| Omni-LUT KV4 | 76.7 | 0.6 | 77.4 (paper 64.0) | **182.3** |

**Step 4: compare**

* Total against FPE: 182.3 / 327.6 = 0.56, so **−44 %** (paper −50 %). Operations only: −38 %.
* Total against FIGLUT: 182.3 / 266.7 = 0.68, so **−32 %** (paper −38 %). Operations only: −28 %.
* 83.8 of the 145.3 J saved against FPE come from DRAM.
* The DRAM saving has two causes. The KV cache has 4 bits instead of 16, so 2.32 TB move instead of 4.04 TB. And the run is
  shorter, so standby power is paid for 78 s instead of 178 s.
* With the assumed memory values and operations only the totals are 257.8, 228.8 and 165.4 J: −36 % and −28 %.

**Where the time and energy go**

| Omni-LUT KV4 | Time | Limited by | Logic | DRAM | Total |
|---|---:|---|---:|---:|---:|
| Prefill, 8,192 tokens | 30.9 s | the array | 71.6 J | 10.7 J | 89.3 J |
| Decode, 512 tokens | 47.2 s | DRAM, except P·V | 5.1 J | 86.0 J | 92.4 J |

In the last decode step, one layer (cycles, for all 32 heads; the longer one counts):

| Operation | Array | DRAM |
|---|---:|---:|
| q_proj (k, v and o_proj are alike) | 4,140 | **82,480** |
| fc1 (fc2 is alike) | 16,551 | **328,480** |
| Q·Kᵀ | 17,088 | **185,520** |
| P·V | **279,936** | 185,040 |

## 10. The 8×8 example, start to finish

One query against 8 keys, 8 channels each, keys quantized to 3 bits, decode mode. Data: `examples/attention_8x8.json`. Everything below is
printed by one command, which also runs the example on the full Verilog core:

```
python hardware/scripts/worked_example.py          # steps, counts, cycles, energy
python hardware/scripts/worked_example.py --rtl    # also the Verilog core, cycle by cycle (about 45 s)
```

**Sizes.** 8 channels / 4 = 2 groups, × 3 planes = **6 steps**, so 6 tables. Each table is read by 8 keys: **48 lookups**.
A direct calculation needs 8 × 8 = 64 multiply-accumulates.

**Query 1** = [−0.5, 1.8, 0.93, 0.39, −1.38, −1.38, −1.77, 1.46]. Key 1 at every step:

| Step | Channels | Plane | a·α | Signs of key 1 | Entry read | Running sum |
|---:|---|---:|---|---|---:|---:|
| 1 | 1–4 | 1 | −0.423, 1.233, 0.583, 0.243 | − − + + | −0.604 | −0.604 |
| 2 | 1–4 | 2 | −0.190, 0.727, 0.347, 0.124 | + − + + | −0.446 | −1.050 |
| 3 | 1–4 | 3 | −0.119, 0.227, 0.186, 0.081 | − − + + | +0.160 | −0.890 |
| 4 | 5–8 | 1 | −0.766, −1.116, −1.078, 1.221 | + + + + | −1.303 | −2.193 |
| 5 | 5–8 | 2 | −0.291, −0.401, −0.589, 0.363 | + + + + | −0.917 | −3.110 |
| 6 | 5–8 | 3 | −0.217, −0.260, −0.242, 0.210 | − + + − | −0.495 | **−3.605** |

Step 1 by hand: 0.423 − 1.233 + 0.583 + 0.243 = 0.016. The zero point part of channels 1–4 is −0.620 and is already inside the table: 0.016 − 0.620 = −0.604.
In step 4 the zero point part is +0.436.

| Score of key | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Table, 3-bit keys | −3.605 | 3.362 | 2.006 | −2.987 | 1.903 | −1.270 | 0.911 | 1.144 |
| Exact, without quantization | −3.588 | 3.406 | 1.558 | −3.289 | 2.128 | −0.918 | 0.732 | 1.484 |

The difference comes from the 3-bit keys, not from the tables.

**Cycle by cycle in the Verilog core** (all 8 outputs match the golden model bit for bit):

| Cycles | What happens |
|---|---|
| 1 | running sums cleared |
| 2–7 | the controller sends steps 1 to 6, one per cycle |
| 3–8 | inputs and scales of steps 1 to 6 are at the LGU |
| 6–11 | the finished tables leave the LGU, 3 cycles after their inputs |
| 7–12 | the tables are in the first PE, and its RACs read and add |
| 8–13 | the new running sums are visible: −0.604, −1.050, −0.890, −2.193, −3.110, −3.605 |
| 8–15 | the controller waits until the last table has passed all 4 PEs |
| 16–47 | read-out, 32 cycles, one result per PE and cycle |
| 48–50 | finish |

Total: 1 × 1 × (6 + 41) + 3 = **50 cycles = 100 ns**. Only 6 of them do lookups. The rest is start-up and read-out, which a real
operation with 136 or more steps hardly notices.

**Energy**

| Event | Count | × energy | = pJ | Source |
|---|---:|---:|---:|---|
| Tables built | 6 | 10.32 | 61.9 | Synopsys |
| Entries moved into the PE: 2 tables of 16, 4 of 8 | 64 | 0.766 | 49.0 | Synopsys |
| Lookups | 48 | 0.811 | 38.9 | Synopsys |
| FIFO bits | 192 | 0.0152 | 2.9 | Synopsys |
| **Logic** | | | **152.8** | |
| SRAM bits read / written | 1,088 / 832 | 0.0381 / 0.0316 | 67.7 | sourced |
| DRAM: 24 B of key bits + 64 B of scales and zero points | 704 bits | 4.003 | 2,818 | sourced |

DRAM standby power is left out: for a run of 100 ns it has no meaning.
The simulator charges only the 48 useful lookups. In the Verilog the other 24 RACs of the same PE switch as well, because power
gating is per PE. This matters only for operations as small as this one.

## 11. Claims of the paper, checked

We do not take a claim as true because it is printed. "Confirmed" means that our own design or runs show the same.

| Claim in the paper | Our result | Verdict |
|---|---|---|
| Half a table is enough, the other half by sign flip (Sec. IV-C) | True without a zero point | confirmed |
| The zero point z is added to every entry of the first plane's table (Sec. IV-C) | The paper does not say how this fits with half a table: a sign flip would also flip z, an error of 2z (1.24 in step 1 of the example). We assume 16 entries on the first plane and 8 on all others. | **gap in the paper**, closed by our assumption |
| The LGU has two stages | Enough for the 8 entries. Our third stage adds the zero point. | partly |
| Table building adds no stall cycles | One table per cycle, 3 cycles delay | confirmed (Verilog) |
| Online KV quantization adds no cycles | One vector per cycle. Each vector is ready 15 cycles later; the simulator does not charge this. | confirmed for the rate |
| Peak 4.1 TOPS (W4) and 5.46 TOPS (KV3) | Same by counting | confirmed |
| OS-V is 1.49× faster than OS in decode, 1.68× than WS; WS 1.30× than OS in prefill | 1.57×, 1.55×, 1.03× | decode close; **prefill not reproduced**. OS is not in our Verilog, and overlapping folds were chosen after seeing this figure |
| Latency about 84 s (64 J / 0.76 W) | 78.1 s | close, 7 % lower |
| Core area 0.532 mm² | 0.8045 mm² | **1.5× larger** |
| Compute energy FPE / Omni-LUT = 2.55 | 1.84 (operations only: 1.42) | **smaller saving** |
| Compute energy FIGLUT / Omni-LUT = 1.46 | 1.19 (operations only: 1.01) | **smaller saving**, and only because idle PEs are clocked |
| Total energy −50 % vs FPE, −38 % vs FIGLUT | −44 %, −32 % (operations only: −38 %, −28 %) | **smaller saving** |
| Compute energy shares: PE 90.1 %, LGU 5.4 %, FIFO 3.9 %, BQU 0.25 % (Table VII) | 90.2 %, 6.3 %, 1.6 %, 0.14 %, and accumulator 1.7 % | close; FIFO lower |

**Where the paper's compute saving comes from.** Not from cheaper operations. At full load its Table VI gives 1.75 W for FPE and 1.65 to
1.83 W for Omni-LUT at the same throughput. The saving comes from decode, where the baselines' arrays run 8 to 13 times longer than ours, almost empty.
We first charged these empty cycles nothing. With their clock and weight shifting, the two ratios rise from 1.42 to 1.84 and from 1.01 to 1.19.

**What still differs.** FIGLUT's compute energy now agrees (92 J, paper 93 J). Our Omni-LUT needs 77 J instead of 64 J: the FP32 adder in the RAC is most of
it, and most of its energy is glitches. Our FPE needs 142 J instead of 163 J: the paper's idle array draws more than ours, and the paper does not describe why.
Without glitches in all designs the compute ratios would be 2.53 and 1.49, close to the paper's 2.55 and 1.46, but the joules only about 0.43 of the paper's.
The paper does not say whether it counts glitches ([syn/README.md](syn/README.md#check-energy-without-glitches)).
With clock gating in all designs the savings would shrink again to about −38 % and −28 %. Details: [syn/clock_energy.md](syn/clock_energy.md).

## 12. Limits

Every choice behind these numbers that the paper does not state: [ASSUMPTIONS.md](../ASSUMPTIONS.md).

* No place and route: wires, clock tree and controller are missing from area and energy. They would raise both.
* SRAM and DRAM energies are calculated, not measured on our design. The SRAM value is for 22 nm and unscaled. SRAM leakage and the
  DRAM interface on the chip are not counted.
* Very short glitches count as full swings, which probably overstates the energy of the adders. Without gate delays the core power
  is 723 mW instead of 1,902 mW; the cell power probably lies between. Wires and the clock tree come on top.
* The recordings contain idle cycles (128 working cycles of 180), whose clock energy is included. This slightly overstates the energy per operation.
* DRAM time assumes the full 51.2 GB/s. Refresh and page changes would take up to about 7 % of it.
* The Verilog has no DRAM, no softmax and no layer normalization. Those are only in the simulator.
* Conventional OS and the baselines' arrays exist only in the simulator. For the baselines, one PE and one table generator were synthesized.

## 13. Questions and answers

**What happens inside one FP add and one multiply, and how long does it take?**
Add: order, align, add, normalize, round, pack. Multiply: XOR the signs, add the exponents, multiply the mantissas, normalize, round,
pack. Both finish within one 2 ns cycle and have no registers inside. FP16 add: 42.6 µm², 0.315 pJ. FP16 multiply: 68.8 µm², 0.360 pJ.
FP32 add: 97.5 µm². Worked with real bits in [section 3](#3-inside-one-addition-and-one-multiplication).

**What does it cost to build a table?**
8 multipliers and 31 adders in the LGU, 3 cycles, 10.3 pJ. A new table starts every cycle. In prefill 128 outputs share it (0.08 pJ per lookup),
in decode linear layers 4,096 (0.003 pJ).

**What does it cost to move a table to the PEs?**
One cycle per PE. 6.1 pJ for 8 entries and 12.3 pJ for 16 entries per PE, or 0.24 pJ per lookup with all 32 RACs working. This value
includes the weight registers and the wiring inside the PE. Wires between PEs are not included.

**What does one lookup cost?**
1 cycle and 0.811 pJ, including the FP32 addition. The addition is the largest part.

**What does it cost to bring K and V from DRAM?**
4.0 pJ per bit read (DRAMPower with Micron currents), plus standby power for as long as the run takes. One 128-channel key is
544 bits, about 2,180 pJ, 20 times the energy of its lookups.
At 102.4 bytes per cycle it takes 0.66 cycles.

**When does a table not pay off?**
When fewer than about 23 outputs share it ([section 5](#5-what-a-lookup-table-costs-build-move-read)).

**Is the latency cycle-accurate?**
The array part is: the formulas equal the Verilog cycle counts exactly in 18 of 18 runs. DRAM time is a bandwidth model, not cycle-accurate.

**Why not run everything in Verilog?**
39 billion cycles. Single operations run in Verilog, the rest follows from formulas that were checked on them.

**How was the energy measured?**
Not on a chip. Logic: Synopsys PrimeTime calculates it from the synthesized gates, with real operands and gate delays. DRAM: DRAMPower
with the currents of a Micron LPDDR5 datasheet. SRAM: CACTI.

**Why are the paper's savings not reached?**
We reach −44 % and −32 % instead of −50 % and −38 %. DRAM agrees with the paper; the rest is compute energy, where our Omni-LUT needs 77 J
(paper 64 J) and our FPE 142 J (paper 163 J). Glitches, which we count, could explain most of the smaller saving at this length, but not the joules.
See [section 11](#11-claims-of-the-paper-checked).

**Why is the area 1.5× the paper's?**
About 35 % of the difference is hardware we chose: a BQU that handles all planes in parallel, 8-deep FIFOs, adders for the zero point,
and accumulators. The rest is larger FP arithmetic. The library (open ASAP7, not TSMC 7 nm) could explain much of that part, but we have not
separated it. Our adder is not the cause: the one from Synopsys DesignWare is only 4 % smaller ([syn/README.md](syn/README.md)).

**Where does the energy go?**
Over the whole run 53 % is DRAM and 39 % the PE array. In decode DRAM is 93 %.

## 14. What the extensions E1 to E4 add in hardware

This section exists only on the `extensions` branch. What each extension does and its accuracy: [EXTENSIONS.md](../EXTENSIONS.md). Everything is off by default.
Area and energy: **Synopsys**, except the power of four tiny blocks (†) and of the cache writer (††), which are estimates
of the open-source flow. Cycles: **Verilog**.
Energy savings: **simulated**.

### On one page

| | Hardware change | Area | Cycles | Total energy (8K input) |
|---|---|---|---|---:|
| **E1** elastic bit-planes | the quantizer uses its 5 stages twice, a cache writer for two parts, a lane count in the FIFOs, address generator | +0.011 mm² (+1.4 %) | a second Q·Kᵀ pass for the first and newest tokens, fewer steps for old tokens | −5 % |
| **E2** value-row skipping | bound unit, 32 skip lanes, side FIFO, address generator | +0.053 mm² (+6.5 %) | +41 per tile and test plane, fewer P·V steps | −4 % |
| E2 simple version | one comparison unit instead of the bound and skip units | +0.002 mm² (+0.2 %) | none in the array, fewer P·V steps | −5 % |
| **E1 + E2** | both | +0.064 mm² (+7.9 %) | both | −7 % |
| **E3** integer tables | FP32 adders become 32-bit integer adders | **−0.373 mm² (−46 %)** | none | −29 % |
| **E4** batched decode | overlapped folds (option `WS_OVERLAP`), 128 more register bits per PE | about +1 % (estimated) | WS formula instead of OS-V for linear layers | −25 % per request (16 requests) |

### E1 and E2: added blocks

| Block | What it does | Cycles | Area (µm²) | Energy per operation |
|---|---|---|---:|---:|
| Quantizer, 5 stages used twice | writes every token once with the most planes it will ever need, up to 9 | 15 (as the base); a token with more than 5 planes takes 20 and one more input cycle | 49,551 (base 42,785) | 394 pJ per vector (base 310), 673 with a second round |
| Cache writer, change only †† | takes planes 6 to 9 of a token later than the first 5 | a group of 4 value tokens with P > 5 planes: P + 1 | +896 | about 2 pJ per cycle |
| FIFO with lane count | 6 more bits: how many of the 32 RACs read this step | as before | 473 (base 452) | 2.68 pJ per entry ‡ |
| Read enables of one PE † | switches off RACs whose token has no more planes | within the step | 4.4 | – |
| Lane counts of one step † | computes the 6-bit counts | within the step | 421 | – |
| Exponent shifter (4) † | halves a scale for the extra planes: exponent − k | within the step | 11.3 | – |
| Bound unit (E2) | from the table: the most that the unread planes can still add to a score | 1 step per cycle | 1,722 | 8.51 pJ per step |
| Skip unit, one lane (E2) | running maximum, threshold, keep or drop | 6 from token to decision, one token per cycle | 1,569 (2,012 with the shared table) | 5.1 pJ (5.94) per token |
| Side FIFO (E2) | carries step information to the bound unit | 1 in, 1 out | 47.8 | 0.264 pJ per entry |
| Address generator † | lists the tokens to read | one token per cycle | 112 | – |
| E2 simple version, 32 lanes | maximum of the final scores, then one comparison per token | 32 scores per cycle | 1,578 | 9.1 pJ per cycle |

‡ Recorded with more idle cycles than the base FIFO, so the two energies are not directly comparable.

**Why five quantizer stages are enough.** Each stage finds one bit-plane and passes on what is left of the value. For a token with more than 5 planes, what leaves stage 5
goes into stage 1 again, with the scales of planes 6 to 9. It takes the place of the token that would have entered 5 cycles later. Other tokens can come out between the two
parts, so each part carries the token's position and the writer puts it in the right place. With the hand-set plan only the first token of a prompt needs a second round. A
quantizer with 9 stages also works (72,163 µm², 557 pJ per vector); this branch used it before.
The way back from stage 5 to stage 1 is the slowest path: Design Compiler just meets 2 ns, PrimeTime misses it by 0.003 ns, without wires.

**Why the bound needs no adder.** The most a plane can add is |c₀| + |c₁| + |c₂| + |c₃|. That sum is already in the table, at the entry whose
signs match the signs of the c. The unit reads it and adds up the planes that are still unread.

### E3: blocks that change

| Block | FP16 table entries | E3, 24-bit integers | Change |
|---|---:|---:|---:|
| RAC, area | 137.5 µm² | 56.5 µm² | −59 % |
| PE, area / energy per working cycle | 4,894 µm² / 33.6 pJ | 2,187 µm² / 9.73 pJ | −55 % / −71 % |
| LGU, area / energy per table | 1,964 µm² / 10.3 pJ | 1,320 µm² / 5.94 pJ | −33 % / −42 % |
| Accumulator bank, area / energy | 3,632 µm² / 22.5 pJ | 871 µm² / 3.88 pJ | −76 % / −83 % |
| Output converter (new, 128) | – | 40.4 µm² / 0.142 pJ per output | |
| **Core** | **0.8045 mm², 1,902 mW** | **0.4315 mm², 736 mW** | **−46 %, −61 %** |

All numbers of one row of activations share one exponent, so table entries and sums are plain integers. An integer adder needs no align, normalize or round
stage ([section 3](#3-inside-one-addition-and-one-multiplication)). The cycle counts do not change.
Without glitches the core power falls by only 29 %: much of the saving is glitch power of the FP32 adders.

### Where each saving comes from

OPT-6.7B, 8,192 input and 512 output tokens, per request, in J:

| | PE array | LGU | FIFO + accumulator | E1/E2 logic | SRAM | DRAM | Total | Change | TB from DRAM | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| KV4 | 70.0 | 5.1 | 1.7 | – | 8.2 | 96.6 | 181.7 | | 2.32 | 78.1 s |
| E1 | 67.5 | 4.9 | 1.6 | 0.006 | 7.9 | 90.7 | 172.6 | −5 % | 2.18 | 73.7 s |
| E2 | 69.7 | 5.0 | 1.6 | 0.05 | 8.2 | 90.1 | 174.7 | −4 % | 2.16 | 73.3 s |
| E1 + E2 | 67.3 | 4.9 | 1.5 | 0.05 | 7.9 | 87.7 | 169.4 | −7 % | 2.10 | 71.7 s |
| E3 | 20.3 | 2.9 | 0.5 | – | 8.2 | 96.6 | 128.6 | −29 % | 2.32 | 78.1 s |
| E4, 16 requests | 70.0 | 5.3 | 1.5 | – | 7.8 | 52.0 | 136.6 | −25 % | 0.77 | 48.9 s |
| E1 + E2 + E3 | 19.5 | 2.8 | 0.5 | 0.05 | 7.9 | 87.7 | 118.4 | −35 % | 2.10 | 71.7 s |
| All four, 16 requests | 19.5 | 2.9 | 0.3 | 0.05 | 7.4 | 41.3 | 71.4 | −61 % | 0.55 | 42.5 s |

* This table uses operation energies only (`energy_synth_asap7_mem.yaml`). With the clock energy of [section 9](#9-how-an-energy-saving-is-derived) KV4 needs 182.3 J, and no saving
  of an extension changes by more than 0.6 points at 1K, 8K or 32K (`sim_combinations.py --memory sourced-clock`).
* **E3** depends on how much energy glitches really cost: its total saving lies between −7 % (no glitches) and −29 % (all glitches, as in the table). A register before the FP32 adder of
  the base design would remove part of them, and E3 would then save 22 % ([syn/README.md](syn/README.md#check-a-register-before-the-fp32-adder)).
* **E1 and E2** save DRAM reads of the KV cache, and standby power because the run is shorter. Their own logic uses 0.05 J.
* **E3** saves only logic: 70.0 + 5.1 + 1.3 J become 20.3 + 2.9 + 0.2 J.
* **E4** reads the weights once for all 16 requests instead of once per request.
* **E4 needs more memory.** Sixteen requests at 8K need a 24 GB DRAM, and its standby power is charged (564 mW instead of 287 mW). At 32K they need 80 GB:
  E4 alone then uses 36 % **more** energy than KV4, all four together 35 % less.

### Limits of these numbers

* E1 and E2 are tested together in Verilog, and E3 is tested with overlapped folds. No single build has all four. The bound unit still expects FP16 entries, so E2
  with E3 needs a small change in the Verilog.
* The skip unit and the address generator are tested next to the core, driven by its real outputs, but are not wired into it.
* E4's choice of dataflow and the softmax are only in the simulator.

### Questions on the extensions

**What does E1 cost?** 1.4 % more core area, mostly the way back in the quantizer. Each new vector costs 394 instead of 310 pJ, or 673 with a second round, which is small: a head
writes one key and one value vector per output token but reads thousands. The second rounds make the run above 0.002 % longer. With an
auto-tuned plan, where every new token needs a second round, it is at most 0.08 % (OPT-1.3B, 1K input) and 0.02 % on OPT-6.7B and LLaMA2-7B, one request.

**What does E2 cost, and does it pay off?** 0.053 mm² and 0.05 J, for 6.6 J less DRAM energy in the run above.

**Why does E3 save so much, when a table lookup looks cheap?** Because 71 % of a RAC is its FP32 adder, and there are 4,096 of them.

**Does E3 lose accuracy?** Perplexity changes by at most 0.06 % on OPT-1.3B, OPT-6.7B and LLaMA2-7B at 2K tokens. The 32-bit sums needed up to 31 bits, so longer contexts are not
yet proven safe ([EXTENSIONS.md](../EXTENSIONS.md#e3-integer-table-entries)).

**How is a "−x %" computed?** Total J with the extension divided by total J of KV4, minus 1. Each total is Σ (count × energy per event), as in
[section 9](#9-how-an-energy-saving-is-derived).
