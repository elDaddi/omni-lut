# Zero point added at the end (`ZP_END`)

An option, off by default. The paper adds the zero point's part z to every entry of the first bit-plane's table (Sec. IV-C).
Our default therefore stores 16 entries on that plane and 8 on all others. With `ZP_END = 1` every table has 8 entries, and
Z = Σ a·zp, one number per token and set of scales, is added once per output.

## How it works

| Part | Default | `ZP_END = 1` |
|---|---|---|
| LGU | 3 stages; stage 3 adds z to 16 entries | 2 stages; z (4 multipliers, 3 adders) goes out beside the table |
| PE | 16 entries × 16 bits | 8 entries × 16 bits, sign flip on every plane |
| Sum of z | inside the tables | `lut/zp_chain.v`: one FP32 adder and register per array row; one FP32 word per token in a small memory |
| Adding Z, prefill (WS) | – | the partial sums of the last pass start at Z instead of 0, so no extra addition |
| Adding Z, decode (OS-V) | – | the accumulator's adders, idle in decode, add it while the results are read out: 2 cycles later |
| Q·Kᵀ | z in the tables | can be left out (`zp_on = 0`): the same shift for every key of a head, which softmax ignores |
| Step order | group by group | plane by plane, so that Z is complete before the last pass |

Cycles: WS one less per pass, OS-V one less per output tile and two more per operation. Very short reductions need one or two more passes
(`hardware/sim/rtl_timing.py`). OPT-6.7B, 8,192 input and 512 output tokens: run time unchanged (below 0.1 %).

## Accuracy

The result is not bit-identical to the default, because the additions round in another order. It is slightly closer to exact arithmetic
(synthetic data, relative error): weights with 2,048 inputs 4.1e-4 (default 5.2e-4), P·V over 2,048 tokens 1.8e-4 (2.2e-4), Q·Kᵀ over 2,000 keys
4.0e-4 (5.4e-4). Without Z in Q·Kᵀ the largest softmax error against exact arithmetic is 9e-5 (default 1.4e-4). With E1 and E2 the shift is
still equal for all keys, since the zero points belong to the channel; the E2 bound rule changed 2 of 7,600 decisions, the simple version none.
Perplexity was not run.

## Area and energy (Synopsys)

Design Compiler, VCS and PrimeTime PX as for all other blocks, 2 ns, glitches included. Old and new blocks got the same recorded inputs, and
every netlist gave the expected bits. Values: `zp_end.json`.

| | Default | `ZP_END` | Change |
|---|---:|---:|---:|
| PE, 32 RACs | 4,860 µm² | 4,374 µm² | −10 % |
| LGU, with the row's z adder | 1,964 µm² | 1,425 µm² | −27 % |
| Accumulator adders of one column, with operand registers | 4,118 µm² | 4,201 µm² | +2 % |
| **Core** (128 PEs, 32 LGUs, 4 accumulators change) | **0.805 mm²** | **0.725 mm²** | **−9.8 %** |

Not in the core area: the 4-byte word per token that Z needs, and the buffers. Every block meets 2 ns with about zero slack, in both designs:
the tool makes a block smaller until it just meets the clock. Wires are not included.

| pJ per table | PE, default | PE, `ZP_END` | LGU, default | LGU + z adder, `ZP_END` |
|---|---:|---:|---:|---:|
| Prefill, weights | 27.2 | 26.1 (−4 %) | 13.8 | 11.3 (−18 %) |
| Prefill, P·V | 26.7 | 23.6 (−12 %) | 13.5 | 10.5 (−23 %) |
| Decode, weights | 35.5 | 27.5 (−22 %) | 9.1 | 12.0 (+31 %) |
| Decode, default design in plane order | 31.1 | | 14.8 | |

* **The LGU needs more energy in decode** because of the plane order: its activations change with every table instead of every fourth one.
  The default LGU in the same order needs 14.8 pJ. In decode one LGU serves all 128 PEs, so this is 0.02 J of the run.
* **About half of the PE's decode saving comes from the plane order alone** (35.5 to 31.1 pJ). The default design could use it too: about 0.7 J of the run.

OPT-6.7B, 8,192 input and 512 output tokens (`python hardware/scripts/zp_end_energy.py`; Synopsys ratios new / old in the simulator):

| | Default | `ZP_END` | Saved |
|---|---:|---:|---:|
| Prefill | 88.3 J | 84.1 J | 4.8 % |
| Decode | 94.0 J | 92.7 J | 1.3 % |
| Total | 182.3 J | 176.8 J | 3.0 % |

Without glitches (`--no-delays`) the total saves 1.8 %. In decode DRAM takes over 90 %.
Q·Kᵀ was not recorded; it uses the ratio of the weights. Leaving Z out there is not counted as a saving.

## Limits

* Not built together with E1/E2 (`E12`) or E3 (`INT_LUT`).

Tests: `python hardware/scripts/run_zp_end_tests.py [--full]`, golden model `software/omnilut/lut/golden_model/zp_end.py`.
