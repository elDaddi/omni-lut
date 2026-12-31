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

## Area and energy (estimate)

Both designs through the open-source flow, same recorded inputs, gate delays included. The ratios scale the Synopsys values of the default
design. **The new blocks have not been through Synopsys.**

| | Open tools, default | `ZP_END` | Change |
|---|---:|---:|---:|
| PE area, 32 RACs (extrapolated from 4 and 8 RACs) | 7,195 µm² | 6,231 µm² | −13 % |
| LGU area, with the row's z adder | 2,504 µm² | 1,917 µm² | −23 % |
| Accumulator, per column, with operand registers | 5,722 µm² | 6,068 µm² | +6 % |
| PE energy, prefill (8 RACs, 12 pairs of windows) | | | −8 % (weights −5 %, P·V −14 %) |
| LGU energy per table without the z term | 13.9 pJ | 10.4 pJ | −25 % |
| z term: dot product + running sum | | 2.9 pJ | |

Core: 0.80 → about 0.71 mm² (−12 %), without the buffers and the 4-byte word per token that Z needs.

OPT-6.7B, 8,192 input and 512 output tokens (`python hardware/scripts/zp_end_energy.py`):

| | Default | `ZP_END` | Saved |
|---|---:|---:|---:|
| Prefill | 88.3 J | 81.6 J | 7.6 % |
| Decode | 94.8 J | 94.3 J | 0.5 % |
| Total | 183.1 J | 175.8 J | 4.0 % |

With the PE saving of weights alone (−5 %) the total saves 2.8 %, with that of P·V (−14 %) 6.4 %. In decode DRAM takes over 90 %.

The plane-by-plane order alone lowers the PE energy in decode by about 20 % (open tools), also in the default design. That is about 1 J of the run
and not counted above.

## Limits

* Not built together with E1/E2 (`E12`) or E3 (`INT_LUT`).
* 8 RACs per PE were measured, not 32.

Tests: `python hardware/scripts/run_zp_end_tests.py [--full]`, golden model `software/omnilut/lut/golden_model/zp_end.py`.
