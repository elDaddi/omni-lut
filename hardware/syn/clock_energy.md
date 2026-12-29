# Energy of an array that is mostly idle

In decode the baselines' arrays are almost empty: one token uses 1 of 64 activations per weight, so the 64×64 FP16 array is 1.6 % used.
The tables `energy_synth_asap7_mem*.yaml` charge only finished operations, so this array costs almost nothing there.
In hardware its registers still receive the clock every cycle, and every new set of weights shifts down 64 rows for one token.
The tables `*_clk.yaml` add both. They are the ones to use when Omni-LUT is compared with FPE and FIGLUT.

## Where the paper shows it

The paper does not say how idle PEs are charged, but its numbers do (OPT-6.7B).

* Table VI: at full load FPE draws 1.75 W and Omni-LUT 1.65 to 1.83 W. **Per operation the paper's Omni-LUT is not cheaper than its FPE.**
  Its 2.55× compute saving must come from the time the arrays run.
* Fig. 11(a), 2,048 input and 8,192 output tokens: FPE compute energy is about 1,380 J (read off the plot). Its operations cost 165 J in our table.
  Divided by our array time, the paper's FPE draws about 0.6 to 0.9 W in decode at 1.6 % use.

## Values

| | Value | How |
|---|---:|---|
| Clock energy of one register bit | 1.224 fJ per cycle | six blocks from 64 to 1,035 bits, all 1.223 to 1.225 |
| FP16 PE without work (80 bits) | 0.098 pJ per cycle | 4,096 PEs: 0.20 W |
| LUT PE without work (1,540 bits) | 1.89 pJ per cycle | 128 PEs: 0.12 W |
| Weight FIFO without work (1,035 bits) | 1.27 pJ per cycle | 128 FIFOs: 0.08 W |
| One weight bit moving down one row | 0.96 fJ | the larger of 0.96 (FP16 PE) and 0.85 (LUT PE) |

Measured with `hardware/scripts/measure_clock_energy.py` on netlists of the **open-source flow** (Yosys, Icarus Verilog, OpenSTA).
Synopsys confirms them on its own netlists: 1.21 to 1.27 fJ per register bit in seven blocks (1.21 in six of them), and 0.75 fJ for a weight bit moving down one row
of the FP16 array. With the Synopsys values the savings below stay at −44 % and −31 %.
`hardware/scripts/clock_energy.py` subtracts the clock from the Synopsys energy of each block, so nothing is counted twice.

## Rules, the same for all designs

* The clock runs in every PE while the array works on an operation.
* LGUs: all 32 in prefill, one in decode (the paper gates the others). FIFOs: decode only. BQU: only while keys or values are written.
* No clock while the array waits for DRAM.
* Both PE types get a second weight register, because the simulator's overlapped folds need one.

## Result

OPT-6.7B, 512 output tokens. Paper values for compute at other lengths are read off Fig. 11.

| 8,192 input tokens | Operations only | With clock and weight shift | Paper |
|---|---:|---:|---:|
| Compute energy FPE | 108.9 J | 142.0 J | 163.3 J |
| Compute energy FIGLUT | 77.7 J | 92.1 J | 93.4 J |
| Compute energy Omni-LUT KV4 | 76.7 J | 78.2 J | 64.0 J |
| Compute ratio FPE / Omni-LUT | 1.42× | **1.82×** | 2.55× |
| Compute ratio FIGLUT / Omni-LUT | 1.01× | **1.18×** | 1.46× |
| Total energy against FPE | −38 % | **−44 %** | −50 % |
| Total energy against FIGLUT | −28 % | **−31 %** | −38 % |

Total energy saved by Omni-LUT KV4 at other lengths (operations only → with clock, paper):

| Input / output tokens | against FPE | against FIGLUT |
|---|---|---|
| 1,024 / 512 | 31 → 43 %, paper 48 % | 16 → 22 %, paper 22 % |
| 2,048 / 512 | 33 → 44 %, paper 49 % | 19 → 25 %, paper 27 % |
| 4,096 / 512 | 36 → 44 %, paper 50 % | 24 → 28 %, paper 33 % |
| 16,384 / 512 | 43 → 47 %, paper 49 % | 35 → 37 %, paper 41 % |
| 32,768 / 512 | 45 → 47 %, paper 46 % | 38 → 40 %, paper 41 % |
| 2,048 / 2,048 | 38 → 48 %, paper 53 % | 26 → 31 %, paper 34 % |
| 2,048 / 8,192 | 51 → 57 %, paper 59 % | 42 → 46 %, paper 46 % |

No value was fitted to the paper.

## What is still open

* DRAM energy at 8,192 tokens agrees with the paper. The rest of the gap is compute: our Omni-LUT needs 78 J instead of 64 J, and our FPE 142 J instead of 163 J.
* These energies include glitches. Without them the ratios are 2.46× and 1.45×, but all joules are far below the paper's ([check](README.md#check-energy-without-glitches)).
* Our idle FP16 array draws about 0.3 W in decode, the paper's 0.6 to 0.9 W. With a single weight register the multiplier input
  would change in every shift cycle, which costs about 60 % of full load and would overshoot the paper. The paper describes neither.
* **The saving depends on clock gating.** If idle PEs were gated in every design, the result would go back to about −38 % and −28 %.
* If the clock also ran while the array waits for DRAM, the savings would be about −42 % and −29 %, because Omni-LUT waits the longest.
