# Latency validation: simulator against RTL

This report shows how the reported latency of the reproduction was validated: OPT-6.7B with 8192
input and 512 output tokens takes **78.1 s**, and decodes at **10.9 tokens/s**.

**Result.** The simulator uses the array cycle counts of the Verilog design. This includes overlapped folds
(explained in section 3), an option of the Verilog that is off by default and needs a second weight register in
every PE. With the option off the total is 79.7 s. The simulator's older formulas, which were
tuned to a figure of the paper, gave the same 78.1 s.

Two separate questions are answered in this report:

* **Do the simulator's cycles match our hardware design?** Yes, sections 2 to 5.
* **Do the results match the paper?** Section 6 puts them side by side, with the place of each value in the
  paper. At 8192 tokens the total is 7 % below the paper's and the effective throughput 5 % below.

The argument for the first question has three steps:

1. **Count.** Run single operations on the Verilog design and count the clock cycles (section 2).
2. **Predict.** Write the cycle count as a formula of the operation's size, and confirm that it equals
   the count exactly in all 18 runs (sections 3 and 4).
3. **Add up.** Use the formulas for every operation of OPT-6.7B and add the DRAM model (section 5).

## 1. Terms

| Term | Meaning |
|---|---|
| RTL | The hardware design written in Verilog: every register, adder and wire of the array. No chip has been built. |
| Verilator | A program that runs the RTL on a computer, one clock cycle at a time |
| Simulator | Our Python model of the whole accelerator (`hardware/sim/`). It computes cycles from formulas and does not run the Verilog. |
| Golden model | Our Python version of the arithmetic, which gives the correct output bits |
| Cycle | One clock tick, 2 ns at 500 MHz |
| Array | 32 rows × 4 PEs × 32 RACs = 4096 RACs, each doing one table lookup per cycle |
| Step | One lookup table: 4 inputs at one bit-plane. A 4-bit operation has as many steps as inputs. Q·Kᵀ has 128 inputs and 136 steps, because 25 % of the key channels use 5 bits. |
| WS | Weight-stationary, the prefill mode. The weights stay in the array and the tokens stream through. |
| OS-V | Output-stationary, the decode mode. The outputs stay in the array and the steps stream through. |

## 2. How the cycles are counted

One operation, for example one Q·Kᵀ, is loaded into the full 32×4×32 Verilog array and run in
Verilator. A counter in the testbench counts clock cycles from the start signal to the done signal.
**That number is the "RTL cycles" in this report.** For example, decode Q·Kᵀ with 8192 keys takes
357 cycles, which is 0.7 µs at 500 MHz.

A run passes only if both of these hold:

1. every output bit equals the golden model;
2. the cycle count equals the formula in section 3 exactly.

The input values are random. The cycle count depends only on the sizes, not on the values.

## 3. The formulas

A complete OPT-6.7B run takes 39 billion cycles, too many to run in Verilog. Formulas predict the
cycles of each operation from its size. There are **two sets**. The reported
results use set A.

### Set A: RTL formulas (used by default)

These describe the Verilog design (`hardware/sim/rtl_timing.py`).

**Decode (OS-V).** The array holds 4096 outputs at a time, so an operation needs
passes = outputs / 4096, rounded up.

    cycles = tokens × passes × (steps + 41) + 3

The 41 cycles per pass are 5 for the pipeline, 4 for the table to travel through the 4 PEs of a row, and
32 to read out the 32 outputs of every PE (each row has its own output line and all rows are read at the
same time). The final 3 are start and finish.

**Prefill (WS).** The array holds the weights of 32 steps and 128 outputs at a time. One such block is a
*fold*, so folds = (steps / 32, rounded up) × (outputs / 128, rounded up).

    folds one by one:   cycles = folds × (tokens + 78) + 3
    overlapped folds:   cycles = (folds − 1) × max(tokens, 32) + tokens + 75

*One by one*: each fold loads its weights (32 cycles), streams the tokens, and fills and empties the
array (46 cycles) before the next fold starts. *Overlapped*: the next fold's weights load while the current fold is still running,
so the 78 cycles are not paid on every fold. This is the RTL option `WS_OVERLAP`.

### Set B: the simulator's older formulas

The simulator used these until December 2026 (`hardware/sim/array.py`, `timing: model`). They were written from the paper's description,
with two settings tuned to its Fig. 10: overlapped folds, and a read-out of 4 outputs per cycle.

    decode (OS-V):   cycles = tokens × passes × max(steps, r) + r + 7,   r = outputs per pass / 4
    prefill (WS):    cycles = folds × max(tokens, 32) + 66

### Worked examples

| Operation | Set A, RTL formula | Verilog count | Set B, older formulas |
|---|---|---:|---:|
| Decode Q·Kᵀ, 8192 keys: 136 steps, 2 passes | 1 × 2 × (136 + 41) + 3 = **357** | **357** | 2 × max(136, 1024) + 1024 + 7 = 3,079 |
| Decode P·V, 8192 values: 8192 steps, 1 pass | 1 × 1 × (8192 + 41) + 3 = **8,236** | **8,236** | 1 × max(8192, 32) + 32 + 7 = 8,231 |
| Prefill P·V, 256 tokens: 256 steps, 8 folds, overlapped | 7 × 256 + 256 + 75 = **2,123** | **2,123** | 8 × 256 + 66 = 2,114 |

## 4. The 18 runs

There are 12 jobs, 6 per mode. Each prefill job runs twice, because the two fold options have different
formulas. That gives 6 × 2 + 6 = **18 runs**.

* **7 jobs are operations of OPT-6.7B**: Q·Kᵀ, P·V and linear layers, in prefill and in decode. Two linear
  layers are cut in size to keep the run short.
* **5 jobs are small tests** of cases such as a partly full array or a single token.

Every operation has one set of scales for all its outputs, so in decode one LGU serves the whole array.

Together they cover both modes, both fold options and every type of matrix operation in the model.

**All 18 runs pass.** In both tables, each Verilog count is also exactly the value of the set A formula.

Prefill mode (WS), 6 jobs × 2 options = 12 runs:

| Job | Operation | Tokens | Steps | Outputs | Folds | Verilog, one by one | Verilog, overlapped | Older formulas (set B) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Small test: 4 step groups, 2 output blocks | 8 | 128 | 256 | 8 | 691 | 307 | 322 |
| 2 | Small test: last step group and output block only partly full | 40 | 49 | 200 | 4 | 475 | 235 | 226 |
| 3 | Small test: a single token | 1 | 128 | 256 | 8 | 635 | 300 | 322 |
| 4 | Prefill Q·Kᵀ, one 256×256 tile | 256 | 136 | 256 | 10 | 3,343 | 2,635 | 2,626 |
| 5 | Prefill P·V, one 256-token tile | 256 | 256 | 128 | 8 | 2,675 | 2,123 | 2,114 |
| 6 | Prefill linear layer (cut to 256 inputs, 256 outputs) | 512 | 256 | 256 | 16 | 9,443 | 8,267 | 8,258 |

Decode mode (OS-V), 6 jobs = 6 runs:

| Job | Operation | Tokens | Steps | Outputs | Passes | Verilog | Older formulas (set B) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 7 | Small test: 4 step groups, 2 output blocks | 8 | 128 | 256 | 1 | 1,355 | 1,095 |
| 8 | Small test: last step group and output block only partly full | 40 | 49 | 200 | 1 | 3,603 | 2,057 |
| 9 | Decode Q·Kᵀ, one head, 8192 keys | 1 | 136 | 8,192 | 2 | 357 | 3,079 |
| 10 | Decode P·V, one head, 8192 values | 1 | 8,192 | 128 | 1 | 8,236 | 8,231 |
| 11 | Decode q_proj, full 4096×4096 | 1 | 4,096 | 4,096 | 1 | 4,140 | 5,127 |
| 12 | Decode fc1, 16384 outputs (cut to 512 inputs) | 1 | 512 | 16,384 | 4 | 2,215 | 5,127 |

**How the older formulas (set B) compare with the Verilog design:**

* **Prefill:** set B assumes overlapped folds. From 32 tokens up it is always 9 cycles below the
  overlapped Verilog count, which is at most 0.5 % on the OPT-6.7B operations.
* **Decode P·V:** 5 cycles apart, less than 0.1 %.
* **Decode Q·Kᵀ and linear layers:** set B counts more cycles than the Verilog design, because
  it reads out 4 outputs per cycle and the Verilog design reads 128. The latency of OPT-6.7B does not change,
  because these operations wait for DRAM (section 5).
* **Jobs 7 and 8:** set B counts fewer cycles, because it overlaps consecutive tokens and the
  Verilog design does not. Decode handles one token per step, so this case is not in the reported figures.

## 5. From single operations to 78.1 s

For every operation the simulator takes the longer of two times: the array cycles, and the time to move
the data to and from DRAM at 51.2 GB/s (102.4 bytes per cycle). It then adds up all operations, layers and
output tokens.

Example, first decode step, one layer:

| Operation | Array cycles, set A | Array cycles, set B | DRAM cycles | Time used, set A | Limited by |
|---|---:|---:|---:|---:|---|
| q_proj | 4,140 | 5,127 | 82,480 | 82,480 | DRAM |
| k_proj | 4,140 | 5,127 | 82,421 | 82,421 | DRAM |
| v_proj | 4,140 | 5,127 | 82,421 | 82,421 | DRAM |
| o_proj | 4,140 | 5,127 | 82,480 | 82,480 | DRAM |
| fc1 | 16,551 | 17,415 | 328,480 | 328,480 | DRAM |
| fc2 | 16,428 | 17,415 | 329,680 | 329,680 | DRAM |
| Q·Kᵀ, 32 heads | 17,088 | 131,296 | 174,661 | 174,661 | DRAM |
| P·V, 32 heads | 263,680 | 263,520 | 174,181 | 263,680 | array |
| **One layer** | | | | **1,426,303** | |

The DRAM cycles of the weight layers include the weight scales. There is one set (four α and one zp, 10
bytes) per input channel, shared by all outputs: 0.5 % or less of the weight data.

The 32 layers take 32 × 1,426,303 = 45,641,696 cycles, or 91.3 ms. The step time grows slowly with
the number of cached tokens; the 512 steps add up to 47.2 s.

With both sets, every operation except P·V waits for DRAM, so only P·V can change the decode time.
Its two formulas differ by 0.06 %. In prefill it is the reverse: the array limits every operation, and the
two sets agree within 0.5 % when folds overlap.

The whole model, OPT-6.7B, W4 KV4, 512 output tokens, 500 MHz:

| Figure | **Reported**: set A, overlapped folds | Set A, folds one by one | Older formulas (set B) |
|---|---:|---:|---:|
| Prefill, 8192 tokens | 30.9 s | 32.5 s | 30.9 s |
| Decode, 512 tokens | 47.2 s | 47.2 s | 47.2 s |
| **Total** | **78.1 s** | **79.7 s** | **78.1 s** |
| Decode speed, 8192-token input | 10.9 tok/s | 10.9 tok/s | 10.9 tok/s |
| Decode speed, 1024-token input | 14.8 tok/s | 14.8 tok/s | 14.8 tok/s |
| Fig. 10 prefill, WS / OS (paper: 1.30) | 1.03 | 0.99 | 1.43 |
| Fig. 10 decode, OS-V / OS (paper: 1.49) | 1.57 | 1.57 | 1.52 |
| Fig. 10 decode, OS-V / WS (paper: 1.68) | 1.55 | 3.82 | 1.54 |

OS is a comparison mode of the paper and is not in our RTL, so its cycles are an estimate in every column. For set A it is
built from the same PE: 128 outputs are read out per cycle, and the next fold waits for the read-out.

## 6. Comparison with the paper

The RTL check compares the simulator with our own Verilog design. It says nothing about the paper, whose
design files and cycle counts are not published. The comparison with the paper uses its printed results.
Page numbers are those printed in the paper. All rows are OPT-6.7B with 512 output tokens, and "ours" is
the simulator with the RTL formulas (set A) and overlapped folds.

**Values printed in the paper:**

| Quantity | Paper | Ours | Difference | Where in the paper |
|---|---:|---:|---:|---|
| Peak throughput, KV4 | 4.1 TOPS | 4.1 TOPS | 0 % | Table I (p. 329), Table VI (p. 332) |
| Peak throughput in attention, KV3 | 5.46 TOPS | 5.46 TOPS | 0 % | Table I (p. 329), Table VI (p. 332) |
| Effective throughput, 8192 tokens: Omni-LUT KV4 | 1.78 TOPS | 1.70 TOPS | −5 % | Table VI (p. 332) |
| Effective throughput, 8192 tokens: Omni-LUT KV3 | 1.93 TOPS | 1.81 TOPS | −6 % | Table VI (p. 332) |
| Effective throughput, 8192 tokens: FPE | 0.76 TOPS | 0.74 TOPS | −2 % | Table VI (p. 332) |
| Effective throughput, 8192 tokens: FIGLUT | 0.96 TOPS | 1.05 TOPS | +9 % | Table VI (p. 332) |
| Prefill throughput, WS / OS, 4096 tokens | 1.30× | 1.03× | −21 % | Sec. IV-D and Fig. 10 (p. 328) |
| Decode throughput, OS-V / OS, 4096 tokens | 1.49× | 1.57× | +5 % | Sec. IV-D and Fig. 10 (p. 328) |
| Decode throughput, OS-V / WS, 4096 tokens | 1.68× | 1.55× | −8 % | Sec. IV-D and Fig. 10 (p. 328) |

**Fig. 10.** The two decode ratios are close to the paper's. They are not fully independent evidence, because we chose
overlapped folds after seeing this figure; without them OS-V / WS is 3.82×. The prefill ratio is **not reproduced**: WS and OS are
nearly equal here, and the paper does not say what makes OS slower. A read-out of 4 outputs per cycle, tuned to this figure, gave
1.43×, but our Verilog reads out 128. No setting was fitted to the other rows or to the latency table below.

**Latency in seconds.** Fig. 14(a) prints the seconds of the FPE baseline (116, 149 and 340 s) and the latency
of the other designs relative to FPE. Their seconds are the product of the two. For 8192 tokens the paper
prints no latency; it follows from Table VI as energy / average power, for Omni-LUT KV4 64 J / 0.76 W = 84 s.

| Input tokens | Design | Paper, relative to FPE | Ours, relative to FPE | Paper, seconds | Ours, seconds | Difference | Where in the paper |
|---:|---|---:|---:|---:|---:|---:|---|
| 1024 | Omni-LUT KV4 | 0.33 | 0.34 | 38.3 | 38.3 | 0 % | Fig. 14(a), Sec. VI-C (p. 333) |
| 4096 | Omni-LUT KV4 | 0.39 | 0.40 | 58.1 | 56.2 | −3 % | Fig. 14(a) |
| **8192** | **Omni-LUT KV4** | – | – | **84.2** | **78.1** | **−7 %** | from Table VI, Sec. VI-B (p. 332) |
| 16384 | Omni-LUT KV4 | 0.53 | 0.55 | 180.2 | 157.2 | −13 % | Fig. 14(a) |
| 1024 | FPE | 1.00 | 1.00 | 116 | 113.4 | −2 % | Fig. 14(a) |
| 4096 | FPE | 1.00 | 1.00 | 149 | 142.1 | −5 % | Fig. 14(a) |
| 16384 | FPE | 1.00 | 1.00 | 340 | 284.9 | −16 % | Fig. 14(a) |
| 1024 | FIGLUT | 0.66 | 0.55 | 76.6 | 61.9 | −19 % | Fig. 14(a) |
| 4096 | FIGLUT | 0.73 | 0.64 | 108.8 | 90.5 | −17 % | Fig. 14(a) |
| 16384 | FIGLUT | 0.88 | 0.82 | 299.2 | 233.4 | −22 % | Fig. 14(a) |

The Fig. 14 rows include softmax and LayerNorm, on a vector unit whose width (64 lanes) is our assumption. The
8192-token row covers matrix operations only, as Table VI does.

**What the comparison shows:**

* **Omni-LUT KV4 against FPE:** the relative latency agrees within 0.02 at every length.
* **Omni-LUT in seconds:** equal at 1024 tokens, and 13 % faster than the paper at 16384 tokens. FPE shows the
  same trend (16 %), which points to the common workload rather than the LUT array.
* **FIGLUT:** our model of this baseline is 17 to 22 % faster than the paper's. The advantage of Omni-LUT over
  FIGLUT is therefore smaller here: 1.62× effective throughput against 1.85× in the paper (Sec. VI-B, p. 333).

**Operation count.** Part of the difference comes from how prefill attention is counted. In Table VI, throughput ×
energy / power gives 149 to 150 trillion operations for each of the four designs above. Our simulator skips the
attention tiles above the diagonal, which a decoder-only model does not need, and has 132.6 trillion. With
those tiles included (`causal: false`) it has 149.6 trillion, and Omni-LUT KV4 takes 82.9 s at 1.80 TOPS,
within 2 % of Table VI. The same setting gives 198 s at 16384 tokens, 10 % above Fig. 14, so it does not explain
every value. The paper does not state its operation count. The reported figures keep the causal setting.

## 7. What is verified and what is assumed

| Item | Basis |
|---|---|
| Array cycles, WS and OS-V | Verified against the Verilog design |
| DRAM time | Modelled: 51.2 GB/s peak bandwidth, no refresh |
| Clock | 500 MHz, the paper's value. With Design Compiler and ASAP7 every block reaches it, without wires (see `hardware/syn/results_dc.md`) |
| Softmax and LayerNorm unit | Modelled with 64 lanes; 6.6 s, reported separately and not part of the 78.1 s |
| OS mode, FPE and FIGLUT baselines | Simulator. FIGLUT's lookup array has the size of ours and uses the same WS formula |
| Area of `WS_OVERLAP` | Estimated at about 1 % of the core from the synthesized FIFO's area per bit |

Effect of the two main assumptions, clock and DRAM bandwidth (set A, overlapped folds):

| Clock | DRAM bandwidth used | Total latency | Decode speed |
|---:|---:|---:|---:|
| **500 MHz** | **100 % (reported)** | **78.1 s** | **10.9 tok/s** |
| 500 MHz | 90 % | 82.3 s | 10.0 tok/s |
| 400 MHz | 100 % | 88.1 s | 10.4 tok/s |
| 250 MHz | 100 % | 117.9 s | 9.1 tok/s |
| 250 MHz | 90 % | 122.2 s | 8.5 tok/s |

The 90 % case represents refresh and row activation: all-bank refresh alone blocks a 16 Gb LPDDR5
die for 280 ns every 3.9 µs, which is 7 % (JESD209-5C Table 240, as transcribed in Ramulator 2.1).

## 8. How to reproduce

    python hardware/scripts/run_latency_check.py                                      # section 4, the Verilog runs
    python hardware/scripts/run_sim.py hardware/configs/omni_opt6.7b.yaml             # section 5, set A (reported)
    python hardware/scripts/run_sim.py hardware/configs/omni_opt6.7b_fig10.yaml       # section 5, set B
    python hardware/scripts/sim_fig10.py                                              # section 6, Fig. 10
    python hardware/scripts/sim_fig10.py --config hardware/configs/omni_opt6.7b_fig10.yaml   # the same with set B
    python hardware/scripts/sim_compare.py --all                                      # section 6, Table VI
    python results/make_figures.py                                                    # section 6, Fig. 14

The first command needs Verilator 5 and PyTorch. It stops with an error if any run fails, and its
last line counts the `runs bit-exact with the predicted cycle count`. The raw results are in
[rtl_vs_sim.json](rtl_vs_sim.json), and the Fig. 14 data in
[fig9_end_to_end.csv](../figures/fig9_end_to_end.csv). For folds one by one set `rtl_ws_overlap: false` in the config;
for section 7 change `freq_mhz` and `dram_gbps`.
