# Latency validation: simulator against RTL

This report shows how the reported latency of the reproduction was validated: OPT-6.7B with 8192
input and 512 output tokens takes **78.1 s**, and decodes at **10.9 tokens/s**.

**Result.** The array cycle counts in the simulator were replaced by those of the Verilog design.
The total is still **78.1 s**. This uses overlapped folds (explained in section 3), an option of the
Verilog design. With the option off, which is its default, the total is 79.7 s.

The argument has three steps:

1. **Count.** Run single operations on the Verilog design and count the clock cycles (section 2).
2. **Predict.** Write the cycle count as a formula of the operation's size, and confirm that it equals
   the count exactly in all 18 runs (sections 3 and 4).
3. **Add up.** Use the formulas for every operation of OPT-6.7B, add the DRAM model, and compare the
   total with the reported one (section 5).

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
351 cycles, which is 0.7 µs at 500 MHz.

A run passes only if both of these hold:

1. every output bit equals the golden model;
2. the cycle count equals the formula in section 3 exactly.

The input values are random. The cycle count depends only on the sizes, not on the values.

## 3. The formulas

A complete OPT-6.7B run takes 39 billion cycles, too many to run in Verilog. Formulas predict the
cycles of each operation from its size. There are **two sets**.

### Set A: RTL formulas

These describe the Verilog design (`hardware/sim/rtl_timing.py`).

**Decode (OS-V).** The array holds 4096 outputs at a time, so an operation needs
passes = outputs / 4096, rounded up.

    cycles = tokens × passes × (steps + 38) + 3

The 38 cycles per pass are 6 for the pipeline and 32 to read out the 32 rows. The final 3 are start and
finish.

**Prefill (WS).** The array holds the weights of 32 steps and 128 outputs at a time. One such block is a
*fold*, so folds = (steps / 32, rounded up) × (outputs / 128, rounded up).

    folds one by one:   cycles = folds × (tokens + 76) + 3
    overlapped folds:   cycles = (folds − 1) × max(tokens, 32) + tokens + 73

*One by one*: each fold loads its weights (32 cycles), streams the tokens, and fills and empties the
array (44 cycles) before the next fold starts. *Overlapped*: the next fold's weights load while the current fold is still running,
so the 76 cycles are not paid on every fold. This is the RTL option `WS_OVERLAP`.

### Set B: the simulator's original formulas

These gave the reported 78.1 s (`hardware/sim/array.py`). They were written from the paper's description,
with two settings calibrated to its Fig. 10: overlapped folds, and a read-out of 4 outputs per cycle.

    decode (OS-V):   cycles = tokens × passes × max(steps, r) + r + 3,   r = outputs per pass / 4
    prefill (WS):    cycles = folds × max(tokens, 32) + 66

### Worked examples

| Operation | Set A, RTL formula | Verilog count | Set B, simulator |
|---|---|---:|---:|
| Decode Q·Kᵀ, 8192 keys: 136 steps, 2 passes | 1 × 2 × (136 + 38) + 3 = **351** | **351** | 2 × max(136, 1024) + 1024 + 3 = 3,075 |
| Decode P·V, 8192 values: 8192 steps, 1 pass | 1 × 1 × (8192 + 38) + 3 = **8,233** | **8,233** | 1 × max(8192, 32) + 32 + 3 = 8,227 |
| Prefill P·V, 256 tokens: 256 steps, 8 folds, overlapped | 7 × 256 + 256 + 73 = **2,121** | **2,121** | 8 × 256 + 66 = 2,114 |

## 4. The 18 runs

There are 12 jobs, 6 per mode. Each prefill job runs twice, because the two fold options have different
formulas. That gives 6 × 2 + 6 = **18 runs**.

* **7 jobs are operations of OPT-6.7B**: Q·Kᵀ, P·V and linear layers, in prefill and in decode. Two linear
  layers are cut in size to keep the run short.
* **5 jobs are small tests** of cases such as a partly full array or a single token.

Together they cover both modes, both fold options and every type of matrix operation in the model.

**All 18 runs pass.** In both tables, each Verilog count is also exactly the value of the set A formula.

Prefill mode (WS), 6 jobs × 2 options = 12 runs:

| Job | Operation | Tokens | Steps | Outputs | Folds | Verilog, one by one | Verilog, overlapped | Simulator (set B) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Small test: 4 step groups, 2 output blocks | 8 | 128 | 256 | 8 | 675 | 305 | 322 |
| 2 | Small test: last step group and output block only partly full | 40 | 49 | 200 | 4 | 467 | 233 | 226 |
| 3 | Small test: a single token | 1 | 128 | 256 | 8 | 619 | 298 | 322 |
| 4 | Prefill Q·Kᵀ, one 256×256 tile | 256 | 136 | 256 | 10 | 3,323 | 2,633 | 2,626 |
| 5 | Prefill P·V, one 256-token tile | 256 | 256 | 128 | 8 | 2,659 | 2,121 | 2,114 |
| 6 | Prefill linear layer (cut to 256 inputs, 256 outputs) | 512 | 256 | 256 | 16 | 9,411 | 8,265 | 8,258 |

Decode mode (OS-V), 6 jobs = 6 runs:

| Job | Operation | Tokens | Steps | Outputs | Passes | Verilog | Simulator (set B) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 7 | Small test: 4 step groups, 2 output blocks | 8 | 128 | 256 | 1 | 1,331 | 1,091 |
| 8 | Small test: last step group and output block only partly full | 40 | 49 | 200 | 1 | 3,483 | 2,053 |
| 9 | Decode Q·Kᵀ, one head, 8192 keys | 1 | 136 | 8,192 | 2 | 351 | 3,075 |
| 10 | Decode P·V, one head, 8192 values | 1 | 8,192 | 128 | 1 | 8,233 | 8,227 |
| 11 | Decode q_proj, full 4096×4096 | 1 | 4,096 | 4,096 | 1 | 4,137 | 5,123 |
| 12 | Decode fc1, 16384 outputs (cut to 512 inputs) | 1 | 512 | 16,384 | 4 | 2,203 | 5,123 |

**How the simulator compares with the Verilog design:**

* **Prefill:** the simulator assumes overlapped folds. From 32 tokens up it is always 7 cycles below the
  overlapped Verilog count, which is at most 0.3 % on the OPT-6.7B operations.
* **Decode P·V:** 6 cycles apart, less than 0.1 %.
* **Decode Q·Kᵀ and linear layers:** the simulator counts more cycles than the Verilog design, because
  it reads out 4 outputs per cycle and the Verilog design reads 128. The latency does not change, because
  these operations wait for DRAM (section 5).
* **Jobs 7 and 8:** the simulator counts fewer cycles, because it overlaps consecutive tokens and the
  Verilog design does not. Decode handles one token per step, so this case is not in the reported figures.

## 5. From single operations to 78.1 s

For every operation the simulator takes the longer of two times: the array cycles, and the time to move
the data to and from DRAM at 51.2 GB/s (102.4 bytes per cycle). It then adds up all operations, layers and
output tokens.

Example, first decode step, one layer:

| Operation | Array cycles, set A | Array cycles, set B | DRAM cycles | Time used, set A | Limited by |
|---|---:|---:|---:|---:|---|
| q_proj | 4,137 | 5,123 | 82,480 | 82,480 | DRAM |
| k_proj | 4,137 | 5,123 | 82,421 | 82,421 | DRAM |
| v_proj | 4,137 | 5,123 | 82,421 | 82,421 | DRAM |
| o_proj | 4,137 | 5,123 | 82,480 | 82,480 | DRAM |
| fc1 | 16,539 | 17,411 | 328,480 | 328,480 | DRAM |
| fc2 | 16,425 | 17,411 | 329,680 | 329,680 | DRAM |
| Q·Kᵀ, 32 heads | 16,800 | 131,168 | 174,661 | 174,661 | DRAM |
| P·V, 32 heads | 263,584 | 263,392 | 174,181 | 263,584 | array |
| **One layer** | | | | **1,426,208** | |

The 32 layers take 32 × 1,426,208 = 45,638,648 cycles, or 91.3 ms. The step time grows slowly with
the number of cached tokens; the 512 steps add up to 47.2 s.

With both sets, every operation except P·V waits for DRAM, so only P·V can change the decode time.
Its two formulas differ by 0.07 %. In prefill it is the reverse: the array limits every operation, and the
two sets agree within 0.3 % when folds overlap.

The whole model, OPT-6.7B, W4 KV4, 512 output tokens, 500 MHz:

| Figure | Reported (set B) | RTL formulas (set A), overlapped folds | RTL formulas (set A), folds one by one |
|---|---:|---:|---:|
| Prefill, 8192 tokens | 30.9 s | 30.9 s | 32.5 s |
| Decode, 512 tokens | 47.2 s | 47.2 s | 47.2 s |
| **Total** | **78.1 s** | **78.1 s** | **79.7 s** |
| Decode speed, 8192-token input | 10.9 tok/s | 10.9 tok/s | 10.9 tok/s |
| Decode speed, 1024-token input | 14.8 tok/s | 14.8 tok/s | 14.8 tok/s |
| Fig. 10 prefill, WS / OS (paper: 1.30) | 1.43 | 1.43 | 1.37 |
| Fig. 10 decode, OS-V / OS (paper: 1.49) | 1.52 | 1.53 | 1.53 |
| Fig. 10 decode, OS-V / WS (paper: 1.68) | 1.54 | 1.55 | 3.72 |

OS is a comparison mode of the paper and is not in our RTL, so its cycles come from the simulator in every
column. The paper's Table VI implies a total of about 84 s.

## 6. What is verified and what is assumed

| Item | Basis |
|---|---|
| Array cycles, WS and OS-V | Verified against the Verilog design |
| DRAM time | Modelled: 51.2 GB/s peak bandwidth, no refresh |
| Clock | 500 MHz, the paper's value. Our open-source synthesis flow does not reach it (see `hardware/syn/README.md`) |
| Softmax and LayerNorm unit | Modelled with 64 lanes; 6.6 s, reported separately and not part of the 78.1 s |
| OS mode, FPE and FIGLUT baselines | Simulator |
| Area of `WS_OVERLAP` | Estimated at about 1 % of the core from the synthesized FIFO's area per bit |

Effect of the two main assumptions, clock and DRAM bandwidth (set A, overlapped folds):

| Clock | DRAM bandwidth used | Total latency | Decode speed |
|---:|---:|---:|---:|
| **500 MHz** | **100 % (reported)** | **78.1 s** | **10.9 tok/s** |
| 500 MHz | 90 % | 82.3 s | 10.0 tok/s |
| 400 MHz | 100 % | 88.0 s | 10.4 tok/s |
| 250 MHz | 100 % | 117.9 s | 9.1 tok/s |
| 250 MHz | 90 % | 122.2 s | 8.5 tok/s |

The 90 % case represents refresh and row activation: all-bank refresh alone blocks a 16 Gb LPDDR5
die for 280 ns every 3.9 µs, which is 7 % (JESD209-5C Table 240, as transcribed in Ramulator 2.1).

## 7. How to reproduce

    python hardware/scripts/run_latency_check.py                                      # section 4, the Verilog runs
    python hardware/scripts/run_sim.py hardware/configs/omni_opt6.7b.yaml             # section 5, set B (reported)
    python hardware/scripts/run_sim.py hardware/configs/omni_opt6.7b_rtl.yaml         # section 5, set A
    python hardware/scripts/sim_fig10.py --config hardware/configs/omni_opt6.7b_rtl.yaml

The first command needs Verilator 5 and PyTorch. It stops with an error if any run fails, and its
last line counts the `runs bit-exact with the predicted cycle count`. The raw results are in
[rtl_vs_sim.json](rtl_vs_sim.json). For folds one by one set `rtl_ws_overlap: false` in the RTL config;
for section 6 change `freq_mhz` and `dram_gbps`.
