# Latency validation: simulator against RTL

This report validates the latency figures of the reproduction (OPT-6.7B, 8192 input and 512
output tokens: **78.1 s in total, 10.9 tokens/s in decode**).

**Result.** With the cycle counts of the Verilog design (RTL) in place of the simulator's own
formulas, prefill, decode and total latency change by less than 0.2 %. This holds with
overlapped weight-stationary folds, which the RTL supports as the option `WS_OVERLAP`. With that
option off (the RTL default) the total is 79.7 s, 2 % higher.

## 1. What was checked, and how

* **RTL** is the Verilog description of the hardware. Simulating it gives the exact number of
  clock cycles the circuit takes. The **simulator** is a Python model that predicts cycles from
  formulas; it is needed because a complete OPT-6.7B run is too long to simulate in Verilog.
* **An RTL check** runs one matrix operation on the full 32×4×32 array in Verilator (a Verilog
  simulator) and tests two things:
  1. every output is identical, bit for bit, to the Python golden model;
  2. the number of cycles from start to done equals the predicted cycle count exactly.
* **From operations to the whole model.** The predicted counts are closed-form expressions of the
  array's controller (`hardware/sim/rtl_timing.py`). Since they match the RTL to the cycle, the
  simulator uses them for every operation of OPT-6.7B and adds the DRAM model. This gives the
  "RTL cycles" columns in section 3.

The operations are taken from OPT-6.7B, plus three small function tests. Two linear layers are cut
in size, as stated in the table, to keep the run short. The data is synthetic; the cycle count depends only on the sizes.

## 2. Single operations

**18 of 18 runs pass both tests.** Terms: *WS* (weight-stationary) is the prefill dataflow, *OS-V*
the decode dataflow. A *fold* is one pass of 32 LUT steps through the array. "Simulator" is
the calibrated model behind all reported figures; the last column compares it with the RTL
(overlapped folds for WS).

| Operation | Tokens × steps × outputs | Dataflow | RTL cycles, folds one by one | RTL cycles, overlapped folds | Simulator cycles | Simulator vs RTL |
|---|---|---|---:|---:|---:|---:|
| Function test: 4 folds, 2 column tiles | 8 × 128 × 256 | WS | 675 | 305 | 322 | +5.6 % |
| Function test: 4 folds, 2 column tiles | 8 × 128 × 256 | OS-V | 1,331 | – | 1,091 | -18.0 % |
| Function test: partly filled fold and tile | 40 × 49 × 200 | WS | 467 | 233 | 226 | -3.0 % |
| Function test: partly filled fold and tile | 40 × 49 × 200 | OS-V | 3,483 | – | 2,053 | -41.1 % |
| Function test: one token | 1 × 128 × 256 | WS | 619 | 298 | 322 | +8.1 % |
| Prefill Q·Kᵀ, one 256×256 tile | 256 × 136 × 256 | WS | 3,323 | 2,633 | 2,626 | -0.3 % |
| Prefill P·V, one 256-token tile | 256 × 256 × 128 | WS | 2,659 | 2,121 | 2,114 | -0.3 % |
| Prefill linear layer, cut to 512 tokens, 256 inputs, 256 outputs | 512 × 256 × 256 | WS | 9,411 | 8,265 | 8,258 | -0.1 % |
| Decode Q·Kᵀ, one head, 8192 keys | 1 × 136 × 8,192 | OS-V | 351 | – | 3,075 | +776.1 % |
| Decode P·V, one head, 8192 values | 1 × 8,192 × 128 | OS-V | 8,233 | – | 8,227 | -0.1 % |
| Decode q_proj, full 4096×4096 | 1 × 4,096 × 4,096 | OS-V | 4,137 | – | 5,123 | +23.8 % |
| Decode fc1, 16384 outputs, inputs cut to 512 | 1 × 512 × 16,384 | OS-V | 2,203 | – | 5,123 | +132.5 % |

* **WS (prefill).** With overlapped folds the simulator is within 0.3 % on the prefill operations.
  On the small function tests it differs by 7 to 24 cycles. Without overlap, each
  fold takes 2·32 + 12 more cycles to load weights, fill and drain: 1 % at 8192 tokens, about 30 %
  on a 256-token attention tile.
* **OS-V (decode).** The simulator reads 4 outputs per cycle from the array (calibrated to the
  paper's Fig. 10); our RTL reads 128. The simulator is therefore conservative on Q·Kᵀ and the
  linear layers. The decode latency is not affected, because these operations wait for DRAM, not
  for the array. The one operation limited by the array, P·V, agrees within 0.1 %.
  The two OS-V function tests use several tokens, where the RTL processes tokens strictly one after
  another; decode has one token per step, so this case does not occur in the reported figures.

## 3. Reported latency figures

OPT-6.7B, W4 KV4, 512 output tokens, 500 MHz, 51.2 GB/s DRAM.

| Figure | Reported | RTL cycles, overlapped folds | RTL cycles, folds one by one |
|---|---:|---:|---:|
| Prefill, 8192 tokens | 30.9 s | 30.9 s | 32.5 s |
| Decode, 512 tokens | 47.2 s | 47.2 s | 47.2 s |
| **Total** | **78.1 s** | **78.1 s** | **79.7 s** |
| Decode speed, 8192-token input | 10.9 tok/s | 10.9 tok/s | 10.9 tok/s |
| Decode speed, 1024-token input | 14.8 tok/s | 14.8 tok/s | 14.8 tok/s |
| Fig. 10 prefill, WS / OS (paper: 1.30) | 1.43 | 1.43 | 1.37 |
| Fig. 10 decode, OS-V / OS (paper: 1.49) | 1.52 | 1.53 | 1.53 |
| Fig. 10 decode, OS-V / WS (paper: 1.68) | 1.54 | 1.55 | 3.72 |

The OS dataflow is a comparison point of the paper and is not part of our RTL, so its cycles come
from the simulator in every column. The paper's Table VI implies a total of about 84 s.

## 4. Scope of the validation

| Item | Basis |
|---|---|
| Array cycles, WS and OS-V | Verified against the RTL |
| DRAM time | Modelled: 51.2 GB/s peak bandwidth, no refresh |
| Clock | 500 MHz, the paper's value. Our open-source synthesis flow does not reach it (see `hardware/syn/README.md`) |
| Softmax and LayerNorm unit | Modelled with 64 lanes; 6.6 s, reported separately and not part of the 78.1 s |
| OS dataflow, FPE and FIGLUT baselines | Simulator |
| Area of `WS_OVERLAP` | Estimated at about 1 % of the core from the synthesized FIFO's area per bit |

The effect of the two main assumptions on the result (RTL cycles, overlapped folds):

| Clock | DRAM bandwidth used | Total latency | Decode speed |
|---:|---:|---:|---:|
| **500 MHz** | **100 % (reported)** | **78.1 s** | **10.9 tok/s** |
| 500 MHz | 90 % | 82.3 s | 10.0 tok/s |
| 400 MHz | 100 % | 88.0 s | 10.4 tok/s |
| 250 MHz | 100 % | 117.9 s | 9.1 tok/s |
| 250 MHz | 90 % | 122.2 s | 8.5 tok/s |

The 90 % case represents refresh and row activation: all-bank refresh alone blocks a 16 Gb LPDDR5
die for 280 ns every 3.9 µs, which is 7 % (JESD209-5C Table 240, as transcribed in Ramulator 2.1).

## 5. How to reproduce

    python hardware/scripts/run_latency_check.py                                      # section 2
    python hardware/scripts/run_sim.py hardware/configs/omni_opt6.7b.yaml             # section 3, reported
    python hardware/scripts/run_sim.py hardware/configs/omni_opt6.7b_rtl.yaml         # section 3, RTL cycles
    python hardware/scripts/sim_fig10.py --config hardware/configs/omni_opt6.7b_rtl.yaml

The first command needs Verilator 5 and PyTorch. It stops with an error if any run fails, and its
last line counts the `runs bit-exact with the predicted cycle count`. The raw results are in
[rtl_vs_sim.json](rtl_vs_sim.json). For folds one by one set `rtl_ws_overlap: false` in the RTL config;
for section 4 change `freq_mhz` and `dram_gbps`.
