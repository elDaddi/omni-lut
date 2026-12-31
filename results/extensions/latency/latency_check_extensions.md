# Latency validation of the extensions: simulator against RTL

This report shows how the latency and speedup figures of the extensions were validated. The base
design (78.1 s, 10.9 tokens/s) is covered by [results/latency/latency_check.md](../../latency/latency_check.md).
That report also defines the terms used here (RTL, step, fold, WS, OS-V) and explains the cycle formulas.

**Result.** The batched-decode speedups (E4) use the cycle counts of the Verilog design, with overlapped folds
(RTL option `WS_OVERLAP`). The formulas that the simulator used until December 2026 gave the same speedups. E4 requires this option: with folds one
by one, the speedup at batch 16 and 1K context is 2.9× instead of 6.3×.

The method is the same as for the base design: run single operations on the Verilog array and count the
clock cycles, confirm that the count equals the RTL formula, then use the formula for the whole model.

## 1. The batched-decode runs

E4 decodes several requests together. The linear layers then process one token per request, so batch 16
means 16 tokens per operation, and they run in WS mode. The cycle formulas are:

    RTL, folds one by one:   cycles = folds × (tokens + 78) + 3
    RTL, overlapped folds:   cycles = (folds − 1) × max(tokens, 32) + tokens + 75
    earlier formula:         cycles = folds × max(tokens, 32) + 66

with folds = (steps / 32, rounded up) × (outputs / 128, rounded up). The simulator uses the second formula.

There are 2 jobs, each run with both fold options, which makes **4 runs**. They are in addition to the 18 runs
of the base report. **All 4 pass**: every output bit is correct, and the clock cycles counted in Verilator
equal the RTL formula exactly.

| Job | Operation | Tokens | Steps | Outputs | Folds | Verilog, one by one | Verilog, overlapped | Earlier formula |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Linear layer, batch 16 (cut to 256 inputs, 1024 outputs) | 16 | 256 | 1024 | 64 | 6,019 | 2,107 | 2,114 |
| 2 | Linear layer, batch 64 (cut to 256 inputs, 512 outputs) | 64 | 256 | 512 | 32 | 4,547 | 2,123 | 2,114 |

Worked example, job 1: 64 × (16 + 78) + 3 = 6,019 cycles one by one, and 63 × 32 + 16 + 75 = 2,107 cycles
overlapped. With 16 tokens a fold does only 16 cycles of useful streaming, so the 78 extra cycles per fold
dominate. The overlap removes them.

## 2. E4 speedups

Decode tokens/s relative to the paper's dataflow at batch 1. OPT-6.7B, W4 KV4, 500 MHz, 51.2 GB/s.

| Batch and context | Reported (RTL formulas, overlapped folds) | RTL formulas, folds one by one | Earlier formulas |
|---|---:|---:|---:|
| Batch 4, 1K | 2.3× | 1.0× | 2.3× |
| **Batch 16, 1K** | **6.3×** | **2.9×** | **6.3×** |
| Batch 64, 1K | 8.9× | 5.9× | 8.9× |
| Batch 16, 8K | 2.6× | 1.9× | 2.6× |
| Batch 16, 1K, with head-parallel P·V | 6.9× | 3.1× | 6.9× |
| Batch 16, 8K, with head-parallel P·V | 3.1× | 2.2× | 3.1× |

Head-parallel P·V (32 heads side by side, one per array row) is not implemented in the RTL. Its two rows
apply the verified OS-V formula to the 32 heads.

## 3. Scope of the validation

| Figure | Basis |
|---|---|
| E4 array cycles | Verified against the RTL (batches of 16 and 64 tokens) |
| E4 DRAM time and weight re-reads | Modelled |
| E3 integer LUT, latency unchanged | Verified: same controller and same cycle counts, on the small RTL array |
| Head-parallel P·V | Simulator |
| E1 and E2 | Simulator estimate: E1 + E2 decode 1.03× / 1.15× / 1.37× at 1K / 8K / 32K input, batch 1 |
| PIM study, 1.07–3.86× | Simulator with its earlier formulas, with internal bandwidth from published designs. Unchanged when the RTL formulas are used |
| Area of `WS_OVERLAP` | Estimated at about 1 % of the core |

**E1 and E2 control overhead (estimate).** Their control logic is not included in the reported
latency. At the last decode step (8703 cached tokens), Q·Kᵀ uses 17k array cycles per layer and takes
186k cycles of DRAM time. The
extra passes and the threshold computation add about 60k cycles, which fit inside the DRAM wait, so
the expected effect on latency is zero. The upper bound, with no overlap at all, is a 4 % longer
decode step.

**Clock and DRAM bandwidth.** Effect on the E4 speedup at batch 16 (RTL formulas, overlapped folds):

| Clock | DRAM bandwidth used | 1K context | 8K context |
|---:|---:|---:|---:|
| **500 MHz** | **100 % (reported)** | **6.3×** | **2.6×** |
| 500 MHz | 90 % | 6.8× | 2.8× |
| 400 MHz | 100 % | 5.3× | 2.4× |
| 250 MHz | 100 % | 3.6× | 1.9× |
| 250 MHz | 90 % | 3.9× | 2.0× |

Batching saves DRAM reads, so its gain grows when DRAM is slower; its speed is limited by the
array, so the gain shrinks when the clock is slower.

## 4. How to reproduce

    python hardware/scripts/run_latency_check.py --only bat16_linear_cut bat64_linear_cut            # section 1
    python hardware/scripts/e2_m5_batch_dataflow.py                                                  # section 2
    python hardware/scripts/pim_study.py --rtl-timing                                                 # PIM

The first command needs Verilator 5 and PyTorch. Its raw results are in
[rtl_vs_sim_batched.json](rtl_vs_sim_batched.json). For folds one by one set `rtl_ws_overlap: false` in
the config `hardware/configs/omni_opt6.7b.yaml`. The earlier formulas: `--config hardware/configs/omni_opt6.7b_fig10.yaml`.
