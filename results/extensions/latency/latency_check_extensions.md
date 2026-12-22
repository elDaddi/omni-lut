# Latency validation of the extensions: simulator against RTL

This report validates the latency and speedup figures of the extensions. The base design (78.1 s,
10.9 tokens/s) is validated in [results/latency/latency_check.md](../../latency/latency_check.md),
which also explains the method: each run simulates the full 32×4×32 Verilog array (RTL) and passes
if every output is bit-exact and the cycle count equals the prediction exactly.

**Result.** The batched-decode speedups (E4) are confirmed with RTL cycle counts, using overlapped
weight-stationary (WS) folds, the RTL option `WS_OVERLAP`. This option is required for E4: with
folds one by one, the speedup at batch 16 and 1K context is 3.0× instead of 6.3×.

## 1. Batched-decode operations

**4 of 4 runs pass.** In E4 the linear layers of B requests run together in WS mode, so one
operation has B tokens. The last column compares the simulator with the RTL (overlapped folds).

| Operation | Tokens × steps × outputs | Dataflow | RTL cycles, folds one by one | RTL cycles, overlapped folds | Simulator cycles | Simulator vs RTL |
|---|---|---|---:|---:|---:|---:|
| Batch-16 decode linear layer, cut to 256 inputs, 1024 outputs | 16 × 256 × 1,024 | WS | 5,891 | 2,105 | 2,114 | +0.4 % |
| Batch-64 decode linear layer, cut to 256 inputs, 512 outputs | 64 × 256 × 512 | WS | 4,483 | 2,121 | 2,114 | -0.3 % |

With folds one by one, every fold takes 2·32 + 12 more cycles for loading, filling and draining. A
batch of 16 keeps the array busy for only 16 cycles per fold, so this overhead dominates; the
overlap removes it.

## 2. E4 speedups with RTL cycle counts

Decode tokens/s relative to the paper's dataflow at batch 1. OPT-6.7B, W4 KV4, 500 MHz, 51.2 GB/s.

| Batch and context | Reported | RTL cycles, overlapped folds | RTL cycles, folds one by one |
|---|---:|---:|---:|
| Batch 4, 1K | 2.3× | 2.3× | 1.0× |
| **Batch 16, 1K** | **6.3×** | **6.3×** | **3.0×** |
| Batch 64, 1K | 8.9× | 8.9× | 6.0× |
| Batch 16, 8K | 2.6× | 2.6× | 2.0× |
| Batch 16, 1K, with head-parallel P·V | 6.9× | 6.9× | 3.1× |
| Batch 16, 8K, with head-parallel P·V | 3.1× | 3.1× | 2.2× |

Head-parallel P·V is not implemented in the RTL. Its two rows apply the verified OS-V cycle count to
32 heads running side by side.

## 3. Scope of the validation

| Figure | Basis |
|---|---|
| E4 array cycles | Verified against the RTL (batches of 16 and 64 tokens) |
| E4 DRAM time and weight re-reads | Modelled |
| E3 integer LUT, latency unchanged | Verified: same controller and same cycle counts, on the small RTL array |
| Head-parallel P·V | Simulator |
| E1 and E2 | Simulator. No speedup is claimed at batch 1 |
| PIM study, 1.07–3.86× | Simulator, with internal bandwidth from published designs. Unchanged when the RTL cycle counts are used |
| Area of `WS_OVERLAP` | Estimated at about 1 % of the core |

**E1 and E2 control overhead (estimate).** Their control logic is not included in the reported
latency. At 8K context, Q·Kᵀ uses 17k array cycles per layer and waits 186k cycles for DRAM. The
extra passes and the threshold computation add about 60k cycles, which fit inside the DRAM wait, so
the expected effect on latency is zero. The upper bound, with no overlap at all, is a 4 % longer
decode step.

**Clock and DRAM bandwidth.** Effect on the E4 speedup at batch 16 (RTL cycles, overlapped folds):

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
    python hardware/scripts/e2_m5_batch_dataflow.py --config hardware/configs/omni_opt6.7b_rtl.yaml   # section 2
    python hardware/scripts/pim_study.py --rtl-timing                                                 # PIM

The first command needs Verilator 5 and PyTorch. Its raw results are in
[rtl_vs_sim_batched.json](rtl_vs_sim_batched.json). For folds one by one set `rtl_ws_overlap: false` in
the config.
