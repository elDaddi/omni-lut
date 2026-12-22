# Latency check of the extensions: RTL against simulator

The base array (WS and OS-V cycles, 78.1 s, 10.9 tok/s) is checked in
[results/latency/latency_check.md](../../latency/latency_check.md), which is the same on `main`.
This file covers only what the extensions add.

**Answer.** The E4 (batched decode) speedups hold only if the array overlaps its WS folds
(`WS_OVERLAP`). Without the overlap, batch 16 at 1K context gains 3.0×, not 6.3×.
Head-parallel P·V, PIM, E1 and E2 are still simulator only.

## 1. Cycles of batched-decode operations

Full 32×4×32 RTL in Verilator, bit-exact, cycles equal to `hardware/sim/rtl_timing.py`.

| Operation | Dataflow | M | LUT steps | N | RTL cycles | Simulator, calibrated | Simulator, code defaults |
|---|---|---:|---:|---:|---:|---:|---:|
| batch-16 decode linear in WS, K cut to 256, N to 1024 | WS | 16 | 256 | 1024 | 5,891 | 2,114 (-64.1 %) | 5,248 (-10.9 %) |
| batch-16 decode linear in WS, K cut to 256, N to 1024 | WS, overlapped folds | 16 | 256 | 1024 | 2,105 | 2,114 (+0.4 %) | 5,248 (+149.3 %) |
| batch-64 decode linear in WS, K cut to 256, N to 512 | WS | 64 | 256 | 512 | 4,483 | 2,114 (-52.8 %) | 4,160 (-7.2 %) |
| batch-64 decode linear in WS, K cut to 256, N to 512 | WS, overlapped folds | 64 | 256 | 512 | 2,121 | 2,114 (-0.3 %) | 4,160 (+96.1 %) |

Without overlap every fold pays 2·32 + 12 extra cycles. On 16 tokens that makes WS about 2.8×
slower than the simulator assumed.

## 2. Quoted figures, recomputed

OPT-6.7B, W4 KV4, 500 MHz, 51.2 GB/s.

| Figure | Quoted | RTL cycles, overlapped folds | RTL cycles, no overlap |
|---|---:|---:|---:|
| E4, batch 16, 1K context | 6.3× | 6.3× | **3.0×** |
| E4, batch 16, 8K context | 2.6× | 2.6× | **2.0×** |
| E4 + head-parallel P·V, batch 16, 1K / 8K | 6.9× / 3.1× | 6.9× / 3.1× (*) | 3.1× / 2.2× (*) |
| PIM study, all speedups | 1.07–3.86× | unchanged | not run |

(*) The RTL has no head-parallel mode. These use the OS-V cycle count for 32 heads side by side.

## 3. What each figure rests on

| Item | Status |
|---|---|
| E3 (integer LUT) latency "unchanged" | Measured: same controller, same cycle counts on the small array |
| E4 dataflow switch | Array cycles measured (16 and 64 tokens); weight re-reads and DRAM time are modelled |
| Head-parallel P·V | Simulator only |
| E1 and E2 | Simulator only, no speedup claimed at batch 1. Estimate below |
| PIM | Simulator only; internal bandwidth comes from other papers |

**E1 / E2 overhead (estimate, the hardware is on hold).** At 8K context, Q·Kᵀ needs 17k array
cycles per layer and waits 186k cycles for DRAM. Splitting it into two passes with up to 8 drains
each, plus one threshold pass over the scores, adds about 60k cycles. That fits inside the DRAM
wait, so the expected cost is zero. If none of it overlapped, a decode step would take 4 % longer.

## 4. Sensitivity of E4 to clock and DRAM

Batch 16, RTL cycles with overlapped folds.

| Clock | DRAM efficiency | 1K context | 8K context |
|---:|---:|---:|---:|
| 500 MHz | 100 % (quoted) | 6.3× | 2.6× |
| 500 MHz | 90 % | 6.8× | 2.8× |
| 400 MHz | 100 % | 5.3× | 2.4× |
| 250 MHz | 100 % | 3.6× | 1.9× |
| 250 MHz | 90 % | 3.9× | 2.0× |

Batching gains more with slower DRAM because it saves DRAM reads, and less with a slower clock
because it is limited by the array.

## Reproduce

    python hardware/scripts/run_latency_check.py --only bat16_linear_cut bat64_linear_cut
    python hardware/scripts/e2_m5_batch_dataflow.py --config hardware/configs/omni_opt6.7b_rtl.yaml
    python hardware/scripts/pim_study.py --rtl-timing

Set `rtl_ws_overlap: false` in the config for the no-overlap column.
