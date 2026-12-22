# Latency check: RTL against simulator

Question: which of the quoted latencies hold when the array's cycles come from the RTL?

**Answer.** The quoted figures hold, on one condition: the array must overlap its
weight-stationary (WS) folds. The simulator always assumed that, but the RTL did not do it.
It now does, as an option (`WS_OVERLAP`), and the totals then agree within 0.2 %. DRAM time and
the 500 MHz clock are still assumptions, not measurements.

## 1. Cycles of single operations

Full 32×4×32 RTL, Verilator, start to done. All 22 runs are bit-exact with the golden
model and match the closed forms in `hardware/sim/rtl_timing.py` to the cycle. Percentages are the
simulator's error against the RTL ("calibrated" is what all quoted figures use).

| Operation | Dataflow | M | LUT steps | N | RTL cycles | Simulator, calibrated | Simulator, code defaults |
|---|---|---:|---:|---:|---:|---:|---:|
| small WS, 4 folds x 2 column tiles | WS | 8 | 128 | 256 | 675 | 322 (-52.3 %) | 592 (-12.3 %) |
| small WS, 4 folds x 2 column tiles | WS, overlapped folds | 8 | 128 | 256 | 305 | 322 (+5.6 %) | 592 (+94.1 %) |
| small WS, 4 folds x 2 column tiles | OS-V | 8 | 128 | 256 | 1,331 | 1,091 (-18.0 %) | 1,064 (-20.1 %) |
| small WS, last fold and tile partly full | WS | 40 | 49 | 200 | 467 | 226 (-51.6 %) | 424 (-9.2 %) |
| small WS, last fold and tile partly full | WS, overlapped folds | 40 | 49 | 200 | 233 | 226 (-3.0 %) | 424 (+82.0 %) |
| small WS, last fold and tile partly full | OS-V | 40 | 49 | 200 | 3,483 | 2,053 (-41.1 %) | 2,160 (-38.0 %) |
| WS with one token | WS | 1 | 128 | 256 | 619 | 322 (-48.0 %) | 536 (-13.4 %) |
| WS with one token | WS, overlapped folds | 1 | 128 | 256 | 298 | 322 (+8.1 %) | 536 (+79.9 %) |
| prefill Q·Kᵀ, one 256x256 tile | WS | 256 | 136 | 256 | 3,323 | 2,626 (-21.0 %) | 3,220 (-3.1 %) |
| prefill Q·Kᵀ, one 256x256 tile | WS, overlapped folds | 256 | 136 | 256 | 2,633 | 2,626 (-0.3 %) | 3,220 (+22.3 %) |
| prefill P·V, one 256-token tile | WS | 256 | 256 | 128 | 2,659 | 2,114 (-20.5 %) | 2,576 (-3.1 %) |
| prefill P·V, one 256-token tile | WS, overlapped folds | 256 | 256 | 128 | 2,121 | 2,114 (-0.3 %) | 2,576 (+21.5 %) |
| prefill linear, 512 tokens, K and N cut to 256 | WS | 512 | 256 | 256 | 9,411 | 8,258 (-12.3 %) | 9,248 (-1.7 %) |
| prefill linear, 512 tokens, K and N cut to 256 | WS, overlapped folds | 512 | 256 | 256 | 8,265 | 8,258 (-0.1 %) | 9,248 (+11.9 %) |
| batch-16 decode linear in WS, K cut to 256, N to 1024 | WS | 16 | 256 | 1024 | 5,891 | 2,114 (-64.1 %) | 5,248 (-10.9 %) |
| batch-16 decode linear in WS, K cut to 256, N to 1024 | WS, overlapped folds | 16 | 256 | 1024 | 2,105 | 2,114 (+0.4 %) | 5,248 (+149.3 %) |
| batch-64 decode linear in WS, K cut to 256, N to 512 | WS | 64 | 256 | 512 | 4,483 | 2,114 (-52.8 %) | 4,160 (-7.2 %) |
| batch-64 decode linear in WS, K cut to 256, N to 512 | WS, overlapped folds | 64 | 256 | 512 | 2,121 | 2,114 (-0.3 %) | 4,160 (+96.1 %) |
| decode Q·Kᵀ, one head, 8192 keys | OS-V | 1 | 136 | 8192 | 351 | 3,075 (+776.1 %) | 342 (-2.6 %) |
| decode P·V, one head, 8192 values | OS-V | 1 | 8192 | 128 | 8,233 | 8,227 (-0.1 %) | 8,196 (-0.4 %) |
| decode q_proj, full 4096x4096 | OS-V | 1 | 4096 | 4096 | 4,137 | 5,123 (+23.8 %) | 4,131 (-0.1 %) |
| decode fc1, 16384 outputs, K cut to 512 | OS-V | 1 | 512 | 16384 | 2,203 | 5,123 (+132.5 %) | 2,188 (-0.7 %) |

Why they differ:

* **WS without overlap** pays 2·32 + 12 extra cycles per fold (weight load, fill, drain). That is
  1 % at 8192 tokens, 30 % on a 256-token attention tile, and 2.9× on a batch of 16 tokens.
* **OS-V**: the simulator drains 4 outputs per cycle, the RTL 128. The calibrated model is
  therefore too slow on Q·Kᵀ and the linear layers. It does not reach the totals, because
  decode waits for DRAM on every operation except P·V, and P·V has only 128 outputs.

## 2. Quoted figures, recomputed

OPT-6.7B, W4 KV4, 512 output tokens, 500 MHz, 51.2 GB/s.

| Figure | Quoted | RTL cycles, overlapped folds | RTL cycles, no overlap |
|---|---:|---:|---:|
| Prefill, 8192 tokens | 30.9 s | 30.9 s | 32.5 s |
| Decode, 512 tokens | 47.2 s | 47.2 s | 47.2 s |
| Total | 78.1 s | 78.1 s | 79.7 s |
| Decode speed, batch 1, 8K / 1K | 10.9 / 14.8 tok/s | 10.9 / 14.8 | 10.9 / 14.8 |
| E4, batch 16, 1K context | 6.3× | 6.3× | **3.0×** |
| E4, batch 16, 8K context | 2.6× | 2.6× | **2.0×** |
| E4 + head-parallel P·V, batch 16, 1K / 8K | 6.9× / 3.1× | 6.9× / 3.1× (*) | 3.1× / 2.2× (*) |
| Fig. 10 prefill WS / OS (paper 1.30) | 1.43 | 1.43 (**) | 1.37 (**) |
| Fig. 10 decode OS-V / OS (paper 1.49) | 1.52 | 1.53 (**) | 1.53 (**) |
| Fig. 10 decode OS-V / WS (paper 1.68) | 1.54 | 1.55 | 3.72 |
| PIM study, all speedups | 1.07–3.86× | unchanged | not run |

(*) The RTL has no head-parallel mode. These use the OS-V cycle count for 32 heads side by side.
(**) OS is not in the RTL and stays on the model.

## 3. What each figure rests on

| Item | Status |
|---|---|
| WS and OS-V array cycles | Measured on the RTL |
| Integer LUT (E3) latency "unchanged" | Measured: same controller, same cycle counts on the small array |
| E4 dataflow switch | Array cycles measured (batch 16 and 64 tokens); weight re-reads and DRAM time are modelled |
| Head-parallel P·V | Simulator only |
| E1 and E2 | Simulator only, no speedup claimed at batch 1. Estimate below |
| PIM | Simulator only; internal bandwidth comes from other papers |
| DRAM time | Model: peak bandwidth, no refresh |
| 500 MHz | Assumed: synthesis does not close it |
| Softmax, LayerNorm (VPU) | Assumed 64 lanes; 6.6 s on top of the 78.1 s, not included in it |

**E1 / E2 overhead (estimate, the hardware is on hold).** At 8K context, Q·Kᵀ needs 17k array
cycles per layer and waits 186k cycles for DRAM. Splitting it into two passes with up to 8 drains
each, plus one threshold pass over the scores, adds about 60k cycles. That fits inside the DRAM
wait, so the expected cost is zero. If none of it overlapped, a decode step would take 4 % longer.

## 4. Sensitivity to the two open assumptions

RTL cycles with overlapped folds.

| Clock | DRAM efficiency | Total, 8192 / 512 | Decode, 8K | E4 batch 16, 1K | E4 batch 16, 8K |
|---:|---:|---:|---:|---:|---:|
| 500 MHz | 100 % (quoted) | 78.1 s | 10.9 tok/s | 6.3× | 2.6× |
| 500 MHz | 90 % | 82.3 s | 10.0 tok/s | 6.8× | 2.8× |
| 400 MHz | 100 % | 88.0 s | 10.4 tok/s | 5.3× | 2.4× |
| 250 MHz | 100 % | 117.9 s | 9.1 tok/s | 3.6× | 1.9× |
| 250 MHz | 90 % | 122.2 s | 8.5 tok/s | 3.9× | 2.0× |

90 % is a realistic value for long sequential reads: all-bank refresh alone blocks a 16 Gb LPDDR5
die for 280 ns every 3.9 µs (7 %; JESD209-5C Table 240, as transcribed in Ramulator 2.1), plus
reopening the rows. The paper's Table VI implies about 84 s. Batching gains more with slower DRAM
because it saves DRAM reads, and less with a slower clock because it is limited by the array.

## Reproduce

    python hardware/scripts/run_latency_check.py                                      # section 1
    python hardware/scripts/run_sim.py hardware/configs/omni_opt6.7b_rtl.yaml         # section 2
    python hardware/scripts/e2_m5_batch_dataflow.py --config hardware/configs/omni_opt6.7b_rtl.yaml
    python hardware/scripts/sim_fig10.py --config hardware/configs/omni_opt6.7b_rtl.yaml
    python hardware/scripts/pim_study.py --rtl-timing

Set `rtl_ws_overlap: false` in the config for the no-overlap column, and `freq_mhz` / `dram_gbps`
for section 4.
