# PIM test: our LUT bank unit against other PIM designs

23 Dec 2026. This follows `PIM_study.md` (21 Dec), which compared PIM options only with Omni-LUT. Here the same simulator also runs two published styles of PIM attention, and both bank units are synthesized.

Code: `hardware/sim/pim.py` (variants `pim-fp16`, `pim-int4`, `pim-int4+e2`, `pimfull`), `hardware/scripts/pim_study.py`, `hardware/scripts/plot_pim_study.py --baselines`, `hardware/rtl/pim/` (both bank units and the Yosys command), `hardware/tests/test_sim_pim.py`.

Results: `pim_baselines{,_pessimistic}.{log,json}` and `fig_pim_baselines{,_pessimistic}_opt-6.7b.png`.

## Verdict: no-go as an Omni-LUT extension

Moving attention into DRAM does pay off: 1.6–4.4× tokens/s over Omni-LUT at batch 16, and up to 1.9× at batch 1 with 32K context. But that gain belongs to PIM itself, which is prior work. An ordinary 4-bit PIM with multipliers (P3-LLM style) gets the same gain or more.

Our bit-plane LUT bank unit adds nothing on top of that:

- **Speed and energy:** 0.95–1.00× the speed and 0.97–1.00× the energy efficiency of a 4-bit MAC PIM without E2. Against the same PIM with E2, it is 0.89–1.00× the speed and 0.88–1.00× the energy efficiency.
- **Area:** about 14× more per bank (32,521 vs 2,360 µm² in ASAP7).

The only piece that survives is E2's skip rule applied inside the bank. It works the same in any 4-bit PIM and adds at most 7% speed and 11% energy there (11% and 15% with pessimistic memory). That is too small, and too loosely tied to Omni-LUT, to carry a paper section.

## What was compared

All designs use OPT-6.7B and LLaMA2-7B shapes, one decode step, contexts of 2K, 8K and 32K, and batch 1 and 16. The linear layers run on the Omni-LUT array in every design (E4 batched decode, W4), so only attention differs.

| Name in code | What it is | Key/value cache | Bank unit |
|---|---|---|---|
| `omni` | Omni-LUT, attention on the accelerator | KV4, AS-Bit 25% | none |
| `pim-fp16` | AttAcc-style (ASPLOS'24): Q·Kᵀ and P·V in the banks | FP16 | FP16 MAC, 0.69 pJ [P3-LLM] |
| `pim-int4` | P3-LLM-style (arXiv 2511.06838): Q·Kᵀ and P·V in the banks | **the same bits as ours** (KV4 + AS-Bit) | 4-bit × FP8 MAC, 0.18 pJ [P3-LLM]; FP8 query and probabilities sent |
| `pim-int4+e2` | the same, with E2's skip rule in the bank | same | same |
| `pimfull`, `pimfull+e2` | **ours**: bit-plane LUTs from the LGU sent to the banks for Q·Kᵀ, per-4-token LUTs for P·V | same | lookup + integer add, 0.123 pJ (0.69 × our ASAP7 ratio of integer lookup 0.088 pJ to FP16 MAC 0.494 pJ) |

The memory model is the same as on 21 Dec: LPDDR5 at 51.2 GB/s and 64 banks.

| Memory case | Internal bandwidth | In-bank read energy | Source |
|---|---|---|---|
| Optimistic | 8× external | 15% of off-chip | LP-Spec / Samsung |
| Pessimistic | 4× external | 45% of off-chip | O'Connor HBM2 |

Every PIM design gets enough lanes to stay bandwidth-bound. **Assumed:** the bank clock (200 MHz), 64 lanes, E2 skipping 33% of value rows (measured on OPT-6.7B at KV3), the energy of our bank lookup (scaled from our own synthesis), and the 100 ns E2 sync. **From papers:** the MAC energies (P3-LLM) and the bandwidth and energy ratios (LP-Spec, Samsung, O'Connor).

## Worked numbers (OPT-6.7B; LLaMA2-7B within ±0.01)

The first table gives speed relative to Omni-LUT. The second gives speed and energy relative to the 4-bit MAC PIM (`pim-int4`); 1.00 means equal, below 1 means ours is worse. Rows marked * need more than 16 GB of LPDDR5 (FP16 KV needs 4× more again).

**Speed relative to Omni-LUT, optimistic memory**

| Context, batch | FP16 MAC PIM | 4-bit MAC PIM | 4-bit MAC PIM + E2 | Ours, LUT + E2 |
|---|---|---|---|---|
| 2K, B1 | 1.04 | 1.06 | 1.07 | 1.06 |
| 8K, B1 | 1.13 | 1.24 | 1.25 | 1.24 |
| 32K, B1 | 1.36* | 1.83 | 1.87 | 1.81 |
| 2K, B16 | 1.29* | 1.63 | 1.65 | 1.59 |
| 8K, B16* | 1.59 | 2.73 | 2.83 | 2.63 |
| 32K, B16* | 1.79 | 4.07 | 4.35 | 3.86 |

**Ours (LUT + E2) relative to the 4-bit MAC PIM, speed / energy**

| Context, batch | Optimistic memory | Pessimistic memory |
|---|---|---|
| 2K, B1 | 1.00 / 1.00 | 1.00 / 1.00 |
| 8K, B1 | 0.99 / 1.00 | 1.00 / 1.01 |
| 32K, B1 | 0.99 / 0.99 | 1.01 / 1.04 |
| 2K, B16 | 0.98 / 0.98 | 0.99 / 1.02 |
| 8K, B16 | 0.96 / 0.98 | 1.01 / 1.06 |
| 32K, B16 | 0.95 / 0.97 | 1.02 / 1.09 |

Even here ours carries E2 and the baseline does not. Give the baseline E2 as well and ours drops to 0.89 / 0.88 at 32K, B16 (optimistic) and 0.92 / 0.95 (pessimistic).

![OPT-6.7B, PIM designs](fig_pim_baselines_opt-6.7b.png)

## Why the LUT unit does not help inside DRAM

1. **Bandwidth is set by the key/value bits, and those are the same.** Both designs read the same 4.25-bit keys and 4-bit values inside the banks: 4,429 vs 4,563 MB per token at 32K, B16 (ours reads the value scales on the accelerator side). Inside DRAM, the format of the arithmetic does not change how many bits must be read.
2. **LUTs cost more on the external bus than the query does.**
    - Q·Kᵀ: one head's LUTs are 2.2 KB, sent to the 2 banks that hold that head. The FP8 query is 128 B.
    - P·V: our per-4-token LUTs are 4 B per token, plus 4 B of value scales. FP8 probabilities are 1 B per token.
    - At 32K, B16, the external traffic per token is 513 MB for ours with E2, against 351 MB for the 4-bit PIM with E2.
3. **Bank logic is only 2–4% of the energy.** At 32K, B16 the bank logic costs 0.95 mJ per token for ours and 1.29 mJ for 4-bit MACs. Internal DRAM reads cost about 20 mJ and external I/O 13–18 mJ. So our cheaper lookup (0.123 vs 0.18 pJ for the same work) barely shows.
4. **The LUT unit is about 14× larger.** In the accelerator, one LUT feeds 32 RACs, so its storage is shared. In a bank, each table entry is read by only 2 lanes per cycle, and the unit must hold a whole head's LUTs: 32 groups × 5 planes × 8 entries × 24 bit ≈ 31 Kbit, plus 64 wide multiplexers. The MAC unit holds only the 1 Kbit query.

## What would have to change for a go

Ours would need fewer bits per key or value than a 4-bit PIM. One route is E1 elastic planes inside the bank, reading fewer planes for old tokens; any bit-plane store can do that, MAC-based PIM included, by skipping planes. The other is a bank unit no larger than a MAC unit. Neither is specific to Omni-LUT's LUTs. So I would not develop this further. If it is mentioned at all, a sentence in future work fits: "E2's bound-based skip rule could also run inside a PIM bank".
