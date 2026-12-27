# Decode attention next to the DRAM banks: a first-order PIM study

21 Dec 2026. Code: `hardware/sim/pim.py`, `hardware/scripts/pim_study.py`, `hardware/scripts/plot_pim_study.py`,
`hardware/tests/test_sim_pim.py`. Logs and JSON: `results/extensions/pim/`.

## Verdict

**Not yet a go.** Keep it as a future-work direction for the paper. It is a go as a follow-up project only if we take the whole attention into the banks (Q·Kᵀ and P·V, with E2).

- **Where it helps.** It helps only where the KV cache dominates DRAM traffic. That means long context at batch 1, or any context at batch 16. At batch 1 with 2K context, the W4 weights still stream from DRAM every token, and all options gain 3–7%.
- **Option 1 alone (Q·Kᵀ in the banks) is moderate.** It gives 1.12–1.31× tokens/s at batch 1 (8K–32K) and 1.23–1.60× at batch 16. Once the keys stay inside, P·V becomes the bottleneck, because it still reads every value row.
- **Option 1 + E2 adds 10–30% on top.** With E2 in the bank, only the surviving tokens leave memory: 1.17–1.49× at batch 1 and 1.35–2.06× at batch 16.
- **P·V in the banks matters more than expected.** The coordinator's note called it "less attractive", but once Q·Kᵀ is inside, the value read is the largest remaining term. Sending the bank one 8-entry LUT per 4-token group (4 B per token) instead of reading 68 B of value bits and scales per token gives 1.27–1.90× at batch 1 (8K–32K) and 1.59–3.86× at batch 16, with energy gains of 1.27–4.39×.
- **Novelty is partial.** Three pieces exist already: LUT-based attention on compressed KV inside HBM-PIM (AQPIM, with product-quantization codebooks), INT4-key Q·Kᵀ in PIM (P3-LLM, with multipliers), and LUT-GEMM in DRAM (PALUTE, Lama, pLUTo). We found none of these elsewhere:
  - a bank unit that consumes the same sign bit-plane LUTs as the Omni-LUT LGU, so it is a lookup plus an integer add, with no multiplier and no codebook;
  - E2's bound-based value-row skipping applied inside the bank;
  - P·V through per-4-token LUTs sent to the bank.
  
  A reviewer may still see it as "AQPIM with BCQ instead of PQ". The claim has to be the multiplier-free bank unit plus in-memory skipping, measured against a PIM baseline, not against our own accelerator.
- **Cost.** It needs a modified DRAM die, which we cannot build or synthesize in a DRAM process. A first-order guess for the bank unit is ~0.1 mm² per bank (~3% of an LPDDR5 die). Everything here is a first-order model with published memory numbers and our own logic energies.

## What the options are

**Option 1, Q·Kᵀ in the banks.** Keys are stored as BCQ / BC-UQ sign bit-planes, so q·kₜ = Σ over planes and 4-channel groups of LUT[plane, group][4 sign bits of token t]. The steps are:

1. The accelerator's LGU builds these LUTs from the query, with α folded in. It uses the half-LUT: 8 entries per group and plane, 136 LUTs per head for KV4 with AS-Bit 25%, which is 2.2 KB per head.
2. It writes the LUTs to a lookup + adder unit beside each bank.
3. Each bank scores its own tokens at the internal all-bank bandwidth.
4. Only one FP16 score per token and head crosses the external bus: 2 B instead of 68 B of key bits.

Softmax and P·V stay on the accelerator.

**Option 1 + E2.** Each bank reports its local maximum score per head. The accelerator broadcasts the skip threshold, and the bank returns only the surviving (token id, score) pairs. The accelerator then reads only the surviving value rows, as E2 already does.

Inside the bank we score every key plane. A plane-wise early exit would need the running maximum, which the bank does not know yet, so this choice is conservative.

**Option 3, P·V in the banks** (modelled only with E2).

- **What the accelerator does.** It computes the probabilities of the survivors and builds one 8-entry LUT per 4-token group, with each token's BC-UQ step folded in. One LUT serves every plane by a shift, because BC-UQ planes are powers of two of one step. It writes the LUT to the bank that holds those value rows.
- **What the bank does.** It looks up 4 tokens × 1 channel × 1 plane per nibble and returns one 128 × 32-bit partial output per head.
- **Layout cost.** This needs a token-group-major value layout. The accelerator buffers the last 4 tokens' values on chip and writes them as one group.
- **Zero-point term.** Σ pₜ·zpₜ stays on the accelerator.

**E1 near memory.** E1 plane truncation only changes how many planes each bank reads internally for old tokens. External traffic is unchanged, and the LUT set is the same: tiers use a subset of planes, and sink tokens need a few extra LUTs. Its benefit moves inside the memory and gets smaller, because internal bits are 6–7× cheaper. It was not modelled separately.

## Model and assumptions

The model is the normal Track B simulator for everything except the replaced op or ops. It uses OPT-6.7B and LLaMA2-7B shapes, W4, KV4 with AS-Bit 25%, and the pratyush energy table. One decode step is modelled at context 2K, 8K and 32K, for batch 1 and batch 16.

The baseline Omni-LUT is the best accelerator-only design:

- the B2-calibrated array;
- E4 batched decode (per-kernel dataflow, 256 KB weight buffer);
- head-parallel OS-V for P·V.

The memory is LPDDR5 at 51.2 GB/s, as in the paper. The bus phases (LUTs out, scores in) and the bank phase do not overlap, which is conservative.

| Parameter | Value used (pessimistic) | Source |
|---|---|---|
| Internal / external bandwidth | 8× (4×) | LP-Spec, arXiv 2508.07227: 409.6 GB/s all-bank vs 51.2 GB/s for a ×64 LPDDR5 chip; Samsung LPDDR5X-PIM, Hot Chips 2026: 614 vs 76.8 GB/s. 4× = Samsung LPDDR5-PIM as cited by LP-Spec (51.2 GB/s per die, 4 dies). |
| In-bank read energy / off-chip | 0.15 (0.45) | LP-Spec citing Samsung: "in-DRAM transfers use about 15% of the energy of off-DRAM transfers". 0.45 = HBM2 breakdown, O'Connor et al. MICRO'17 Table 3: pre-GSA 1.51 of 1.51 + 1.17 + 0.80 pJ/b. |
| Off-chip DRAM energy | 4.5 pJ/bit | Our energy_pratyush.yaml (LPDDR5) |
| Banks | 64 (16 per die × 4 dies) | LPDDR5 |
| Bank unit | 64 lookups/cycle at 200 MHz | One 256-bit column read = 64 nibbles. The 200 MHz PIM clock is from LP-Spec. ASSUMPTION. |
| Bank lookup energy | 2× the accelerator's lookup + add | DRAM-process logic. ASSUMPTION. |
| E2 shares | 33% of value rows skipped, 90% of key planes read | OPT-6.7B Prajna batch 7 (KV3, tau 8), applied to KV4 and LLaMA. ASSUMPTION. |
| Sync for E2 in the bank | 100 ns per layer and request | ~2 tRC. ASSUMPTION. |

**Area (not modelled, rough).**

- One integer lookup + add lane is 58 µm² in ASAP7 (E4/E3 integer RAC with EB24 entries), so 64 lanes ≈ 3,700 µm².
- LUT registers for one head are 32 groups × 5 planes × 8 entries × 24 bit ≈ 31 Kbit, roughly 9,000 µm².
- Assuming DRAM-process logic is ~10× less dense, that is ~0.13 mm² per bank, or ~2 mm² on a ~61 mm² 16 Gb LPDDR5 die (~3%).
- For comparison, LP-Spec's PIM adds 16.9% and CD-PIM's bank unit 0.8%.
- The E3 integer LUT is what keeps this small: the in-bank adders are integer, with no multipliers and no FP.

## Results (OPT-6.7B; LLaMA2-7B within ±0.01)

Speed is tokens/s and energy is per generated token, both relative to Omni-LUT. The optimistic memory column is 8× bandwidth with internal reads at 0.15 of the off-chip energy. Rows marked * exceed 16 GB of LPDDR5 (KV cache plus W4 weights), so they need a bigger memory.

| Context, batch | Omni-LUT + E2 | Option 1 | Option 1 + E2 | Q·Kᵀ + P·V in banks + E2 |
|---|---|---|---|---|
| 2K, B1 | 1.02 / 1.02 | 1.03 / 1.03 | 1.05 / 1.05 | 1.07 / 1.07 |
| 8K, B1 | 1.06 / 1.06 | 1.12 / 1.12 | 1.17 / 1.17 | 1.27 / 1.27 |
| 32K, B1 | 1.14 / 1.14 | 1.31 / 1.31 | 1.49 / 1.50 | 1.90 / 1.91 |
| 2K, B16 | 1.11 / 1.13 | 1.23 / 1.28 | 1.35 / 1.43 | 1.59 / 1.77 |
| 8K, B16 * | 1.19 / 1.22 | 1.45 / 1.50 | 1.76 / 1.87 | 2.63 / 3.03 |
| 32K, B16 * | 1.23 / 1.26 | 1.60 / 1.63 | 2.06 / 2.16 | 3.86 / 4.39 |

**Pessimistic memory** (4× bandwidth, internal reads at 0.45 of the off-chip energy), speed / energy:

| Context, batch | Option 1 | Option 1 + E2 | Q·Kᵀ + P·V in banks + E2 |
|---|---|---|---|
| 32K, B1 | 1.25 / 1.18 | 1.42 / 1.33 | 1.71 / 1.51 |
| 2K, B16 | 1.19 / 1.16 | 1.30 / 1.29 | 1.49 / 1.45 |
| 32K, B16 | 1.47 / 1.33 | 1.85 / 1.67 | 2.87 / 2.23 |

So the ranking holds and the gains shrink by about a quarter. The synthesis energy table (EB24, Design Compiler + PrimeTime) gives the same ranking; its energy ratios differ by at most 0.17. The energy of the lookup in the bank still comes from the older open-source synthesis.

![OPT-6.7B](fig_pim_opt-6.7b.png)

**Why option 1 alone stalls.** At 32K and batch 16, one step takes:

| Design | Q·Kᵀ | P·V | Linear layers |
|---|---|---|---|
| Omni-LUT | 714 ms | 713 ms | 101 ms |
| Option 1 | 112 ms | 713 ms | 101 ms |

Q·Kᵀ falls from 714 to 112 ms, but P·V is untouched. E2 cuts P·V to 478 ms, and P·V in the banks cuts it to 113 ms.

At batch 1 the 63 ms of linear layers stays in every design. A fair batch-1 competitor would also run the weight GEMV in PIM, which is existing work: Samsung LPDDR5(X)-PIM, CD-PIM, LP-Spec.

## Literature check

| Work | What runs in memory | KV format | LUT? | Overlap with us |
|---|---|---|---|---|
| Samsung HBM-PIM / FIMDRAM (ISCA'21, ISSCC'21) | GEMV, FP16 SIMD per 2 banks | n/a | no | Platform only |
| SK hynix GDDR6-AiM (ISSCC'22) | GEMV, BF16 MAC per bank | n/a | no | Platform only |
| Samsung LPDDR5X-PIM (Hot Chips 2026) | MAC trees per bank, 614 GB/s internal | FP8 example | no | Platform, our bandwidth number |
| AttAcc (ASPLOS'24) | Attention (Q·Kᵀ, P·V) in HBM-PIM, batched | FP16 | no | The "attention in PIM" idea |
| NeuPIMs (ASPLOS'24) | NPU + PIM, attention GEMV in PIM | FP16 | no | Same |
| pLUTo (MICRO'22) | Generic LUT queries in DRAM subarrays | n/a | yes | LUT in DRAM, not attention |
| Lama / LamaAccel (arXiv 2502.02142) | LUT multiply in HBM2 mats; K/V mapped like weights | 4/8-bit | yes | LUT in DRAM, multiply tables |
| PALUTE (arXiv 2606.08891) | LUT GEMM: activation partial-sum tables queried by weight indices, M3D DRAM | W4A4 | yes | Closest LUT mechanism, but for weights |
| **AQPIM (arXiv 2604.18137)** | Attention on product-quantized KV in HBM-PIM: inner-product LUTs indexed by centroid IDs | PQ codebooks | yes | **Closest overall** |
| **P3-LLM (arXiv 2511.06838)** | Q·Kᵀ (post-RoPE caches) and P·V in HBM-PIM | INT4 + scale | no (multipliers) | Quantized-KV attention in PIM |
| STARC (arXiv 2505.05772) | Clustered sparse attention on AttAcc, row skipping | FP16 | no | Skipping KV rows in PIM, cluster-based |
| Pimba (MICRO'25) | State update + attention in PIM | MX8 | no | Quantized attention in PIM |
| CD-PIM (arXiv 2601.12298), LP-Spec (arXiv 2508.07227) | LPDDR5 PIM decode GEMV incl. KV GEMVs | INT8 | no | Edge LPDDR PIM |
| UniCAIM (arXiv 2504.07479) | CAM/CIM KV pruning | n/a | no | In-memory pruning, not DRAM |
| SALUT (arXiv 2608.03229) | Accelerator, signed-digit K/V LUT | ternary/SD | yes | Not PIM; LUT-KV competitor |

**Not found:** a sign bit-plane (BCQ / BC-UQ) LUT unit in the DRAM bank that shares its LUTs with the host LUT accelerator; bound-based value-row skipping done inside the bank; P·V by per-token-group LUTs sent to the bank. The search was about 12 web queries plus reading the closest papers, not a full survey.

## If we pursue it

1. Model it as one design: Q·Kᵀ + P·V in the banks with E2.
2. Add a PIM baseline to the simulator: AttAcc-style FP16 and P3-LLM-style INT4 with MACs. This tests whether the gain comes from the multiplier-free unit and E2, not just from moving work into memory.
3. Make capacity explicit. 8K and 32K at batch 16 do not fit 16 GB, so use 32–64 GB LPDDR5X or HBM numbers.
4. Check that E2 works with bank-local maxima: the threshold should come from the global maximum, which costs one round trip.
5. Look at RoPE. LLaMA keys are post-RoPE here, which is fine for the bank; pre-RoPE caches would not work (P3-LLM hits the same issue).
