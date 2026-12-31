# Assumptions

Everything we had to assume to rebuild Omni-LUT, why, and what changes if an assumption is wrong.

**Why there are any.** The paper describes the method and the architecture, but not every detail needed to build them, and its code is not public.
It gives, for example, no size for the buffers, no number format for the running sums, no fitting method for the weights and no cycle counts of
single steps. Wherever the paper states a value, we use it. This page lists the rest, checked line by line against the paper and our code.

| Mark | Meaning |
|---|---|
| **silent** | the paper does not say it, we chose |
| **unclear** | the paper can be read in more than one way |
| **differs** | the paper says something else, and we deviate on purpose |
| **★** | chosen or tuned **after seeing a result of the paper**. Agreement with that result is then not independent proof |

"If wrong" is for OPT-6.7B with 4-bit weights and KV cache, 8,192 input and 512 output tokens, unless a row says otherwise.
We report 78.1 s, 182 J, −44 % energy against FPE and −32 % against FIGLUT.
Simulator effects come from `python hardware/scripts/sim_assumptions.py`, which changes one setting at a time ([table](#simulator-one-change-at-a-time)).

**Contents.** [The ones that matter most](#the-ones-that-matter-most) · [Tuned to the paper](#tuned-to-the-paper) ·
[Quantization](#quantization-and-calibration) · [Evaluation](#evaluation) · [Verilog](#verilog) · [Cycle model](#cycle-model) ·
[DRAM and SRAM](#dram-and-sram) · [Energy and area](#energy-and-area-of-the-logic) · [Baselines](#baselines) · [Extensions](#extensions-e1-to-e4) ·
[Where the paper contradicts itself](#where-the-paper-is-unclear-or-contradicts-itself) · [What the paper states](#what-the-paper-states)

## The ones that matter most

1. **Folds overlap in the array ★.** Our Verilog can do it (option `WS_OVERLAP`, off by default; it needs a second weight register in every PE).
   Our own time moves only from 78.1 to 79.7 s without it, but the baselines become 2 to 2.5 times slower and our energy
   saving would read −60 % instead of −44 % against FPE. We use the setting that is less favourable to Omni-LUT.
2. **Idle units still receive the clock.** Without this the savings are −38 % and −28 % instead of −44 % and −32 %.
3. **The lookup table sits in registers.** In a memory with one port, writing and reading would take turns and the run would take 117.7 s (+51 %).
4. **Glitches are counted.** Our logic energies come from a gate simulation with gate delays. Without glitches the logic of Omni-LUT needs 27 instead of 77 J
   (paper 64 J), and the savings are −48 % and −39 %. Real chips have glitches, so the main numbers keep them ([both sides](hardware/syn/README.md#check-energy-without-glitches)).
5. **Another 7 nm library, and no wires.** All logic energy and area comes from the open library ASAP7. How much this changes the energy is not known.
6. **SRAM energy from a 22 nm model ★.** The paper gives neither buffer sizes nor energies. With a published 7 nm value the savings are −40 % and −30 %.
7. **Two details of the key calibration ★.** Without them the perplexity of OPT-1.3B with 4-bit keys is 16.53 instead of 14.73 (paper 14.74).
8. **The fit of the 4-bit weights ★.** The paper names no method. A plain fit costs about 1.2 perplexity on OPT-1.3B.
9. **DRAM always runs at its peak rate.** At 90 % of it the run takes 82.3 s (+5 %).

## Tuned to the paper

These are all the places where a number of the paper influenced our choice.

| Choice | Which result we looked at | How strong the influence is |
|---|---|---|
| Folds overlap | Fig. 10 (OS-V against WS in decode) | **Chosen** after seeing that figure. With it OS-V is 1.55 times as fast as WS, without it 3.82 times (paper 1.68). Table VI supports the overlap separately: it gives FPE 0.76 TOPS, we get 0.74 with overlap and 0.30 without |
| First token always in the key calibration; key offset fixed at the middle of the range | Table II, BCQ keys on OPT-1.3B | **Chosen among several options** because it closes the gap. The other models and all BC-UQ rows were not used for the choice |
| Weight fit that corrects its own errors | Table III, OPT-1.3B | **Method adopted** after a plain fit was about 1.2 worse than the paper. On LLaMA2-7B the settings were chosen on validation text, not on the paper's number |
| SRAM energy from CACTI | Fig. 11 | **Chosen between two public sources** after seeing that it lies near the figure (8.2 J, paper 6.9 J; the other source 31 J) |
| Clock of idle units is charged | Table VI, Fig. 11(a) | **The decision** followed from these results. **The values** are measured on our own circuits and not fitted |
| Zero-shot metric per task | FP16 rows of Table II | **Chosen** so that the unquantized model gives the paper's accuracy |
| Always-on power of 100 mW | Table VI | **Tuned**, but only in the old table `energy_pratyush.yaml`, which is kept for comparison. No main result uses it |

Not tuned: clock, array size, peak rate, DRAM energy, logic energy and area, cycle counts of the Verilog.

**No longer used:** a read-out of 4 outputs per cycle, tuned to Fig. 10. The simulator now takes the 128 per cycle of our Verilog. With 4, prefill in WS was 1.43 times
as fast as in OS (paper 1.30). With 128 it is 1.03 times, so **we do not reproduce this part of Fig. 10**. The paper does not say what slows OS down.
The old settings are kept in `hardware/configs/omni_opt6.7b_fig10.yaml`.

## Quantization and calibration

| Assumption | In the paper | Why this choice | If wrong |
|---|---|---|---|
| Keys are calibrated on 16 random windows of 2,048 tokens, 256 tokens kept from each | **silent**: "a representative calibration dataset", "the proposed sampling method" (Sec. VI-A), never described | 4,096 samples per channel are enough for 16 levels | Table V of the paper finds little effect of the dataset. We did not vary the number of windows |
| ★ The first token of each window is always kept | **silent** | It has the most extreme key values, and nearly every query attends to it. A random choice mostly misses it | OPT-1.3B, 4 bits: 14.95 instead of 14.73 |
| ★ The key offset stays at the middle of the range; Algorithm 1 fits only the scales α | **unclear**: line 3 of Algorithm 1 updates only α and does not say where the offset comes from | Follows line 3 literally | 15.37 instead of 14.73. Without this and the row above: 16.53, and 18.47 instead of 15.27 at 3 bits |
| At most 20 rounds of Algorithm 1, started greedily, stopped when no code changes | **silent**: R has no value | Usually converged by then | No effect seen: 50 rounds give the same perplexity for LLaMA2-7B weights |
| The extra bit of AS-Bit is one bit (5 instead of 4) for 25 % of the key channels | 25 % is stated, the higher width follows from the average bits | Only one bit fits the average of 4.25 | – |
| The 5-bit channels are stored next to each other | **silent** | Groups of 4 channels share one table, so mixed groups would waste steps | No change in time, energy +0.5 % |
| Values get one scale per token and head | **unclear**: "per token"; the quantizer is 128 wide, one head vector (Sec. IV-B) | What the hardware unit computes | 64 instead of 128 values per scale: perplexity ±0.03 on LLaMA2-7B, zero-shot average up to 0.6 points |
| LLaMA keys are quantized after the rotary embedding | **silent** | The table for Q·Kᵀ reads the rotated keys | At most 0.07 perplexity |
| Keys outside the calibrated range are cut to the largest level | **silent** | Offline scales allow nothing else | Included in all perplexities |
| Weights: one scale set per input channel, for all outputs | Stated: row-wise scaling (Sec. IV-B), one table for the whole array in decode (Sec. IV-D) | – | With one set per 128 outputs: 83.0 s and −41 % against FPE |
| ★ Weights are fitted with error compensation: each channel's error is corrected in the channels that follow | **silent**: "a BCQ-based weight quantization strategy" (Sec. V-B) | The idea of ShiftAddLLM, which the paper cites for this layout | Plain fit: OPT-1.3B 16.40 instead of 15.16 (paper 15.19) |
| LLaMA2-7B only: 3 refits, then the scales are tuned towards the FP16 model on 1,024 training windows | **silent** | Best setting on validation text | 5.90 instead of 5.76 on validation text |
| Embeddings and the output layer stay in FP16 | **silent** | Usual practice for these models | Not measured |

## Evaluation

| Assumption | In the paper | Why this choice | If wrong |
|---|---|---|---|
| Perplexity on the WikiText-2 test text in windows of 2,048 tokens | The test split is stated, the window is not | Standard protocol. FP16 gives 14.62 (paper 14.64) and 5.47 (5.47) | All rows would shift together |
| ★ Zero-shot: acc_norm for PIQA and HellaSwag, acc for WinoGrande, lm-eval 0.4.13 | **silent** | The FP16 model then gives the paper's scores | All rows would shift together |
| Perplexity runs use rounded values in ordinary arithmetic, not the table hardware | **silent** | Thousands of times faster | Checked: with the tables' own arithmetic OPT-1.3B gives 14.725 instead of 14.73 |

## Verilog

| Assumption | In the paper | Why this choice | If wrong |
|---|---|---|---|
| Table entries in FP16, running sums in FP32 | **silent** | FP16 inputs; FP16 sums lose accuracy over thousands of additions | The FP32 adder is 71 % of a lookup unit's area. With FP16 sums the unit is 47 % smaller |
| **The first bit-plane has a table of 16 entries, every other bit-plane a table of 8.** The 16 entries already contain the zero point z | **unclear**: Sec. IV-C adds z to every entry of the first bit-plane's table, and says that a table of 8 entries is stored and the rest comes from sign symmetry. It does not say how the two work together on the first plane | On the first plane a sign flip would also flip z. With all 16 entries stored, no flip is needed there. The other planes contain no z, so 8 entries and a sign flip are enough | With 8 entries on the first plane too, z would have to be added after the lookup, or every flipped entry would be wrong by 2z. Our choice costs a third stage, 4 multipliers and 19 adders in each table builder (about 0.036 mm² for all 32), and the table register of a PE has room for 16 entries |
| The table is held in registers and written while the previous one is read | **silent**: neither storage nor writing is described | "No additional stall cycles" (Sec. IV-C) is only possible this way | One-port memory: 117.7 s (+51 %) |
| One floating-point addition or multiplication per 2 ns cycle, without registers inside | **silent** | Simplest design that reaches 500 MHz in synthesis | If an FP32 addition took 2 cycles in decode: 86.9 s (+11 %) |
| "32×4" means 32 rows of 4 PEs, one table builder per row | **unclear** | Fits the 32 table builders and the 1×4,096 decode output | – |
| The weight FIFOs hold 8 entries, in registers | **silent** | Enough to bridge a change of operation | 0.058 mm² against the paper's 0.030 |
| The quantizer (BQU) is fully parallel, in FP16, 15 cycles from input to output | Width 128 and "no extra cycles" are stated, the rest is **silent** | One vector per cycle, as the paper claims | 0.043 mm² against 0.014. The 15 cycles are not charged; they add about 3 ms per run |
| Overlapped folds need a second weight register in each PE | **silent** | The next weights load while the current ones work | The 78.1 s need it, but the 0.80 mm² do not contain it: about +1 % area (estimated) |
| Registers between the FIFO, the FP32 adders and the accumulator's memory | **silent** | The FP32 addition needs almost the whole 2 ns, so nothing else shares its cycle | 2 cycles per operation in prefill, no visible effect on the time. The accumulator's registers (3,072 bits per column) are not in the 0.80 mm². FIFO and PE synthesized together meet 2 ns with the change, without wires and with no margin, and the area stays the same to about 1 % |
| Buffers deliver every word on time; a new key is written into its 136 rows in one cycle | **silent**: no buffer widths | Buffers are not part of our Verilog | One row per cycle: +0.2 % time |
| Units without work do not load tables | Stated for the table builders, **silent** for the PEs | Saves energy, no effect on results | – |

## Cycle model

The array cycles of Omni-LUT are not an assumption: the simulator uses formulas that equal the cycle counts of our Verilog exactly in every
test run. The assumption is only which option of the Verilog is on (first row). The rest of the time, and the baselines, are modelled.

| Assumption | In the paper | Why this choice | If wrong |
|---|---|---|---|
| ★ Folds overlap: the next weights load while the current fold runs | **silent** | Fig. 10; it is also what an efficient array does. An option of our Verilog, with a second weight register per PE (about 1 % more area, not in our 0.80 mm²) | 79.7 s; the baselines 178 to 448 s (FPE) and 126 to 267 s (FIGLUT) |
| OS-V reads out 128 outputs per cycle, one per PE | **silent** | Our Verilog does | 4 per cycle, our earlier setting: 78.1 s, 183 J |
| OS (only for Fig. 10) reads out 128 outputs per cycle too, and the next fold waits for it | **silent** | OS is not in our Verilog. We use the same PE, which has one set of registers for its sums | WS / OS in prefill 0.99 to 1.66 instead of 1.03 |
| Every operation takes the longer of array time and DRAM time | Stated: roofline model | – | – |
| DRAM always reaches 51.2 GB/s | **unclear**: the paper calls this the peak | The paper names no lower rate | 90 %: 82.3 s. A DRAM simulation of the KV reads reaches 96 % |
| Clock 500 MHz | Stated (Table I) | Every block reaches it in synthesis, without wires and with almost no margin | 400 MHz: 88.1 s |
| Attention scores above the diagonal are not computed in prefill | **silent** | A language model never uses them | Full square: 82.9 s and 1.80 TOPS. The paper's 1.78 TOPS suggests that it counts them |
| In decode P·V uses one head at a time, 128 of 4,096 outputs | Follows Sec. IV-D: one table is sent to all rows | – | One head per row: 75.1 s |
| Softmax and LayerNorm run on a unit with 64 lanes, after the array | **silent**: a "vector processing unit" without a size (Sec. VI) | Round number, the same for every design | 6.6 s, reported separately and **not** in the 78.1 s. With 32 lanes 13.3 s |
| Activations of the weight layers go through DRAM | **silent** | No buffer size is given | 78.1 s if they stay on the chip |
| K and V are read again for every block of 256 queries in prefill | **silent** | Usual FlashAttention | Below 0.5 % energy |
| Mixture-of-experts models: tokens spread evenly over the experts | **silent** | Real routing depends on the text | Only the Mixtral and Qwen3-30B estimates |

## DRAM and SRAM

| Assumption | In the paper | Why this choice | If wrong |
|---|---|---|---|
| DRAM: 4.00 pJ per bit read, 2.84 written, 287 mW standby for 8 GB and 138 mW for each further 8 GB | DRAMPower, LPDDR5 and 51.2 GB/s are stated, energies and memory size are not | DRAMPower with the currents of a Micron LPDDR5-6400 datasheet | 97 J, as in Fig. 11(b). At 32,768 tokens ours is 31 % above the paper. Datasheet currents are maxima, so the values are probably high |
| ★ SRAM: 0.038 pJ per bit read, 0.032 written | "SRAM macros in the same process", no energies | CACTI, the standard public model, at its smallest node of 22 nm, not scaled | Published 7 nm value (0.133): 205 J instead of 182 J, savings −40 % and −30 % |
| SRAM banks of 32 KB with 64-bit ports | **silent**: no buffer sizes at all | Common bank size | Contained in the row above |
| SRAM leakage and the DRAM interface on the chip are not counted | **silent** | No macro available | Our energy is too low by an unknown amount, for all designs |

## Energy and area of the logic

| Assumption | In the paper | Why this choice | If wrong |
|---|---|---|---|
| Library ASAP7 | **differs**: TSMC 7 nm | TSMC's library is not public | Area 0.80 against 0.53 mm². About a third of the difference is hardware we chose; the rest is larger floating-point arithmetic, and how much of that is the library is not known |
| No wires, no clock tree, no controller | The paper also stops at synthesis, but lists control logic (0.013 mm²) | Needs place and route | Our area and power are too low by an unknown amount |
| The core is the sum of its blocks | **silent** | 4,096 lookup units are too large to synthesize at once | Small |
| **Glitches (short extra flips before an adder settles) count in full.** The gate simulation uses the delay of every gate | **silent**: Sec. V-C names gate-level simulation with VCS and PrimeTime PX, but not whether gate delays were used | Real chips have glitches. Very short ones count as full flips, so the true energy probably lies between the two cases | Without gate delays: core 0.72 instead of 1.90 W, compute 27 instead of 77 J, savings −48 % and −39 % (paper −50 % and −38 %). The compute ratios come close to the paper's, but the joules fall to about 0.43 of the paper's, so this does not show that the paper left glitches out ([table](hardware/syn/README.md#check-energy-without-glitches)) |
| One energy per operation, from recordings of up to 180 cycles with real activations | Stated in the same form (Sec. V-C) | – | Not measured with other recordings |
| Multiplier or table read and FP32 addition share one cycle | **silent** | Fewest registers | One register between them, in all designs: compute 61 instead of 77 J (paper 64 J), savings −41 % and −33 % (Synopsys, [syn/README.md](hardware/syn/README.md#check-a-register-before-the-fp32-adder)) |
| ★ Idle units receive the clock while the array works, but not while it waits for DRAM. 1.224 fJ per register bit and cycle | **silent**, but its results need it: at full load FPE and Omni-LUT draw about the same power (Table VI) | Same rule for all designs. Measured on our netlists with open-source tools, confirmed with Synopsys (1.21 fJ) | No idle cost: −38 % and −28 %. Clock also during DRAM waits: −42 % and −29 % |
| Logic leakage 0.63 mW; for the baselines scaled by area | **silent** | From the library | No visible effect |

## Baselines

FPE and FIGLUT are our models of them. KIVI, KVQuant, Oaken, Atom, Tender, QServe and NVFP4 are quoted from the paper and not rerun.

| Assumption | In the paper | Why this choice | If wrong |
|---|---|---|---|
| FPE: 64×64 PEs with an FP16 multiplier and an FP32 adder | FP16 multiply and accumulate on a systolic array; the sum's format is **silent** | 4,096 units give the stated peak; same sum format as ours | FPE's compute energy is 142 J, the paper's 163 J |
| Both baselines keep the weights in the array (WS) in prefill and decode | **silent** | FIGLUT's own paper does this | With OS in decode: −44 % and −31 % |
| FIGLUT's table builder has 14 adders and scales after the lookup | From FIGLUT's paper | – | – |
| FIGLUT's lookup unit costs the same energy as ours | **silent** | Only its table builder was synthesized separately | FIGLUT runs at 1.05 TOPS here, 0.96 in the paper |
| Baselines keep the KV cache in FP16 | Stated: W4A16KV16 | – | – |
| Area efficiency (Fig. 13) uses the areas of the paper's Table I for all designs | – | We synthesized only one PE and one table builder of each baseline | With our own core area Omni-LUT's TOPS/mm² would be a third lower. FPE's would fall too: our FPE unit is 1.76× the paper's |

## Extensions E1 to E4

These are our own ideas, so nothing here can be compared with the paper, and nothing was tuned to it. They inherit every assumption above. What each one does
and gains: [EXTENSIONS.md](EXTENSIONS.md).

| | Assumption | Why this choice | If wrong |
|---|---|---|---|
| **E1** | Old tokens matter less than the first and the newest ones | Measured: attention per token falls with age on OPT-1.3B and OPT-6.7B | On LLaMA2-7B it does not keep falling: tokens 513 or more back get more than those 65 to 512 back. Perplexity still improves there. A task that needs a detail from far back was not tested |
| **E1** | The planes that old tokens lose are overwritten by new ones | A ring of slots for the newest tokens keeps the cache small | If they stay stored, the cache is not smaller than with KV4; only the reads are fewer |
| **E1** | Prompt queries also read the extra planes, in the perplexity runs only; the simulated prefill reads 3 planes | Both were built at different times | Perplexity and speed describe slightly different settings. Measured as the hardware runs it (1,024-token prompt) on OPT-1.3B, OPT-6.7B and LLaMA2-7B, E1 closes 55 % / 77 % / 69 % of the gap with the hand-set plan and 73 % / 108 % / 91 % with the searched one ([details](EXTENSIONS.md#search-with-whole-run-limits)) |
| **E1** | The auto-tuned plan of OPT-1.3B suits other models | Used unchanged on LLaMA2-7B it gives 5.63, its own search 5.62. The later search picks the same plan on OPT-1.3B, OPT-6.7B and LLaMA2-7B | Better than the hand-set plan on all models tested |
| **E2** | A token may be dropped when its weight is below e⁻⁸ of the largest one (τ = 8) | Largest saving without loss of perplexity on OPT-1.3B | A single query can still lose up to 13 % of its attention. With τ = 6 up to 44 %, with τ = 4 up to 81 %. For the simple version at 32K tokens τ = 8 is too low on Llama-3.1-8B (perplexity +0.09); τ = 11 costs nothing |
| **E2** | The share of skipped rows, 54.0 % (33.3 % with E1), measured at 2K tokens on OPT-6.7B, holds at 1K, 8K and 32K | OPT ends at 2K tokens | On newer models the share grows with length (Llama-3.1-8B: 61 % at 2K, 89 % at 32K), so the assumption is on the low side. If nothing is skipped the speed is 1.00× |
| **E2** | Reading scattered rows keeps the full DRAM rate | Bank conflicts were expected to be few | Checked with a DRAM simulator: 1.113× becomes 1.109× at 8K, 1.262× becomes 1.254× at 32K |
| **E2** | The skip unit works next to the core | It is tested there with the core's real outputs | It is not wired into the core. Its place in the pipeline is not proven |
| **E3** | 24 bits per table entry and 32 bits per sum are enough | Perplexity changes by at most 0.06 % | The largest sum needed 31 bits at 2K tokens. Longer contexts are not proven |
| **E3** | The common exponent of each row is known before the table is built | It needs the largest value of the row | The unit that finds it is in the software only, not in the Verilog and not in the −46 % area |
| **E3** | Glitches count in full | As for all other blocks ([row above](#energy-and-area-of-the-logic)) | Total energy −29 %; without glitches −7 % |
| **E4** | 16 (or 8) requests of the same length are ready at the same time | Best case for sharing the weight reads | With 4 requests at 1K decode is 2.3× faster instead of 6.3× |
| **E4** | Folds overlap | Built in the Verilog as an option, about +1 % area (estimated) | 16 requests at 1K: 2.9× instead of 6.3×. 4 requests gain nothing |
| **E4** | A weight buffer of 256 KB on the chip | Holds the weights while all requests use them | It is not in the core area |
| **E4** | The DRAM can grow in steps of 8 GB, each with its standby power | 16 requests need 24 GB at 8K and 80 GB at 32K | Already charged: E4 alone costs 36 % more energy at 32K |
| **E4** | All prompts are read before the first answer starts | Simplest schedule | With 8 requests at 8K one user waits 247 s for the first token |
| All | The gains can be combined | The simulator adds up the effects of each one | No single Verilog build contains all four. The bound unit of E2 still expects the FP16 tables that E3 replaces |
| **E1** | The quantizer works with 5 encoder stages, and tokens with more than 5 planes go through twice. Every extra cycle counts as waiting time of the whole array | It saves 74 % of the area that 9 stages add, with the cache writer counted. In the Verilog most of these cycles are hidden behind other work | Upper bound, one request: 0.002 % of the run with the hand-set plan on OPT-6.7B, at most 0.08 % with the auto-tuned plans |
| **E1** | The change in the cache writer takes 896 µm² (Synopsys). Its power is an estimate | Measured with one Key group instead of 33; the Key permutation is the same with and without E1 | 0.1 % of the core. The writer itself is not in the core area, with or without E1 |
| All | Four very small E1/E2 blocks use power from the open-source tools | Not recorded with Synopsys | Below 0.1 % of the energy |

## Where the paper is unclear or contradicts itself

* **Half a table and a zero point: a gap.** Sec. IV-C adds the zero point z to every entry of the first bit-plane's table. It also says that only 8 of the 16
  entries are stored and the other 8 are read by flipping the sign. It does not say how this works on the first plane, where the flip would turn
  (sum + z) into −(sum + z) instead of −sum + z, an error of 2z. We assume 16 entries on the first plane and 8 on all others.
* **Operation count.** The throughput and energy in Table VI fit about 149.6 trillion operations, which is the full attention square including the unused half.
  At 16,384 tokens the same count gives 10 % more time than Fig. 14, so it does not explain every value.
* **"No extra cycles" for the quantizer** (Sec. IV-B) holds for the rate, one vector per cycle. Each vector still arrives some cycles later.
* **Fig. 10** compares dataflows, but its decode ratios appear only when the DRAM time is included. The array alone gives 6× and more.
* **Idle power.** Table VI shows nearly equal full-load power for FPE and Omni-LUT, so the compute saving comes from an almost empty baseline array. The
  paper does not say how that array is charged.

## What the paper states

Used as given: 32×4 PEs with 32 lookup units each, groups of 4 inputs, 500 MHz, WS in prefill and OS-V in decode, one cycle to switch, one table broadcast
in decode, one FIFO per row, quantizer width 128, BC-UQ and BCQ with Algorithm 1, 25 % sensitive key channels chosen by ΔJ, WikiText-2 for calibration and
perplexity, LPDDR5 with 51.2 GB/s, FlashAttention with tiles of 256, one request at a time.

## Simulator: one change at a time

Output of `python hardware/scripts/sim_assumptions.py`. TOPS is the effective throughput of the whole run (paper, Table VI: Omni-LUT 1.78, FPE 0.76, FIGLUT 0.96).

| One change | Time | Energy | TOPS | TOPS FPE | TOPS FIGLUT | Energy against FPE | against FIGLUT |
|---|---:|---:|---:|---:|---:|---:|---:|
| reported | 78.1 s | 182 J | 1.70 | 0.74 | 1.05 | −44 % | −32 % |
| folds do not overlap | 79.7 s | 183 J | 1.66 | 0.30 | 0.50 | −60 % | −45 % |
| old formulas tuned to Fig. 10 | 78.1 s | 183 J | 1.70 | 0.74 | 1.05 | −44 % | −31 % |
| DRAM at 90 % of its peak | 82.3 s | 184 J | 1.61 | 0.72 | 1.01 | −44 % | −32 % |
| clock 400 MHz | 88.1 s | 185 J | 1.51 | 0.62 | 0.90 | −45 % | −32 % |
| full attention square in prefill | 82.9 s | 195 J | 1.80 | 0.82 | 1.14 | −43 % | −31 % |
| 5-bit key channels scattered | 78.1 s | 183 J | 1.70 | 0.74 | 1.05 | −44 % | −31 % |
| one attention head per row in decode | 75.1 s | 180 J | 1.77 | 0.74 | 1.05 | −45 % | −33 % |
| own weight scales per 128 outputs | 83.0 s | 192 J | 1.60 | 0.74 | 1.05 | −41 % | −28 % |
| activations stay on chip | 78.1 s | 181 J | 1.70 | 0.74 | 1.05 | −45 % | −32 % |
| K/V tiles stay on chip in prefill | 78.1 s | 182 J | 1.70 | 0.74 | 1.05 | −44 % | −31 % |
| baselines use OS in decode | 78.1 s | 182 J | 1.70 | 0.74 | 1.05 | −44 % | −31 % |
| idle PEs cost nothing | 78.1 s | 182 J | 1.70 | 0.74 | 1.05 | −38 % | −28 % |
| no glitches | 78.1 s | 132 J | 1.70 | 0.74 | 1.05 | −48 % | −39 % |
| SRAM at the published 7 nm value | 78.1 s | 205 J | 1.70 | 0.74 | 1.05 | −40 % | −30 % |
