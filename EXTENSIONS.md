# Extensions E1 to E4

**[README](README.md)** · [Hardware of each extension](hardware/REFERENCE.md#14-what-the-extensions-e1-to-e4-add-in-hardware) · [Data and logs](results/extensions/README.md) · [Assumptions](ASSUMPTIONS.md#extensions-e1-to-e4)

Beyond reproducing the paper, we tried about a dozen ideas on top of it. **Two are our
contributions (E1 and E2). Two more are design choices that make the hardware cheaper or
faster (E3 and E4). Five smaller ones [improve the base design itself](#improvements-to-the-base-design).** The rest did not pay off and
are listed at the end. Every extension is an option that is off by default, so the
default path gives exactly the `main` results.

All numbers are measured on this reimplementation: WikiText-2 perplexity (PPL) at
2K tokens, OPT-1.3B unless noted, BCQ keys with AS-Bit 25 % and BC-UQ values (on
LLaMA2-7B the keys are quantized after RoPE). The
**baseline is the paper's own method as reproduced here**: KV4 = 14.73 (paper 14.74)
and KV3 = 15.27 on OPT-1.3B; KV4 = 10.92 and KV3 = 11.30 on OPT-6.7B;
KV4 = 5.63 and KV3 = 5.87 on LLaMA2-7B. Hardware
numbers come from synthesis with Design Compiler and PrimeTime (ASAP7,
[results_dc.md](hardware/syn/results_dc.md)) and the cycle and energy simulator in `hardware/`.

The simulator's **main energy table** has logic energies from our synthesis, and DRAM and SRAM energies from DRAMPower, a Micron
datasheet and CACTI ([hardware/memory](hardware/memory/README.md)). A second table, marked **assumed**, has only values from the literature. Speed does not
depend on the table.

The extension tables count finished operations only. The comparison with FPE and FIGLUT in the README also counts the clock of idle PEs
([clock_energy.md](hardware/syn/clock_energy.md)). That changes no saving of an extension by more than 0.6 points.

What is in the Verilog, all checked bit for bit: E1 and E2 (`hardware/rtl/e12/`), the skip unit of E2's
simple version, E3 (integer LUT) and the overlapped folds that E4 needs. The simulator counts the
cycles, area and energy of the E1 and E2 logic.

## Results at a glance

| | Extension | Headline result vs the paper's baseline |
|---|---|---|
| **E1** | Elastic bit-planes, auto-tuned policy | At **3.16 bits** per element: PPL **14.98** (OPT-1.3B), **11.04** (OPT-6.7B) and **5.68** (LLaMA2-7B), closing **55 % / 69 % / 78 %** of the KV3→KV4 gap for +0.04 bits over KV3. Beats every static allocation (per channel, per layer, per head) at the same bits by 0.12–0.27 PPL. The auto-tuned policy improves on the hand-set one: **14.91 vs 14.98** at 3.15 bits, **14.87 vs 14.92** at 3.20 bits, with less decode energy. Tuned on LLaMA2-7B it reaches **5.62** at 3.15 bits, level with KV4 (5.63) at 4.125 bits. A second search, over the whole run, picks **one plan for all three models**, which closes 73 % / 108 % / 91 % of the gap ([details](#search-with-whole-run-limits)). |
| **E2** | Value-row skipping | **34–54 % of P·V value rows never read** on OPT-1.3B, with no PPL loss (KV4 14.71 vs 14.73; KV3 15.27 vs 15.27). With KV4 the share is **54 %** on OPT-6.7B (10.91 vs 10.92) and **57 %** on LLaMA2-7B (5.63 vs 5.63). No extra loss on top of E1. |
| E1 + E2 | Together (simulator, RTL costs included) | KV3 + E1 + E2 on OPT-6.7B as the RTL builds it (every key plane read, added logic and its leakage): total energy **0.97× / 0.93× / 0.87×** of KV4 at 2K / 8K / 32K context (0.97× / 0.92× / 0.83× with assumed energies), at PPL 11.03 (KV4 10.92). Decode reads 0.64× the KV-cache bytes of KV4. The logic adds 7.9 % to the core area (0.064 mm²). Zero-shot accuracy, three-task average: 69.24 % (KV4 69.31 %, KV3 68.19 %). |
| E2 simple version | Final-score skipping (design choice, useful for longer context) | Replaces E2's rule: compares final scores instead of using the bound. With E1, decode speed over KV4 goes from 1.13× to 1.19× at 8K and from 1.33× to 1.51× at 32K, and the E1 + E2 logic shrinks from 7.9 % to 1.6 % of the core. On five newer models it skips 74–96 % of the value rows on top of E1 (E2: 7–49 %). At 32K it needs τ = 11 on Llama-3.1-8B. Not novel and not the default ([details](#e2-simple-version-useful-for-longer-context)). |
| E3 | Integer LUT datapath (design choice) | 32×4 core area **0.805 → 0.431 mm² (−46 %)**, core power **1.90 → 0.74 W (−61 %)**, glitches included (−29 % without them); total energy −29 % (8K context, one request), between −7 % (no glitches) and −29 % (all glitches); −4 % with the old assumed energies. Perplexity within 0.06 % of the paper's FP16 tables on three models. |
| E4 | Batched decode in WS mode (design choice) | Decode throughput **2.3× / 6.3× / 8.9×** at batch 4 / 16 / 64 and **2.8× / 5.7× / 7.1× less energy per token** (OPT-6.7B, 1K context). At long contexts it needs a large memory: with 16 requests at 32K, E4 alone uses **36 % more** energy. Hardware: the WS mode with overlapped folds (RTL option `WS_OVERLAP`, about 1 % core area, estimated). |
| — | Zero point added at the end ([improvement to the base design](#improvements-to-the-base-design)) | Core area **−9.8 %**, total energy **−3.0 %** at 8K context, same run time. Not combined with E1 to E3, not the default ([details](#zero-point-added-at-the-end)). |
| — | Wider key range ([improvement to the base design](#improvements-to-the-base-design)) | Every offline key scale × 1.15 at KV3: PPL **15.27 → 15.06** (C4 17.06 → 16.88); × 1.05 at KV4: 14.73 → 14.69. Free: folds into the stored scales. OPT-1.3B only. |

## Combining the extensions

OPT-6.7B, W4 weights, 512 output tokens. Every value is relative to the paper's design with KV4 at
batch 1. Rows with E4 serve 16 requests together and are counted per request.

| Extensions | Decode speed at 1K / 8K / 32K input | Total energy at 1K / 8K / 32K | Total energy, assumed energies |
|---|---|---|---|
| E1 | 1.01× / 1.07× / 1.18× | −1 % / −5 % / −11 % | −1 % / −6 % / −13 % |
| E2 | 1.02× / 1.11× / 1.26× | −1 % / −4 % / −4 % | −1 % / −6 % / −9 % |
| E3 | 1.00× / 1.00× / 1.00× | −10 % / −29 % / −43 % | −1 % / −4 % / −8 % |
| E4 | 6.28× / 2.62× / 1.48× | −73 % / −25 % / +36 % | −86 % / −58 % / −24 % |
| E1 + E2 | 1.01× / 1.13× / 1.33× | −2 % / −7 % / −13 % | −1 % / −8 % / −17 % |
| E1 + E2 + E3 | 1.01× / 1.13× / 1.33× | −11 % / −35 % / −51 % | −2 % / −11 % / −23 % |
| E1 + E2 + E4 | 6.78× / 3.72× / 2.33× | −74 % / −33 % / +4 % | −87 % / −66 % / −41 % |
| E1 + E2 + E3 + E4 | 6.78× / 3.72× / 2.33× | −84 % / −61 % / −35 % | −88 % / −70 % / −48 % |

* **E1 and E2** read less of the KV cache, so they help more as the context grows. At short
  contexts decode time is mostly reading the weights, which they do not change.
* **E1's speed is about that of plain KV3.** What E1 adds is accuracy: on OPT-6.7B, PPL
  11.04 instead of 11.30.
* **E3** never changes the speed. It saves energy and area. Its energy saving depends on the energy
  table: with synthesis energies the logic is 42 % of the total at 8K (FP32 adders with their glitches),
  with assumed energies 6 %.
* **E4** gives the largest gain in speed, and only when several requests run together. It pays with memory: the KV caches of all
  requests must fit. The simulator charges standby power for the memory a run needs, in steps of 8 GB. At 8K context 16 requests need 24 GB. At
  32K they need 80 GB, and **E4 alone then costs 36 % more energy than KV4**; all four together still save 35 %.
* **With 8 requests**, E4 gives 2.22× the decode speed and −26 % energy at 8K, all four together 2.96× and −61 %. At 32K, E4 alone is at +12 %
  and all four at −46 %.
* These are simulator estimates. The share of rows that E2 skips was measured on OPT-6.7B with 2K tokens
  and applied at every context length: 33.3 % for the rows with E1 and E2 together, 54.0 % for the rows
  with E2 but without E1. E1 and E2 include the costs of their RTL: every key plane is read, and the added
  logic (7.9 % of the core area for both, 1.4 % for E1 alone) uses energy and leaks.

All 15 combinations, with whole-run speed: [results/extensions/README.md](results/extensions/README.md#all-combinations).
Code: `hardware/scripts/sim_combinations.py`.

## Contributions

### E1: Elastic bit-planes

Omni-LUT gives every cached token the same number of bit-planes. E1 gives each
token a plane count by its position: the attention-sink token gets 8 planes (on the
LUT path, with no FP16 side copy), the newest 16–512 tokens get one or two extra
planes, and old tokens can drop a plane. It needs little extra hardware (+1.4 % core area: the BQU uses its five encoder stages
a second time for tokens with more than 5 planes) and no re-encoding, because
the BQU's greedy encoder makes every prefix of a token's planes a valid
lower-precision code: lowering a token's precision means reading fewer planes. Which tokens get how many planes (the policy) is picked by a search
rather than by hand (see "Auto-tuned policy" below).

![E1 elastic bit-planes vs static allocations](results/extensions/figures/fig_e1_elastic_planes.png)

*Orange: E1. Dashed circles: the hand-set policy; solid stars: the auto-tuned policy
(arrows: the PPL gain at the same bit budget, see below; searched on OPT-1.3B and LLaMA2-7B).
Grey: static allocations that give the extra bits to fixed channels (AS-Bit 50 %),
layers or heads. At equal average bits E1 is better on all three models. The two OPT-6.7B points at
3.25 and 3.38 bits also have E2 on, which changes PPL by less than 0.01.*

| OPT-1.3B, bits per element | 3.125 (KV3) | 3.16 | 3.25 | 3.38 | 4.125 (KV4) |
|---|---|---|---|---|---|
| Uniform (paper) | 15.27 | | | | 14.73 |
| Best static (layer / head / channel) | | 15.15 | 15.04 | 14.98 | |
| E1, hand-set policy | | 14.98 | 14.92 | 14.83 | |
| **E1, auto-tuned policy** | | **14.91** (3.15) | **14.87** (3.20) | | |

On OPT-6.7B the hand-set schedules give 11.04 / 11.02 / 10.95 (static: 11.28 / 11.21 /
11.20; KV3 11.30, KV4 10.92).

| LLaMA2-7B, bits per element | 3.125 (KV3) | 3.16 | 3.25 | 3.38 | 4.125 (KV4) |
|---|---|---|---|---|---|
| Uniform, BCQ keys | 5.87 | | | | 5.63 |
| Best static (layer / head / channel) | | 5.85 | 5.83 | | |
| E1, hand-set policy | | 5.68 | 5.67 | 5.62 | |
| **E1, auto-tuned policy** | | **5.62** (3.15) | **5.61** (3.21) | | |
| Uniform, BC-UQ keys | 5.65 | | | | 5.50 |
| E1, hand-set policy, BC-UQ keys | | 5.53 | 5.52 | | |

Full precision gives 5.47 on LLaMA2-7B, so the whole KV3→KV4 gap is only 0.25 (0.15 with BC-UQ keys).
E1 closes 78 % of it at 3.16 bits (82 % with BC-UQ keys). The bits are those of a full 2,048-token cache.
Averaged over all the queries of a window the newest tokens weigh more: 3.28 bits for the 3.16-bit row.

Code: `software/omnilut/elastic.py`, options `e1*`; configs `software/configs/e1_e7_opt1.3b.yaml`,
`e1e3_opt1.3b.yaml`, `hpc14_e1_opt6.7b.yaml`, `e1_llama2-7b.yaml`, static baselines `s3_static_opt1.3b.yaml`, `s3_heads_opt1.3b.yaml`.

#### Why position: where attention goes

Measured on full-precision OPT-1.3B (WikiText-2, 2,048-token windows, mean over all layers
and heads):

![Attention by token position](results/extensions/attention/fig_attention_opt-1.3b.png)

| Tokens | Total share of attention | Share per token | vs an equal split |
|---|---|---|---|
| First token (sink) | 16.2 % | 16.2 % | 240× |
| The query itself | 2.8 % | 2.8 % | 41× |
| 1–16 back | 17.1 % | 1.07 % | 16× |
| 17–64 back | 12.2 % | 0.25 % | 3.8× |
| 65–512 back | 33.3 % | 0.074 % | 1.1× |
| 513 or more back | 18.3 % | 0.018 % | 0.27× |

On OPT-1.3B, attention per token falls with age in all 24 layers. The first token plus the newest 64,
4 % of the cached tokens, get 48 % of the attention. Limits: the sink is weak in layer 0;
only the very first token is a sink; and old tokens still matter as a group (52 % of
attention goes more than 64 tokens back, much of it to a few of them), which age alone
cannot see.

![Attention by token position, three models](results/extensions/attention/fig_attention_models.png)

OPT-6.7B behaves like OPT-1.3B. **LLaMA2-7B does not fully**: its sink is twice as strong (31 %) and the
newest 64 tokens still get far more per token than an average old one, but attention does not keep falling
after that. Tokens 513 or more back get 0.040 % each, more than those 65–512 back (0.024 %), and ten tokens
per query hold 85 % of that old group's attention. The first token plus the newest 64 get 48 % of the
attention on all three models, so this share does not explain why E1 closes more of the gap on the larger
ones. Method, checks and details:
[attention by position](results/extensions/attention/attention_by_position.md).
Code: `software/scripts/attention_by_position.py`.

#### Auto-tuned policy

E1's policy has knobs (sink planes, recent-window sizes and planes, ageing). Instead of
setting them by hand, E1 picks them with a search over about 780 schedules: an
attention-weighted error proxy ranks them (milliseconds each;
Spearman 0.87 against held-out ΔNLL), the simulator gives each one's KV traffic and
energy, and the best per bit budget are checked on WikiText-2 **validation**. Only the
picks run on the test split.

| Budget | Hand-set policy | **Auto-tuned policy** | Pick |
|---|---|---|---|
| ≤ 3.16 bits | 14.98 @ 3.16 | **14.91 @ 3.15** | 4-bit code aged to 3 planes, 4 sink tokens at 5 planes, 16 newest at 6 |
| ≤ 3.25 bits | 14.92 @ 3.25 | **14.87 @ 3.20** | as above, sink 8 planes, next 48 tokens at 5 |
| KV3 quality | — | **15.20 @ 2.75** | cheapest schedule with held-out ΔNLL ≤ KV3's |

The same search on LLaMA2-7B (Spearman 0.99):

| Budget | Hand-set policy | **Auto-tuned policy** | Pick |
|---|---|---|---|
| ≤ 3.16 bits | 5.68 @ 3.16 | **5.62 @ 3.15** | 4-bit code aged to 3 planes, sink 8 planes, 16 newest at 6 |
| ≤ 3.25 bits | 5.67 @ 3.25 | **5.61 @ 3.21** | as above, 4 sink tokens at 8 planes, next 48 tokens at 5 |
| KV3 quality | — | **5.74 @ 2.29** | cheapest schedule tested with held-out ΔNLL ≤ KV3's (KV3: 5.87 @ 3.125) |

The first pick also has a held-out ΔNLL no higher than KV4's, so on this model E1 matches KV4 (5.63 at
4.125 bits) with one bit less. The policy carries over between models: the two OPT-1.3B picks, used
unchanged on LLaMA2-7B, give 5.63 and 5.61.

Code: `software/omnilut/s4.py`, `software/scripts/s4_search.py`,
`software/configs/s4_e1_opt1.3b.yaml`, `s4_e1_llama2-7b.yaml` (working name "S4"); logs
`results/extensions/s4_e1_opt1.3b.log`, `hpc13_s4_llama2-7b_prajna.log`.

#### Search with whole-run limits

The first search counted only decode cost. Its picks store 4 planes, and the prefill read all four, so part of E1's saving in the whole run was lost.
The second search fixes this: the prefill reads only the first 3 planes, and a plan may take at most 0.5 % more time or energy than the
hand-set plan over a whole run at 8K and 32K input. It scores about 1,500 plans per model and also measures the loss as the hardware
runs a request. **On all three models it picks the same plan at ≤ 3.16 bits**: 4-bit code, first token 8 planes, newest 16 tokens 6, all others 3
(`b4 s1x8 r16x6 o3 p3`, 3.15 bits).

PPL on the test set as the hardware runs it: 1,024 prompt tokens read with 3 planes, the next 1,024 tokens scored. These values are lower than in
the other tables, because every scored token has at least 1,024 tokens before it.

| | FP16 | KV4 | KV3 | E1, hand-set | **E1, searched** | E1, searched + E2 | Rows E2 skips |
|---|---|---|---|---|---|---|---|
| OPT-1.3B | 12.59 | 12.81 | 13.41 | 13.08 | **12.98** | 12.96 | 41.7 % |
| OPT-6.7B | 9.38 | 9.56 | 10.12 | 9.69 | **9.52** | 9.52 | 36.4 % |
| LLaMA2-7B | 4.84 | 5.01 | 5.27 | 5.09 | **5.03** | 5.04 | 34.6 % |

The searched plan closes 73 % / 108 % / 91 % of the KV3→KV4 gap (hand-set: 55 % / 77 % / 69 %), so on OPT-6.7B it is better than KV4. Speed and energy are those of the
hand-set plan: decode 1.07× and total energy −5 % at 8K on OPT-6.7B, with E2 1.13× and −7 %, all four with 16 requests 3.78× and −61 %. On OPT-6.7B
the search also found a plan with 2.17 bits (`b3 s1x8 r16x6 r32x4 o2 p2`) that is better than KV3: 9.88 against 10.12.
The proxy ranks the plans less well on OPT-6.7B (Spearman 0.65; 0.88 on OPT-1.3B, 0.93 on LLaMA2-7B). The 3-plane prefill is checked in the golden model, not in the Verilog.

Configs `software/configs/e1_search_run_{opt1.3b,opt6.7b,llama2-7b}.yaml`; log `results/extensions/hpc20_e1_search_prajna.log`; simulator `combinations_e1_search.json`.

### E2: Bound-guided value-row skipping

Keys are read one bit-plane at a time. The largest entry of the table the LGU already
builds bounds how much the unread planes can still change a score. A token whose
upper bound is more than τ below the best score provably ends with softmax weight
below e^−τ of the top one, so it is dropped from the softmax and **its value row is
never fetched** in P·V. An optional cap keeps the total dropped probability mass under
1 % per query (software only). The new logic is a bound unit fed by the LGU and a skip unit next to the
softmax ([RTL](hardware/rtl/README.md#extensions-this-branch-all-off-by-default)): 5.9 % of the core area.

![How the bound drops tokens](results/extensions/figures/fig_e2_bound.png)

![E2 value rows skipped and perplexity](results/extensions/figures/fig_e2_value_skip.png)

*Share of P·V value rows skipped per threshold τ, with the resulting PPL. At τ = 8
more than a third of the value rows are skipped with no loss; on top of E1 it skips
28–39 % and changes PPL by less than 0.01.*

The larger models agree (τ = 8, no cap):

| | Value rows skipped | PPL with E2 | PPL without |
|---|---|---|---|
| OPT-6.7B, KV4 | 54.0 % | 10.91 | 10.92 |
| OPT-6.7B, KV3 + E1 (3.16 bits) | 33.3 % | 11.03 | 11.04 |
| LLaMA2-7B, KV4 | 57.3 % | 5.632 | 5.628 |
| LLaMA2-7B, KV3 | 42.4 % | 5.874 | 5.874 |
| LLaMA2-7B, KV3 + E1 (3.16 bits) | 37.6 % | 5.683 | 5.681 |
| LLaMA2-7B, KV4, BC-UQ keys | 59.1 % | 5.504 | 5.504 |
| LLaMA2-7B, KV3 + E1 (3.16 bits), BC-UQ keys | 32.3 % | 5.532 | 5.531 |

The surprise: exiting early on the **key** planes barely happens (only 3–8 % of tokens
are decided by plane 2), so the saving is on the value side, not the key side.

Code: `software/omnilut/early_exit.py`, `software/scripts/e3_exit_stats.py`, options
`e3_tau`, `e3_mass_cap` (the code still uses the study's working name "E3" for this);
configs `software/configs/e3_vskip_asbit50_opt1.3b.yaml`, `e1e3_opt1.3b.yaml`,
`hpc14_e2_opt6.7b.yaml`, `e1e2_llama2-7b.yaml`, `e1e2_bcuq_llama2-7b.yaml`.
Newer models and longer contexts: [five models with grouped K/V heads](#five-models-with-grouped-kv-heads-up-to-32k-tokens).

### E1 + E2 in the simulator

![Energy with E1 and E2](results/extensions/figures/fig_e1e2_energy.png)

*OPT-6.7B, W4 weights, batch 1, simulator. The saving grows with context because the
KV cache becomes a larger share of DRAM traffic. Assumed energies.*

Accuracy of this setting on OPT-6.7B (KV3 + E1 at 3.16 bits + E2, FP16 weights):

| | PIQA | WinoGrande | HellaSwag | Average | PPL |
|---|---|---|---|---|---|
| KV4 | 76.44 | 65.19 | 66.30 | 69.31 | 10.92 |
| **KV3 + E1 + E2** | 76.55 | 64.96 | 66.21 | **69.24** | 11.03 |
| KV3 | 76.22 | 63.38 | 64.97 | 68.19 | 11.30 |

Code: `hardware/scripts/sim_extensions.py`, `hardware/configs/ext_e1e3_opt6.7b.yaml`.

### Five models with grouped K/V heads, up to 32K tokens

WikiText-2 PPL with weights in BF16, BC-UQ keys quantized after RoPE and AS-Bit 25 %. KV4 and KV3 take 4.125
and 3.125 bits per value; the two E1 plans take 3.13 to 3.16 bits at a full cache: hand-set (3 planes, newest 64
tokens at 4) and auto-tuned (4 planes aged to 3, newest 16 at 6; tuned on OPT-1.3B, used unchanged). "E1 + E2"
uses the hand-set plan. E2 uses τ = 8; the last two columns are the shares of value rows it skips.

| Model | Context | FP16 | KV4 | KV3 | E1, hand-set | E1, auto-tuned | KV4 + E2 | E1 + E2 | E2 skips on KV4 | on E1 |
|---|---|---|---|---|---|---|---|---|---|---|
| LLaMA3-8B | 2K | 6.14 | 6.25 | 6.68 | 6.24 | 6.20 | 6.25 | 6.24 | 61.9 % | 8.3 % |
| LLaMA3-8B | 8K | 5.54 | 5.67 | 6.20 | 5.65 | 5.61 | 5.68 | 5.66 | 79.6 % | 20.0 % |
| Llama-3.1-8B | 2K | 6.24 | 6.33 | 6.71 | 6.34 | 6.30 | 6.33 | 6.34 | 60.9 % | 7.2 % |
| Llama-3.1-8B | 8K | 5.61 | 5.70 | 6.07 | 5.71 | 5.67 | 5.70 | 5.71 | 78.1 % | 16.9 % |
| Llama-3.1-8B | 32K | 5.40 | 5.69 | 6.06 | 5.67 | 5.64 | 5.74 | 5.66 | 88.6 % | 36.5 % |
| Qwen3-8B | 2K | 9.73 | 9.76 | 9.94 | 9.80 | 9.79 | 9.74 | 9.80 | 54.5 % | 14.0 % |
| Qwen3-8B | 8K | 8.55 | 8.56 | 8.78 | 8.61 | 8.60 | 8.52 | 8.61 | 71.7 % | 29.4 % |
| Qwen3-8B | 32K | 8.08 | 8.11 | 8.34 | 8.14 | 8.13 | 8.08 | 8.14 | 83.4 % | 49.3 % |
| Qwen3-4B | 2K | 13.66 | 13.82 | 14.04 | 13.84 | 13.79 | 13.79 | 13.85 | 56.5 % | 14.2 % |
| Qwen3-4B | 8K | 11.67 | 11.91 | 12.02 | 11.89 | 11.77 | 11.81 | 11.89 | 73.2 % | 30.2 % |
| Mistral-7B | 2K | 5.25 | 5.28 | 5.39 | 5.32 | 5.31 | 5.28 | 5.32 | 53.2 % | 27.2 % |

- **E1 carries over.** It closes 76–120 % of the KV3–KV4 gap on the Llama and Qwen models with the hand-set plan
  and 64 % on Mistral-7B; the auto-tuned plan is better on every row.
- **E2 costs no accuracy on E1**: PPL changes by less than 0.01. On KV4 the same holds or PPL improves, except on
  Llama-3.1-8B at 32K (+0.04). There τ = 11 gives 5.70, as without E2, and still skips 64.5 %.
- **E2 skips far less on E1 than on KV4.** The bound can only drop a token while planes are unread, and the
  counts show that on E1 practically every drop is decided with one plane left. A 3-plane code leaves a larger
  uncertainty in that plane than a 4-plane code, so fewer tokens can be ruled out. The auto-tuned plan behaves
  the same, since its old tokens also have 3 planes. The [E2 simple version](#the-e2-simple-version-on-these-models) has no such limit.

Simulator with the skip shares measured on the same model and length: W4 weights, 512 output tokens, 8 requests
together with E4, hand-set E1 plan. Speed relative to KV4 with one request, decode / whole run:

| Model | Input | E1 | E2 | E1 + E2 | E4 | E2 + E3 + E4 | All four |
|---|---|---|---|---|---|---|---|
| LLaMA3-8B | 2K | 1.01× / 1.01× | 1.04× / 1.03× | 1.01× / 1.01× | 3.85× / 2.63× | 4.54× / 2.89× | 4.00× / 2.71× |
| LLaMA3-8B | 8K | 1.05× / 1.04× | 1.18× / 1.10× | 1.08× / 1.06× | 2.62× / 1.56× | 4.41× / 1.81× | 3.26× / 1.71× |
| Llama-3.1-8B | 2K | 1.01× / 1.01× | 1.04× / 1.03× | 1.01× / 1.01× | 3.85× / 2.63× | 4.53× / 2.88× | 4.00× / 2.70× |
| Llama-3.1-8B | 8K | 1.05× / 1.04× | 1.18× / 1.10× | 1.08× / 1.06× | 2.62× / 1.56× | 4.35× / 1.80× | 3.21× / 1.70× |
| Llama-3.1-8B | 32K | 1.15× / 1.11× | 1.68× / 1.13× | 1.34× / 1.16× | 1.59× / 1.12× | 4.51× / 1.28× | 2.66× / 1.32× |
| Qwen3-8B | 2K | 1.01× / 1.01× | 1.04× / 1.03× | 1.01× / 1.01× | 3.75× / 2.60× | 4.39× / 2.84× | 3.96× / 2.69× |
| Qwen3-8B | 8K | 1.06× / 1.05× | 1.18× / 1.10× | 1.11× / 1.08× | 2.50× / 1.54× | 4.06× / 1.78× | 3.31× / 1.73× |
| Qwen3-8B | 32K | 1.16× / 1.12× | 1.68× / 1.13× | 1.46× / 1.19× | 1.53× / 1.11× | 4.03× / 1.27× | 2.95× / 1.35× |
| Qwen3-4B | 2K | 1.02× / 1.02× | 1.08× / 1.06× | 1.03× / 1.03× | 3.14× / 2.35× | 4.04× / 2.73× | 3.41× / 2.49× |
| Qwen3-4B | 8K | 1.09× / 1.08× | 1.32× / 1.17× | 1.18× / 1.13× | 1.96× / 1.41× | 3.74× / 1.78× | 2.80× / 1.69× |
| Mistral-7B | 2K | 1.01× / 1.01× | 1.04× / 1.03× | 1.02× / 1.02× | 3.85× / 2.63× | 4.43× / 2.85× | 4.16× / 2.76× |

These speeds use the array cycles of our Verilog, which reads out 128 sums per cycle. The simulator's earlier formulas read out 4 per cycle. That held up Q·Kᵀ
on these models, whose keys are shared by several query heads, so older versions of this table showed smaller gains for E4. OPT-6.7B is not affected.

Total energy per request, main table / assumed energies:

| Model | Input | E1 + E2 | E3 | E2 + E3 + E4 | All four |
|---|---|---|---|---|---|
| LLaMA3-8B | 2K | −1 % / 0 % | −15 % / −1 % | −77 % / −82 % | −77 % / −82 % |
| LLaMA3-8B | 8K | −3 % / −2 % | −32 % / −4 % | −68 % / −72 % | −68 % / −72 % |
| Llama-3.1-8B | 2K | −1 % / 0 % | −15 % / −1 % | −77 % / −82 % | −77 % / −82 % |
| Llama-3.1-8B | 8K | −3 % / −2 % | −32 % / −4 % | −68 % / −72 % | −67 % / −71 % |
| Llama-3.1-8B | 32K | −10 % / −9 % | −47 % / −12 % | −55 % / −50 % | −57 % / −51 % |
| Qwen3-8B | 2K | −1 % / 0 % | −15 % / −1 % | −77 % / −82 % | −77 % / −82 % |
| Qwen3-8B | 8K | −4 % / −3 % | −32 % / −4 % | −67 % / −71 % | −68 % / −71 % |
| Qwen3-8B | 32K | −11 % / −10 % | −47 % / −12 % | −54 % / −49 % | −58 % / −52 % |
| Qwen3-4B | 2K | −2 % / −1 % | −16 % / −1 % | −76 % / −80 % | −75 % / −80 % |
| Qwen3-4B | 8K | −7 % / −5 % | −33 % / −4 % | −65 % / −68 % | −66 % / −68 % |
| Mistral-7B | 2K | −1 % / 0 % | −15 % / −1 % | −77 % / −82 % | −77 % / −82 % |

With E2's bound rule, **E2 + E3 + E4 decodes faster than all four** on these models, because adding E1 lowers the share of skipped value
rows ([the simple version](#the-e2-simple-version-on-these-models) removes this). E1 still makes the KV cache 23 % smaller, and at 32K all four are ahead on the whole run and on energy.
LLaMA3-8B's 8K row passes the model's own limit of 8,192 tokens by the 512 output tokens.
In the PPL runs every query, prompt included, reads the extra planes of the first and newest tokens, while the
simulated prefill reads 3 planes; this also holds for the E1 results of the other models, except those under
[Search with whole-run limits](#search-with-whole-run-limits).

Data: `results/extensions/hpc17_19_e1e2_more_models_prajna.log`, `combinations_more_models.json` (also with 16
requests); configs `software/configs/e1e2_{llama3-8b,llama3.1-8b,qwen3-8b,qwen3-4b,mistral-7b}*.yaml`, run with
`--dtype bf16`; `hardware/scripts/sim_combinations.py --model ... --contexts ... --skip-kv4 ... --skip-e1 ... --batch 8`.

#### The E2 simple version on these models

The [E2 simple version](#e2-simple-version-useful-for-longer-context) drops a token by its final score, so it does not depend on how many planes are
unread. Its share of skipped rows is the same with and without E1. PPL without skipping → with it, τ = 8:

| Model | Context | KV4 | E1, hand-set | E1, auto-tuned | Rows skipped on E1, auto-tuned |
|---|---|---|---|---|---|
| LLaMA3-8B | 2K | 6.25 → 6.26 | 6.24 → 6.25 | 6.20 → 6.21 | 80.7 % |
| LLaMA3-8B | 8K | 5.67 → 5.69 | 5.65 → 5.68 | 5.61 → 5.63 | 91.8 % |
| Llama-3.1-8B | 2K | 6.33 → 6.34 | 6.34 → 6.35 | 6.30 → 6.30 | 80.2 % |
| Llama-3.1-8B | 8K | 5.70 → 5.72 | 5.71 → 5.73 | 5.67 → 5.69 | 90.9 % |
| Llama-3.1-8B | 32K | 5.69 → 5.80 | 5.67 → 5.75 | 5.64 → 5.74 | 95.7 % |
| Qwen3-8B | 2K | 9.76 → 9.68 | 9.80 → 9.72 | 9.79 → 9.73 | 75.7 % |
| Qwen3-8B | 8K | 8.56 → 8.46 | 8.61 → 8.51 | 8.60 → 8.50 | 88.0 % |
| Qwen3-8B | 32K | 8.11 → 8.01 | 8.14 → 8.04 | 8.13 → 8.03 | 94.7 % |
| Qwen3-4B | 2K | 13.82 → 13.61 | 13.84 → 13.67 | 13.79 → 13.60 | 77.2 % |
| Qwen3-4B | 8K | 11.91 → 11.62 | 11.89 → 11.61 | 11.77 → 11.51 | 88.9 % |
| Mistral-7B | 2K | 5.28 → 5.28 | 5.32 → 5.32 | 5.31 → 5.31 | 74.4 % |

- **It skips 74–96 % of the value rows on E1**, where the bound rule skips 7–49 %. With plain KV3 the bound rule also skips only 29–35 % at 2K
  tokens (KV4: 53–62 %), so the 3-bit keys cause the low share, not E1's plan.
- **At 2K tokens it costs at most 0.012 PPL**, at 8K up to 0.024 on the two Llama models. On the two Qwen models PPL gets lower, in most rows even
  lower than with FP16. So skipping changes the model itself there, and the gain is not a smaller quantization error.
- **At 32K, τ = 8 is too low for Llama-3.1-8B**: PPL rises by 0.09 (hand-set plan), and 7 % of the attention is dropped on average. With τ = 11 PPL is
  5.67, as without skipping, and 84.5 % of the rows are still skipped. Qwen3-8B gives 8.04 with τ = 8 and 8.13 with τ = 11 (80.8 % skipped).

Simulator with these shares, 8 requests together with E4. "All four" uses the auto-tuned plan with a 3-plane prefill (`b4 s1x8 r16x6 o3 p3`):

| Model | Input | Decode speed, E1 + E2 | E2 + E3 + E4 | All four | Whole run, E2 + E3 + E4 | All four | Total energy, E2 + E3 + E4 | All four |
|---|---|---|---|---|---|---|---|---|
| LLaMA3-8B | 2K | 1.05× | 4.81× | 4.73× | 2.97× | 2.96× | −78 % | −78 % |
| LLaMA3-8B | 8K | 1.22× | 4.93× | 5.03× | 1.86× | 1.92× | −68 % | −69 % |
| Llama-3.1-8B | 2K | 1.05× | 4.80× | 4.73× | 2.97× | 2.96× | −78 % | −78 % |
| Llama-3.1-8B | 8K | 1.22× | 4.89× | 5.00× | 1.85× | 1.91× | −68 % | −69 % |
| Llama-3.1-8B | 32K | 1.84× | 5.29× | 5.86× | 1.30× | 1.43× | −55 % | −59 % |
| Qwen3-8B | 2K | 1.05× | 4.70× | 4.64× | 2.94× | 2.94× | −77 % | −78 % |
| Qwen3-8B | 8K | 1.24× | 4.72× | 4.88× | 1.85× | 1.91× | −68 % | −69 % |
| Qwen3-8B | 32K | 1.92× | 5.16× | 5.79× | 1.30× | 1.44× | −55 % | −59 % |
| Qwen3-4B | 2K | 1.10× | 4.52× | 4.42× | 2.91× | 2.90× | −76 % | −77 % |
| Qwen3-4B | 8K | 1.44× | 4.64× | 4.87× | 1.88× | 1.99× | −66 % | −69 % |
| Mistral-7B | 2K | 1.05× | 4.71× | 4.66× | 2.94× | 2.94× | −78 % | −78 % |

**With the simple version E1 no longer slows down the combination.** At 8K and 32K all four are ahead of E2 + E3 + E4: 2 to 12 % in decode, and also on the
whole run and on energy. At 2K they are 1–2 % behind in decode. At 32K with τ = 11 (hand-set plan) all four decode at 4.78× on Llama-3.1-8B and
4.48× on Qwen3-8B, with 59 % less energy. The hand-set plan gives the same speeds within 0.03×. The PPL runs give the first and newest tokens their extra planes in prompt
queries too, the simulated prefill does not.

Data: `hpc21_e2_simple_prajna.log`, `combinations_e2_simple_more_models.json` in `results/extensions/` (also with 16 requests); configs `software/configs/e2_final_*.yaml`;
`sim_combinations.py --e2-rule final`.

## Design choices (not claimed as novel)

E3 and E4 follow known techniques (LUT Tensor Core and T-MAC for E3; MxGLUT's per-kernel
dataflow switch for E4). They are reported because they set the cost of the datapath
that E1 and E2 run on.

### E2 simple version (useful for longer context)

A second version of E2, not a fifth extension: it replaces E2's rule, so only one of the two is used.
The hardware reads every key plane anyway, so the skip decision can wait for the final scores: a token
is dropped when its **final score is more than τ below the best score**. No bound, no partial scores.
It drops every token that E2 drops, and more, with the same guarantee per token (softmax weight below
e^−τ of the top one).

Full WikiText-2 test set, 2K-token windows, τ = 8, each cell without skipping → E2 → E2 simple version:

| Model | Setting | PPL | Value rows skipped, E2 → simple | Attention dropped per query (mean), E2 → simple |
|---|---|---|---|---|
| OPT-1.3B | KV4 | 14.73 → 14.71 → 14.70 | 54.1 % → 64.6 % | 0.4 % → 0.9 % |
| OPT-1.3B | KV3 + E1 | 14.98 → 14.98 → 14.94 | 37.8 % → 64.4 % | 0.1 % → 0.9 % |
| OPT-6.7B | KV4 | 10.92 → 10.91 → 10.89 | 54.0 % → 65.2 % | 0.3 % → 0.9 % |
| OPT-6.7B | KV3 + E1 | 11.04 → 11.03 → 11.01 | 33.3 % → 65.0 % | 0.1 % → 0.9 % |
| LLaMA2-7B | KV4 | 5.628 → 5.632 → 5.638 | 57.3 % → 77.3 % | 0.4 % → 1.4 % |
| LLaMA2-7B | KV3 + E1 | 5.681 → 5.682 → 5.685 | 37.6 % → 78.1 % | 0.1 % → 1.5 % |

Perplexity changes by at most 0.04. For a single query the simple version dropped up to 15 % of the attention, E2 up to 13 %.

Simulator, OPT-6.7B, one request, relative to KV4, at 1K / 8K / 32K input tokens, with the skip shares of OPT-6.7B above applied to every context length:

| | Decode speed | Total energy | Total energy, assumed energies | Added core area |
|---|---|---|---|---|
| E2 | 1.02× / 1.11× / 1.26× | −1 % / −4 % / −4 % | −1 % / −6 % / −9 % | 6.5 % |
| E2 simple version | 1.03× / 1.14× / 1.33× | −2 % / −5 % / −5 % | −2 % / −8 % / −12 % | 0.2 % |
| E1 + E2 | 1.01× / 1.13× / 1.33× | −2 % / −7 % / −13 % | −1 % / −8 % / −17 % | 7.9 % |
| E1 + E2 simple version | 1.03× / 1.19× / 1.51× | −2 % / −9 % / −14 % | −2 % / −12 % / −22 % | 1.6 % |

With 16 requests, all four extensions together go from 3.72× to 4.51× decode speed at 8K and from 2.33× to 2.97× at 32K.
On five newer models at up to 32K tokens it skips 74–96 % of the rows: [results](#the-e2-simple-version-on-these-models).

The gain is small at 8K and grows with context. E2 stays the default: its bound from the lookup table
is the contribution, while comparing final scores is a plain threshold. The bound is also known before
all key planes are read, which the simple version cannot use.

Code: option `e3_rule: final`; `software/configs/hpc18_{opt13,opt67,llama}_e2.yaml` (log
`results/extensions/hpc18_e1e2e3_prajna.log`), `hardware/rtl/e12/e2_final.v`, `hardware/scripts/sim_e2_rules.py`.

### E3: Integer table entries

The LGU turns its scaled activations into 24-bit integers on a per-row grid, so every
RAC becomes a plain integer adder (32-bit accumulator) and each output needs one
integer-to-FP32 conversion. Integer sums do not depend on order, so WS and OS-V give
identical bits. RTL is bit-exact against the golden model (122 of 122 checks).

![E3 integer LUT vs FP16 LUT](results/extensions/figures/fig_e3_integer_lut.png)

*Design Compiler and PrimeTime (ASAP7, same flow as the reproduction) and simulator. On real OPT-1.3B
tensors the 24-bit datapath's error is 0.56–1.17× that of the FP16-LUT datapath.
On the five newer models above it is 0.57–0.70× for Q·Kᵀ and A·W and 1.00–1.40× for P·V, there about 100×
or more below the KV4 quantization error.
16-bit entries are not enough (P·V error as large as the KV4 quantization error).*

Whole-model perplexity with the tables' own arithmetic (WikiText-2, 2K-token windows, BCQ keys). In the W4 rows all weight layers run on the
tables too, otherwise Q·Kᵀ and P·V:

| Model | Setting | FP16 tables (the paper's) | 24-bit integers (E3) |
|---|---|---:|---:|
| OPT-1.3B | KV4 | 14.725 | 14.727 |
| OPT-1.3B | KV3 + E1 + E2 | 14.975 | 14.977 |
| OPT-1.3B | W4 + KV4 | 15.121 | 15.117 |
| OPT-1.3B | W4 + KV3 + E1 + E2 | 15.366 | 15.358 |
| OPT-6.7B | KV4 | 10.919 | 10.917 |
| OPT-6.7B | KV3 + E1 + E2 | 11.035 | 11.036 |
| OPT-6.7B | W4 + KV4 | 11.119 | 11.120 |
| LLaMA2-7B | KV4 | 5.631 | 5.629 |
| LLaMA2-7B | KV3 + E1 + E2 | 5.682 | 5.682 |
| LLaMA2-7B | W4 + KV4 | 5.743 | 5.743 |

The difference is at most 0.06 %. No accumulator overflowed, but the largest sum needed 31 of the 32 bits.
Sums of P·V can grow with the context, so 32 bits are only shown to be enough at 2K tokens.

We also compared other number formats for the table entries (block floating point, mini-floats,
power-of-two values, other rules for the grid). None was clearly better, so E3 keeps 24-bit integers:
[LUT entry formats](results/extensions/E3_lut_formats.md).

Code: `software/omnilut/lut/fixed.py`, `hardware/rtl/fix/`, RTL parameter `INT_LUT`;
`hardware/scripts/*e4*`, `software/scripts/e4_accuracy.py`. Perplexity: option `e4_lut`,
`software/omnilut/lut/batched.py`, `software/configs/e4_ppl_opt1.3b.yaml` and `hpc18_*_e3.yaml`, `hpc18_*_w4.yaml`.

### E4: Batched decode in weight-stationary mode

The paper decodes in OS-V mode, which re-reads every weight for each request, so
batching gains nothing. Letting each kernel pick WS or OS-V means batched decode
linears run in the existing WS mode and read each weight once per step. Both modes are
in the RTL. The speedups use overlapped WS folds, the RTL option `WS_OVERLAP`; the array
cycles are verified against the RTL ([latency validation](results/extensions/latency/latency_check_extensions.md)).
Running several heads in parallel in P·V adds 1.03–1.23× on top
at batch ≥ 4.

![E4 batched decode](results/extensions/figures/fig_e4_batched_decode.png)

*Decode tokens/s relative to the paper's dataflow at batch 1. Hatched bars: the KV
cache no longer fits in DRAM at that batch and context. At 8K context and batch 16: 2.6× the
throughput and 2.4× less energy per token.*

Code: `hardware/scripts/e2_m5_batch_dataflow.py`, `plot_e2_m5.py`,
`hardware/scripts/e2_head_parallel.py`; simulator options `workload.batch`,
`*_dataflow: auto`, `per_row_heads` (working names "M5" and "E2").

## Improvements to the base design

These are not extensions like E1 to E4. They change details of the paper's own design. None is in the default, and no other result of this
repository uses them unless it says so. They were tested one at a time, so their gains must not be added up.

| Improvement | What it gives | Limits | How to use it |
|---|---|---|---|
| [Zero point added at the end](#zero-point-added-at-the-end) | core area −9.8 %, total energy −3.0 % at 8K context, same run time | not built together with E1, E2 or E3; perplexity not measured | Verilog option `ZP_END` |
| [Key zero point left out](#key-zero-point-left-out) | in Q·Kᵀ the keys' zero points need not be added | exact, but no energy saving was measured | `k_drop_zp`; in Verilog `zp_on = 0` with `ZP_END` |
| [Register before the FP32 adder](#register-before-the-fp32-adder) | total energy −9 %, one lookup and add −31 % | helps the baselines too, so the saving against FPE falls from 44 % to 41 %; about +3 % core area | a Synopsys check, not an option in the Verilog |
| [Wider key range](#wider-key-range) | PPL 15.27 → 15.06 at KV3, 14.73 → 14.69 at KV4 | tested on OPT-1.3B only | `e6_fixed` |
| [Uniform start of the BCQ fit](#uniform-start-of-the-bcq-fit) | better PPL than the paper's start on 7 of 9 models | worse on both Qwen3 models; at KV3 plain uniform scales are still better on 7 of 9 | `bcq_init: uniform` |

### Zero point added at the end

It is not built together with E1, E2 or E3, so its savings must not be added to theirs. Option `ZP_END`, off by default.

**Problem.** The paper adds the zero point's part z to every entry of the first bit-plane's table, and reads half of the entries by flipping the
sign. A flip would also flip z, so our default stores all 16 entries on that plane, and 8 on the others ([assumption](ASSUMPTIONS.md#where-the-paper-is-unclear-or-contradicts-itself)).

**Idea.** z does not depend on the output. Its sum is one number per token and set of scales, so it can be added once at the end, and every table
needs only 8 entries.

* **Prefill:** the partial sums of the last pass start at this number instead of at 0.
* **Decode:** the accumulator's adders, idle in this mode, add it while the results are read out.
* **Q·Kᵀ:** it can be left out, because it shifts all scores of a query equally and softmax ignores that.

| OPT-6.7B, 8,192 input and 512 output tokens | 16 entries on the first plane (default) | Zero point at the end | Change |
|---|---:|---:|---:|
| Core area | 0.805 mm² | 0.725 mm² | **−9.8 %** |
| Total energy | 182.3 J | 176.8 J | **−3.0 %** |
| Energy, prefill / decode | 88.3 / 94.0 J | 84.1 / 92.7 J | −4.8 % / −1.3 % |
| Run time | | | unchanged (below 0.1 %) |

Areas and energies per operation are from Synopsys, glitches included; the run is simulated. Without glitches the total saves 1.8 %. The Verilog matches
its golden model bit for bit. The results differ from the default only in rounding; perplexity was not measured.

**Why it is not the default.** The paper puts z into the table, and all E1 to E4 results are built on that design.

Details, tests and limits: [hardware/syn/zp_end.md](hardware/syn/zp_end.md).

### Key zero point left out

In Q·Kᵀ the term q·z is the same for every token, so softmax cancels it and the LGU need not add it. The attention output is exact without it, also with E1
(tested in software, `k_drop_zp`). In the Verilog this is `zp_on = 0` together with `ZP_END`. We did not measure an energy saving for it, and the numbers
above count none.

### Register before the FP32 adder

The table read and the FP32 adder work in the same cycle, so the adder sees many glitches. A register between them cuts one lookup and add from
0.81 to 0.56 pJ and the total energy of the 8K run from 182 to 165 J (Synopsys energies, simulated run). The results are the same, one cycle later.
It helps the baselines as well: with it in all designs the saving is 41 % against FPE (44 % without) and 33 % against FIGLUT (32 %). The paper does
not say whether its PEs have this register, so we leave it out. Table: [hardware/syn/README.md](hardware/syn/README.md#check-a-register-before-the-fp32-adder).

### Wider key range

Multiplying every offline BCQ key scale by one fixed factor, picked on the validation split, improves the test PPL: KV3 × 1.15 gives
**15.06** (WikiText-2) / **16.88** (C4) vs 15.27 / 17.06; KV4 × 1.05 gives 14.69 / 16.59 vs 14.73 / 16.65. It folds into the stored scales, so it needs
no hardware and no run time. Tested on OPT-1.3B only; another model needs its own factor from validation. Options `e6_fixed` with `e6_tokens: 0`;
configs `software/configs/e6v_*_opt1.3b.yaml`.

### Uniform start of the BCQ fit

The paper's fit of the key scales starts from a greedy guess. Starting it from the uniform scales gives a better PPL on 7 of 9 models, for example
11.72 → 10.56 on OPT-13B at KV3. It needs no hardware. It does not make BCQ better than plain uniform scales in general. All numbers are in the
[next section](#bcq-keys-the-starting-point-of-the-fit).

## BCQ keys: the starting point of the fit

Not an extension, but a check of the paper's key quantizer. BCQ fits the scales of each key channel with Algorithm 1, which starts from a greedy guess.
On most larger models our BCQ keys give a worse PPL than plain uniform scales (BC-UQ). We tested whether the start is the reason, by starting the same fit
from the uniform scales. WikiText-2 PPL, 2K tokens, AS-Bit 25 %, BC-UQ values, FP16 or BF16 weights:

| Model | FP16 | KV4: BC-UQ | BCQ (paper) | BCQ, uniform start | KV3: BC-UQ | BCQ (paper) | BCQ, uniform start |
|---|---|---|---|---|---|---|---|
| OPT-1.3B | 14.62 | 14.75 | 14.73 | 14.72 | 15.24 | 15.27 | 15.20 |
| OPT-6.7B | 10.86 | 10.90 | 10.92 | 10.91 | 11.04 | 11.31 | 11.08 |
| OPT-13B | 10.13 | 10.16 | 10.37 | 10.15 | 10.29 | 11.72 | 10.56 |
| LLaMA2-7B | 5.47 | 5.50 | 5.63 | 5.50 | 5.65 | 5.87 | 5.69 |
| LLaMA3-8B | 6.14 | 6.25 | 6.86 | 6.26 | 6.68 | 7.83 | 6.96 |
| Llama-3.1-8B | 6.24 | 6.33 | 6.90 | 6.38 | 6.71 | 7.90 | 7.15 |
| Mistral-7B | 5.25 | 5.28 | 5.38 | 5.28 | 5.40 | 5.55 | 5.43 |
| Qwen3-8B | 9.73 | 9.76 | 9.68 | 9.76 | 9.95 | 9.84 | 9.95 |
| Qwen3-4B | 13.66 | 13.79 | 13.61 | 13.90 | 14.03 | 13.69 | 13.89 |

- **The uniform start is better than the greedy start on 7 of 9 models**, at both bit widths (on OPT-1.3B by less than 0.01 at KV4). The two Qwen3 models prefer the greedy start.
- **It does not make BCQ better than uniform scales.** At KV4 the two are about equal (within 0.03 on seven models; worse by 0.05 on Llama-3.1-8B
  and 0.11 on Qwen3-4B). At KV3 BCQ still loses on 7 of 9 models, by 0.01 to 0.44.
- **A smaller key error does not mean a better PPL.** At 3 bits the squared error of BCQ keys is about half that of uniform keys on every model,
  yet PPL is mostly worse. BCQ cuts off 4–5 % of the keys at the ends of its range, uniform scales 0.05 %. That may be the reason; it is not proven.
- Taking the better start per channel, or encoding to the nearest level instead of greedily, is not better overall.

The default stays the paper's greedy start. Options `bcq_init: greedy | uniform | best | best_bea`; configs `software/configs/bcq_start_*.yaml`;
`software/scripts/key_start_stats.py`; log `results/extensions/hpc22_bcq_start_prajna.log`.

## Tried, didn't work

| Idea | Result | Why it was dropped |
|---|---|---|
| Early exit on key planes | only 3–8 % of tokens decided by plane 2; key reads −10–15 % | kept only the value-side form (E2) |
| Attention-weighted key fit | KV4 15.13 vs 14.73 | worse than the plain fit |
| Per-head value clipping | best KV3 15.28 vs 15.27 | no gain |
| FP16 outlier slots per token | 1 slot KV3 15.12–15.17; 2 slots 15.03 at ~3.8 bits | worse than E1 at fewer bits |
| Mantissa-limited scales (shift-add LGU multipliers) | K/V free, with W4 weights +0.07 PPL; core −0.7 % area, ~−0.1 % energy | saving smaller than the accuracy cost |
| Prompt-adapted key scales | best adaptive KV3 15.24 vs a fixed ×1.15 scale 15.06 | a fixed scale does better (kept as the calibration tweak above) |
| Head-parallel P·V alone, batch 1 | decode 1.03–1.15× faster, energy unchanged | batch 1 decode is weight-bound; kept only inside E4 |
| Attention inside the DRAM banks (processing in memory) | up to 2× decode speed at batch 1, 1.6–4.4× at batch 16 | an ordinary 4-bit multiplier unit in the bank gains as much with 14× less area ([study](results/extensions/pim/PIM_baselines.md)) |

Their code stays on this branch behind off-by-default options (`k_fit_weight`,
`k_fit_mix`, `v_clip`, `e9_*`, `*_scale_mant`, `e6_*`) so the results can be checked.

## Names used in the code

The code and logs keep the working names from the study:

| Here | In code, configs and logs |
|---|---|
| E1 elastic bit-planes | `e1*`, `elastic.py` (static baselines `s3_*`) |
| E1 auto-tuned policy | `s4`, `s4_search.py` |
| E2 value-row skipping | `e3_*`, `early_exit.py`, `e3_*` logs |
| E2 simple version | `e3_rule: final`, `e2_final`, simulator `e2_rule: final` |
| E3 integer LUT | `e4`, `INT_LUT` |
| E4 batched decode | `M5` / `e2_m5` (head-parallel P·V: `E2`, `per_row_heads`) |
| wider key range | `e6_fixed` (prompt-adapted scales: `e6_*`) |
| failed ideas | `E7` (weighted fit, value clip, zero-point drop), `E9` (outlier slots), `E10` (mantissa-limited scales) |

Every figure is drawn by `python results/extensions/make_ext_figures.py` (the attention
figure by `software/scripts/attention_by_position.py`); the result
rows and logs behind each number are listed in
[results/extensions/README.md](results/extensions/README.md).

Run checks: `python -m pytest` (all extension tests included), and for the E3 (integer LUT) and
mantissa-scale RTL `python hardware/scripts/run_e4_rtl_tests.py` and
`python hardware/scripts/run_e10_rtl_tests.py`.
