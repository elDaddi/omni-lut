# Omni-LUT: an open reimplementation

An independent, from-scratch reimplementation of

> **Omni-LUT: Energy-Efficient LUT-Based Accelerator with Hardware-Aware KV Cache Quantization** (ISCA 2026)

The paper has no public code. Everything in this repository is rebuilt from the
paper's text and checked against the numbers the paper reports. The work is split into
two tracks:

| Track | What | Folder | Details |
|---|---|---|---|
| **A** Software | KV-cache and W4 weight quantizers (BC-UQ, BCQ, AS-Bit), perplexity and zero-shot evaluation, bit-exact golden model of the LUT datapath | `software/` | [software/README.md](software/README.md) |
| **B** Hardware | Verilog RTL (LGU, PE/RAC, 32×4 array, BQU, KV-cache path), synthesis in 7 nm (ASAP7), cycle and energy simulator with its energy tables | `hardware/` | [hardware/README.md](hardware/README.md) |

**Results at a glance**

* **OPT-1.3B perplexity** (paper Tables II and III): every row is within 0.05 of the paper,
  except KV3 with BC-UQ keys, which is 0.20 better.
* **LLaMA2-7B perplexity**: every row is at or below the paper's value, with 4-bit weights too
  (5.74 with BCQ keys and 5.62 with BC-UQ keys; paper 5.83 and 5.63).
* **Zero-shot accuracy** (three-task average): within 0.2 points on OPT-6.7B and within
  0.45 points on LLaMA2-7B.
* **Simulator**: same peak throughput as the paper. The latency of Omni-LUT KV4 relative
  to the FPE baseline (a 64×64 FP16 array) is within 0.02 of Fig. 14. OPT-6.7B with 8192
  input and 512 output tokens takes 78.1 s, against about 84 s in the paper
  ([all values, with their place in the paper](hardware/README.md#results)).
* **RTL**: 64 of 64 checks are bit-exact against the golden model.

**Extensions** (this branch): two of our own ideas improve on the paper: elastic
bit-planes with an auto-tuned policy (E1) and value-row skipping (E2). Two design choices halve
the core area (E3, integer LUT) and speed up decode for several requests at once (E4, batched
decode). See [Extensions](#extensions-this-branch).

![OPT-1.3B perplexity vs paper](results/figures/fig1_ppl_opt1.3b.png)

## Repository layout

```
software/            Track A (Python)
  omnilut/             the package: KV hook, quantizers, calibration, evaluation, golden model
  configs/             experiment configs (perplexity, zero-shot, ablations)
  scripts/             entry points: ppl.py, zeroshot.py, diag_keys.py, fig_qkv.py
  tests/
hardware/            Track B
  rtl/                 Verilog, with testbenches
  syn/                 synthesis flow and results
  sim/                 cycle and energy simulator (Python)
  configs/             simulator configs and energy tables
  scripts/             RTL tests, test-vector export, synthesis, simulator runs
  tests/
results/             raw logs of the large-model runs, figures/, make_figures.py
  extensions/          logs and result rows of the extension studies (this branch only)
```

Every command runs from the repository root. Each track folder has a README with its
usage and full results; `software/omnilut/quant/`, `software/omnilut/lut/`,
`hardware/rtl/`, `hardware/syn/` and `hardware/sim/` have READMEs of their own.

### Branches

* `main`: the complete reproduction (both tracks). Start here.
* `extensions` (this branch): `main` plus the extension studies below. Every extension is an
  option that is off by default, so the default path gives the same results as `main`.
* `track-a`, `track-b`: snapshots of 14 December 2026 with only the software track or only
  the hardware track. `main` is newer; use it for current code and numbers.

## What Omni-LUT is

Omni-LUT runs both kinds of LLM matrix products on one LUT-based array:
activation × weight (AW-GEMM) and activation × activation in attention
(AA-GEMM: Q·Kᵀ and P·V). It has two halves.

**KV cache quantization in binary-coding form.** Every quantized number is
`zp + Σ sᵢ·αᵢ` with signs `sᵢ = ±1`, so it can be consumed by a lookup table.

* Values: **BC-UQ**, uniform quantization written as bit-planes with
  power-of-two scales, computed online per token.
* Keys: per channel, with parameters fitted offline. Either **BCQ** (free
  scales, the paper's Algorithm 1) or **BC-UQ**.
* **AS-Bit**: the key channels with the largest query-weighted error
  reduction get one extra bit.

**A LUT-based accelerator.** A 32×4 array of PEs, each with 32 RAC
(read-accumulate) units. The **LGU** (LUT Generation Unit) scales 4 activations
by their α *before* building the table, so each row can have its own scale. The
table is an 8-entry half-LUT that also covers the other 8 entries by flipping the
sign. The **BQU** (Binary-coding Quantization Unit) encodes new K/V tokens into bit-planes
online. The array uses a weight-stationary (WS) dataflow in prefill and OS-V
(outputs stay in the array, weights come from FIFOs) in decode.

## Installation

Python 3.11 on Linux or Windows.

```
conda create -n omnilut python=3.11 -y
conda activate omnilut
# For an NVIDIA GPU, install the CUDA build of PyTorch first (the default wheel is CPU-only)
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m pytest -q                # all unit tests; no model download needed
```

`requirements.txt` lists torch, transformers, datasets, accelerate, pyyaml, pytest and
`lm_eval==0.4.13` (zero-shot only). The simulator needs only `pyyaml`; the figure
scripts also need `matplotlib`. Models and WikiText-2 are downloaded from the
Hugging Face Hub on first use (LLaMA2 requires accepting Meta's license there).

Scripts run in FP32 on CPU and in FP16 on CUDA. An 8 GB GPU fits OPT-125m and
OPT-1.3B; OPT-6.7B and LLaMA2-7B need at least 16 GB.

Hardware tools, needed only for Track B:

* RTL simulation: **Icarus Verilog** 12. See [hardware/rtl/README.md](hardware/rtl/README.md).
* Latency validation: **Verilator** 5 on Linux or WSL.
* Synthesis: Design Compiler, VCS and PrimeTime, or the open-source **Yosys**, **OpenSTA** and **7z**, on Linux or WSL. See [hardware/syn/README.md](hardware/syn/README.md).

## Quick start

```
python -m pytest -q                                                        # unit tests, both tracks
python software/scripts/ppl.py --model facebook/opt-125m --max-chunks 4      # perplexity, quick check
python software/scripts/ppl.py --config software/configs/a3_omni_opt1.3b.yaml  # paper Table II rows
python hardware/scripts/run_rtl_tests.py                                   # RTL vs golden model
python hardware/scripts/sim_compare.py --all                               # simulator vs FPE and FIGLUT
python results/make_figures.py                                             # all figures -> results/figures/
```

See [software/README.md](software/README.md), [hardware/README.md](hardware/README.md)
and [results/README.md](results/README.md) for every command and result table.

## Differences from the paper

Where the paper is silent we made a choice and documented it in the relevant README.
The choices that affect reported numbers:

* **BCQ key calibration**: first token of each window always kept; offset fixed at the
  BC-UQ midpoint (see [software/README.md](software/README.md)).
* **W4 weights**: one (zp, α) set per input channel, shared by all outputs, as in the paper:
  one LGU then serves the whole array in decode (Sec. IV-D). The paper does not say how the
  scales are fitted. We fit them with error compensation on calibration text
  (`w_fit: comp`), the idea of ShiftAddLLM, which the paper cites for this scale layout. On
  LLaMA2-7B the scales are then tuned on training text so that the model's output stays close to
  the FP16 model (`w_tune`; setting chosen on validation text). The
  accuracy rows, the simulator and the RTL use this layout for all models.
* **Value groups**: one scale per token per head vector, as in the BQU (`v_group_size`
  64 on OPT-1.3B, 128 on OPT-6.7B and LLaMA2-7B).
* **LLaMA keys** are quantized after RoPE (`key_rope: post`), as the LUT Q·Kᵀ reads them. Quantizing
  them before RoPE changes perplexity by at most 0.07.
* **Hardware**: FP16 LUT entries with an FP32 accumulator; the zero-point term is folded
  into a full 16-entry LUT on the first bit-plane.

## Status

| Component | Status |
|---|---|
| KV hook, uniform baseline | done |
| BC-UQ values (bit-exact with uniform) | done |
| Calibrated BC-UQ / BCQ keys, AS-Bit | done; matches Table II and Fig. 4 trend |
| W4 weights, zero-shot evaluation | done; matches Tables II and III on OPT-1.3B, OPT-6.7B, LLaMA2-7B |
| Bit-exact golden model (LGU, PE/RAC, BQU) and test vectors | done |
| Simulator: workload, dataflows, energy, FPE and FIGLUT baselines | done; calibrated to Fig. 10 |
| RTL: FP units, LGU, PE/RAC, 32×4 array, BQU, KV-cache path | done; bit-exact |
| Synthesis (Design Compiler, ASAP7, 500 MHz) | done; 0.80 mm² (paper 0.53), every block meets 500 MHz ([results_dc.md](hardware/syn/results_dc.md)) |
| Power from simulated switching activity (VCS, PrimeTime PX) | done; 1.90 W for the core with every block busy |
| Open-source synthesis (Yosys + ASAP7) | done, kept as a cross-check; 0.96 mm² |

Known limitations: the core is 1.5× the paper's area, in an open 7 nm library instead of the
paper's TSMC 7 nm; there is no place and route, so wires and the clock tree are missing from
area and power; SRAM and DRAM energies are assumed values.

## Extensions (this branch)

Beyond reproducing the paper, we tried about a dozen ideas on top of it. **Two are our
contributions (E1 and E2). Two more are design choices that make the hardware cheaper or
faster (E3 and E4). One is a free calibration tweak.** The rest did not pay off and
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

The simulator prices energy with one of two tables, and the text says which one is used:
**assumed** energies per operation from the literature, or **synthesis** energies from our own
ASAP7 results. Speed does not depend on the table.

What is in the Verilog, all checked bit for bit: E1 and E2 (`hardware/rtl/e12/`), the skip unit of E2's
simple version, E3 (integer LUT) and the overlapped folds that E4 needs. The simulator counts the
cycles, area and energy of the E1 and E2 logic.

### Results at a glance

| | Extension | Headline result vs the paper's baseline |
|---|---|---|
| **E1** | Elastic bit-planes, auto-tuned policy | At **3.16 bits** per element: PPL **14.98** (OPT-1.3B), **11.04** (OPT-6.7B) and **5.68** (LLaMA2-7B), closing **55 % / 69 % / 78 %** of the KV3→KV4 gap for +0.04 bits over KV3. Beats every static allocation (per channel, per layer, per head) at the same bits by 0.12–0.27 PPL. The auto-tuned policy improves on the hand-set one: **14.91 vs 14.98** at 3.15 bits, **14.87 vs 14.92** at 3.20 bits, with less decode energy. Tuned on LLaMA2-7B it reaches **5.62** at 3.15 bits, level with KV4 (5.63) at 4.125 bits. |
| **E2** | Value-row skipping | **34–54 % of P·V value rows never read** on OPT-1.3B, with no PPL loss (KV4 14.71 vs 14.73; KV3 15.27 vs 15.27). With KV4 the share is **54 %** on OPT-6.7B (10.91 vs 10.92) and **57 %** on LLaMA2-7B (5.63 vs 5.63). No extra loss on top of E1. |
| E1 + E2 | Together (simulator, RTL costs included) | KV3 + E1 + E2 on OPT-6.7B as the RTL builds it (every key plane read, added logic and its leakage): total energy **0.97× / 0.92× / 0.84×** of KV4 at 2K / 8K / 32K context with assumed energies, 0.97× / 0.93× / 0.87× with synthesis energies, at PPL 11.03 (KV4 10.92). Decode reads 0.64× the KV-cache bytes of KV4. The logic adds 10.6 % to the core area. Zero-shot accuracy, three-task average: 69.24 % (KV4 69.31 %, KV3 68.19 %). |
| E2 simple version | Final-score skipping (design choice, useful for longer context) | Replaces E2's rule: compares final scores instead of using the bound. With E1, decode speed over KV4 goes from 1.14× to 1.19× at 8K and from 1.35× to 1.51× at 32K, and the E1 + E2 logic shrinks from 10.6 % to 4.3 % of the core. Not novel and not the default ([details](#e2-simple-version-useful-for-longer-context)). |
| E3 | Integer LUT datapath (design choice) | 32×4 core area **0.805 → 0.431 mm² (−46 %)**, core power **1.90 → 0.74 W (−61 %)**, glitches included (−29 % without them); total energy −32 % with synthesis energies, −4 % with assumed ones (8K context, batch 1). Error no larger than the paper's FP16-LUT datapath. |
| E4 | Batched decode in WS mode (design choice) | Decode throughput **2.3× / 6.3× / 8.9×** at batch 4 / 16 / 64 and **3.3× / 8.1× / 12.7× less energy per token** (OPT-6.7B, 1K context, assumed energies). Hardware: the WS mode with overlapped folds (RTL option `WS_OVERLAP`, about 1 % core area, estimated). |
| — | Wider key range (calibration tweak) | Every offline key scale × 1.15 at KV3: PPL **15.27 → 15.06** (C4 17.06 → 16.88); × 1.05 at KV4: 14.73 → 14.69. Free: folds into the stored scales. |

### Combining the extensions

OPT-6.7B, W4 weights, 512 output tokens. Every value is relative to the paper's design with KV4 at
batch 1. Rows with E4 serve 16 requests together and are counted per request.

| Extensions | Decode speed at 1K / 8K / 32K input | Total energy at 1K / 8K / 32K, synthesis energies | Total energy, assumed energies |
|---|---|---|---|
| E1 | 1.01× / 1.07× / 1.18× | −1 % / −5 % / −11 % | −1 % / −6 % / −12 % |
| E2 | 1.02× / 1.11× / 1.26× | −1 % / −4 % / −4 % | −1 % / −6 % / −9 % |
| E3 | 1.00× / 1.00× / 1.00× | −11 % / −32 % / −48 % | −1 % / −4 % / −8 % |
| E4 | 6.28× / 2.62× / 1.48× | −74 % / −34 % / −9 % | −86 % / −58 % / −24 % |
| E1 + E2 | 1.01× / 1.13× / 1.33× | −2 % / −7 % / −13 % | −1 % / −8 % / −16 % |
| E1 + E2 + E3 | 1.01× / 1.13× / 1.33× | −12 % / −38 % / −56 % | −1 % / −11 % / −23 % |
| E1 + E2 + E4 | 6.81× / 3.72× / 2.33× | −76 % / −41 % / −22 % | −87 % / −66 % / −41 % |
| E1 + E2 + E3 + E4 | 6.81× / 3.72× / 2.33× | −86 % / −72 % / −65 % | −88 % / −69 % / −47 % |

* **E1 and E2** read less of the KV cache, so they help more as the context grows. At short
  contexts decode time is mostly reading the weights, which they do not change.
* **E1's speed is about that of plain KV3.** What E1 adds is accuracy: on OPT-6.7B, PPL
  11.04 instead of 11.30.
* **E3** never changes the speed. It saves energy and area. Its energy saving depends most on the energy
  table: with synthesis energies the logic is 46 % of the total at 8K (FP32 adders with their glitches),
  with assumed energies 6 %.
* **E4** gives the largest gain, and only when several requests run together. At 8K context the
  KV cache of 16 KV4 requests takes 19.4 GB, more than a 16 GB memory holds. With 8 requests E4 gives
  2.22× and all four together 2.97× the decode speed.
* These are simulator estimates. The share of rows that E2 skips was measured on OPT-6.7B with 2K tokens
  and applied at every context length: 33.3 % for the rows with E1 and E2 together, 54.0 % for the rows
  with E2 but without E1. E1 and E2 include the costs of their RTL: every key plane is read, and the added
  logic (10.6 % of the core area for both) uses energy and leaks.

All 15 combinations, with whole-run speed: [results/extensions/README.md](results/extensions/README.md#all-combinations).
Code: `hardware/scripts/sim_combinations.py`.

### Contributions

#### E1: Elastic bit-planes

Omni-LUT gives every cached token the same number of bit-planes. E1 gives each
token a plane count by its position: the attention-sink token gets 8 planes (on the
LUT path, with no FP16 side copy), the newest 16–512 tokens get one or two extra
planes, and old tokens can drop a plane. It costs nothing in the datapath because
the BQU's greedy encoder makes every prefix of a token's planes a valid
lower-precision code: lowering a token's precision means reading fewer planes, with
no re-encoding. Which tokens get how many planes (the policy) is picked by a search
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

##### Why position: where attention goes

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

##### Auto-tuned policy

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

#### E2: Bound-guided value-row skipping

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

#### E1 + E2 in the simulator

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

#### Five models with grouped K/V heads, up to 32K tokens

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
  the same, since its old tokens also have 3 planes. The E2 simple version below has no such limit, but it has
  not been measured on these models.

Simulator with the skip shares measured on the same model and length: W4 weights, 512 output tokens, 8 requests
together with E4, hand-set E1 plan. Speed relative to KV4 with one request, decode / whole run:

| Model | Input | E1 | E2 | E1 + E2 | E4 | E2 + E3 + E4 | All four |
|---|---|---|---|---|---|---|---|
| LLaMA3-8B | 2K | 1.01× / 1.01× | 1.04× / 1.03× | 1.01× / 1.01× | 3.64× / 2.56× | 4.21× / 2.79× | 3.74× / 2.62× |
| LLaMA3-8B | 8K | 1.04× / 1.04× | 1.17× / 1.09× | 1.07× / 1.05× | 2.39× / 1.53× | 3.64× / 1.76× | 2.83× / 1.66× |
| Llama-3.1-8B | 2K | 1.01× / 1.01× | 1.04× / 1.03× | 1.01× / 1.01× | 3.64× / 2.56× | 4.20× / 2.78× | 3.73× / 2.61× |
| Llama-3.1-8B | 8K | 1.04× / 1.04× | 1.16× / 1.09× | 1.06× / 1.05× | 2.39× / 1.53× | 3.60× / 1.75× | 2.79× / 1.65× |
| Llama-3.1-8B | 32K | 1.12× / 1.10× | 1.60× / 1.13× | 1.28× / 1.15× | 1.54× / 1.12× | 3.64× / 1.27× | 2.30× / 1.30× |
| Qwen3-8B | 2K | 1.01× / 1.01× | 1.04× / 1.03× | 1.01× / 1.01× | 3.52× / 2.52× | 4.05× / 2.73× | 3.67× / 2.59× |
| Qwen3-8B | 8K | 1.05× / 1.04× | 1.16× / 1.09× | 1.09× / 1.07× | 2.28× / 1.51× | 3.36× / 1.72× | 2.83× / 1.67× |
| Qwen3-8B | 32K | 1.12× / 1.11× | 1.59× / 1.13× | 1.37× / 1.18× | 1.48× / 1.11× | 3.31× / 1.26× | 2.48× / 1.33× |
| Qwen3-4B | 2K | 1.02× / 1.02× | 1.07× / 1.06× | 1.02× / 1.02× | 2.89× / 2.24× | 3.57× / 2.57× | 3.07× / 2.35× |
| Qwen3-4B | 8K | 1.07× / 1.07× | 1.28× / 1.15× | 1.15× / 1.11× | 1.79× / 1.38× | 2.93× / 1.69× | 2.33× / 1.61× |
| Mistral-7B | 2K | 1.01× / 1.01× | 1.03× / 1.03× | 1.02× / 1.02× | 3.64× / 2.56× | 4.12× / 2.75× | 3.87× / 2.67× |

Total energy per request, synthesis / assumed energies:

| Model | Input | E1 + E2 | E3 | E2 + E3 + E4 | All four |
|---|---|---|---|---|---|
| LLaMA3-8B | 2K | −1 % / 0 % | −17 % / −1 % | −80 % / −82 % | −80 % / −82 % |
| LLaMA3-8B | 8K | −3 % / −2 % | −36 % / −4 % | −73 % / −72 % | −73 % / −71 % |
| Llama-3.1-8B | 2K | −1 % / 0 % | −17 % / −1 % | −80 % / −82 % | −80 % / −82 % |
| Llama-3.1-8B | 8K | −3 % / −2 % | −36 % / −4 % | −73 % / −72 % | −73 % / −71 % |
| Llama-3.1-8B | 32K | −9 % / −8 % | −54 % / −12 % | −66 % / −50 % | −69 % / −51 % |
| Qwen3-8B | 2K | −1 % / 0 % | −17 % / −1 % | −80 % / −82 % | −80 % / −81 % |
| Qwen3-8B | 8K | −4 % / −2 % | −36 % / −4 % | −72 % / −71 % | −73 % / −71 % |
| Qwen3-8B | 32K | −10 % / −10 % | −54 % / −12 % | −66 % / −49 % | −69 % / −51 % |
| Qwen3-4B | 2K | −2 % / −1 % | −17 % / −1 % | −79 % / −80 % | −79 % / −79 % |
| Qwen3-4B | 8K | −6 % / −5 % | −37 % / −4 % | −70 % / −67 % | −71 % / −67 % |
| Mistral-7B | 2K | −1 % / 0 % | −17 % / −1 % | −80 % / −82 % | −80 % / −82 % |

On these models **E2 + E3 + E4 decodes faster than all four**, because adding E1 lowers the share of skipped value
rows. E1 still makes the KV cache 23 % smaller, and at 32K all four are ahead on the whole run and on energy.
LLaMA3-8B's 8K row passes the model's own limit of 8,192 tokens by the 512 output tokens.
In the PPL runs every query, prompt included, reads the extra planes of the first and newest tokens, while the
simulated prefill reads 3 planes; this also holds for the E1 results of the other models.

Data: `results/extensions/hpc17_19_e1e2_more_models_prajna.log`, `combinations_more_models.json` (also with 16
requests); configs `software/configs/e1e2_{llama3-8b,llama3.1-8b,qwen3-8b,qwen3-4b,mistral-7b}*.yaml`, run with
`--dtype bf16`; `hardware/scripts/sim_combinations.py --model ... --contexts ... --skip-kv4 ... --skip-e1 ... --batch 8`.

### Design choices (not claimed as novel)

#### E2 simple version (useful for longer context)

A second version of E2, not a fifth extension: it replaces E2's rule, so only one of the two is used.
The hardware reads every key plane anyway, so the skip decision can wait for the final scores: a token
is dropped when its **final score is more than τ below the best score**. No bound, no partial scores.
It drops every token that E2 drops, and more, with the same guarantee per token (softmax weight below
e^−τ of the top one).

| τ = 8, OPT-1.3B, 8 windows of 2K tokens | Value rows skipped | PPL | Attention dropped per query, mean / worst |
|---|---|---|---|
| KV4, no skipping | – | 14.64 | – |
| KV4 + E2 | 54.8 % | 14.61 | 0.4 % / 12 % |
| KV4 + E2 simple version | 65.2 % | 14.60 | 0.9 % / 14 % |
| KV3 + E1, no skipping | – | 14.94 | – |
| KV3 + E1 + E2 | 38.4 % | 14.92 | 0.1 % / 7 % |
| KV3 + E1 + E2 simple version | 64.9 % | 14.87 | 0.9 % / 15 % |

*A short run: compare these PPLs only with each other, not with the full-test numbers elsewhere.*

Simulator, OPT-6.7B, one request, relative to KV4, at 1K / 8K / 32K input tokens. The skip shares are
the OPT-1.3B ones above, applied to every context length, so the E2 rows differ slightly from the
table of combinations:

| | Decode speed | Total energy, synthesis energies | Total energy, assumed energies | Added core area |
|---|---|---|---|---|
| E2 | 1.02× / 1.11× / 1.27× | −1 % / −4 % / −4 % | −1 % / −6 % / −10 % | 6.5 % |
| E2 simple version | 1.03× / 1.14× / 1.33× | −2 % / −5 % / −5 % | −2 % / −8 % / −12 % | 0.2 % |
| E1 + E2 | 1.01× / 1.14× / 1.35× | −2 % / −7 % / −13 % | −1 % / −9 % / −17 % | 10.6 % |
| E1 + E2 simple version | 1.03× / 1.19× / 1.51× | −2 % / −8 % / −14 % | −2 % / −11 % / −22 % | 4.3 % |

The gain is small at 8K and grows with context. E2 stays the default: its bound from the lookup table
is the contribution, while comparing final scores is a plain threshold. The bound is also known before
all key planes are read, which the simple version cannot use.

Code: option `e3_rule: final`; `software/configs/e2_final_rule_opt1.3b.yaml` (run with `--max-chunks 8`),
`hardware/rtl/e12/e2_final.v`, `hardware/scripts/sim_e2_rules.py`.

These follow known techniques (LUT Tensor Core and T-MAC for E3; MxGLUT's per-kernel
dataflow switch for E4). They are reported because they set the cost of the datapath
that E1 and E2 run on.

#### E3: Integer LUT entries and integer RAC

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

Whole-model perplexity with the tables' own arithmetic (OPT-1.3B, KV4 BCQ, WikiText-2, 2K-token
windows, every Q·Kᵀ and P·V through the tables, weights in FP16):

| Table entries | PPL |
|---|---|
| FP16 (the paper's) | 14.7247 |
| 24-bit integers (E3) | 14.7273 |

No accumulator overflowed; the largest sum needed 30 of the 32 bits. Sums of P·V can grow with
the context, so contexts beyond 2K tokens still need this check. Not measured yet: the weight layers
on integer tables, and E1 + E2 + E3 together.

We also compared other number formats for the table entries (block floating point, mini-floats,
power-of-two values, other rules for the grid). None was clearly better, so E3 keeps 24-bit integers:
[LUT entry formats](results/extensions/E3_lut_formats.md).

Code: `software/omnilut/lut/fixed.py`, `hardware/rtl/fix/`, RTL parameter `INT_LUT`;
`hardware/scripts/*e4*`, `software/scripts/e4_accuracy.py`. Perplexity: option `e4_lut`,
`software/omnilut/lut/batched.py`, `software/configs/e4_ppl_opt1.3b.yaml`.

#### E4: Batched decode in weight-stationary mode

The paper decodes in OS-V mode, which re-reads every weight for each request, so
batching gains nothing. Letting each kernel pick WS, OS or OS-V means batched decode
linears run in the existing WS mode and read each weight once per step. Both modes are
in the RTL. The speedups use overlapped WS folds, the RTL option `WS_OVERLAP`; the array
cycles are verified against the RTL ([latency validation](results/extensions/latency/latency_check_extensions.md)).
Running several heads in parallel in P·V adds 1.03–1.23× on top
at batch ≥ 4.

![E4 batched decode](results/extensions/figures/fig_e4_batched_decode.png)

*Decode tokens/s relative to the paper's dataflow at batch 1. Hatched bars: the KV
cache no longer fits in DRAM at that batch and context. At 8K context and batch 16: 2.6× the
throughput and 3.1× less energy per token (assumed energies).*

Code: `hardware/scripts/e2_m5_batch_dataflow.py`, `plot_e2_m5.py`,
`hardware/scripts/e2_head_parallel.py`; simulator options `workload.batch`,
`*_dataflow: auto`, `per_row_heads` (working names "M5" and "E2").

### Free details

* **Wider key range.** Multiplying every offline BCQ key scale by one fixed factor,
  picked on the validation split, improves the test PPL: KV3 × 1.15 gives
  **15.06** (WikiText-2) / **16.88** (C4) vs 15.27 / 17.06; KV4 × 1.05 gives 14.69 /
  16.59 vs 14.73 / 16.65. It folds into the stored scales (no hardware, no run-time
  cost). Off by default and off in every result above. Options `e6_fixed` with
  `e6_tokens: 0`; configs `software/configs/e6v_*_opt1.3b.yaml`.
* **Dropping the key zero point in Q·Kᵀ is exact**: the term q·z is the same for every
  token, so softmax cancels it and the LGU need not add it (`k_drop_zp`).

### Tried, didn't work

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

### Names used in the code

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
