# Omni-LUT: an open reimplementation

An independent, from-scratch reimplementation of

> **Omni-LUT: Energy-Efficient LUT-Based Accelerator with Hardware-Aware KV Cache Quantization** (ISCA 2026)

The paper has no public code. Everything in this repository is rebuilt from the
paper's text and checked against the numbers the paper reports. The work is split into
two tracks:

| Track | What | Folder | Details |
|---|---|---|---|
| **A** Software | KV-cache and W4 weight quantizers (BC-UQ, BCQ, AS-Bit), perplexity and zero-shot evaluation, bit-exact golden model of the LUT datapath | `software/` | [software/README.md](software/README.md) |
| **B** Hardware | Verilog RTL (LGU, PE/RAC, 32×4 array, BQU, KV-cache path), Yosys + ASAP7 synthesis, cycle and energy simulator with its energy tables | `hardware/` | [hardware/README.md](hardware/README.md) |

**Results at a glance.** OPT-1.3B perplexities match the paper's Tables II and III to
within 0.11. OPT-6.7B and LLaMA2-7B zero-shot averages match to within 0.5 and 0.9
points. LLaMA2-7B perplexities match or beat the paper's. The simulator reproduces the
paper's peak throughput, and the latency of Omni-LUT KV4 relative to the FPE baseline to
within 0.05 (Fig. 14). OPT-6.7B with 8192 input tokens takes 83.0 s, against about 84 s
in the paper ([all values, with their place in the paper](hardware/README.md#results)).
The RTL passes 64 of 64 bit-exact checks against the golden model.

**Extensions** (this branch): two of our own ideas improve on the paper (elastic
bit-planes with an auto-tuned policy, and value-row skipping), and two design choices halve the core
area and speed up batched decode. See [Extensions](#extensions-this-branch).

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
* `track-a`: the software track alone (`software/` and its results).
* `track-b`: the hardware track alone (`hardware/` and its results, plus the
  `software/omnilut` package, whose golden model generates the RTL test vectors).
* `extensions`: `main` plus the extension studies below. Every extension is an
  option that is off by default, so the default path gives the same results as `main`.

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
sign. The **BQU** (Binary Quantization Unit) encodes new K/V tokens into bit-planes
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
* Synthesis: **Yosys**, **OpenSTA** and **7z** on Linux or WSL. See [hardware/syn/README.md](hardware/syn/README.md).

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
* **W4 weights (OPT)**: one (zp, α) set per input channel per block of 128 output
  channels (`w_scale_dir: in`, `w_group_size: 128`): the LGU scales each activation row
  before the lookup, and one PE row serves 128 outputs. The paper does not
  give the block size; one set per input channel over all outputs loses about 1.2
  perplexity on OPT-1.3B and 2.5–4 zero-shot points on OPT-6.7B.
* **LGUs in decode**: for the W4 weight layers every PE row uses its own LGU, because the
  128 outputs of a row have their own scale set. The paper (Sec. IV-D) sends the LUT of one
  LGU to the whole array in decode and switches the other LGUs off, which allows only one
  scale set for 4096 outputs. Q·Kᵀ and P·V have one scale set and use one LGU, as in the
  paper. The extra scales are read from DRAM and are included in the reported latency and
  energy.
* **W4 weights (LLaMA2-7B)**: the reported rows use one set per output row per group of
  64 inputs, started from the BC-UQ solution; per input channel per 128 outputs gives the
  same perplexity (W4 5.64, W4KV4 5.84 / 5.68). The LUT array needs scales
  per input channel, so the simulator and the RTL use that scheme for all models.
* **Value groups**: one scale per token per head vector, as in the BQU (`v_group_size`
  64 on OPT-1.3B, 128 on OPT-6.7B and the LLaMA2-7B KV rows; the LLaMA2-7B W4KV4 rows
  use 64).
* **LLaMA keys** are quantized after RoPE in the KV-only rows (`key_rope: post`); the
  W4KV4 rows quantize them before RoPE. The difference is at most 0.07 perplexity.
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
| Synthesis (Yosys + ASAP7) | done; 0.96 mm² |
| Timing closure and activity-based power (DC / PrimeTime) | scripts provided, not run |

Known limitations: the open-source flow gives 1.8× the paper's area; there is no place
and route and no power from simulated switching activity.

## Extensions (this branch)

Beyond reproducing the paper, we tried about a dozen ideas on top of it. **Three
worked and are our contributions; two more are design choices that make the
datapath cheaper; one is a free calibration tweak.** The rest did not pay off and
are listed at the end. Every extension is an option that is off by default, so the
default path gives exactly the `main` results.

All numbers are measured on this reimplementation: WikiText-2 perplexity (PPL) at
2K tokens, OPT-1.3B unless noted, BCQ keys with AS-Bit 25 % and BC-UQ values. The
**baseline is the paper's own method as reproduced here**: KV4 = 14.73 (paper 14.74)
and KV3 = 15.27 on OPT-1.3B; KV4 = 10.92 and KV3 = 11.30 on OPT-6.7B. Hardware
numbers come from the ASAP7 synthesis flow and the cycle and energy simulator in
`hardware/`.

### Results at a glance

| | Extension | Headline result vs the paper's baseline |
|---|---|---|
| **E1** | Elastic bit-planes, auto-tuned policy | At **3.16 bits** per element: PPL **14.98** (OPT-1.3B) and **11.04** (OPT-6.7B), closing **55 % / 70 %** of the KV3→KV4 gap for +0.04 bits over KV3. Beats every static allocation (per channel, per layer, per head) at the same bits by 0.12–0.27 PPL. The auto-tuned policy improves on the hand-set one: **14.91 vs 14.98** at 3.15 bits, **14.87 vs 14.92** at 3.20 bits, with less decode energy. |
| **E2** | Value-row skipping | **34–54 % of P·V value rows never read**, with no PPL loss (KV4 14.71 vs 14.73; KV3 15.27 vs 15.27). No extra loss on top of E1. |
| E1 + E2 | Energy (simulator) | KV3 + E1 + E2 on OPT-6.7B: total energy **0.97× / 0.91× / 0.81×** of KV4 at 2K / 8K / 32K context, at PPL 11.04 (KV4 10.92). Decode KV-cache bytes 0.58× of KV4. |
| E3 | Integer LUT datapath (design choice) | 32×4 core area **0.963 → 0.504 mm² (−48 %)**, core power **−52 %**, RAC critical path 4.7 → 1.1 ns; total energy −13 % at batch 1. Error no larger than the paper's FP16-LUT datapath. |
| E4 | Batched decode in WS mode (design choice) | Decode throughput **2.6× / 7.2× / 10.1×** at batch 4 / 16 / 64 and **3.4× / 8.7× / 14.2× less energy per token** (OPT-6.7B, 1K context). Hardware: the WS mode with overlapped folds (RTL option `WS_OVERLAP`, about 1 % core area, estimated). |
| — | Wider key range (calibration tweak) | Every offline key scale × 1.15 at KV3: PPL **15.27 → 15.06** (C4 17.06 → 16.88); × 1.05 at KV4: 14.73 → 14.69. Free: folds into the stored scales. |

E1 and E2 claim no speedup at batch 1: decode there is DRAM-bound and dominated by
weight traffic. Their gains are accuracy per bit and KV-cache traffic. The
throughput and area gains come from E3 and E4.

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
(arrows: the PPL gain at the same bit budget, see below; searched on OPT-1.3B only).
Grey: static allocations that give the extra bits to fixed channels (AS-Bit 50 %),
layers or heads. At equal average bits E1 is better on both model sizes.*

| OPT-1.3B, bits per element | 3.125 (KV3) | 3.16 | 3.25 | 3.38 | 4.125 (KV4) |
|---|---|---|---|---|---|
| Uniform (paper) | 15.27 | | | | 14.73 |
| Best static (layer / head / channel) | | 15.15 | 15.04 | 14.98 | |
| E1, hand-set policy | | 14.98 | 14.92 | 14.83 | |
| **E1, auto-tuned policy** | | **14.91** (3.15) | **14.87** (3.20) | | |

On OPT-6.7B the hand-set schedules give 11.04 / 11.02 / 10.95 (static: 11.28 / 11.21 /
11.20; KV3 11.30, KV4 10.92).

Code: `software/omnilut/elastic.py`, options `e1*`; configs `software/configs/e1_e7_opt1.3b.yaml`,
`e1e3_opt1.3b.yaml`, static baselines `s3_static_opt1.3b.yaml`, `s3_heads_opt1.3b.yaml`.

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

Per token, attention falls with age in all 24 layers. The first token plus the newest 64,
4 % of the cached tokens, get 48 % of the attention. Limits: the sink is weak in layer 0;
only the very first token is a sink; and old tokens still matter as a group (52 % of
attention goes more than 64 tokens back, much of it to a few of them), which age alone
cannot see. Method, checks and details:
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

Code: `software/omnilut/s4.py`, `software/scripts/s4_search.py`,
`software/configs/s4_e1_opt1.3b.yaml` (working name "S4"); log `results/extensions/s4_e1_opt1.3b.log`.

#### E2: Bound-guided value-row skipping

Keys are read one bit-plane at a time. The largest entry of the table the LGU already
builds bounds how much the unread planes can still change a score. A token whose
upper bound is more than τ below the best score provably ends with softmax weight
below e^−τ of the top one, so it is dropped from the softmax and **its value row is
never fetched** in P·V. An optional cap keeps the total dropped probability mass under
1 % per query. The new logic is one comparator per score and a survivor mask.

![How the bound drops tokens](results/extensions/figures/fig_e2_bound.png)

![E2 value rows skipped and perplexity](results/extensions/figures/fig_e2_value_skip.png)

*Share of P·V value rows skipped per threshold τ, with the resulting PPL. At τ = 8
more than a third of the value rows are skipped with no loss; on top of E1 it skips
28–39 % and changes PPL by less than 0.01.*

The surprise: exiting early on the **key** planes barely happens (only 3–8 % of tokens
are decided by plane 2), so the saving is on the value side, not the key side.

Code: `software/omnilut/early_exit.py`, `software/scripts/e3_exit_stats.py`, options
`e3_tau`, `e3_mass_cap` (the code still uses the study's working name "E3" for this);
configs `software/configs/e3_vskip_asbit50_opt1.3b.yaml`, `e1e3_opt1.3b.yaml`.

#### E1 + E2 in the simulator

![Energy with E1 and E2](results/extensions/figures/fig_e1e2_energy.png)

*OPT-6.7B, W4 weights, batch 1, simulator. The saving grows with context because the
KV cache becomes a larger share of DRAM traffic.*

Code: `hardware/scripts/sim_extensions.py`, `hardware/configs/ext_e1e3_opt6.7b.yaml`.

### Design choices (not claimed as novel)

These follow known techniques (LUT Tensor Core and T-MAC for E3; MxGLUT's per-kernel
dataflow switch for E4). They are reported because they set the cost of the datapath
that E1 and E2 run on.

#### E3: Integer LUT entries and integer RAC

The LGU turns its scaled activations into 24-bit integers on a per-row grid, so every
RAC becomes a plain integer adder (32-bit accumulator) and each output needs one
integer-to-FP32 conversion. Integer sums do not depend on order, so WS and OS-V give
identical bits. RTL is bit-exact against the golden model (121 of 121 checks).

![E3 integer LUT vs FP16 LUT](results/extensions/figures/fig_e3_integer_lut.png)

*ASAP7 synthesis (same flow as the reproduction) and simulator. On real OPT-1.3B
tensors the 24-bit datapath's error is 0.56–1.17× that of the FP16-LUT datapath.
16-bit entries are not enough (P·V error as large as the KV4 quantization error).*

Code: `software/omnilut/lut/fixed.py`, `hardware/rtl/fix/`, RTL parameter `INT_LUT`;
`hardware/scripts/*e4*`, `software/scripts/e4_accuracy.py`.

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
cache no longer fits in DRAM at that batch and context. At 8K context: 2.9× / 3.4× at
batch 16 (throughput / energy per token).*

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
| Head-parallel P·V alone, batch 1 | decode 1.03–1.14× faster, energy unchanged | batch 1 decode is weight-bound; kept only inside E4 |

Their code stays on this branch behind off-by-default options (`k_fit_weight`,
`k_fit_mix`, `v_clip`, `e9_*`, `*_scale_mant`, `e6_*`) so the results can be checked.

### Names used in the code

The code and logs keep the working names from the study:

| Here | In code, configs and logs |
|---|---|
| E1 elastic bit-planes | `e1*`, `elastic.py` (static baselines `s3_*`) |
| E1 auto-tuned policy | `s4`, `s4_search.py` |
| E2 value-row skipping | `e3_*`, `early_exit.py`, `e3_*` logs |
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
