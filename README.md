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
paper's peak throughput and Fig. 10 dataflow ratios. The RTL passes 39 of 39 bit-exact
checks against the golden model.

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
(LUT broadcast with per-row weight FIFOs) in decode.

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
  before the lookup, and one PE row serves 128 outputs in WS mode. The paper does not
  give the block size; one set per input channel over all outputs loses about 1.2
  perplexity on OPT-1.3B and 2.5–4 zero-shot points on OPT-6.7B.
* **W4 weights (LLaMA2-7B)**: the reported rows use one set per output row per group of
  64 inputs, started from the BC-UQ solution; per input channel per 128 outputs gives the
  same perplexity (W4 5.64, W4KV4 5.84 / 5.68).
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
| Synthesis (Yosys + ASAP7) | done; 0.94 mm² |
| Timing closure and activity-based power (DC / PrimeTime) | scripts provided, not run |

Known limitations: the open-source flow gives 1.8× the paper's area; there is no place
and route and no power from simulated switching activity.

## Extensions (this branch)

Studies beyond the paper, each behind an option that is off by default. Perplexity is
WikiText-2, OPT-1.3B unless noted, BCQ keys with AS-Bit 25 % and BC-UQ values; the
references are KV4 = 14.73 and KV3 = 15.27 (OPT-6.7B: 10.92 and 11.30). Result rows are in
`results/extensions/`.

| Extension | What it does | Where | Result | Verdict |
|---|---|---|---|---|
| E1 elastic key planes | per-token plane count: attention-sink and recent tokens get extra planes, old tokens fewer | `software/omnilut/elastic.py`; `e1*` options; `software/configs/e1_e7_opt1.3b.yaml` | sink + 64 recent at 3.16 bits: 14.98 (closes 55 % of the KV3→KV4 gap; 70 % on OPT-6.7B, 11.04). Beats every static policy at the same bits: AS-Bit 50 % 15.04, best 3 layers +1 bit 15.08, best 96 heads +1 bit 15.05 (OPT-6.7B: 0.19–0.27 better) | go |
| E3 early exit in Q·Kᵀ | bound each score after each key plane; skip tokens that cannot matter | `software/omnilut/early_exit.py`, `software/scripts/e3_exit_stats.py`; `e3_tau`, `e3_mass_cap` | as key-plane saving: only 3–8 % of tokens exit by plane 2 (no-go). As V-row skipping: 34–54 % of P·V rows skipped with no perplexity loss (KV4 14.71, KV3 15.27); no extra loss on top of E1 | go as V-row skipping |
| E1 + E3 in the simulator | decode KV traffic and energy with E1 and E3 | `hardware/scripts/sim_extensions.py`, `hardware/configs/ext_e1e3_opt6.7b.yaml` | KV3 + E1 + E3 on OPT-6.7B: total energy 0.96× of KV4 at 2K context, 0.90× at 8K, 0.80× at 32K | supports E1/E3 |
| E7 attention-weighted key fit | weight the BCQ fit by attention mass; clip value ranges; drop the key zero point | `k_fit_weight`, `k_fit_mix`, `v_clip`, `k_drop_zp`; `software/omnilut/quant/vclip.py` | weighted fit hurts (KV4 15.13 vs 14.73); best value clipping KV3 15.28; dropping the zero point is exact | no-go |
| E9 outlier slots | keep the m worst K/V elements per token in FP16 | `software/omnilut/quant/outliers.py`; `e9_*` options | 1 slot KV3 15.12–15.17; 2 slots 15.03 at about 3.8 bits, worse than E1 | no-go |
| E10 mantissa-limited scales | all scales that enter the LGU on an m-bit mantissa grid, so its scale multipliers become shift-adds | `k_scale_mant`, `v_scale_mant`, `w_scale_mant`; `lgu #(.ALPHA_MB(m))`, `fp_mul #(.BW(m))`; `hardware/scripts/*e10*` | K/V only, m = 3: free (within 0.02). With the W4 weights also on the grid (needed, the LGU is shared): +0.07. Hardware: scale multiplier −47 %, LGU −7.8 %, core −0.7 % area, ~−0.1 % energy; bit-exact RTL | no-go (cost > saving) |
| E2 head-parallel OS-V | map several heads onto the PE rows for P·V in decode | `hardware/scripts/e2_head_parallel.py`; simulator `per_row_heads` | P·V utilization 3 % → 99 %; decode 1.04–1.15× faster at batch 1 (7B, 4K–32K), energy unchanged (decode is weight-bound at batch 1) | small gain at batch 1 |
| E2 + M5 batched decode | serve B requests together; each kernel picks WS / OS / OS-V (M5, after MxGLUT's per-kernel mode switch), so batched decode linears run in the existing WS mode and read each weight once per step; E2 on top for P·V | `hardware/scripts/e2_m5_batch_dataflow.py`, `plot_e2_m5.py`; simulator `workload.batch`, `*_dataflow: auto`, `weight_buffer_kb` | OPT-6.7B / LLaMA2-7B KV4 vs paper at batch 1: the paper's OS-V gains nothing from batching (weights re-read per token). M5 at B=16: decode 6.3× tokens/s, 8.3× less energy/token (1K context); 2.6× / 3.1× at 8K. E2 adds 1.10–1.23× throughput on top at B ≥ 4 (energy ±1 %). No new hardware: both modes are already in the RTL | go (as a system feature, not a paper contribution) |
| E4 integer LUT entries + integer RAC | the LGU converts its scaled activations to EB-bit integers on a per-row grid 2^lsb (lsb from an offline weight/key bound × max|a|), builds the table and folds z with integer adders; every RAC is an integer adder (−e as ~e + carry-in); one int → FP32 conversion per output. Integer sums are order-independent, so WS and OS-V give identical bits | `software/omnilut/lut/fixed.py`; `lgu`/`rac`/`pe`/`lut_array`/`lut_core #(.INT_LUT(1), .EB, .AB, .PREINV)`, `hardware/rtl/fix/`; `hardware/scripts/*e4*`, `software/scripts/e4_accuracy.py` | Accuracy on OPT-1.3B tensors (KV4 BCQ, W4): with the cheap bound exponent, 24-bit entries match the FP16-LUT datapath on QK, P·V and AW (0.56–1.17× its error); 16-bit entries are 2.5× (QK), 12× (AW) and 147× (P·V, as large as the KV4 quantization error) because one exponent per row wastes bits on small probabilities. Hardware (ASAP7, same flow), EB 24 / AB 32: RAC 167.9 → 66.4 µm², 32×4 core 0.943 → 0.483 mm² (−49 %), core power −52 %, RAC path 4.7 → 1.1 ns (EB 16: −54 %). Sim OPT-6.7B 8K/512 KV4: total energy −15 % (synth table) / −3.5 % (placeholder), from prefill; decode −1 % (DRAM-bound); batched decode with M5 (B = 4–64): −11 to −32 % per request. Narrow AW entries and the pre-inverted index save ≤ 2.5 % more | go on hardware with EB = 24, AB = 32 (low novelty: a design choice) |
| S4 auto-tuned E1 | picks E1's sink / recent-window / ageing settings instead of setting them by hand: a cheap proxy (E7's attention-weighted error carried to the attention output, from FP calibration windows) scores ~780 grid points, the simulator gives each one's decode KV bytes and energy, the best per bit budget get a held-out NLL on WikiText-2 validation (gate: dNLL vs FP16 ≤ that of KV3 / KV4), and only the picks run on the test split | `software/omnilut/s4.py`, `software/scripts/s4_search.py`, `software/configs/s4_e1_opt1.3b.yaml` | Picks chosen on validation, PPL on test: at the r64 budget (≤ 3.16 bits at 2048 / 3.28 chunk mean) native 4-bit code aged to 3 planes, 4 sink tokens at 5 planes, 16 newest at 6 planes: **14.91 vs hand-set 14.98** at 3.152 bits; at the r256 budget (≤ 3.25 / 3.53) 4-bit aged to 3, sink 8 planes, 16 newest at 6, next 48 at 5: **14.87 vs 14.92** at 3.198 bits. Both also use less simulator decode energy than the hand-set rows. KV3 15.27, KV4 14.73. Cheapest setting with held-out dNLL ≤ KV3: 15.20 at 2.75 bits at 2048 (sim decode KV −8 % vs KV3; its chunk mean is 3.72, so the saving only shows at long contexts). No setting reached KV4's held-out dNLL. Proxy vs held-out dNLL Spearman 0.87 (14 settings). Log `results/extensions/s4_e1_opt1.3b.log` | go (−0.05 to −0.07 PPL vs hand-set E1 at equal or fewer bits; the best E1 is the aged 4-bit code, not 3-bit + extension planes) |
| E6 prompt-adapted key scales | keep each key channel's offline BCQ shape, rescale its alphas per prompt by spread(prompt) / spread(calibration), measured over the first 256 prompt tokens after the sink (one multiplier per channel or per head, loaded once per request) | `software/omnilut/quant/e6_adapt.py`; `e6_*` options (`e6_ref pos` = calibration rows at the same positions, `e6_fixed` = static-scale control); `software/configs/e6*_opt1.3b.yaml` (WikiText-2) and `e6*_c4_opt1.3b.yaml` (C4 validation, 128 chunks, `eval_data: c4`) | OPT-1.3B KV3 BCQ AS25, WikiText-2 / C4: baseline 15.27 / 17.06. Against all calibration rows the first-256-token scales come out 0.71x (OPT's early positions have narrower keys): 24.8 / 24.8. Position-matched reference: std 15.46 / 17.15, std per head 15.46 / 17.20, std over 1024 tokens 15.29 / 17.12, range 15.24 / 16.97 (its scales average 1.33x). Whole-chunk oracle 15.17 / 17.03. Static control, every key alpha × 1.15 with no prompt statistics: **15.06 / 16.88**; × 1.33: 15.18 / 16.87. KV4 baseline 14.73 / 16.65, std 14.88 / 16.74, range 14.81 / 16.59. Logs `results/extensions/e6_opt1.3b.jsonl`, `e6_c4_opt1.3b.jsonl` | no-go for prompt adaptation (no adaptive row beats a fixed scale) |
| Static key-range widening (E6 side finding) | multiply every offline BCQ key alpha by one fixed factor (folds into the stored alphas: no hardware change, no run-time cost) | `e6_fixed` (with `e6_tokens: 0`); `software/configs/e6v_val_opt1.3b.yaml` (factor picked on WikiText-2 **validation**, `eval_data: wikitext2_val`), `e6v_test_opt1.3b.yaml`, `e6v_test_c4_opt1.3b.yaml` | Validation picks: KV3 ×1.15 (15.58 vs 15.79), KV4 ×1.05 (15.20 vs 15.24). Test, WikiText-2 / C4: KV3 **15.06 / 16.88** vs 15.27 / 17.06; KV4 **14.69 / 16.59** vs 14.73 / 16.65. Logs `results/extensions/e6v_*.jsonl` | go as a calibration tweak (−0.21 / −0.18 at KV3, −0.03 / −0.06 at KV4); off by default so main stays paper-faithful |

Static per-layer and per-head plane baselines for E1 (`s3_*` options,
`software/configs/s3_*.yaml`) are included for comparison.

Run checks: `python -m pytest` (all extension tests included), and for the E10 / E4 RTL
`python hardware/scripts/run_e10_rtl_tests.py` and `python hardware/scripts/run_e4_rtl_tests.py`.

Further ideas not studied here: RoPE-aware
channel permutation for LUT groups and AS-Bit, prompt-adapted key scales, rotation-based
outlier removal combined with BC-UQ, and latent-space KV compression combined with BC-UQ.
