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

**Results at a glance**

* **OPT-1.3B perplexity** (paper Tables II and III): every row is within 0.05 of the paper,
  except KV3 with BC-UQ keys, which is 0.20 better.
* **LLaMA2-7B perplexity**: the KV-only rows are at or below the paper's values, and the
  rows with 4-bit weights are within 0.04. The 4-bit-weight rows of the two 7B models
  still use an earlier weight fit ([details](#differences-from-the-paper)).
* **Zero-shot accuracy** (three-task average): within 0.55 points on OPT-6.7B and within
  0.5 points on LLaMA2-7B.
* **Simulator**: same peak throughput as the paper. The latency of Omni-LUT KV4 relative
  to the FPE baseline (a 64×64 FP16 array) is within 0.02 of Fig. 14. OPT-6.7B with 8192
  input and 512 output tokens takes 78.1 s, against about 84 s in the paper
  ([all values, with their place in the paper](hardware/README.md#results)).
* **RTL**: 64 of 64 checks are bit-exact against the golden model.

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
```

Every command runs from the repository root. Each track folder has a README with its
usage and full results; `software/omnilut/quant/`, `software/omnilut/lut/`,
`hardware/rtl/`, `hardware/syn/` and `hardware/sim/` have READMEs of their own.

### Branches

* `main`: the complete reproduction (both tracks). Start here.
* `extensions`: `main` plus our own ideas beyond the paper, each behind an option that is
  off by default. Its README has the results.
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
* **W4 weights**: one (zp, α) set per input channel, shared by all outputs, as in the paper:
  one LGU then serves the whole array in decode (Sec. IV-D). The paper does not say how the
  scales are fitted. We fit them with error compensation on calibration text
  (`w_fit: comp`), the idea of ShiftAddLLM, which the paper cites for this scale layout. The
  simulator and the RTL use this layout for all models.
* **W4 accuracy rows with an earlier weight fit**: the OPT-1.3B rows use the layout and fit
  above. The W4 rows of OPT-6.7B (one set per input channel per 128 outputs) and LLaMA2-7B
  (one set per output row per 64 inputs) were measured with an earlier fit and layout, and are
  marked in [software/README.md](software/README.md).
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

Ideas beyond the paper are implemented and measured on the `extensions` branch: elastic
bit-planes per token, value-row skipping, integer LUT entries and batched decode. This
branch contains only the reproduction.
