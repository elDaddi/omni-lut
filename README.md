# Omni-LUT: an open reimplementation

An independent, from-scratch reimplementation of

> **Omni-LUT: Energy-Efficient LUT-Based Accelerator with Hardware-Aware KV Cache Quantization** (ISCA 2026)

The paper has no public code. Everything in this repository is rebuilt from the
paper's text and checked against the numbers the paper reports.

**This is the `track-b` branch: the hardware track only.** The complete project, with
the software track (quantizers, perplexity and zero-shot evaluation), is on the `main`
branch. This branch keeps the `software/omnilut` Python package because its bit-exact
golden model generates the RTL test vectors.

| Track | What | Folder | Details |
|---|---|---|---|
| **B** Hardware | Verilog RTL (LGU, PE/RAC, 32×4 array, BQU, KV-cache path), Yosys + ASAP7 synthesis, cycle and energy simulator with its energy tables | `hardware/` | [hardware/README.md](hardware/README.md) |

**Results at a glance.** The RTL passes 39 of 39 bit-exact checks against the golden
model. The simulator reproduces the paper's peak throughput and Fig. 10 dataflow ratios.
Synthesis on ASAP7 (Yosys) gives 0.94 mm² for the core.

![Energy and TOPS/W vs FPE and FIGLUT](results/figures/fig4_energy.png)

## Repository layout

```
software/omnilut/    Python package with the golden model (used for the RTL test vectors)
hardware/            Track B
  rtl/                 Verilog, with testbenches
  syn/                 synthesis flow and results
  sim/                 cycle and energy simulator (Python)
  configs/             simulator configs and energy tables
  scripts/             RTL tests, test-vector export, synthesis, simulator runs
  tests/
results/             figures/ (hardware figures), make_figures.py
```

Every command runs from the repository root. `hardware/` has a README with its usage
and full results; `hardware/rtl/`, `hardware/syn/`, `hardware/sim/` and
`software/omnilut/lut/` have READMEs of their own.

### Branches

* `main`: the complete reproduction (both tracks). Start here.
* `track-a`: the software track alone (`software/` and its results).
* `track-b`: the hardware track alone (`hardware/` and its results, plus the
  `software/omnilut` package, whose golden model generates the RTL test vectors).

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
python -m pytest -q                # simulator unit tests
```

`requirements.txt` lists torch, transformers, datasets, accelerate, pyyaml, pytest and
`lm_eval==0.4.13` (zero-shot only). The simulator needs only `pyyaml`; the figure
scripts also need `matplotlib`. Models and WikiText-2 are downloaded from the
Hugging Face Hub on first use (LLaMA2 requires accepting Meta's license there).

Hardware tools:

* RTL simulation: **Icarus Verilog** 12. See [hardware/rtl/README.md](hardware/rtl/README.md).
* Synthesis: **Yosys**, **OpenSTA** and **7z** on Linux or WSL. See [hardware/syn/README.md](hardware/syn/README.md).

## Quick start

```
python -m pytest -q                                                        # simulator unit tests
python hardware/scripts/run_rtl_tests.py                                   # RTL vs golden model
python hardware/scripts/sim_compare.py --all                               # simulator vs FPE and FIGLUT
python results/make_figures.py                                             # hardware figures -> results/figures/
```

See [hardware/README.md](hardware/README.md) and [results/README.md](results/README.md) for every command and result table.

## Differences from the paper

Where the paper is silent we made a choice and documented it in the relevant README.
The main hardware choice: FP16 LUT entries with an FP32 accumulator; the zero-point term
is folded into a full 16-entry LUT on the first bit-plane. The quantization choices are
listed on the `main` branch.

## Status

| Component | Status |
|---|---|
| Bit-exact golden model (LGU, PE/RAC, BQU) and test vectors | done |
| Simulator: workload, dataflows, energy, FPE and FIGLUT baselines | done; calibrated to Fig. 10 |
| RTL: FP units, LGU, PE/RAC, 32×4 array, BQU, KV-cache path | done; bit-exact |
| Synthesis (Yosys + ASAP7) | done; 0.94 mm² |
| Timing closure and activity-based power (DC / PrimeTime) | scripts provided, not run |

Known limitations: the open-source flow gives 1.8× the paper's area; there is no place
and route and no power from simulated switching activity.

Possible extensions beyond the paper (not implemented): elastic bit-planes per token,
head-parallel OS-V mapping for P·V in decode, bit-plane early exit in Q·Kᵀ, fixed-point
LUT entries with an integer RAC, RoPE-aware channel permutation for LUT groups and
AS-Bit, prompt-adapted key scales, rotation-based outlier removal combined with BC-UQ,
and latent-space KV compression combined with BC-UQ.
