# Omni-LUT: an open reimplementation

An independent, from-scratch reimplementation of

> **Omni-LUT: Energy-Efficient LUT-Based Accelerator with Hardware-Aware KV Cache Quantization** (ISCA 2026)

The paper has no public code. Everything in this repository is rebuilt from the
paper's text and checked against the numbers the paper reports:

* **Quantization software** (PyTorch, Hugging Face models): BC-UQ values, BCQ and
  BC-UQ keys with AS-Bit, W4 weights, perplexity and zero-shot evaluation.
* **Bit-exact golden model** of the LUT datapath (LGU, PE/RAC, BQU) in Python.
* **Analytical simulator** for cycles and energy of the 32×4 LUT array, with the
  FPE and FIGLUT baselines.
* **Verilog RTL** of the datapath, array, BQU and KV-cache write path, verified
  bit-exact against the golden model.
* **Synthesis flow** (Yosys + ASAP7, open source) with area and power estimates,
  plus Synopsys DC / PrimeTime scripts.

**Results at a glance.** OPT-1.3B perplexities match the paper's Tables II and III to
within 0.11. OPT-6.7B and LLaMA2-7B zero-shot averages match to within 0.5 and 0.9
points. LLaMA2-7B perplexities match or beat the paper's. The simulator reproduces the
paper's peak throughput and Fig. 10 dataflow ratios. The RTL passes 39 of 39 bit-exact
checks against the golden model.

![OPT-1.3B perplexity vs paper](figures/fig1_ppl_opt1.3b.png)

## Contents

* [What Omni-LUT is](#what-omni-lut-is)
* [Installation](#installation)
* [Usage](#usage)
* [Repository layout](#repository-layout)
* [Results](#results)
* [Differences from the paper](#differences-from-the-paper)
* [Status](#status)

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

The implementation is organized in three tracks:

| Track | Scope | Code |
|---|---|---|
| **A** Software | KV hook, BC-UQ / BCQ / AS-Bit, W4 weights, perplexity and zero-shot, bit-exact LUT golden model (incl. BQU) | `omnilut/`, `eval/`, `scripts/`, `configs/` |
| **B** Simulator | Analytical cycle and energy model of the array, FPE and FIGLUT baselines | `sim/`, `configs/sim/` |
| **C** Hardware | FP units, LGU, PE/RAC, 32×4 array, BQU, KV-cache path (Verilog); synthesis on ASAP7 | `rtl/`, `syn/` |

## Installation

Python 3.11 on Linux or Windows.

```
conda create -n omnilut python=3.11 -y
conda activate omnilut
# For an NVIDIA GPU, install the CUDA build of PyTorch first (the default wheel is CPU-only)
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m pytest -q tests          # unit tests; no model download needed
```

`requirements.txt` lists torch, transformers, datasets, accelerate, pyyaml, pytest and
`lm_eval==0.4.13` (zero-shot only). The simulator needs only `pyyaml`; the figure
scripts also need `matplotlib`. Models and WikiText-2 are downloaded from the
Hugging Face Hub on first use (LLaMA2 requires accepting Meta's license there).

Scripts run in FP32 on CPU and in FP16 on CUDA. An 8 GB GPU fits OPT-125m and
OPT-1.3B; OPT-6.7B and LLaMA2-7B need at least 16 GB.

Hardware tools, needed only for Track C:

* RTL simulation: **Icarus Verilog** 12. See [rtl/README.md](rtl/README.md).
* Synthesis: **Yosys**, **OpenSTA** and **7z** on Linux or WSL. See [syn/README.md](syn/README.md).

## Usage

Run all commands from the repository root. Perplexity and zero-shot results are
appended as JSON lines to `results/*.jsonl`.

### Perplexity

```
# quick check, 4 chunks
python scripts/ppl.py --model facebook/opt-125m --max-chunks 4 --log-every 1

python scripts/ppl.py --config configs/a1_naive_uniform.yaml   # FP16, identity hook, uniform K/V 8/4/3/2
python scripts/ppl.py --config configs/a2_bcuq_check.yaml      # BC-UQ must equal uniform
python scripts/ppl.py --config configs/a3_omni_opt125m.yaml    # Omni-LUT quantizers on OPT-125m
python scripts/ppl.py --config configs/a3_omni_opt1.3b.yaml    # paper Table II rows, OPT-1.3B
python scripts/ppl.py --config configs/a6_w4g64_opt1.3b.yaml   # paper Table III rows (W4 BCQ, group 64)
python scripts/ppl.py --config configs/a3_sink_opt125m.yaml    # attention-sink study (beyond the paper)
python scripts/ppl.py --config configs/hpc2_ppl_llama2-7b.yaml # LLaMA2-7B FP16 and KV rows
python scripts/ppl.py --config configs/hpc4_ppl_llama2-7b.yaml # LLaMA2-7B W4KV4 rows

# a single configuration from flags
python scripts/ppl.py --model facebook/opt-125m --kv omni --k-quant bcq \
    --v-quant bcuq --k-bits 3 --v-bits 3 --as-bit-frac 0.25 --max-chunks 4
```

**Calibration.** The first calibrated run for a model collects key statistics and
caches them in `results/calib_cache/` (about 75 MB for OPT-125m, 400 MB for OPT-1.3B).
The pass uses 16 random 2048-token windows of WikiText-2 train and keeps 256 key rows
per window, always including position 0 of each window (`keep_first: 1`), plus E[Q²]
per channel. Later runs reuse the cache; a W4 model gets its own cache file.
`--save-params DIR` writes each configuration's per-layer key parameters (zp, α, bits).
`--calib-seqlen`, `--calib-keep-first` and `--calib-window-start` change the sampling;
`configs/bcq_gap_*.yaml` are the ablations behind the default calibration settings.

**KV configuration fields** (YAML `kv_configs` entries or CLI flags):

| Field | Values |
|---|---|
| `mode` | `omni` \| `uniform` \| `identity` \| `none` |
| `k_quant` | `bcq` \| `bcuq` (calibrated per channel) \| `bcuq_dyn` \| `uniform` \| `bcq_range` |
| `v_quant` | `bcuq` \| `uniform` \| `none` |
| `k_encoder` | `greedy` (BEA, as in the paper) \| `optimal` (nearest level) |
| `bcq_offset` | BCQ keys: `mid` (default; offset fixed at the BC-UQ midpoint, Algorithm 1 fits α) \| `joint` \| `mean` |
| `bcq_init` | `greedy` (default, as in the paper) \| `uniform` \| `best` |
| `as_bit_frac` | fraction of key channels at `as_bit_high` (default `k_bits + 1`) |
| `as_bit_score` | `attention` (E[Q²]-weighted, as in the paper) \| `mse` |
| `v_group_size` | value group size; 64 = one scale per head vector on OPT-1.3B |
| `fp_first_tokens` | keep the first N tokens' K/V in full precision (default 0; not in the paper) |
| `key_rope` | `pre` (default; keys quantized at the `k_proj` output) \| `post` (after RoPE; LLaMA only) |

**Weight fields:** `w_bits` (16 or 4); `w_quant` (`bcq`, Algorithm 1 with offset, or
`rtn`, which equals BC-UQ); `w_group_size` (not given in the paper; 64 matches its W4
rows, `null` = whole row); `w_bcq_init` (`greedy`, the default and Algorithm 1's own
initialization; `uniform` starts from the BC-UQ solution; `best`); `w_bcq_rounds`
(default 20). Only the linear layers inside decoder blocks are quantized.

### Zero-shot accuracy

```
python scripts/zeroshot.py --model facebook/opt-125m --limit 100         # quick check
python scripts/zeroshot.py --config configs/a6_zeroshot_opt6.7b.yaml     # OPT-6.7B paper rows
python scripts/zeroshot.py --config configs/hpc2_zeroshot_llama2-7b.yaml # LLaMA2-7B FP16 and KV rows
python scripts/zeroshot.py --config configs/hpc4_zeroshot_llama2-7b.yaml # LLaMA2-7B W4 rows
```

PIQA (acc_norm), WinoGrande (acc) and HellaSwag (acc_norm), 0-shot, with lm-eval on
the in-memory quantized model.

### Key quantizer diagnostics

```
python scripts/diag_keys.py --model facebook/opt-125m --bits 3 4 [--per-layer]
```

Prints per layer the key MSE on calibration and test keys, the clipping rate, the
error on the attention-sink token and the attention-logit error, each relative to a
dynamic uniform quantizer.

### Golden model of the LUT datapath

```
python -m pytest -q tests/test_golden_model.py tests/test_bqu.py
python scripts/export_test_vectors.py                      # -> results/test_vectors/<case>/
python scripts/export_test_vectors.py --lut fp16 --acc fp32 --out results/test_vectors
```

A bit-exact Python model of the LGU, PE/RAC units and BQU; it is the reference the RTL
must match. Each test-vector case holds hex files and a `meta.json`.
See [omnilut/lut/README.md](omnilut/lut/README.md).

### Simulator

```
python scripts/run_sim.py configs/sim/omni_opt6.7b.yaml       # per-layer tables and totals (KV4)
python scripts/run_sim.py configs/sim/omni_kv3_opt6.7b.yaml   # KV3
python scripts/sim_fig10.py                                   # WS vs OS vs OS-V (paper Fig. 10)
python scripts/sim_compare.py --all                           # vs FPE and FIGLUT (Table VI, Fig. 11, Fig. 12)
python scripts/sim_compare.py --all --energy configs/sim/energy_synth_asap7.yaml
python scripts/synth_to_energy.py                             # syn/results.json -> energy_synth_asap7.yaml
python -m pytest -q tests/test_sim.py
```

Two energy tables are provided: `configs/sim/energy_pratyush.yaml` (assumed per-event
energies from the literature, 100 mW static power) and `configs/sim/energy_synth_asap7.yaml`
(derived from our ASAP7 synthesis). See [sim/README.md](sim/README.md).

### RTL simulation

```
python scripts/run_rtl_tests.py            # FP units, LGU, PE row, BQU, KV path, small 4x2x8 core
python scripts/run_rtl_tests.py --full     # adds the full 32x4x32 array (about 8 min more)
python scripts/run_rtl_tests.py --regen    # regenerate the test vectors first
```

Every line should report PASS. See [rtl/README.md](rtl/README.md).

### Synthesis (Linux or WSL)

```
python scripts/get_asap7.py             # once: ASAP7 RVT TT liberty -> syn/lib/
python scripts/run_synth.py             # about 4 min: syn/build/<block>/, syn/results.md and .json
python scripts/run_synth.py --emit-dc   # Synopsys DC + PrimeTime scripts in syn/dc/
```

See [syn/README.md](syn/README.md).

### Figures

```
python scripts/make_figures.py                          # all figures -> figures/
python scripts/make_figures.py --zeroshot-log job.out   # add zero-shot rows from a log
python scripts/fig_qkv.py                               # fig6: Q/K/V magnitudes (loads OPT-1.3B)
python scripts/ppl.py --config configs/fig4_asbit_opt.yaml   # data for fig7 (AS-Bit sweep)
```

`figures/` holds each PNG and the CSV behind it:

| Figure | Content | Paper |
|---|---|---|
| fig1 | OPT-1.3B perplexity | Tables II, III |
| fig2 | OPT-6.7B zero-shot | Tables II, III |
| fig3 | Core area breakdown | Table VII |
| fig4 | Energy and TOPS/W vs FPE and FIGLUT | Fig. 11, 12 |
| fig5 | LLaMA2-7B perplexity and zero-shot | Tables II, III |
| fig6 | Q/K/V magnitudes per channel and token | Fig. 3 |
| fig7 | AS-Bit sensitivity | Fig. 4 |
| fig8 | Area efficiency (TOPS/mm²) | Fig. 13 |
| fig9 | End-to-end latency and energy | Fig. 14 |
| fig10 | Perplexity vs TOPS/W | Fig. 15 |

## Repository layout

```
configs/          YAML experiment configs (perplexity, zero-shot, ablations, LLaMA2-7B)
configs/sim/      simulator configs and energy tables
eval/             WikiText-2 loader and chunked perplexity
omnilut/          Track A library
  patch_attention.py   forward hooks on k_proj / v_proj (OPT, LLaMA) that fake-quantize K and V
  runner.py            model loading, weight quantization, calibration cache
  quant/               quantizers: uniform, binary coding, BC-UQ, BCQ, per-channel keys + AS-Bit, W4 weights
  calib/               calibration pass and per-layer key quantizer build / save / load
  lut/                 golden model: LGU, PE/RAC, BQU, whole-GEMM model, number formats
sim/              Track B simulator: workload, dataflows, BQU, VPU, energy, FPE / FIGLUT baselines
rtl/              Track C Verilog: fp/, lut/, array/, bqu/, baseline/, tb/
syn/              Yosys + ASAP7 flow, wrappers, DC / PrimeTime scripts, results.md / .json
scripts/          command-line entry points
tests/            unit tests (tiny random models, no download)
figures/          result figures (PNG + CSV)
results/          run outputs and raw logs of the large-model runs
```

Each of `omnilut/quant/`, `omnilut/lut/`, `sim/`, `rtl/` and `syn/` has its own README.

## Results

All perplexities are WikiText-2 test with 2048-token chunks. Paper values are quoted
from the paper; other baselines (KIVI, KVQuant, Oaken, Atom, Tender, QServe, NVFP4) are
not rerun. Unless noted, AS-Bit is 25 % of key channels at b+1 bits.

### OPT-1.3B perplexity (Tables II and III; GPU, FP16)

| Configuration | Ours | Paper |
|---|---|---|
| KV4, BCQ keys | 14.73 | 14.74 |
| KV4, BC-UQ keys | 14.76 | 14.81 |
| KV3, BCQ keys | 15.27 | 15.22 |
| KV3, BC-UQ keys | 15.25 | 15.45 |
| W4g64 KV4, BCQ keys | 15.30 | 15.19 |
| W4g64 KV4, BC-UQ keys | 15.12 | 15.23 |

All rows are within 0.11 of the paper. The paper leaves two details of BCQ key
calibration open; our defaults are to always keep the first token of each calibration
window (`keep_first: 1`) and to fix the key offset at the BC-UQ midpoint while
Algorithm 1 fits the scales α (`bcq_offset: mid`).

For reference, the full-precision baseline and naive uniform KV quantization
(per-token min/max; CPU, FP32). The paper's FP16 perplexity for OPT-1.3B is 14.64.

| Model | FP | K8V8 | K4V4 | K3V3 | K2V2 |
|---|---|---|---|---|---|
| OPT-125m | 27.66 | 27.66 | 28.40 | 32.84 | 222.60 |
| OPT-1.3B | 14.62 | 14.62 | 15.02 | 16.90 | 204.34 |

### OPT-6.7B zero-shot (Tables II and III; one L40S, FP16, lm-eval 0.4.13, full test sets)

Ours, with the paper in brackets. PIQA and HellaSwag are acc_norm, WinoGrande is acc.

| Configuration | PIQA | WinoGrande | HellaSwag | Avg | Paper avg |
|---|---|---|---|---|---|
| FP16 | 76.77 (76.50) | 65.67 (65.35) | 67.14 (67.18) | 69.86 | 69.68 |
| KV4, BCQ keys | 76.71 (76.28) | 64.72 (64.96) | 66.22 (66.35) | 69.22 | 69.20 |
| KV4, BC-UQ keys | 77.26 (76.71) | 65.27 (64.56) | 67.06 (66.87) | 69.86 | 69.38 |
| KV3, BCQ keys | 75.95 (76.33) | 63.46 (64.09) | 64.92 (64.64) | 68.11 | 68.35 |
| KV3, BC-UQ keys | 76.17 (76.12) | 64.88 (64.64) | 66.63 (66.09) | 69.23 | 68.95 |
| W4g64 only | 76.06 | 65.90 | 65.47 | 69.14 | – |
| W4g64 KV4, BCQ keys | 75.95 (76.39) | 64.72 (63.62) | 64.53 (65.07) | 68.40 | 68.36 |
| W4g64 KV4, BC-UQ keys | 76.12 (76.06) | 65.04 (65.04) | 65.33 (65.97) | 68.83 | 69.02 |

Every three-task average is within 0.5 of the paper, and every individual score within
1.1 points. The standard error is about ±1.3 points on WinoGrande (1,267 examples) and
±1 on PIQA. Raw output: `results/a6_zeroshot_opt6.7b_prajna.log`.

![OPT-6.7B zero-shot vs paper](figures/fig2_zeroshot_opt6.7b.png)

### LLaMA2-7B (Tables II and III; one L40S, FP16)

Perplexity on WikiText-2; zero-shot is the three-task average (PIQA acc_norm, WinoGrande
acc, HellaSwag acc_norm). Paper in brackets. Keys are quantized at the `k_proj` output
(before RoPE); W4 rows start BCQ from the BC-UQ solution (`w_bcq_init: uniform`).

| Configuration | PPL | Zero-shot avg | PIQA | WinoGrande | HellaSwag |
|---|---|---|---|---|---|
| FP16 | 5.47 (5.47) | 74.75 (74.73) | 78.73 (79.05) | 69.38 (69.14) | 76.13 (75.99) |
| KV4, BCQ keys | 5.62 (5.70) | 74.56 (74.80) | 79.27 (79.00) | 68.98 (70.17) | 75.42 (75.23) |
| KV4, BC-UQ keys | 5.49 (5.51) | 74.47 (74.20) | 78.40 (78.51) | 68.82 (68.11) | 76.19 (75.99) |
| KV3, BCQ keys | 5.86 (6.11) | 73.97 (74.02) | 78.84 (78.78) | 68.59 (69.61) | 74.47 (73.67) |
| KV3, BC-UQ keys | 5.56 (5.68) | 74.07 (73.17) | 77.80 (77.97) | 69.14 (67.17) | 75.27 (74.36) |
| W4g64 only | 5.65 | 74.20 | 78.02 | 69.30 | 75.28 |
| W4g64 KV4, BCQ keys | 5.82 (5.83) | 73.88 (73.74) | 78.89 (78.24) | 68.19 (69.22) | 74.57 (73.77) |
| W4g64 KV4, BC-UQ keys | 5.67 (5.63) | 74.03 (73.55) | 77.75 (77.75) | 69.30 (68.51) | 75.05 (74.38) |

FP16 matches exactly, the KV-only rows are at or below the paper's perplexity, the W4KV4
rows are within 0.04, and every zero-shot average is within 0.9. Raw output:
`results/hpc2_llama2-7b_prajna.log` and `results/hpc4_llama2-7b_prajna.log`.

![LLaMA2-7B perplexity and zero-shot vs paper](figures/fig5_llama2-7b.png)

**LLaMA2-7B ablations** (perplexity, FP16 = 5.47; raw output `results/hpc3_llama2-7b_prajna.log`):

| W4 weights only | PPL |
|---|---|
| BCQ g64, greedy init | 5.75 |
| BCQ g64, greedy init, 50 rounds | 5.75 |
| BCQ g32, greedy init | 5.67 |
| RTN g64 (= BC-UQ weights) | 5.68 |
| BCQ g64, init from BC-UQ (`w_bcq_init: uniform`) | 5.65 |

| Keys quantized | KV4 BCQ | KV4 BC-UQ | KV3 BCQ | KV3 BC-UQ |
|---|---|---|---|---|
| at `k_proj` (before RoPE, default) | 5.62 | 5.49 | 5.86 | 5.56 |
| after RoPE (`key_rope: post`) | 5.63 | 5.50 | 5.85 | 5.63 |
| paper | 5.70 | 5.51 | 6.11 | 5.68 |

On LLaMA2-7B, greedy-initialized BCQ weights converge to a worse optimum than plain RTN;
starting Algorithm 1 from the BC-UQ solution fixes this. OPT models keep the greedy
initialization, which already matches the paper. Quantizing keys before or after RoPE
changes perplexity by at most 0.07.

### Golden model

In float64 the LUT path equals dequantize-then-matmul to about 1e-12. With FP16 LUT
entries and an FP32 accumulator the relative error is 0.05–0.2 %, against about 0.03 %
for a plain FP16 GEMM. The FP16 BQU picks a neighbouring level for under 0.3 % of
elements (values within FP16 rounding of a decision boundary).

### RTL

39 of 39 checks pass bit-exact against the golden model: the FP units (about 240k
vectors each), LGU, one PE row in WS and OS-V, BQU, the KV-cache path
(BQU → cache → Q·Kᵀ and P·V) and the whole core in both dataflows.

### Synthesis (Yosys + ASAP7 RVT TT, 500 MHz, sum of blocks, excluding SRAM)

| Block | Ours (mm²) | Paper Table VII (mm²) |
|---|---|---|
| PE array (128 PEs × 32 RACs) | 0.725 | 0.459 |
| LGUs (32) | 0.085 | 0.017 |
| BQU | 0.047 | 0.014 |
| Weight FIFOs (32) | 0.070 | 0.030 |
| Accumulator adders | 0.016 | – |
| Total | 0.943 | 0.532 (incl. control) |

The open-source flow gives 1.8× the paper's area, mostly from unoptimized FP adders and a
fully parallel BQU (see [syn/README.md](syn/README.md)). Timing is not closed (no gate
sizing), and power is an OpenSTA estimate at default switching activity.

### Simulator (OPT-6.7B, 8192 input / 512 output tokens unless noted)

| Quantity | Assumed energies | Synthesis energies | Paper |
|---|---|---|---|
| Peak throughput, W4 / KV3 | 4.1 / 5.46 TOPS | same | 4.1 / 5.46 TOPS |
| Fig. 10 prefill WS / OS (4096 in) | 1.43 | same | 1.30 |
| Fig. 10 decode OS-V / OS (4096 in) | 1.52 | same | 1.49 |
| Fig. 10 decode OS-V / WS (4096 in) | 1.54 | same | 1.68 |
| Latency | 78.1 s | same | ~84 s (from Table VI) |
| Compute energy FPE / Omni-KV4 | 2.47 | 1.33 | 2.55 |
| Compute energy FIGLUT / Omni-KV4 | 1.21 | 1.00 | 1.46 |
| Total energy, Omni-KV4 vs FPE | −46 % | −39 % | −50 % |
| Total energy, Omni-KV4 vs FIGLUT | −45 % | −36 % | −38 % |
| Fig. 12 TOPS/W, Omni-KV4 / FIGLUT | 1.12–2.12× | 1.01–1.87× | 1.25–1.91× |

The cycle model is calibrated to Fig. 10 with two settings the paper does not state: fold
pipelining in WS and an OS-V partial-sum drain of 4 outputs per cycle. With synthesis
energies the compute saving is smaller than the paper's, because our RAC's FP32
accumulate costs about as much as an FP16 MAC. Details in [sim/README.md](sim/README.md).

## Differences from the paper

Where the paper is silent we made a choice and documented it in the relevant README.
The choices that affect reported numbers:

* **BCQ key calibration**: first token of each window always kept; offset fixed at the
  BC-UQ midpoint (see above).
* **W4 weights**: one (zp, α) set per output row per group of 64 input channels
  (`w_group_size: 64`), as in LUT-GEMM-style weight quantization.
* **Value groups**: `v_group_size: 64` in all configs. This equals one head vector on
  OPT-1.3B; on models with head dimension 128 it is finer than one scale per head.
* **LLaMA keys** are quantized before RoPE by default; the post-RoPE option is
  available and changes perplexity by at most 0.07.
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

Possible extensions beyond the paper (not implemented): elastic bit-planes per token,
head-parallel OS-V mapping for P·V in decode, bit-plane early exit in Q·Kᵀ, fixed-point
LUT entries with an integer RAC, RoPE-aware channel permutation for LUT groups and
AS-Bit, prompt-adapted key scales, rotation-based outlier removal combined with BC-UQ,
and latent-space KV compression combined with BC-UQ.
