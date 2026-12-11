# Omni-LUT reimplementation

A from-scratch reimplementation of **Omni-LUT: Energy-Efficient LUT-Based
Accelerator with Hardware-Aware KV Cache Quantization** (ISCA 2026). The paper
has no public code, so every part here is rebuilt from the paper's text and
checked against a number in the paper.

**Status (10 Dec 2026): the reproduction is complete.** All three tracks run end to end on `main`:
the quantization software reproduces the paper's OPT-1.3B perplexities
(Table II and III) to within 0.11, the simulator reproduces the paper's
throughput and Fig. 10 ratios, and the Verilog datapath (LGU, PE/RAC, 32×4
array, BQU, KV-cache write path) passes 39 of 39 checks bit-exact against
the Python golden model and has been synthesized on ASAP7. OPT-6.7B
zero-shot (A6) matches the paper's Table II and III rows to within 0.5 on average.
LLaMA2-7B perplexity and zero-shot match too: FP16 exactly, the W4KV4 rows within
0.04 perplexity, and every zero-shot average within 0.9.

![OPT-1.3B perplexity vs paper](figures/fig1_ppl_opt1.3b.png)

## What Omni-LUT is

Omni-LUT runs both kinds of LLM matrix products on one LUT-based array:
activation × weight (AW-GEMM) and activation × activation in attention
(AA-GEMM: Q·Kᵀ and P·V). It has two halves:

* **KV cache quantization in binary-coding form.** Every quantized number is
  `zp + Σ sᵢ·αᵢ` with signs `sᵢ = ±1`, so it can be used by a lookup table.
  * Values: **BC-UQ**, uniform quantization written as bit-planes with
    power-of-two scales, computed online per token.
  * Keys: per channel, with parameters fitted offline. Either **BCQ** (free
    scales, the paper's Algorithm 1) or **BC-UQ**.
  * **AS-Bit**: the key channels with the largest query-weighted error
    reduction get one extra bit.
* **A LUT-based accelerator.** A 32×4 array of PEs, each with 32 RAC
  (read-accumulate) units. The **LGU** (LUT Generation Unit) scales 4
  activations by their α *before* building the table, so each row can have
  its own scale. The table is an 8-entry half-LUT that also covers the other
  8 entries by flipping the sign. The **BQU** (Binary Quantization Unit)
  encodes new K/V tokens into bit-planes online. The array uses the WS
  dataflow in prefill and OS-V (LUT broadcast + per-row weight FIFOs) in
  decode.

The work has three tracks:

| Track | What | Where |
|---|---|---|
| **A** Software quantization | KV hook, BC-UQ / BCQ / AS-Bit, W4 weights, perplexity and zero-shot, bit-exact LUT golden model (incl. BQU) | `omnilut/`, `eval/`, `scripts/`, `configs/` |
| **B** Simulator | Analytical cycle + energy model of the array, FPE and FIGLUT baselines, energies from our own synthesis | `sim/`, `configs/sim/` |
| **C** RTL | FP units, LGU, PE/RAC, 32×4 array, BQU, KV-cache path (Verilog, Icarus); Yosys + ASAP7 synthesis, DC/PrimeTime scripts | `rtl/`, `syn/` |

## Install

Windows (Anaconda Prompt) or Linux. Python 3.11.

```
conda create -n omnilut python=3.11 -y
conda activate omnilut
# NVIDIA GPU: CUDA build of PyTorch first (the default pip wheel is CPU-only)
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # should print True
python -m pytest -q tests                                     # unit tests, no download
```

`requirements.txt` holds torch, transformers, datasets, accelerate, pyyaml,
pytest and `lm_eval==0.4.13` (needed only for zero-shot). The simulator needs only
`pyyaml`; the figures also need `matplotlib`. Models and WikiText-2 are downloaded
from Hugging Face on first use. On CPU the scripts run in FP32; on CUDA they run
in FP16. An 8 GB GPU fits OPT-125m and OPT-1.3B. OPT-6.7B and LLaMA2-7B need ≥16 GB.

Extra tools, only for Track C:
* RTL simulation: **Icarus Verilog**. See [rtl/README.md](rtl/README.md).
* Synthesis: **Yosys**, **OpenSTA** and **7z** on Linux / WSL. See [syn/README.md](syn/README.md).

## How to run

Run everything from the repo root. Perplexity and zero-shot results are appended as
JSON lines to `results/*.jsonl` (git-ignored, so back them up).

### Perplexity (Track A: A1–A4, A6)

```
# quick debug, 4 chunks
python scripts/ppl.py --model facebook/opt-125m --max-chunks 4 --log-every 1

python scripts/ppl.py --config configs/a1_naive_uniform.yaml --log-every 20   # A1: FP, identity, uniform K/V 8/4/3/2
python scripts/ppl.py --config configs/a2_bcuq_check.yaml    --log-every 20   # A2: BC-UQ must equal uniform
python scripts/ppl.py --config configs/a3_omni_opt125m.yaml  --log-every 20   # A3/A4 on OPT-125m
python scripts/ppl.py --config configs/a3_omni_opt1.3b.yaml  --log-every 20   # paper Table II rows, OPT-1.3B
python scripts/ppl.py --config configs/a6_w4g64_opt1.3b.yaml --log-every 20   # paper Table III rows (W4 BCQ, group 64)
python scripts/ppl.py --config configs/a3_sink_opt125m.yaml  --log-every 20   # attention-sink study (not paper-faithful)
python scripts/ppl.py --config configs/hpc2_ppl_llama2-7b.yaml                # LLaMA2-7B FP16 + KV rows (>=16 GB GPU)
python scripts/ppl.py --config configs/hpc4_ppl_llama2-7b.yaml                # LLaMA2-7B W4KV4 rows (W4 init from BC-UQ)

# one run from flags
python scripts/ppl.py --model facebook/opt-125m --kv omni --k-quant bcq \
    --v-quant bcuq --k-bits 3 --v-bits 3 --as-bit-frac 0.25 --max-chunks 4
```

The first calibrated run per model runs a calibration pass and caches it in
`results/calib_cache/` (~75 MB for OPT-125m, ~400 MB for OPT-1.3B). The pass
uses 16 random 2048-token windows of WikiText-2 train and keeps 256 key rows
per window, always including position 0 of each window (`keep_first: 1`, the
default), plus E[Q²] per channel. Later runs reuse the cache. A W4 model gets
its own cache file. `--save-params DIR` writes each config's per-layer key
parameters (zp, α, bits). `--calib-seqlen`, `--calib-keep-first` and
`--calib-window-start` change the calibration sampling.

`configs/bcq_gap_*.yaml` are the runs used to pick those two calibration choices.

KV config fields (YAML `kv_configs` entries or CLI flags):

| Field | Values |
|---|---|
| `mode` | `omni` (A2–A4) \| `uniform` (A1) \| `identity` \| `none` |
| `k_quant` | `bcq` \| `bcuq` (calibrated per channel) \| `bcuq_dyn` (A1-style check) \| `uniform` \| `bcq_range` (study) |
| `v_quant` | `bcuq` \| `uniform` |
| `k_encoder` | `greedy` (BEA, paper) \| `optimal` (nearest level) |
| `bcq_offset` | BCQ keys: `mid` (default: offset fixed at the BC-UQ midpoint, Algorithm 1 updates α) \| `joint` \| `mean` |
| `bcq_init` | `greedy` (paper, default) \| `uniform` \| `best` |
| `as_bit_frac` | fraction of key channels at `as_bit_high` (default `k_bits + 1`) |
| `as_bit_score` | `attention` (E[Q²]-weighted, paper) \| `mse` (ablation) |
| `v_group_size` | 64 = one scale per head vector (OPT) |
| `fp_first_tokens` | keep the first N tokens' K/V in full precision (default 0; study option, not in the paper) |
| `key_rope` | `pre` (default: keys quantized at the `k_proj` output) \| `post` (after RoPE; Llama only) |

Weight fields (A6): `w_bits` (16 or 4), `w_quant` (`bcq`, the paper's
Algorithm 1 with offset, or `rtn`, which is the same as BC-UQ), and `w_group_size`
(the paper does not give it; we use 64, which matches the paper's W4 rows;
`null` = whole row), `w_bcq_init` (`greedy`, the default and Algorithm 1's own
init, used for OPT; `uniform` starts from the BC-UQ solution, used for LLaMA2-7B;
`best`) and `w_bcq_rounds` (default 20). Only the linear layers inside decoder
blocks are quantized.

### Key quantizer diagnosis

```
python scripts/diag_keys.py --model facebook/opt-125m --bits 3 4 [--per-layer]
```

This script prints, per layer, the key MSE on calibration and test keys, the
clipping rate, the error on the attention-sink token (position 0) and the
attention-logit error. Each number is given relative to the dynamic uniform
quantizer. It does not run a perplexity pass.

### Zero-shot accuracy (A6)

```
python scripts/zeroshot.py --model facebook/opt-125m --limit 100            # quick check
python scripts/zeroshot.py --config configs/a6_zeroshot_opt6.7b.yaml        # paper rows, needs >=16 GB GPU
python scripts/zeroshot.py --config configs/hpc2_zeroshot_llama2-7b.yaml    # LLaMA2-7B FP16 + KV rows
python scripts/zeroshot.py --config configs/hpc4_zeroshot_llama2-7b.yaml    # LLaMA2-7B W4 rows
```

The script runs PIQA (acc_norm), WinoGrande (acc) and HellaSwag (acc_norm) with lm-eval,
0-shot, on the in-memory quantized model.

### Golden model of the LUT datapath (A5)

```
python -m pytest -q tests/test_golden_model.py tests/test_bqu.py
python scripts/export_test_vectors.py                          # -> results/test_vectors/<case>/
python scripts/export_test_vectors.py --lut fp16 --acc fp32 --out results/test_vectors
```

The golden model is a bit-exact Python model of the LGU, the PE/RAC units and the
BQU. It is the reference the RTL must match. Each test-vector case holds hex
files (activations, α, zero points, signs, LUT entries, partial sums, outputs)
and a `meta.json`. Details: [omnilut/lut/README.md](omnilut/lut/README.md).

### Simulator (Track B)

```
python scripts/run_sim.py configs/sim/omni_opt6.7b.yaml        # per-layer tables + totals (KV4)
python scripts/run_sim.py configs/sim/omni_kv3_opt6.7b.yaml    # KV3
python scripts/sim_fig10.py                                    # WS vs OS vs OS-V (Fig. 10), calibrated
python scripts/sim_fig10.py --uncalibrated                     # same with code defaults
python scripts/sim_compare.py --all                            # vs FPE and FIGLUT (Table VI, Fig. 11, Fig. 12)
python scripts/sim_compare.py --all --energy configs/sim/energy_synth_asap7.yaml   # same with synthesis energies
python scripts/synth_to_energy.py                              # syn/results.json -> energy_synth_asap7.yaml
python -m pytest -q tests/test_sim.py
```

Two energy tables: `configs/sim/energy_pratyush.yaml` (our own assumed values,
100 mW static power) and `configs/sim/energy_synth_asap7.yaml` (per-event energies
from our ASAP7 synthesis power estimates). Details: [sim/README.md](sim/README.md).

### RTL (Track C)

```
python scripts/run_rtl_tests.py            # FP units, LGU, PE row, BQU, KV path, small (4x2x8) core
python scripts/run_rtl_tests.py --full     # + the full 32x4x32 array (~8 min more)
python scripts/run_rtl_tests.py --regen    # remake the test vectors first
```

Every line should say PASS. Details: [rtl/README.md](rtl/README.md).

### Synthesis (Track C, Linux / WSL)

```
python scripts/get_asap7.py          # once: ASAP7 RVT TT liberty -> syn/lib/
python scripts/run_synth.py          # ~4 min: syn/build/<block>/, syn/results.md / .json
python scripts/run_synth.py --emit-dc   # Synopsys DC + PrimeTime scripts in syn/dc/
```

Details: [syn/README.md](syn/README.md).

### Figures

```
python scripts/make_figures.py                         # all figures -> figures/
python scripts/make_figures.py --zeroshot-log job.out  # add zero-shot rows from a log
python scripts/fig_qkv.py                              # fig6: Q/K/V magnitudes (GPU, loads OPT-1.3B)
python scripts/ppl.py --config configs/fig4_asbit_opt.yaml   # data for fig7 (AS-Bit sweep)
```

`figures/` holds the PNGs and the CSV behind each one: OPT-1.3B perplexity,
OPT-6.7B zero-shot, core area, energy / TOPS/W vs FPE and FIGLUT, and LLaMA2-7B
perplexity and zero-shot (read from `results/hpc{2,3,4}_llama2-7b_prajna.log`).
fig6–fig10 follow the paper's Fig. 3, 4, 13, 14 and 15: Q/K/V magnitudes, AS-Bit
sensitivity, area efficiency (TOPS/mm²), end-to-end latency and energy, and
perplexity vs TOPS/W (simulator, see [sim/README.md](sim/README.md)).

## Layout

```
configs/                 YAML sweep configs for Track A (a1_* … a6_*, bcq_gap_*, hpc*_llama2-7b)
configs/sim/             simulator configs (model, workload, hardware calibration) and the energy tables
eval/                    WikiText-2 loader and chunked perplexity
omnilut/                 Track A library
omnilut/patch_attention.py   forward hooks on k_proj / v_proj (OPT, Llama) that fake-quantize K and V
omnilut/runner.py        shared model loading, weight quantization and calibration cache
omnilut/quant/           quantizers: uniform, binary coding, BC-UQ, BCQ, per-channel keys + AS-Bit, W4 weights (README inside)
omnilut/calib/           calibration pass (key samples + E[Q²]) and per-layer key quantizer build/save/load
omnilut/lut/             A5 golden model: LGU, PE/RAC, BQU, whole-GEMM model, number formats (README inside)
sim/                     Track B simulator: workload, array dataflows, BQU, energy, FPE/FIGLUT baselines (README inside)
rtl/                     Track C Verilog: fp/, lut/ (LGU, PE, RAC), array/, bqu/, baseline/ (FPE PE, FIGLUT LGU), tb/ (README inside)
syn/                     Yosys + ASAP7 synthesis flow, wrappers, DC/PT scripts, results.md / .json (README inside)
scripts/                 command-line entry points (ppl, zeroshot, diag_keys, test vectors, sim, RTL tests, synthesis, figures)
tests/                   unit tests (tiny random models, no download)
figures/                 result figures vs the paper (PNG + CSV)
results/                 run outputs: *.jsonl, calib_cache/ (git-ignored), test_vectors/
```

## Results

All perplexities are WikiText-2 test with 2048-token chunks. Baselines from other
papers are quoted from the paper, not rerun.

**FP baseline and naive uniform KV (A1, CPU, FP32)**

| Model | FP | Identity hook | K8V8 | K4V4 | K3V3 | K2V2 | Paper FP |
|---|---|---|---|---|---|---|---|
| OPT-125m | 27.66 | 27.66 | 27.66 | 28.40 | 32.84 | 222.60 | – |
| OPT-1.3B | 14.62 | 14.62 | 14.62 | 15.02 | 16.90 | 204.34 | 14.64 |

**Omni-LUT quantization, OPT-1.3B (paper Table II and III rows; GPU, FP16, AS-Bit 25 %, b_h = b+1)**

| Config | Ours | Paper |
|---|---|---|
| KV4, BCQ keys | 14.73 | 14.74 |
| KV4, BC-UQ keys | 14.76 | 14.81 |
| KV3, BCQ keys | 15.27 | 15.22 |
| KV3, BC-UQ keys | 15.25 | 15.45 |
| W4g64 KV4, BCQ keys | 15.30 | 15.19 |
| W4g64 KV4, BC-UQ keys | 15.12 | 15.23 |

All six rows are within 0.11 of the paper. The paper leaves two details of BCQ
key calibration open; our choices are the defaults: the calibration sample always
keeps the first token of each window (`keep_first: 1`), and Algorithm 1 fixes the
key offset at the BC-UQ midpoint and fits only the scales α (`bcq_offset: mid`).

**Zero-shot, OPT-6.7B (A6; IITB Prajna cluster, one L40S, FP16, lm-eval 0.4.13, full test sets)**

Ours (paper in brackets). PIQA and HellaSwag are acc_norm, WinoGrande is acc.

| Config | PIQA | WinoGrande | HellaSwag | Avg | Paper avg |
|---|---|---|---|---|---|
| FP16 | 76.77 (76.5) | 65.67 (65.35) | 67.14 (67.18) | 69.86 | 69.68 |
| KV4, BCQ keys | 76.71 (76.28) | 64.72 (64.96) | 66.22 (66.35) | 69.22 | 69.20 |
| KV4, BC-UQ keys | 77.26 (76.71) | 65.27 (64.56) | 67.06 (66.87) | 69.86 | 69.38 |
| KV3, BCQ keys | 75.95 (76.33) | 63.46 (64.09) | 64.92 (64.64) | 68.11 | 68.35 |
| KV3, BC-UQ keys | 76.17 (76.12) | 64.88 (64.64) | 66.63 (66.09) | 69.23 | 68.95 |
| W4g64 only | 76.06 | 65.90 | 65.47 | 69.14 | – |
| W4g64 KV4, BCQ keys | 75.95 (76.39) | 64.72 (63.62) | 64.53 (65.07) | 68.40 | 68.36 |
| W4g64 KV4, BC-UQ keys | 76.12 (76.06) | 65.04 (65.04) | 65.33 (65.97) | 68.83 | 69.02 |

Every row's three-task average is within 0.5 of the paper's, and all 21 paper numbers are within 1.1 points (largest gap: W4KV4 BCQ WinoGrande, +1.10). The standard error is about ±1.3 points on WinoGrande (1,267 examples) and ±1 on PIQA, so the remaining gaps are within noise. Raw lines: `results/a6_zeroshot_opt6.7b_prajna.log`.

![OPT-6.7B zero-shot vs paper](figures/fig2_zeroshot_opt6.7b.png)

**LLaMA2-7B (Tables II and III; Prajna, one L40S, FP16)**

Perplexity is WikiText-2 (2048-token chunks); zero-shot is the three-task average of PIQA acc_norm, WinoGrande acc and HellaSwag acc_norm. Paper in brackets. Keys are quantized at the `k_proj` output, i.e. before RoPE. On LLaMA2-7B the W4 rows start BCQ from the BC-UQ solution (`w_bcq_init: uniform`, see below).

| Config | PPL | Zero-shot avg | PIQA | WinoGrande | HellaSwag |
|---|---|---|---|---|---|
| FP16 | 5.47 (5.47) | 74.75 (74.73) | 78.73 (79.05) | 69.38 (69.14) | 76.13 (75.99) |
| KV4, BCQ keys | 5.62 (5.70) | 74.56 (74.80) | 79.27 (79.00) | 68.98 (70.17) | 75.42 (75.23) |
| KV4, BC-UQ keys | 5.49 (5.51) | 74.47 (74.20) | 78.40 (78.51) | 68.82 (68.11) | 76.19 (75.99) |
| KV3, BCQ keys | 5.86 (6.11) | 73.97 (74.02) | 78.84 (78.78) | 68.59 (69.61) | 74.47 (73.67) |
| KV3, BC-UQ keys | 5.56 (5.68) | 74.07 (73.17) | 77.80 (77.97) | 69.14 (67.17) | 75.27 (74.36) |
| W4g64 only | 5.65 | 74.20 | 78.02 | 69.30 | 75.28 |
| W4g64 KV4, BCQ keys | 5.82 (5.83) | 73.88 (73.74) | 78.89 (78.24) | 68.19 (69.22) | 74.57 (73.77) |
| W4g64 KV4, BC-UQ keys | 5.67 (5.63) | 74.03 (73.55) | 77.75 (77.75) | 69.30 (68.51) | 75.05 (74.38) |

FP16 matches exactly, all four KV-only rows are at or below the paper's perplexity, and the W4KV4 rows are within 0.04 (BCQ 5.82 vs 5.83, BC-UQ 5.67 vs 5.63). Every zero-shot average is within 0.9 of the paper's (largest: KV3 BC-UQ, +0.90). Raw lines: `results/hpc2_llama2-7b_prajna.log`, W4 rows `results/hpc4_llama2-7b_prajna.log`.

![LLaMA2-7B perplexity and zero-shot vs paper](figures/fig5_llama2-7b.png)

Follow-up on LLaMA2-7B (perplexity; FP16 5.47):

| W4 only (no KV quantization) | PPL | Cost vs FP16 |
|---|---|---|
| BCQ g64, greedy init (code default) | 5.75 | +0.27 |
| BCQ g64, greedy init, 50 rounds | 5.75 | +0.27 |
| BCQ g32, greedy init | 5.67 | +0.20 |
| RTN g64 (= BC-UQ weights) | 5.68 | +0.21 |
| BCQ g64, init from BC-UQ (`w_bcq_init: uniform`) | 5.65 | +0.18 |

| Keys quantized | KV4 BCQ | KV4 BC-UQ | KV3 BCQ | KV3 BC-UQ |
|---|---|---|---|---|
| at `k_proj` (before RoPE, default) | 5.62 | 5.49 | 5.86 | 5.56 |
| after RoPE (`key_rope: post`) | 5.63 | 5.50 | 5.85 | 5.63 |
| paper | 5.70 | 5.51 | 6.11 | 5.68 |

Greedy-initialized BCQ weights land in a worse local optimum than plain RTN on LLaMA2-7B; starting Algorithm 1 from the BC-UQ solution fixes that (the paper implies about +0.12 for W4), so the LLaMA2-7B W4 rows above use it. OPT keeps greedy init, which already matches the paper there. Where the keys are quantized (before or after RoPE) changes perplexity by at most 0.07. Raw lines: `results/hpc3_llama2-7b_prajna.log`.

**Golden model (A5)**: in float64 the LUT path equals dequantize-then-matmul to
~1e-12. With FP16 LUT entries and an FP32 accumulator the relative error is 0.05–0.2 %,
against ~0.03 % for a plain FP16 GEMM. The FP16 BQU picks the neighbouring level
for under 0.3 % of elements (values within FP16 rounding of a decision boundary).

**RTL (C1–C3)**: 39 of 39 checks pass bit-exact against the golden model: FP units
(~240k vectors each), LGU, one PE row in WS and OS-V, BQU, the KV-cache path
(BQU → cache → Q·Kᵀ and P·V) and the whole core in both dataflows.

**Synthesis (C4–C4b, Yosys + ASAP7 RVT TT, 500 MHz, sum of blocks, no SRAM)**

| Part | Ours (mm²) | Paper Table VII (mm²) |
|---|---|---|
| PE array (128 PEs × 32 RACs) | 0.725 | 0.459 |
| LGUs (32) | 0.085 | 0.017 |
| BQU | 0.047 | 0.014 |
| Weight FIFOs (32) | 0.070 | 0.030 |
| Accumulator adders | 0.016 | – |
| Total | 0.943 | 0.532 (incl. control) |

1.8× the paper, mostly from unoptimized FP adders and a fully parallel BQU (see
[syn/README.md](syn/README.md)). Timing is not met yet (no gate sizing), and power
is an OpenSTA estimate at default activity.

**Simulator (Track B), OPT-6.7B, 8192 in / 512 out where it applies**

| Quantity | Ours, assumed energies | Ours, synthesis energies | Paper |
|---|---|---|---|
| Peak throughput, W4 / KV3 | 4.1 / 5.46 TOPS | same | 4.1 / 5.46 TOPS |
| Fig. 10: prefill WS / OS | 1.43 | same | 1.30 |
| Fig. 10: decode OS-V / OS | 1.52 | same | 1.49 |
| Fig. 10: decode OS-V / WS | 1.54 | same | 1.68 |
| Latency | 78.1 s | same | ~84 s (from Table VI) |
| Compute energy FPE / Omni-KV4 | 2.47 | 1.33 | 2.55 |
| Compute energy FIGLUT / Omni-KV4 | 1.21 | 1.00 | 1.46 |
| Total energy, Omni-KV4 vs FPE | −46 % | −39 % | −50 % |
| Total energy, Omni-KV4 vs FIGLUT | −45 % | −36 % | −38 % |
| Fig. 12 TOPS/W Omni-KV4 / FIGLUT | 1.12–2.12× | 1.01–1.87× | 1.25–1.91× |

The cycle model is calibrated to Fig. 10. Two settings the paper does not state are
our assumptions: fold pipelining in WS, and an OS-V partial-sum drain of
**4 outputs per cycle** (`psum_drain_per_cycle = 4`). The RTL drains 128 per cycle
through the psum chain, so the RTL is faster here than the simulator. With synthesis
energies the compute saving is smaller than the paper's, because our RAC's FP32
accumulate add costs about as much as an FP16 MAC (details in
[sim/README.md](sim/README.md)).

## Status and roadmap

| Milestone | Status |
|---|---|
| A1 perplexity + K/V hook | done |
| A2 BC-UQ values (bit-exact with uniform) | done |
| A3 calibrated BC-UQ / BCQ keys | done; matches paper Table II |
| A4 AS-Bit | done; full Fig. 4 sweep pending |
| A5 bit-exact LUT golden model (LGU, PE/RAC, BQU) + test vectors | done |
| A6 W4 weights + zero-shot | done: OPT-1.3B PPL matches Table III; OPT-6.7B zero-shot and LLaMA2-7B PPL + zero-shot match Tables II/III |
| B1 workload generator | done |
| B2 array dataflows, calibrated to Fig. 10 | done |
| B3 energy model | done: assumed energies and ASAP7 synthesis energies |
| B4 FPE and FIGLUT baselines | done (synthesized in the same flow) |
| C1 FP units, LGU, PE/RAC | done, bit-exact |
| C2 32×4 array, WS + OS-V control | done, bit-exact |
| C3 BQU + KV-cache write path | done, bit-exact |
| C4 synthesis (Yosys + ASAP7), C4b zero point folded into the LGU | done; 0.94 mm² |
| C5 timing closure, activity-based power (DC / PrimeTime) | scripts ready, not run |

What is not done: the area is 1.8× the paper's with the open-source flow, and
there is no place and route and no power from simulated switching activity.

Next steps:
1. C5: DC + PrimeTime with real switching activity; optimized FP adders, a
   plane-serial BQU and shallower FIFOs to close the area gap.
2. AS-Bit Fig. 4 sweep. Then join Tracks A and B in an accuracy-vs-energy plot (Fig. 15).
3. Extensions beyond the paper (proposed, not started), in ranked order:
   E1 elastic bit-planes per token (sink token in 8 planes, recent window b+1,
   older tokens drop LSB planes); E2 head-parallel OS-V mapping for P·V in decode;
   E3 certified bit-plane early exit in Q·Kᵀ; E4 fixed-point LUT entries with an
   integer RAC; E5 RoPE-aware channel permutation for LUT groups and AS-Bit;
   E6 prompt-adapted key scales. Also: rotation + BC-UQ, output-aware BCQ for keys,
   latent-space KV + BC-UQ.
