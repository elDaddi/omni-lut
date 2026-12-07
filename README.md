# Omni-LUT reimplementation

A from-scratch reimplementation of **Omni-LUT: Energy-Efficient LUT-Based
Accelerator with Hardware-Aware KV Cache Quantization** (ISCA 2026). The paper
has no public code, so every part here is rebuilt from the paper's text and
checked against a number in the paper.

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
| **A** Software quantization | KV hook, BC-UQ / BCQ / AS-Bit, W4 weights, perplexity and zero-shot, bit-exact LUT golden model | `omnilut/`, `eval/`, `scripts/` |
| **B** Simulator | Analytical cycle + energy model of the array, FPE and FIGLUT baselines | `sim/`, `configs/sim/` |
| **C** RTL | PE/RAC, LGU, BQU, array, synthesis, checked against the golden model | not started |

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
`pyyaml`. Models and WikiText-2 are downloaded from Hugging Face on first use.
On CPU the scripts run in FP32; on CUDA they run in FP16. An 8 GB GPU fits
OPT-125m and OPT-1.3B. OPT-6.7B and LLaMA2-7B need ≥16 GB.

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
python scripts/ppl.py --config configs/a3_sink_opt125m.yaml  --log-every 20   # attention-sink study (not paper-faithful)
python scripts/ppl.py --config configs/a6_w4_opt1.3b.yaml    --log-every 20   # A6: W4 + KV, paper Table III rows

# one run from flags
python scripts/ppl.py --model facebook/opt-125m --kv omni --k-quant bcq \
    --v-quant bcuq --k-bits 3 --v-bits 3 --as-bit-frac 0.25 --max-chunks 4
```

The first calibrated run per model runs a calibration pass and caches it in
`results/calib_cache/` (~75 MB for OPT-125m, ~400 MB for OPT-1.3B). The pass
uses 16 random 2048-token windows of WikiText-2 train and keeps 256 key rows
per window, plus E[Q²] per channel. Later runs reuse the cache. A W4 model
gets its own cache file. `--save-params DIR` writes each config's per-layer key
parameters (zp, α, bits). `--calib-seqlen` changes the calibration window length.

KV config fields (YAML `kv_configs` entries or CLI flags):

| Field | Values |
|---|---|
| `mode` | `omni` (A2–A4) \| `uniform` (A1) \| `identity` \| `none` |
| `k_quant` | `bcq` \| `bcuq` (calibrated per channel) \| `bcuq_dyn` (A1-style check) \| `uniform` |
| `v_quant` | `bcuq` \| `uniform` |
| `k_encoder` | `greedy` (BEA, paper) \| `optimal` (nearest level) |
| `as_bit_frac` | fraction of key channels at `as_bit_high` (default `k_bits + 1`) |
| `as_bit_score` | `attention` (E[Q²]-weighted, paper) \| `mse` (ablation) |
| `v_group_size` | 64 = one scale per head vector (OPT) |
| `fp_first_tokens` | keep the first N tokens' K/V in full precision (default 0; study option) |

Weight fields (A6): `w_bits` (16 or 4), `w_quant` (`bcq`, the paper's
Algorithm 1 with offset, or `rtn`, which is the same as BC-UQ), and `w_group_size` (default 128; `null` = whole
row). Only the linear layers inside decoder blocks are quantized.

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
python scripts/zeroshot.py --config configs/a6_zeroshot_opt1.3b.yaml        # OPT-1.3B sweep (~1 h GPU)
python scripts/zeroshot.py --config configs/a6_zeroshot_opt6.7b.yaml        # paper rows, needs >=16 GB GPU
```

The script runs PIQA (acc_norm), WinoGrande (acc) and HellaSwag (acc_norm) with lm-eval,
0-shot, on the in-memory quantized model.

### Golden model of the LUT datapath (A5)

```
python -m pytest -q tests/test_golden_model.py
python scripts/export_test_vectors.py                          # -> results/test_vectors/<case>/
python scripts/export_test_vectors.py --lut fp16 --acc fp32 --out results/test_vectors
```

The golden model is a bit-exact Python model of the LGU and the PE/RAC units. It is the reference
the RTL must match. Each test-vector case holds hex files (activations, α,
zero points, signs, LUT entries, partial sums, outputs) and a `meta.json`.
Details: [omnilut/lut/README.md](omnilut/lut/README.md).

### Simulator (Track B)

```
python scripts/run_sim.py configs/sim/omni_opt6.7b.yaml        # per-layer tables + totals (KV4)
python scripts/run_sim.py configs/sim/omni_kv3_opt6.7b.yaml    # KV3
python scripts/sim_fig10.py                                    # WS vs OS vs OS-V (Fig. 10), calibrated
python scripts/sim_fig10.py --uncalibrated                     # same with code defaults
python scripts/sim_compare.py --all                            # vs FPE and FIGLUT (Table VI, Fig. 11, Fig. 12)
python -m pytest -q tests/test_sim.py
```

Per-event energies are in `configs/sim/energy_pratyush.yaml`. FP16 add and
multiply are our own values; the other entries are still literature placeholders.
Details: [sim/README.md](sim/README.md).

## Layout

```
configs/                 YAML sweep configs for Track A (a1_* … a6_*)
configs/sim/             simulator configs (model, workload, hardware calibration) and the energy table
eval/                    WikiText-2 loader and chunked perplexity
omnilut/                 Track A library
omnilut/patch_attention.py   forward hooks on k_proj / v_proj (OPT, Llama) that fake-quantize K and V
omnilut/runner.py        shared model loading, weight quantization and calibration cache
omnilut/quant/           quantizers: uniform, binary coding, BC-UQ, BCQ, per-channel keys + AS-Bit, W4 weights (README inside)
omnilut/calib/           calibration pass (key samples + E[Q²]) and per-layer key quantizer build/save/load
omnilut/lut/             A5 golden model: LGU, PE/RAC, whole-GEMM model, number formats (README inside)
sim/                     Track B simulator: workload, array dataflows, BQU, energy, FPE/FIGLUT baselines (README inside)
scripts/                 command-line entry points (ppl, diag_keys, zeroshot, export_test_vectors, run_sim, sim_fig10, sim_compare)
tests/                   unit tests (tiny random models, no download)
results/                 run outputs: *.jsonl, calib_cache/ (git-ignored), test_vectors/
```

## Results so far

All perplexities are WikiText-2 test with 2048-token chunks. Baselines from other papers are quoted from the paper, not rerun.

**FP baseline and naive uniform KV (A1, CPU, FP32)**

| Model | FP | Identity hook | K8V8 | K4V4 | K3V3 | K2V2 | Paper FP |
|---|---|---|---|---|---|---|---|
| OPT-125m | 27.66 | 27.66 | 27.66 | 28.40 | 32.84 | 222.60 | – |
| OPT-1.3B | 14.62 | 14.62 | 14.62 | 15.02 | 16.90 | 204.34 | 14.64 |

**Omni-LUT KV quantization, OPT-1.3B (paper Table II rows; GPU, FP16, AS-Bit 25 %, b_h = b+1)**

| Config | Ours (paper-faithful) | Ours, sink token in FP | Paper |
|---|---|---|---|
| KV4, BC-UQ keys | 14.84 | 14.74 | 14.81 |
| KV3, BC-UQ keys | 15.43 | 15.26 | 15.45 |
| KV4, BCQ keys | 16.53 | 15.04 | 14.74 |
| KV3, BCQ keys | 18.47 | 15.80 | 15.22 |

BC-UQ keys reproduce the paper. BCQ keys follow Algorithm 1 as written but
do not reach the paper's numbers. `scripts/diag_keys.py` traces most of the gap to the
attention-sink first token, where BCQ's error is about 2.3× that of uniform.
Keeping that token in full precision is an extra option (`fp_first_tokens`), not part
of the paper.

**W4 weights and zero-shot (A6)**: pending. The code is ready and the runs
have not been done. Paper Table III targets for OPT-1.3B are W4KV4-BCQ 15.19 and W4KV4-BC-UQ 15.23.

**Golden model (A5)**: in float64 the LUT path equals dequantize-then-matmul to
~1e-12. With FP16 LUT entries and an FP32 accumulator the relative error is 0.05–0.2 %,
against ~0.03 % for a plain FP16 GEMM.

**Simulator (Track B)**

| Quantity | Ours | Paper |
|---|---|---|
| Peak throughput, W4 / KV3 | 4.1 / 5.46 TOPS | 4.1 / 5.46 TOPS |
| Fig. 10: prefill WS / OS (calibrated) | 1.43 | 1.30 |
| Fig. 10: decode OS-V / OS | 1.52 | 1.49 |
| Fig. 10: decode OS-V / WS | 1.54 | 1.68 |
| OPT-6.7B, 8192 in / 512 out, latency | 78.1 s | ~84 s (from Table VI) |
| Compute energy FPE / Omni-KV4 | 2.47 | 2.55 |
| Compute energy FIGLUT / Omni-KV4 | 1.21 | 1.46 |
| Total energy, Omni-KV4 vs FPE | −44 % | −50 % |
| Total energy, Omni-KV4 vs FIGLUT | −42 % | −38 % |

The energy table is only partly filled, so only the ratios mean anything.

## Status and roadmap

| Milestone | Status |
|---|---|
| A1 perplexity + K/V hook | done |
| A2 BC-UQ values (bit-exact with uniform) | done |
| A3 calibrated BC-UQ / BCQ keys | done; BCQ gap to the paper documented |
| A4 AS-Bit | done; full Fig. 4 sweep pending |
| A5 bit-exact LUT golden model + test vectors | done; BQU golden form and real-tensor vectors pending |
| A6 W4 weights + zero-shot | code done, runs pending |
| B1 workload generator | done |
| B2 array dataflows, calibrated to Fig. 10 | done |
| B3 energy model | running; placeholder values to be replaced by own / synthesis values |
| B4 FPE and FIGLUT baselines | done |
| C1–C5 RTL + synthesis | not started |

Next steps:
1. A6 runs on OPT-1.3B (laptop GPU). Then OPT-6.7B / LLaMA2-7B on a ≥16 GB GPU:
   FP baseline, Table II and III rows, zero-shot.
2. AS-Bit Fig. 4 sweep. Then join Tracks A and B in an accuracy-vs-energy plot (Fig. 15).
3. Track C: PE/RAC, LGU and BQU in SystemVerilog, checked bit for bit against
   `results/test_vectors` in Verilator or Icarus. Then the 32×4 array, and synthesis at
   500 MHz (lab Synopsys, or Yosys + OpenROAD on ASAP7). The synthesis numbers replace
   the placeholder energies.
4. After the reproduction: attention-sink fix, rotation + BC-UQ, output-aware
   BCQ for keys, latent-space KV + BC-UQ.
