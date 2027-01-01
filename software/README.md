# Track A: software

Quantization software and the bit-exact golden model, in Python (PyTorch and Hugging Face
models). Run every command from the repository root; perplexity and zero-shot results are
appended as JSON lines to `results/*.jsonl`.

```
software/
  omnilut/               Python package
    patch_attention.py     forward hooks on k_proj / v_proj (OPT, LLaMA) that fake-quantize K and V
    rope_tap.py            keys after RoPE (LLaMA)
    runner.py              model loading, weight quantization, calibration cache
    quant/                 quantizers: uniform, binary coding, BC-UQ, BCQ, per-channel keys + AS-Bit, W4 weights
    calib/                 calibration pass and per-layer key quantizer build / save / load
    eval/                  WikiText-2 loader and chunked perplexity
    lut/                   golden model: LGU, PE/RAC, BQU, whole-GEMM model, number formats
    elastic.py, s4.py      extension E1: bit-planes by token position; search for its policy
    early_exit.py          extension E2: score bounds that decide which value rows are skipped
  configs/               YAML experiment configs (perplexity, zero-shot, ablations, LLaMA2-7B)
  scripts/               ppl.py, zeroshot.py, diag_keys.py, fig_qkv.py; extension scripts (see Extensions)
  tests/                 unit tests (tiny random models, no download)
```

[omnilut/quant/](omnilut/quant/README.md) and [omnilut/lut/](omnilut/lut/README.md) have
their own READMEs.

```
python -m pytest -q software/tests
```

## Usage

### Perplexity

```
# quick check, 4 chunks
python software/scripts/ppl.py --model facebook/opt-125m --max-chunks 4 --log-every 1

python software/scripts/ppl.py --config software/configs/a1_naive_uniform.yaml   # FP16, identity hook, uniform K/V 8/4/3/2
python software/scripts/ppl.py --config software/configs/a2_bcuq_check.yaml      # BC-UQ must equal uniform
python software/scripts/ppl.py --config software/configs/a3_omni_opt125m.yaml    # Omni-LUT quantizers on OPT-125m
python software/scripts/ppl.py --config software/configs/a3_omni_opt1.3b.yaml    # paper Table II rows, OPT-1.3B
python software/scripts/ppl.py --config software/configs/w4_comp_opt1.3b.yaml    # paper Table III rows (W4 BCQ, compensated fit, ~1 h on a laptop GPU)
python software/scripts/ppl.py --config software/configs/a3_sink_opt125m.yaml    # attention-sink study (beyond the paper)
python software/scripts/ppl.py --config software/configs/hpc2_ppl_llama2-7b.yaml     # LLaMA2-7B FP16 row
python software/scripts/ppl.py --config software/configs/hpc5_ppl_llama2-7b_kv.yaml  # LLaMA2-7B KV rows (post-RoPE keys)
python software/scripts/ppl.py --config software/configs/w4_comp_ppl_llama2-7b.yaml  # LLaMA2-7B W4 rows (compensated fit + scale tuning, ~3 h fit)

# a single configuration from flags
python software/scripts/ppl.py --model facebook/opt-125m --kv omni --k-quant bcq \
    --v-quant bcuq --k-bits 3 --v-bits 3 --as-bit-frac 0.25 --max-chunks 4
```

**Calibration.** The first calibrated run for a model collects key statistics and
caches them in `results/calib_cache/` (about 75 MB for OPT-125m, 400 MB for OPT-1.3B).
The pass uses 16 random 2048-token windows of WikiText-2 train and keeps 256 key rows
per window, always including position 0 of each window (`keep_first: 1`), plus E[Q²]
per channel. Later runs reuse the cache; a W4 model gets its own cache file.
`--save-params DIR` writes each configuration's per-layer key parameters (zp, α, bits).
`--calib-seqlen`, `--calib-keep-first` and `--calib-window-start` change the sampling;
`software/configs/bcq_gap_*.yaml` are the ablations behind the default calibration settings.

**KV configuration fields** (YAML `kv_configs` entries or CLI flags):

| Field | Values |
|---|---|
| `mode` | `omni` \| `uniform` \| `identity` \| `none` |
| `k_quant` | `bcq` \| `bcuq` (calibrated per channel) \| `bcuq_dyn` \| `uniform` \| `bcq_range` |
| `v_quant` | `bcuq` \| `uniform` \| `none` |
| `k_encoder` | `greedy` (BEA, as in the paper) \| `optimal` (nearest level) |
| `bcq_offset` | BCQ keys: `mid` (default; offset fixed at the BC-UQ midpoint, Algorithm 1 fits α) \| `joint` \| `mean` |
| `bcq_init` | `greedy` (default, as in the paper) \| `uniform` (start from the BC-UQ scales) \| `best` (better of both, nearest level) \| `best_bea` (better of both through the greedy encoder); [comparison](../EXTENSIONS.md#bcq-keys-the-starting-point-of-the-fit) |
| `as_bit_frac` | fraction of key channels at `as_bit_high` (default `k_bits + 1`) |
| `as_bit_score` | `attention` (E[Q²]-weighted, as in the paper) \| `mse` |
| `v_group_size` | value group size; set it to the head dimension (64 on OPT-1.3B, 128 on OPT-6.7B / LLaMA2-7B) for one scale per head vector, as the BQU does |
| `fp_first_tokens` | keep the first N tokens' K/V in full precision (default 0; not in the paper) |
| `key_rope` | `pre` (code default; keys quantized at the `k_proj` output) \| `post` (after RoPE, what the LUT Q·Kᵀ reads; used for the reported LLaMA KV rows) |

**Weight fields:** `w_bits` (16 or 4); `w_quant` (`bcq`, Algorithm 1 with offset, or
`rtn`, which equals BC-UQ); `w_scale_dir` (`out`, the code default: one (zp, α) set per
output row per group of input channels, LUT-GEMM style; `in`: one set per input channel
per block of output channels, the direction the LGU applies);
`w_group_size` (`null` with `in` = one set for all outputs, the paper's layout and the one the
hardware uses); `w_fit` (`plain`, the code default: least weight error, no data needed; `comp`:
least error of the layer's output, see "W4 weight fit" below); `w_nsamples` / `w_seqlen` (calibration
windows of `comp`, 128 × 2048 tokens of WikiText-2 train);
`w_damp` (damping of H, default 0.01); `w_refine` (extra passes that refit every channel given all
others, default 0); `w_tune` / `w_tune_lr` (windows and step size of the final scale tuning, default
0 = off); `w_bcq_init` (`greedy`, the default and Algorithm 1's own
initialization; `uniform` starts from the BC-UQ solution; `best`); `w_bcq_rounds`
(default 20). Only the linear layers inside decoder blocks are quantized.

### Zero-shot accuracy

```
python software/scripts/zeroshot.py --model facebook/opt-125m --limit 100         # quick check
python software/scripts/zeroshot.py --config software/configs/a6_zeroshot_opt6.7b.yaml     # OPT-6.7B paper rows
python software/scripts/zeroshot.py --config software/configs/hpc2_zeroshot_llama2-7b.yaml # LLaMA2-7B FP16 row
python software/scripts/zeroshot.py --config software/configs/hpc5_zs_llama2-7b_kv.yaml     # LLaMA2-7B KV rows (post-RoPE keys)
python software/scripts/zeroshot.py --config software/configs/w4_comp_zs_opt6.7b.yaml      # OPT-6.7B W4 rows, compensated fit
python software/scripts/zeroshot.py --config software/configs/w4_comp_zs_llama2-7b.yaml    # LLaMA2-7B W4 rows, compensated fit + scale tuning
```

PIQA (acc_norm), WinoGrande (acc) and HellaSwag (acc_norm), 0-shot, with lm-eval on
the in-memory quantized model.

### Key quantizer diagnostics

```
python software/scripts/diag_keys.py --model facebook/opt-125m --bits 3 4 [--per-layer]
```

Prints per layer the key MSE on calibration and test keys, the clipping rate, the
error on the attention-sink token and the attention-logit error, each relative to a
dynamic uniform quantizer.

### Golden model of the LUT datapath

```
python -m pytest -q software/tests/test_golden_model.py software/tests/test_bqu.py
```

A bit-exact Python model of the LGU, PE/RAC units and BQU; it is the reference the RTL
must match. The RTL test vectors are exported from it (see
[hardware/README.md](../hardware/README.md)). Details in [omnilut/lut/README.md](omnilut/lut/README.md).

### Extensions (this branch)

Results are in [EXTENSIONS.md](../EXTENSIONS.md) and
[results/extensions/](../results/extensions/README.md). Configs and scripts keep the names used during
the study; the code name is in brackets.

```
# E1 elastic bit-planes (e1)
python software/scripts/ppl.py --config software/configs/e1_e7_opt1.3b.yaml              # hand-set policy
python software/scripts/ppl.py --config software/configs/s3_static_opt1.3b.yaml          # extra bits per layer, for comparison
python software/scripts/ppl.py --config software/configs/s3_heads_opt1.3b.yaml           # extra bits per head, for comparison
python software/scripts/s4_search.py software/configs/s4_e1_opt1.3b.yaml                 # auto-tuned policy (s4)
python software/scripts/s4_search.py software/configs/e1_search_run_opt1.3b.yaml         # the search with whole-run limits (also _opt6.7b, _llama2-7b)
python software/scripts/attention_by_position.py                                         # attention by token position

# E2 value-row skipping (e3)
python software/scripts/ppl.py --config software/configs/e3_vskip_asbit50_opt1.3b.yaml
python software/scripts/ppl.py --config software/configs/e1e3_opt1.3b.yaml               # E1 and E2 together
python software/scripts/ppl.py --config software/configs/hpc14_e2_opt6.7b.yaml            # E2 alone, OPT-6.7B (E1 alone: hpc14_e1_opt6.7b.yaml)
python software/scripts/ppl.py --config software/configs/hpc18_opt13_e2.yaml                # E2 against its simple version (hpc18_opt67_e2, hpc18_llama_e2: larger models)
python software/scripts/ppl.py --config software/configs/e2_final_llama3-8b.yaml --dtype bf16  # simple version on newer models (e2_final_*)
python software/scripts/zeroshot.py --config software/configs/hpc14zs_e1e2_opt6.7b.yaml   # E1 and E2, zero-shot, OPT-6.7B
python software/scripts/e3_exit_stats.py                                                 # how many tokens the bound decides

# E3 integer LUT (e4): error on real tensors
python software/scripts/e4_accuracy.py
python software/scripts/ppl.py --config software/configs/e4_ppl_opt1.3b.yaml  # E3: perplexity with FP16 and integer tables, about 1 h per row on a laptop GPU
python software/scripts/ppl.py --config software/configs/hpc18_opt67_e3.yaml  # the same on OPT-6.7B, with and without E1 + E2 (hpc18_llama_e3: LLaMA2-7B; hpc18_opt13_e3: E1 + E2 on OPT-1.3B)
python software/scripts/ppl.py --config software/configs/hpc18_opt67_w4.yaml  # the same with W4 weights, weight layers on the tables too (hpc18_opt13_w4, hpc18_llama_w4)
python software/scripts/e3_lut_formats.py                                                # other formats for the entries
python software/scripts/e3_lut_stats.py                                                  # size of the entries

# BCQ keys with other starting points of the fit
python software/scripts/ppl.py --config software/configs/bcq_start_opt1.3b.yaml
python software/scripts/key_start_stats.py --model facebook/opt-1.3b                     # key error per starting point

# wider key range (e6_fixed): factor picked on validation, then tested
python software/scripts/ppl.py --config software/configs/e6v_val_opt1.3b.yaml
python software/scripts/ppl.py --config software/configs/e6v_test_opt1.3b.yaml
```

Ideas that did not pay off have their own configs: `e6_*`, `e6b_*`, `e6c_*` (key scales adapted to the
prompt), `e7p3_*` (value clipping), `e9_e10_*` (outlier slots and mantissa-limited scales) and `e10_hw_*`.
E4 (batched decode) changes only the hardware schedule and has no software part.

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
| W4 only | 15.08 | – |
| W4 KV4, BCQ keys | 15.16 | 15.19 |
| W4 KV4, BC-UQ keys | 15.22 | 15.23 |

Every row is within 0.05 of the paper, except KV3 BC-UQ, which is 0.20 better. W4 is BCQ
with one (zp, α) set per input channel for all outputs (`w_scale_dir: in`,
`w_group_size: null`, `w_fit: comp`). Raw output of the W4 rows: `results/w4_comp_opt1.3b.log`.
The KV-only rows come from `a3_omni_opt1.3b.yaml`. The paper leaves two details of BCQ key
calibration open; our defaults are to always keep the first token of each calibration
window (`keep_first: 1`) and to fix the key offset at the BC-UQ midpoint while
Algorithm 1 fits the scales α (`bcq_offset: mid`).

**W4 weight fit.** The paper gives every input channel one set of scales, shared by all outputs,
so that one LUT serves the whole array in decode. It cites ShiftAddLLM for this layout. A column
of 2048 to 8192 weights with 16 levels has a visible weight error, so the fit follows
ShiftAddLLM's idea and minimises the error of the layer's output instead
(`omnilut/quant/compensate.py`):

1. Run 128 calibration windows through the model and collect H = XᵀX, the correlation of the
   layer's inputs X.
2. Take the input channels one at a time, the most active first. Fit zp and α to the channel's
   weights with Algorithm 1 and quantize them.
3. Correct the weights of the channels still to come so that they cancel the error just made,
   using H.

The result has the same 4-bit planes and the same number of scales; only the values differ.
`tests/test_compensate.py` checks that the output error falls, that the format is unchanged, and
that nothing changes when the inputs are uncorrelated (then there is nothing to compensate).

Two optional steps follow on LLaMA2-7B. The OPT rows match the paper without them.

4. **Refits** (`w_refine: 3`): go over all channels again and refit each one given all the others.
5. **Scale tuning** (`w_tune: 1024`, `omnilut/quant/scale_tune.py`): keep every 4-bit code and
   adjust only the scales of all layers together, so that the next-token probabilities come
   closer to those of the FP16 model. It uses 1024 windows of WikiText-2 training text and
   the FP16 model's own output as the target.

The setting was chosen on the WikiText-2 validation split with
`software/configs/w4_refit_search_llama2-7b.yaml` and `software/scripts/pick_weight_fit.py`. Only
the chosen setting was then measured on the test split.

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
| KV4, BCQ keys | 76.44 (76.28) | 65.19 (64.96) | 66.30 (66.35) | 69.31 | 69.20 |
| KV4, BC-UQ keys | 76.66 (76.71) | 64.64 (64.56) | 66.61 (66.87) | 69.30 | 69.38 |
| KV3, BCQ keys | 76.22 (76.33) | 63.38 (64.09) | 64.97 (64.64) | 68.19 | 68.35 |
| KV3, BC-UQ keys | 76.39 (76.12) | 63.69 (64.64) | 66.46 (66.09) | 68.85 | 68.95 |
| W4 only | 76.17 | 64.25 | 66.12 | 68.85 | – |
| W4 KV4, BCQ keys | 76.55 (76.39) | 63.85 (63.62) | 65.10 (65.07) | 68.50 | 68.36 |
| W4 KV4, BC-UQ keys | 76.39 (76.06) | 65.04 (65.04) | 65.87 (65.97) | 69.10 | 69.02 |

Values use one scale per token per head vector (`v_group_size: 128`, head dimension 128),
as the BQU does. The W4 rows have one scale set per input channel for all outputs, as in the
hardware, with the compensated fit. Every three-task average is within 0.2 of the paper, and
every individual score within 1 point. The standard error is about ±1.3
points on WinoGrande (1,267 examples) and ±1 on PIQA. Raw output:
`results/a6_zeroshot_opt6.7b_prajna.log` (FP16), `results/hpc5_opt6.7b_prajna.log` (KV rows)
and `results/w4_comp_opt6.7b_prajna.log` (W4 rows).

![OPT-6.7B zero-shot vs paper](../results/figures/fig2_zeroshot_opt6.7b.png)

### LLaMA2-7B (Tables II and III; FP16; one L40S, W4 rows one A40)

Perplexity on WikiText-2; zero-shot is the three-task average (PIQA acc_norm, WinoGrande
acc, HellaSwag acc_norm). Paper in brackets. Keys are quantized after RoPE
(`key_rope: post`, what the LUT Q·Kᵀ reads) with one value scale per head vector
(`v_group_size: 128`). The W4 rows have one scale set per input channel for all outputs, with the
compensated fit, refits and scale tuning (steps 1 to 5 of the [W4 weight
fit](#opt-13b-perplexity-tables-ii-and-iii-gpu-fp16)); per channel, Algorithm 1 takes the better of
its greedy and BC-UQ starts (`w_bcq_init: best`).

| Configuration | PPL | Zero-shot avg | PIQA | WinoGrande | HellaSwag |
|---|---|---|---|---|---|
| FP16 | 5.47 (5.47) | 74.75 (74.73) | 78.73 (79.05) | 69.38 (69.14) | 76.13 (75.99) |
| KV4, BCQ keys | 5.63 (5.70) | 74.52 (74.80) | 79.11 (79.00) | 69.22 (70.17) | 75.23 (75.23) |
| KV4, BC-UQ keys | 5.50 (5.51) | 74.42 (74.20) | 78.13 (78.51) | 69.06 (68.11) | 76.08 (75.99) |
| KV3, BCQ keys | 5.88 (6.11) | 73.72 (74.02) | 79.00 (78.78) | 68.19 (69.61) | 73.96 (73.67) |
| KV3, BC-UQ keys | 5.65 (5.68) | 73.58 (73.17) | 78.24 (77.97) | 67.64 (67.17) | 74.87 (74.36) |
| W4 only | 5.63 | 73.86 | 78.56 | 68.11 | 74.90 |
| W4 KV4, BCQ keys | 5.74 (5.83) | 73.82 (73.74) | 78.84 (78.24) | 68.19 (69.22) | 74.43 (73.77) |
| W4 KV4, BC-UQ keys | 5.62 (5.63) | 73.19 (73.55) | 78.24 (77.75) | 66.69 (68.51) | 74.63 (74.38) |

FP16 matches exactly, every quantized row is at or below the paper's perplexity, and every
zero-shot average is within 0.45. The W4 KV4 averages are 0.08 above (BCQ keys) and 0.36 below
(BC-UQ keys) the paper; the largest single difference is WinoGrande with BC-UQ keys, 1.8 points
below (standard error about ±1.3). The paper does not describe its weight fit, so its W4 rows may
use less or other calibration data than ours. Raw output:
`results/hpc2_llama2-7b_prajna.log` (FP16), `results/hpc5_llama2-7b_prajna.log` (KV rows)
and `results/w4_tuned_llama2-7b_prajna.log` (W4 rows).

![LLaMA2-7B perplexity and zero-shot vs paper](../results/figures/fig5_llama2-7b.png)

**LLaMA2-7B ablations** (perplexity, FP16 = 5.47; raw output `results/hpc3_llama2-7b_prajna.log`,
`results/hpc4_llama2-7b_prajna.log`, `results/hpc5_llama2-7b_prajna.log` and
`results/w4_tuned_llama2-7b_prajna.log`):

| W4 weights only (fitted to the weights alone, except the last row) | PPL |
|---|---|
| BCQ g64, greedy init | 5.75 |
| BCQ g64, greedy init, 50 rounds | 5.75 |
| BCQ g32, greedy init | 5.67 |
| RTN g64 (= BC-UQ weights) | 5.68 |
| BCQ g64, init from BC-UQ (`w_bcq_init: uniform`) | 5.65 |
| BCQ per input channel, blocks of 128 outputs (`w_scale_dir: in`), init from BC-UQ | 5.64 |
| BCQ per input channel, all outputs, init from BC-UQ | 6.10 |
| BCQ per input channel, all outputs, compensated fit + scale tuning (reported) | 5.63 |

| W4 fit, one set per input channel for all outputs (validation text, FP16 = 5.58) | PPL |
|---|---|
| compensated, 128 windows | 5.89 |
| compensated, 128 windows, init from BC-UQ | 5.80 |
| compensated, 512 windows | 5.92 |
| compensated, 512 windows, 3 refits | 5.90 |
| compensated, 512 windows, 3 refits, damping 0.05 | 5.85 |
| compensated, 512 windows, 3 refits, scale tuning (chosen) | 5.76 |
| same, tuning step size 0.0003 / 0.003 | 5.77 / 5.78 |

| W4 KV4 (keys after RoPE, value groups of 128) | BCQ keys | BC-UQ keys |
|---|---|---|
| W4 per input channel, blocks of 128 outputs, fitted to the weights alone | 5.84 | 5.68 |
| W4 per input channel, all outputs, fitted to the weights alone | 6.42 | 6.15 |
| W4 per input channel, all outputs, compensated fit + scale tuning (reported) | 5.74 | 5.62 |
| paper | 5.83 | 5.63 |

| Keys quantized | KV4 BCQ | KV4 BC-UQ | KV3 BCQ | KV3 BC-UQ |
|---|---|---|---|---|
| at `k_proj` (before RoPE), value groups of 64 | 5.62 | 5.49 | 5.86 | 5.56 |
| after RoPE, value groups of 64 | 5.63 | 5.50 | 5.85 | 5.63 |
| after RoPE, value groups of 128 (reported) | 5.63 | 5.50 | 5.88 | 5.65 |
| paper | 5.70 | 5.51 | 6.11 | 5.68 |

On LLaMA2-7B, greedy-initialized BCQ weights converge to a worse optimum than plain RTN;
starting Algorithm 1 from the BC-UQ solution fixes this. OPT models keep the greedy
initialization, which already matches the paper. Quantizing keys before or after RoPE
changes perplexity by at most 0.07, and value groups of 128 instead of 64 by at most
0.03. Fitted to the weights alone, one weight scale set per input channel over all outputs is
clearly worse than smaller blocks (zero-shot W4 KV4 72.6 / 72.3). This is the layout the compensated
fit is made for: with scale tuning it gives 73.8 / 73.2. More windows or refits alone do not lower
the validation perplexity; the scale tuning brings the gain (raw output
`results/w4_fit_search_llama2-7b_prajna.log`).

### Golden model

In float64 the LUT path equals dequantize-then-matmul to about 1e-12. With FP16 LUT
entries and an FP32 accumulator the relative error is 0.05–0.2 %, against about 0.03 %
for a plain FP16 GEMM. The FP16 BQU picks a neighbouring level for under 0.3 % of
elements (values within FP16 rounding of a decision boundary).
