# software/omnilut/quant: quantizers

All quantizers here are *fake quantizers*: they return a tensor in the input dtype
whose values lie on the quantization grid, so the rest of the model runs unchanged.
Every Omni-LUT format is binary-coded:

    x_hat = zp + Σᵢ sᵢ·αᵢ,     sᵢ ∈ {−1, +1},  α stored largest first

Each sign plane `s` is a bit-plane consumed by the LUT array, and `α` and `zp` are
the scales the LGU folds into the table (paper Eq. 6–7).

| File | Description | Paper |
|---|---|---|
| `uniform.py` | Asymmetric min/max uniform quantization per dimension, with optional groups. Used as the baseline. | – |
| `binary_coding.py` | The shared ±1 representation, with two encoders: `greedy` (the BQU's BEA: take the sign of the residual, subtract α, move to the next plane) and `optimal` (nearest of the 2^b levels). They agree for power-of-two α; for learned BCQ α the greedy encoder can be worse. | Eq. 6–9 |
| `bcuq.py` | **BC-UQ**: uniform quantization in binary-coding form. Per token (values): `zp = (max+min)/2`, `δ = (max−min)/(2^b−1)`, `α = δ·[2^(b−2), …, 1, ½]`. Level-for-level identical to `uniform.py` (tested), which is why the hardware can treat uniform values as bit-planes. | Sec. III-B, IV-B, Eq. 2, 6 |
| `bcq.py` | **BCQ with offset**, the paper's Algorithm 1: greedy initialization, then alternating least squares for (zp, α) and nearest-level codes until no code changes. For keys the offset is fixed at the BC-UQ midpoint by default (`bcq_offset: mid`) and only α is fitted. `bcq_fit_range` and `uniform_init` are optional variants. | Alg. 1 |
| `key_channel.py` | The **key path**. Fits one (zp, α) set per key channel offline on calibration keys, with BCQ or BC-UQ. At run time it only encodes the bits of new keys (greedy BEA, or `optimal`) and saturates outside the calibrated range. **AS-Bit** ranks channels by ΔJ = E[Q²]·(MSE_b − MSE_b+1) and gives the top fraction one extra bit. Channels with fewer bits get α = 0 on the unused plane, so one table holds mixed widths. | Sec. III-B/C, Eq. 3–5 |
| `weights.py` | **W4 weights**: BCQ (Algorithm 1, the same solver as for keys) or RTN (= BC-UQ), with `w_scale_dir: out` (code default) in groups of input channels per output row, or with `w_scale_dir: in` one set per input channel per block of output channels (the direction the LGU applies; the hardware uses one set for all outputs). Applied to the linear layers inside decoder blocks; embeddings and the LM head stay FP16. `w_bcq_init: uniform` starts Algorithm 1 from the BC-UQ solution. | Sec. III, Table III |
| `compensate.py` | **Compensated W4 fit** (`w_fit: comp`): fits one (zp, α) set per input channel for all outputs. It quantizes the input channels one at a time and corrects the remaining ones so that the layer's output error, not the weight error, is smallest. Uses calibration text. Steps in [software/README.md](../../README.md#opt-13b-perplexity-tables-ii-and-iii-gpu-fp16). | Sec. IV-D, ref. [73] |
| `scale_tune.py` | **Scale tuning** (`w_tune`, off by default, used on LLaMA2-7B): after the compensated fit, keeps every 4-bit code and adjusts only the scales of all layers, so that the next-token probabilities come closer to the FP16 model's. The stored format does not change. | – (our choice) |

### Extensions (this branch, off by default)

| File | Description | Outcome |
|---|---|---|
| `e6_adapt.py` | Rescales the offline key scales, per prompt or by one fixed factor. | The fixed factor helps (`e6_fixed`, "wider key range"); adapting to the prompt does not. |
| `vclip.py` | Clips the value range before quantization. | no gain |
| `outliers.py` | Keeps the worst elements of each token in FP16 (`e9_*`); limits the scales to m mantissa bits (`*_scale_mant`). | neither is used |
| `rotation.py` | Rotates each head's channels before quantization. | study code, not part of the results |

E1 and E2 do not add a quantizer: they choose how many bit-planes of a token are read
(`../elastic.py`) and which value rows are read (`../early_exit.py`). The results are in the
[top-level README](../../../README.md#extensions-this-branch).

## Integration

* `software/omnilut/patch_attention.py`: forward hooks on `k_proj` / `v_proj`.
* `software/omnilut/calib/`: calibration pass and per-layer key quantizers.
* `software/omnilut/runner.py`: model loading, weight quantization and the calibration cache.

Tests (`software/tests/`): `test_uniform.py`, `test_bcuq.py`, `test_bcq.py`, `test_bcq_gap.py`,
`test_omni_hook.py`, `test_rope.py`, `test_weights.py`, `test_compensate.py`; extensions: `test_extensions.py`,
`test_e6.py`, `test_e9_e10.py`, `test_vclip.py`, `test_s3.py`, `test_s4.py`.
