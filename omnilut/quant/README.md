# omnilut/quant: the quantizers

All quantizers here are *fake quant*. They return a tensor in the input dtype
whose values lie on the quantization grid, so the rest of the model runs
unchanged. Every Omni-LUT format is binary-coded:

    x_hat = zp + Σᵢ sᵢ·αᵢ,     sᵢ ∈ {−1, +1},  α stored largest first

Each sign plane `s` is a bit-plane the LUT array consumes, and `α` and `zp` are the
scales the LGU folds into the table (paper Eq. 6–7).

| File | What it does | Paper |
|---|---|---|
| `uniform.py` | Asymmetric min/max uniform quantization, per dimension, with optional groups. The A1 baseline. | – |
| `binary_coding.py` | The shared ±1 representation. Two encoders: `greedy` (the BQU's BEA: take the sign of the residual, subtract α, move to the next plane) and `optimal` (nearest of the 2^b levels). For power-of-two α they agree; for learned BCQ α greedy can be worse. | Eq. 6–9 |
| `bcuq.py` | **BC-UQ**: uniform quantization in binary-coding form. Per token (values): `zp = (max+min)/2`, `δ = (max−min)/(2^b−1)`, `α = δ·[2^(b−2), …, 1, ½]`. It is level-for-level identical to `uniform.py` (tested), which is why the hardware can treat uniform values as bit-planes. | Sec. III-B, IV-B, Eq. 2, 8–9 |
| `bcq.py` | **BCQ with offset**: the paper's Algorithm 1. Greedy init, then alternate least squares for (zp, α) and nearest-level codes until no code changes. Key path: offset fixed at the BC-UQ midpoint (`bcq_offset: mid`), only α is updated, and calibration keeps position 0 of every window (`keep_first: 1`); this closes the gap to the paper (OPT-1.3B KV4-BCQ 14.73 vs 14.74). `bcq_fit_range` and `uniform_init` are study variants, off by default. | Alg. 1 |
| `key_channel.py` | The **key path**. Fits one (zp, α) set per key channel offline on calibration keys, with BCQ or BC-UQ. At run time it only encodes the bits of new keys (greedy BEA, or `optimal`) and saturates outside the calibrated range. **AS-Bit**: ranks channels by ΔJ = E[Q²]·(MSE_b − MSE_b+1) and gives the top fraction one extra bit. Channels with fewer bits get α = 0 on the unused plane, so one table holds mixed widths. | Sec. III-B/C, Eq. 3–5 |
| `weights.py` | **A6 W4 weights**. BCQ (Algorithm 1, the same solver as for keys) or RTN (= BC-UQ), in groups of input channels per output row (code default 128; all paper-row configs use 64), applied to the linear layers inside the decoder blocks. Embeddings and LM head stay FP16. `w_bcq_init: uniform` starts Algorithm 1 from the BC-UQ solution (used for LLaMA2-7B, where greedy init lands in a worse optimum); OPT keeps the greedy init. | Sec. III, Table III |

How they are wired into the model: `omnilut/patch_attention.py` (hooks on
`k_proj` / `v_proj`), `omnilut/calib/` (calibration pass and per-layer key
quantizers) and `omnilut/runner.py` (loading, weight quantization, cache).
Tests: `tests/test_uniform.py`, `test_bcuq.py`, `test_bcq.py`, `test_omni_hook.py`,
`test_weights.py`.
