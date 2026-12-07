# Omni-LUT reimplementation

Track A (quantization, below) and Track B (simulator, see sim/README.md).

Step A1: WikiText-2 perplexity + K/V hook (identity and naive uniform quant).
Steps A2-A4: Omni-LUT KV quantization in binary-coding (±1 bit-plane) form:
BC-UQ values (online, per token), BC-UQ or BCQ keys (per channel, calibrated
offline on WikiText-2 train), and AS-Bit key bit allocation.

## Setup (Windows / Anaconda Prompt, or Linux)
    conda create -n omnilut python=3.11 -y
    conda activate omnilut
    # GPU (NVIDIA): pip install torch --index-url https://download.pytorch.org/whl/cu124
    pip install -r requirements.txt
    python -m pytest -q tests          # 61 tests, no download needed

## Runs
    # quick debug (4 chunks)
    python scripts/ppl.py --model facebook/opt-125m --max-chunks 4 --log-every 1
    # full A1 sweep: FP, identity, K/V 8/4/3/2 bits, OPT-125m and OPT-1.3b
    python scripts/ppl.py --config configs/a1_naive_uniform.yaml --log-every 20

Results append as JSON lines to results/a1_naive_uniform.jsonl.

## A2-A4 runs (Omni-LUT quantizers)
    # A2 check (~12 min): BC-UQ must reproduce the A1 uniform rows
    python scripts/ppl.py --config configs/a2_bcuq_check.yaml --log-every 20
    # A3 + A4 on OPT-125m (~18 rows x 4 min)
    python scripts/ppl.py --config configs/a3_omni_opt125m.yaml --log-every 20
    # paper Table II rows on OPT-1.3b (4 rows x ~35 min)
    python scripts/ppl.py --config configs/a3_omni_opt1.3b.yaml --log-every 20
    # one run from flags
    python scripts/ppl.py --model facebook/opt-125m --kv omni --k-quant bcq \
        --v-quant bcuq --k-bits 3 --v-bits 3 --as-bit-frac 0.25 --max-chunks 4

The first calibrated run per model does a calibration pass (16 random
2048-token windows of WikiText-2 train, 256 key rows kept per window) and
caches it in results/calib_cache/ (~75 MB for 125m, ~400 MB for 1.3b); later
runs reuse it. `--save-params DIR` writes each config's per-layer key
parameters (zp, alpha, bits), e.g. for golden-model test vectors.

Config fields (YAML `kv_configs` entries, or CLI flags):
    mode        omni (A2-A4) | uniform (A1) | identity | none
    k_quant     bcq | bcuq (calibrated) | bcuq_dyn (A1-style, check) | uniform
    v_quant     bcuq | uniform
    k_encoder   greedy (BEA, default) | optimal (nearest level)
    as_bit_frac fraction of key channels at as_bit_high (default k_bits+1)
    as_bit_score attention (E[Q^2]-weighted, paper) | mse (ablation)
    v_group_size 64 = one scale per head vector
On CPU the script uses FP32 (FP16 on CPU is slow/unsupported); on CUDA, FP16.

## Expected FP baselines (seqlen 2048)
    OPT-125m  ~27.65
    OPT-1.3b  ~14.62 (paper table: 14.64)
The identity row must equal the FP row exactly.

## Layout
    omnilut/quant/uniform.py     asymmetric min/max fake quant, per-dim, optional groups
    omnilut/quant/binary_coding.py  ±1 bit-planes: greedy (BEA) / optimal encoders
    omnilut/quant/bcuq.py        BC-UQ (power-of-two basis, shifted zero point)
    omnilut/quant/bcq.py         BCQ Algorithm 1 (greedy init, least squares, BST)
    omnilut/quant/key_channel.py per-channel calibrated key quantizer + AS-Bit
    omnilut/calib/collect.py     calibration pass: key samples + E[Q^2] per layer
    omnilut/calib/keys.py        build / save / load per-layer key quantizers
    omnilut/patch_attention.py   forward hooks on k_proj / v_proj (OPT, Llama)
    eval/perplexity.py           WikiText-2 loader + chunked PPL
    scripts/ppl.py               CLI / YAML sweep driver
    configs/                     sweep configs
    tests/                       unit tests (tiny random OPT, no download)

## Track B: simulator (sim/)
Analytical cycle + energy model of the accelerator; needs only pyyaml.
    python scripts/run_sim.py configs/sim/omni_opt6.7b.yaml
    python scripts/sim_fig10.py
Energy values: configs/sim/energy_pratyush.yaml (placeholders). Details in sim/README.md.
