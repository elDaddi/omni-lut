# Omni-LUT reimplementation

Track A (quantization, below) and Track B (simulator, see sim/README.md).

Step A1: WikiText-2 perplexity + K/V hook (identity and naive uniform quant).
Steps A2-A4: Omni-LUT KV quantization in binary-coding (±1 bit-plane) form:
BC-UQ values (online, per token), BC-UQ or BCQ keys (per channel, calibrated
offline on WikiText-2 train), and AS-Bit key bit allocation.
Step A6: 4-bit BCQ weights (W4) and zero-shot accuracy (PIQA, WinoGrande,
HellaSwag through lm-eval) on top of the KV quantization.

## Setup (Windows / Anaconda Prompt, or Linux)
    conda create -n omnilut python=3.11 -y
    conda activate omnilut
    # GPU (NVIDIA): pip install torch --index-url https://download.pytorch.org/whl/cu124
    pip install -r requirements.txt
    python -m pytest -q tests          # no download needed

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

## A6 runs (W4 weights, zero-shot)
    pip install lm_eval==0.4.13       # zero-shot only (EleutherAI harness, MIT)
    # quick check (~3 min on GPU): 100 examples per task, OPT-125m
    python scripts/zeroshot.py --model facebook/opt-125m --limit 100
    # paper Table III PPL rows on OPT-1.3b: W4 alone, W4+KV4/KV3 (~50 min GPU)
    python scripts/ppl.py --config configs/a6_w4_opt1.3b.yaml --log-every 20
    # zero-shot sweep on OPT-1.3b, KV only and W4+KV4 (~1 h GPU)
    python scripts/zeroshot.py --config configs/a6_zeroshot_opt1.3b.yaml
    # one W4 run from flags
    python scripts/ppl.py --model facebook/opt-125m --w-bits 4 --w-group-size 128 \
        --kv omni --k-quant bcuq --k-bits 4 --v-bits 4 --as-bit-frac 0.25

Weight fields (YAML entries or CLI flags; any entry may mix them with KV fields):
    w_bits        16 = FP16 weights (default), 4 = W4
    w_quant       bcq (Algorithm 1 with offset, paper) | rtn (min/max uniform = BC-UQ)
    w_group_size  input channels per (zp, alpha) set, default 128; null = whole row
Only nn.Linear layers inside the decoder blocks are quantized (not the
embeddings or LM head). The model is loaded once per weight config, and a W4
model gets its own calibration cache file (its keys differ from FP16's).
The paper reports zero-shot accuracy only for OPT-6.7B and LLaMA2-7B;
configs/a6_zeroshot_opt6.7b.yaml has those rows but needs a >=16 GB GPU.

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
    omnilut/quant/weights.py     A6: W4 BCQ / RTN weight fake quant (block linears)
    omnilut/patch_attention.py   forward hooks on k_proj / v_proj (OPT, Llama)
    omnilut/runner.py            model loading, weight quant, calibration cache (shared)
    eval/perplexity.py           WikiText-2 loader + chunked PPL
    scripts/ppl.py               CLI / YAML sweep driver (WikiText-2 PPL)
    scripts/zeroshot.py          CLI / YAML sweep driver (lm-eval zero-shot)
    configs/                     sweep configs
    tests/                       unit tests (tiny random OPT, no download)

## Track B: simulator (sim/)
Analytical cycle + energy model of the accelerator; needs only pyyaml.
    python scripts/run_sim.py configs/sim/omni_opt6.7b.yaml
    python scripts/sim_fig10.py
Energy values: configs/sim/energy_pratyush.yaml (placeholders). Details in sim/README.md.
