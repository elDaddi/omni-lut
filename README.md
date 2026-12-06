# Omni-LUT reimplementation — Track A code

Step A1: WikiText-2 perplexity + K/V hook (identity and naive uniform quant).

## Setup (Windows / Anaconda Prompt, or Linux)
    conda create -n omnilut python=3.11 -y
    conda activate omnilut
    # GPU (NVIDIA): pip install torch --index-url https://download.pytorch.org/whl/cu124
    pip install -r requirements.txt
    python -m pytest -q tests          # 11 tests, no download needed

## Runs
    # quick debug (4 chunks)
    python scripts/ppl.py --model facebook/opt-125m --max-chunks 4 --log-every 1
    # full A1 sweep: FP, identity, K/V 8/4/3/2 bits, OPT-125m and OPT-1.3b
    python scripts/ppl.py --config configs/a1_naive_uniform.yaml --log-every 20

Results append as JSON lines to results/a1_naive_uniform.jsonl.
On CPU the script uses FP32 (FP16 on CPU is slow/unsupported); on CUDA, FP16.

## Expected FP baselines (seqlen 2048)
    OPT-125m  ~27.65
    OPT-1.3b  ~14.62 (paper table: 14.64)
The identity row must equal the FP row exactly.

## Layout
    omnilut/quant/uniform.py     asymmetric min/max fake quant, per-dim, optional groups
    omnilut/patch_attention.py   forward hooks on k_proj / v_proj (OPT, Llama)
    eval/perplexity.py           WikiText-2 loader + chunked PPL
    scripts/ppl.py               CLI / YAML sweep driver
    configs/                     sweep configs
    tests/                       unit tests (tiny random OPT, no download)
