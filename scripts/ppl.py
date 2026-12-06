#!/usr/bin/env python
"""WikiText-2 perplexity with optional K/V quantization hooks.

Examples
  python scripts/ppl.py --model facebook/opt-125m
  python scripts/ppl.py --model facebook/opt-125m --kv identity
  python scripts/ppl.py --model facebook/opt-125m --kv uniform --k-bits 4 --v-bits 4
  python scripts/ppl.py --config configs/a1_naive_uniform.yaml   # full sweep
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from eval.perplexity import load_wikitext2_test, perplexity, tokenize_corpus  # noqa: E402
from omnilut.patch_attention import KVHook, KVQuantConfig  # noqa: E402


def load_model(name: str, dtype: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    torch_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch_dtype)
    except TypeError:  # transformers < 4.56 only knows torch_dtype
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch_dtype)
    model.to(device).eval()
    return model, tok


def run(model_name, kv_cfgs, seqlen=2048, dtype=None, device=None,
        max_chunks=None, data_file=None, out=None, log_every=0):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # FP16 matmuls on CPU are slow and partly unsupported; use FP32 there.
    dtype = dtype or ("fp16" if device.startswith("cuda") else "fp32")
    print(f"model={model_name} device={device} dtype={dtype} seqlen={seqlen}", flush=True)
    model, tok = load_model(model_name, dtype, device)
    ids = tokenize_corpus(tok, load_wikitext2_test(data_file))
    print(f"corpus tokens: {ids.shape[1]}  chunks: {ids.shape[1] // seqlen}", flush=True)
    rows = []
    for cfg in kv_cfgs:
        t0 = time.time()
        with KVHook(model, cfg) as h:
            ppl, n = perplexity(model, ids, seqlen, max_chunks, device, log_every)
        row = dict(model=model_name, config=cfg.label(), mode=cfg.mode,
                   k_bits=cfg.k_bits, v_bits=cfg.v_bits,
                   k_group_size=cfg.k_group_size, v_group_size=cfg.v_group_size,
                   ppl=round(ppl, 4), chunks=n, seqlen=seqlen, dtype=dtype,
                   device=device, hooked_blocks=h.n_blocks,
                   seconds=round(time.time() - t0, 1))
        print(json.dumps(row), flush=True)
        rows.append(row)
        if out:
            os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
            with open(out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
    return rows


def cfgs_from_yaml(path):
    import yaml
    with open(path, encoding="utf-8") as f:
        y = yaml.safe_load(f)
    cfgs = []
    for c in y["kv_configs"]:
        cfgs.append(KVQuantConfig(**c))
    return y, cfgs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", help="YAML sweep file (overrides the per-run flags)")
    p.add_argument("--model", default="facebook/opt-125m")
    p.add_argument("--kv", default="none", choices=["none", "identity", "uniform"])
    p.add_argument("--k-bits", type=int, default=16)
    p.add_argument("--v-bits", type=int, default=16)
    p.add_argument("--k-group-size", type=int, default=None)
    p.add_argument("--v-group-size", type=int, default=None)
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--max-chunks", type=int, default=None, help="debug: stop early")
    p.add_argument("--data-file", default=None, help="local wiki.test.raw instead of HF datasets")
    p.add_argument("--out", default=None, help="append JSON lines here")
    p.add_argument("--log-every", type=int, default=0)
    a = p.parse_args()

    if a.config:
        y, cfgs = cfgs_from_yaml(a.config)
        models = y.get("models", [a.model])
        for m in models:
            run(m, cfgs, y.get("seqlen", a.seqlen), a.dtype, a.device, a.max_chunks,
                a.data_file, a.out or y.get("out"), a.log_every)
    else:
        cfg = KVQuantConfig(a.kv, a.k_bits, a.v_bits, a.k_group_size, a.v_group_size)
        run(a.model, [cfg], a.seqlen, a.dtype, a.device, a.max_chunks,
            a.data_file, a.out, a.log_every)


if __name__ == "__main__":
    main()
