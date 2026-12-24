#!/usr/bin/env python
"""Pick the W4 weight fit with the lowest VALIDATION perplexity.

Step 1: every entry of a search YAML is measured on the WikiText-2 validation
split, one output file per entry:

  python software/scripts/ppl.py --config software/configs/w4_refit_search_llama2-7b.yaml \
      --split validation --entry 0 --out results/w4_refit_search/0.jsonl

Step 2 (this script): takes the entry with the lowest validation perplexity and
writes copies of the reported configs with that weight fit in them. The test
split is then measured once, for that fit only:

  python software/scripts/pick_weight_fit.py --rows "results/w4_refit_search/*.jsonl" \
      --templates software/configs/w4_comp_ppl_llama2-7b.yaml \
      software/configs/w4_comp_zs_llama2-7b.yaml --out-dir results/w4_refit_search
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import yaml

FIT_FIELDS = ("w_bcq_init", "w_nsamples", "w_damp", "w_refine", "w_tune", "w_tune_lr")


def read_rows(pattern: str) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def pick(rows: list[dict]) -> dict:
    """Lowest validation perplexity among the W4-only rows of the search."""
    if any(r.get("split") != "validation" for r in rows):
        raise ValueError("a row was not measured on the validation split")
    rows = [r for r in rows if r.get("w_fit") == "comp" and r["mode"] == "none"
            and math.isfinite(r["ppl"])]
    if not rows:
        raise ValueError("no finished search row found")
    return min(rows, key=lambda r: r["ppl"])


def write_config(template: str, best: dict, out_dir: str) -> str:
    with open(template, encoding="utf-8") as f:
        y = yaml.safe_load(f)
    y["defaults"].update({k: best[k] for k in FIT_FIELDS})
    name = os.path.splitext(os.path.basename(template))[0] + "_picked"
    y["out"] = os.path.join(out_dir, name + ".jsonl")
    path = os.path.join(out_dir, name + ".yaml")
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(y, f, sort_keys=False)
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", required=True, help="glob of the search output files")
    p.add_argument("--templates", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    rows = read_rows(a.rows)
    best = pick(rows)
    for r in sorted(rows, key=lambda r: r["ppl"]):
        print(f"VALIDATION {r['ppl']:.4f}  {r['config']}" + ("  <- picked" if r is best else ""))
    for t in a.templates:
        print("wrote", write_config(t, best, a.out_dir))


if __name__ == "__main__":
    main()
