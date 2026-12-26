"""The weight fit is chosen on the validation split only."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]

import pytest

from omnilut.runner import parse_entries
from pick_weight_fit import FIT_FIELDS, pick, write_config


def _row(ppl, split="validation", **kw):
    return dict(dict(split=split, ppl=ppl, mode="none", w_fit="comp", w_bcq_init="best",
                     w_nsamples=128, w_damp=0.01, w_refine=0,
                     w_tune=0, w_tune_lr=0.001), **kw)


def test_pick_and_config(tmp_path):
    import yaml
    rows = [_row(5.8), _row(5.6, w_refine=3, w_nsamples=512), _row(float("nan")),
            dict(split="validation", ppl=5.4, mode="none")]       # FP16 reference row
    best = pick(rows)
    assert best["ppl"] == 5.6
    template = os.path.join(ROOT, "configs", "w4_comp_ppl_llama2-7b.yaml")
    with open(write_config(template, best, str(tmp_path)), encoding="utf-8") as f:
        new = yaml.safe_load(f)
    with open(template, encoding="utf-8") as f:
        old = yaml.safe_load(f)
    for w, _ in parse_entries(new["kv_configs"], new["defaults"]):
        assert (w.w_refine, w.w_nsamples, w.w_fit, w.w_group_size) == (3, 512, "comp", None)
    for y in (old, new):                    # nothing but the fit and the output file changes
        y.pop("out")
        for k in FIT_FIELDS:
            y["defaults"].pop(k, None)
    assert old == new


def test_test_split_rows_are_refused():
    with pytest.raises(ValueError):
        pick([_row(5.8), _row(5.6, split="test")])
    with pytest.raises(ValueError):
        pick([])
