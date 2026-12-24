"""S4: dNLL-gated, simulator-scored search over E1 settings (extension study)."""
import importlib.util
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from omnilut.calib.collect import CalibConfig, collect_calibration
from omnilut.elastic import decode_keys, decode_values, heads_of, project_qkv, tier_matrix
from omnilut.runner import key_quantizers_for
from omnilut.s4 import (Candidate, age_offsets, avg_kv_bits, collect_tables, grid, pareto,
                        shortlist, spearman, within)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
T = 48


def _script():
    path = os.path.join(ROOT, "software", "scripts", "s4_search.py")
    spec = importlib.util.spec_from_file_location("s4_search", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def tiny():
    from transformers import OPTConfig, OPTForCausalLM
    torch.manual_seed(0)
    cfg = OPTConfig(vocab_size=256, hidden_size=64, num_hidden_layers=2, ffn_dim=128,
                    num_attention_heads=4, max_position_embeddings=256,
                    word_embed_proj_dim=64)
    m = OPTForCausalLM(cfg).eval()
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(4, 256, (1, 2000), generator=g)
    stats = collect_calibration(m, None, CalibConfig(nsamples=3, seqlen=T, tokens_per_sample=24),
                                "cpu", ids=ids)
    return m, ids, stats


@pytest.fixture(scope="module")
def tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                                     num_hidden_layers=2, num_attention_heads=4,
                                     num_key_value_heads=4, max_position_embeddings=256)).eval()
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(4, 256, (1, 2000), generator=g)
    stats = collect_calibration(m, None, CalibConfig(nsamples=3, seqlen=T, tokens_per_sample=24,
                                                     key_rope="post"), "cpu", ids=ids)
    return m, ids, stats


def _kqs(stats, b=3, need=5):
    cfg = Candidate(b, 0.25, 1, b + need).kv_config()
    kqs, avg = key_quantizers_for(cfg, stats, {}, "cpu")
    return kqs, avg


# ------------------------------------------------------------------ candidates

def test_grid_and_candidates():
    cs = grid({"bases": [3], "sink_tokens": [0, 1], "sink_planes": [1, "8"],
               "windows": [16, 64], "recent_planes": [1], "two_tier": True, "old": [0, -1]})
    names = [c.name() for c in cs]
    assert len(names) == len(set(names))
    assert "KV3" in names and "b3 s1x8 r64x4" in names and "b3 r16x5 r64x4 o2" in names
    for c in cs:
        cfg = c.kv_config()                       # every candidate is a valid KVQuantConfig
        assert cfg.e1 == (not c.plain)
    c = Candidate(3, 0.25, 1, 8, ((64, 4),))
    assert c.offsets() == {0, 1, 5}
    assert Candidate(3, old=3).plain and not Candidate(3, old=2).plain
    # bits as ppl.py reports them (hand-set E1 row: 3.16 at 2048, 3.28 chunk mean)
    b = avg_kv_bits(c, 3.25, 2048)
    assert abs(b["at_L"] - (3.125 + (5 + 64) / 2048)) < 1e-3
    assert abs(b["chunk_mean"] - 3.28) < 0.01


def test_age_offsets_match_tier_matrix():
    c = Candidate(3, 0.25, 2, 6, ((8, 5), (20, 4)), 2)
    cfg = c.kv_config()
    tm = tier_matrix(cfg, T)
    d = age_offsets(cfg, T)
    for s in range(c.sink_tokens, T):
        assert tm[T - 1, s] == d[T - 1 - s]


def test_selection_helpers():
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12
    assert abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12
    rows = [dict(name=n, bits_at_L=b, bits_chunk_mean=b + .1, proxy=p)
            for n, b, p in (("a", 3.1, 5), ("b", 3.2, 3), ("c", 3.3, 4), ("d", 3.4, 1))]
    assert [r["name"] for r in pareto(rows, "bits_at_L", "proxy")] == ["a", "b", "d"]
    assert within(rows[1], {"at": 3.2}) and not within(rows[1], {"at": 3.2, "chunk": 3.25})
    pick = shortlist(rows, [{"at": 3.25}], top_k=1, n_front=0)
    assert [r["name"] for r in pick] == ["b"]


# ------------------------------------------------------------------ proxy tables

@torch.no_grad()
def _brute_proxy(model, windows, c, kqs):
    """Direct sum over (query, key) pairs with the tier matrix, per layer
    normalised by sum |o|^2: an independent check of the age-table bookkeeping."""
    cfg = c.kv_config()
    tot = {}
    caps = {}
    mods = dict(model.named_modules())
    hooks = []
    for name in kqs:
        def mk(name):
            def h(mod, args, kwargs, out):
                caps.setdefault(name, []).append(
                    (kwargs.get("hidden_states", args[0] if args else None), kwargs))
            return h
        hooks.append(mods[name].register_forward_hook(mk(name), with_kwargs=True))
    with torch.no_grad():
        for w in windows:
            model(w, use_cache=False)
    for hd in hooks:
        hd.remove()
    for name, hs in caps.items():
        mod = mods[name]
        H, D = heads_of(mod), mod.head_dim
        num, den = 0.0, 0.0
        for h, kwargs in hs:
            B, L, _ = h.shape
            dt = tier_matrix(cfg, L) if not c.plain else torch.zeros(L, L, dtype=torch.long)
            offs = sorted(set(dt.unique().tolist()))
            kq = kqs[name]
            q, kf, vf = project_qkv(mod, h, kwargs)
            q, kf, vf = q.transpose(1, 2).reshape(B, L, H * D), kf.float(), vf.float()
            kh = decode_keys(kf, kq, kq.ext, offs)
            vh = decode_values(vf, 3, 64, max(0, max(offs)), offs)
            for hh in range(H):
                sl = slice(hh * D, (hh + 1) * D)
                qh, kk, vv = q[0, :, sl], kf[0, :, sl], vf[0, :, sl]
                s = (qh @ kk.T).masked_fill(~torch.tril(torch.ones(L, L, dtype=torch.bool)), -1e30)
                p = torch.softmax(s, -1)
                o = p @ vv
                den += float(o.pow(2).sum())
                for t in range(L):
                    for s_ in range(t + 1):
                        d = int(dt[t, s_])
                        dk = kk[s_] - kh[d][0, s_, sl]
                        dv = vv[s_] - vh[d][0, s_, sl].float()
                        delta = float(qh[t] @ dk)
                        w = float(p[t, s_]) ** 2
                        num += w * delta ** 2 * float((vv[s_] - o[t]).pow(2).sum())
                        num += w * float(dv.pow(2).sum())
        tot[name] = num / den
    return sum(tot.values())


@pytest.mark.parametrize("which", ["tiny", "tiny_llama"])
def test_proxy_tables_exact_and_monotone(which, request):
    m, ids, stats = request.getfixturevalue(which)
    kqs, _ = _kqs(stats)
    windows = [ids[:, 100:100 + 20], ids[:, 700:700 + 20]]
    cfg = Candidate(3, 0.25, 1, 8).kv_config(
        {"key_rope": "post"} if which == "tiny_llama" else None)
    tabs = collect_tables(m, windows, cfg, kqs, range(-1, 6), S=2, head_chunk=2, log=None)
    for c in (Candidate(3), Candidate(3, 0.25, 1, 8, ((4, 4),)),
              Candidate(3, 0.25, 2, 5, ((3, 5), (8, 4)), 2)):
        fast = tabs.proxy(c)
        slow = _brute_proxy(m, windows, c, kqs)
        assert fast == pytest.approx(slow, rel=2e-3), c.name()
    # more planes everywhere -> smaller error; fewer -> larger
    p3 = tabs.proxy(Candidate(3))
    assert tabs.proxy(Candidate(3, 0.25, 0, 8, ((10 ** 6, 4),))) < p3
    assert tabs.proxy(Candidate(3, old=2)) > p3
    with pytest.raises(ValueError):
        tabs.proxy(Candidate(3, 0.25, 4, 8))      # more sink tokens than table columns


# ------------------------------------------------------------------ simulator cost + search

def test_sim_cost_orders_candidates():
    s4 = _script()
    spec = dict(model="opt-125m", energy="hardware/configs/energy_pratyush.yaml",
                workload=dict(input_tokens=96, output_tokens=8), w_bits=4)
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        kv3 = s4.sim_cost(Candidate(3), spec)
        kv4 = s4.sim_cost(Candidate(4), spec)
        e1 = s4.sim_cost(Candidate(3, 0.25, 1, 8, ((32, 4),)), spec)
        aged = s4.sim_cost(Candidate(3, 0.25, 0, 8, ((32, 4),), 2), spec)
    finally:
        os.chdir(cwd)
    assert kv3["sim_kv_gb"] < e1["sim_kv_gb"] < kv4["sim_kv_gb"]
    assert aged["sim_kv_gb"] < e1["sim_kv_gb"]
    assert kv3["sim_dec_j"] < kv4["sim_dec_j"]


@pytest.mark.parametrize("which", ["tiny", "tiny_llama"])
def test_search_end_to_end(which, request, tmp_path):
    m, ids, _ = request.getfixturevalue(which)
    s4 = _script()
    g = torch.Generator().manual_seed(5)
    val = torch.randint(4, 256, (1, T * 3), generator=g)
    tst = torch.randint(4, 256, (1, T * 2), generator=g)
    out = tmp_path / "s4.jsonl"
    y = dict(model="tiny", seqlen=T, out=str(out),
             calib=dict(nsamples=3, seqlen=T, tokens_per_sample=24),
             defaults=dict(key_rope="post" if which == "tiny_llama" else "pre"),
             proxy=dict(windows=2, seed=3, sink_cols=1, head_chunk=2),
             grid=dict(bases=[3], sink_tokens=[0, 1], sink_planes=["8"], windows=[4, 16],
                       recent_planes=[1], two_tier=False, old=[0, -1]),
             budgets=[dict(name="r16", ref=dict(sink_tokens=1, sink_planes=8, recent=[[16, 4]]))],
             shortlist=dict(top_k=2, front=2),
             heldout=dict(chunks=2), gate=dict(eps=["kv4", 10.0]),
             sim=dict(model="opt-125m", energy="hardware/configs/energy_pratyush.yaml",
                      workload=dict(input_tokens=32, output_tokens=16), w_bits=4),
             known_test_ppl={"KV3": 300.0, "b3 s1x8 r16x4": 280.0})
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        res = s4.search(m, None, y, "cpu", calib_cache=None, test=True,
                        val_ids=val, test_ids=tst, train_ids=ids, log=lambda s: None)
    finally:
        os.chdir(cwd)
    assert len(res["rows"]) >= 9
    names = {r["name"] for r in res["heldout"]}
    assert {"KV3", "KV4", "b3 s1x8 r16x4"} <= names
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    kinds = [x["kind"] for x in lines]
    assert kinds.count("heldout") == len(res["heldout"]) + 1 and "proxy_check" in kinds
    picks = [x for x in lines if x["kind"] == "pick" and x.get("name")]
    assert picks and all(math.isfinite(p["test_ppl"]) for p in picks)
    bud = [p for p in picks if p["pick"].startswith("budget")][0]
    assert bud["bits_at_L"] <= res["rows"][0]["bits_at_L"] + 10      # sane fields
    assert bud["handset"] == "b3 s1x8 r16x4" and "vs_handset" in bud and "vs_kv3" in bud
    assert any(p["pick"].startswith("eps 10.0") for p in picks)
