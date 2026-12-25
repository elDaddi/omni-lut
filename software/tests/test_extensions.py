"""E1 (elastic planes), E3 (early-exit statistics), E7 (attention-weighted
key fit, key zero-point removal): extension studies, all off by default."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from omnilut.early_exit import exit_stats, merge, summarize
from omnilut.elastic import (avg_planes, decode_keys, decode_values, key_extension,
                             tier_matrix)
from omnilut.patch_attention import KVHook, KVQuantConfig
from omnilut.quant.bcq import bcq_fit, least_squares_alpha
from omnilut.quant.bcuq import fake_quant_bcuq
from omnilut.quant.binary_coding import decode, greedy_encode
from omnilut.quant.key_channel import calibrate_key_quantizer, fit_weights


def _keys(n=3000, c=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(n, c, generator=g) * (torch.rand(c, generator=g) * 2 + 0.2)
    k[0] += 6.0                                   # sink-like outlier token
    return k


def _e1(**kw):
    base = dict(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", v_quant="bcuq", e1=True)
    base.update(kw)
    return KVQuantConfig(**base)


# ------------------------------------------------------------------ E1 policy

def test_tier_matrix_and_avg_planes():
    cfg = _e1(e1_sink_tokens=1, e1_sink_planes=8, e1_recent=[[4, 4], [2, 5]])
    d = tier_matrix(cfg, 10) + 3
    assert d[9, 0] == 8                          # sink
    assert d[9, 9] == 5 and d[9, 8] == 5         # age 0, 1 -> smallest window
    assert d[9, 7] == 4 and d[9, 6] == 4         # age 2, 3
    assert d[9, 5] == 3                          # old
    cfg = _e1(e1_sink_tokens=1, e1_sink_planes=8, e1_recent=[[128, 4]])
    want = (8 + 128 * 4 + (2048 - 129) * 3) / 2048
    assert abs(avg_planes(cfg, 2048)["at_L"] - want) < 1e-3
    assert "e1-s1x8-r128x4" in cfg.label()


def test_e1_validation():
    with pytest.raises(ValueError):
        _e1(k_quant="bcuq_tok")
    with pytest.raises(ValueError):
        _e1(v_bits=4)
    with pytest.raises(ValueError):
        _e1(fp_first_tokens=1)


# ------------------------------------------------------------------ E1 ladders

@pytest.mark.parametrize("method", ["bcq", "bcuq"])
def test_key_prefix_is_truncated_native_code(method):
    k = _keys()
    q = calibrate_key_quantizer(k, 4, method, as_bit_frac=0.25,
                                q_energy=torch.ones(k.shape[1]))
    ext = key_extension(q, k, 3)
    x = _keys(seed=1)[None, :200]
    out = decode_keys(x, q, ext, [-1, 0, 1, 2, 3])
    # d = 0 is the native quantizer, exactly
    assert torch.allclose(out[0][0], q(x[0]).float(), atol=1e-5)
    # d = -1: greedy prefix == greedy with the first bits_c - 1 alphas
    for c in range(k.shape[1]):
        n = int(q.bits[c]) - 1
        a = q.alpha[c:c + 1, :n]
        y = decode(greedy_encode(x[0, :, c:c + 1], q.zp[c:c + 1], a), q.zp[c:c + 1], a)
        assert torch.allclose(out[-1][0, :, c], y[:, 0], atol=1e-5)
    # more planes, less error
    errs = [(out[d] - x).pow(2).mean().item() for d in (-1, 0, 1, 2, 3)]
    assert all(e1 > e2 for e1, e2 in zip(errs, errs[1:])), errs


def test_value_ladder():
    x = torch.randn(1, 50, 128)
    out = decode_values(x, 3, 64, 2, [-1, 0, 1, 2])
    assert torch.allclose(out[0], fake_quant_bcuq(x, 3, -1, 64), atol=1e-5)
    errs = [(out[d] - x).pow(2).mean().item() for d in (-1, 0, 1, 2)]
    assert all(e1 > e2 for e1, e2 in zip(errs, errs[1:])), errs
    # with power-of-two extension planes, 3 + 1 planes are as fine as 4-bit BC-UQ steps
    step3 = (x.reshape(1, 50, 2, 64).amax(-1) - x.reshape(1, 50, 2, 64).amin(-1)) / 7
    err1 = (out[1] - x).abs().reshape(1, 50, 2, 64).amax(-1)
    assert (err1 <= step3 / 4 + 1e-5).all()


# ------------------------------------------------------------------ hook (tiny OPT)

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tiny():
    from transformers import OPTConfig, OPTForCausalLM
    torch.manual_seed(0)
    cfg = OPTConfig(vocab_size=512, hidden_size=64, num_hidden_layers=2, ffn_dim=128,
                    num_attention_heads=4, max_position_embeddings=256, word_embed_proj_dim=64)
    model = OPTForCausalLM(cfg).eval()
    torch.manual_seed(1)
    ids = torch.randint(0, 512, (1, 4 * 128))
    from omnilut.calib.collect import CalibConfig, collect_calibration
    torch.manual_seed(2)
    cal = torch.randint(0, 512, (1, 2000))
    stats = collect_calibration(model, None, CalibConfig(nsamples=4, seqlen=128,
                                tokens_per_sample=64, attn_weights=True), ids=cal)
    return model, ids, stats


def _ppl(model, ids, cfg, kqs=None):
    from omnilut.eval.perplexity import perplexity
    with KVHook(model, cfg, kqs):
        return perplexity(model, ids, seqlen=128)[0]


def _kqs(stats, cfg, extra=0):
    from omnilut.calib.keys import build_key_quantizers
    kqs = build_key_quantizers(stats, cfg, verbose=False)
    for n, q in kqs.items():
        q.ext = key_extension(q, stats.keys[n], extra)
    return kqs


def test_calibration_attn_weights(tiny):
    model, _, stats = tiny
    for n, k in stats.keys.items():
        w = stats.key_weights[n]
        assert w.shape == k.shape and (w >= 0).all()


def test_attention_key_weights_sum():
    from omnilut.calib.collect import attention_key_weights

    class M:
        num_heads, scaling = 2, 0.25
    q, k = torch.randn(1, 20, 8), torch.randn(1, 20, 8)
    w = attention_key_weights(q, k, M())
    # sum over keys of p[q, t] is 1, so sum_t w[t, c] = sum_q (s q_c)^2
    assert torch.allclose(w.sum(1), (q * 0.25).pow(2).sum(1), atol=1e-5)


def test_e1_no_tiers_matches_omni_hook(tiny):
    model, ids, stats = tiny
    for kq in ("bcq", "bcuq"):
        base = KVQuantConfig("omni", 3, 3, k_quant=kq, v_quant="bcuq", v_group_size=32,
                             as_bit_frac=0.25)
        ref = _ppl(model, ids, base, _kqs(stats, base))
        e1 = _e1(k_quant=kq, v_group_size=32, as_bit_frac=0.25)
        got = _ppl(model, ids, e1, _kqs(stats, e1))
        assert abs(got - ref) / ref < 1e-4, (kq, got, ref)


def test_e1_more_planes_help(tiny):
    model, ids, stats = tiny
    lo = _e1(e1_old_planes=2)
    hi = _e1(e1_recent=[[1000, 6]])                 # every token 6 planes
    p_lo = _ppl(model, ids, lo, _kqs(stats, lo))
    p_hi = _ppl(model, ids, hi, _kqs(stats, hi, 3))
    p_fp = _ppl(model, ids, KVQuantConfig("none"))
    assert abs(p_hi - p_fp) < abs(p_lo - p_fp)
    with pytest.raises(ValueError):                 # extension planes missing
        with KVHook(model, hi, _kqs(stats, hi, 0)):
            pass


# ------------------------------------------------------------------ E7

def test_drop_zp_is_exact(tiny):
    model, ids, stats = tiny
    for e1 in (False, True):
        a = KVQuantConfig("omni", 3, 3, k_quant="bcq", v_quant="bcuq", e1=e1)
        b = KVQuantConfig("omni", 3, 3, k_quant="bcq", v_quant="bcuq", e1=e1, k_drop_zp=True)
        pa, pb = _ppl(model, ids, a, _kqs(stats, a)), _ppl(model, ids, b, _kqs(stats, b))
        assert abs(pa - pb) / pa < 1e-5, (e1, pa, pb)


def test_weighted_ls_uniform_weights_equal_plain():
    g = torch.Generator().manual_seed(0)
    s = torch.where(torch.rand(3, 400, 3, generator=g) > 0.5, 1.0, -1.0)
    y = torch.randn(3, 400, generator=g)
    a0 = least_squares_alpha(y, s)
    a1 = least_squares_alpha(y, s, weights=torch.full((3, 400), 2.5))
    assert torch.allclose(a0, a1, atol=1e-5)
    k = _keys().T.contiguous()
    f0 = bcq_fit(k, 3, offset="mid")
    f1 = bcq_fit(k, 3, offset="mid", weights=torch.ones_like(k))
    assert torch.allclose(f0["alpha"], f1["alpha"], atol=1e-5)


def test_weighted_fit_protects_heavy_token():
    k = _keys()
    w = torch.ones_like(k)
    w[0] = 2000.0                                   # the sink gets the attention
    q0 = calibrate_key_quantizer(k, 3, "bcq")
    q1 = calibrate_key_quantizer(k, 3, "bcq", fit_w=fit_weights(w), fit_w_tag="t")
    e0 = (q0(k[:1]) - k[:1]).pow(2).mean()
    e1 = (q1(k[:1]) - k[:1]).pow(2).mean()
    assert e1 < e0
    with pytest.raises(ValueError):
        calibrate_key_quantizer(k, 3, "bcuq", fit_w=fit_weights(w))


def test_attn_fit_hook_runs(tiny):
    model, ids, stats = tiny
    cfg = KVQuantConfig("omni", 3, 3, k_quant="bcq", v_quant="bcuq", k_fit_weight="attn",
                        k_fit_mix=0.5)
    assert cfg.label().endswith("-aw0.5")
    assert math.isfinite(_ppl(model, ids, cfg, _kqs(stats, cfg)))
    with pytest.raises(ValueError):
        KVQuantConfig("omni", 3, 3, k_quant="bcuq", k_fit_weight="attn")


# ------------------------------------------------------------------ E3

def test_exit_rule_is_certified():
    torch.manual_seed(0)
    T, D, P = 64, 16, 4
    alpha = torch.rand(D, P).sort(-1, descending=True).values
    signs = torch.where(torch.rand(T, D, P) > 0.5, 1.0, -1.0)
    signs[0] = 1.0                                   # a dominant token
    q = torch.randn(T, D) * 0.8
    st = exit_stats(q, signs, alpha, [2.0, 4.0], q_mins=(0, 32))
    for qm in (0, 32):
        s = summarize(merge(None, st[qm]))
        assert s["bound_violations_1"] == 0 and s["bound_violations_2"] == 0
        assert 0 < s["remainder_over_U1"] <= 1
        for tau in (2.0, 4.0):
            r = s[tau]
            assert 1 <= r["avg_k_planes"] <= P
            assert r["exit_by_plane1"] <= r["exit_by_plane2"] <= r["exit_by_plane3"]
            # each dropped token has weight < e^-tau x the best one
            assert r["dropped_mass_max"] <= (T - 1) * math.exp(-tau)
    s0 = summarize(merge(None, st[0]))
    assert s0[4.0]["exit_by_plane3"] <= s0[2.0]["exit_by_plane3"]   # larger tau, fewer exits


def test_e3_drop_emulation(tiny):
    model, ids, stats = tiny
    base = KVQuantConfig("omni", 3, 3, k_quant="bcq", v_quant="bcuq", as_bit_frac=0.25)
    ref = _ppl(model, ids, base, _kqs(stats, base))
    # tau huge: nothing dropped, same as the plain hook
    cfg = KVQuantConfig("omni", 3, 3, k_quant="bcq", v_quant="bcuq", as_bit_frac=0.25,
                        e3_tau=1e9)
    from omnilut.eval.perplexity import perplexity
    with KVHook(model, cfg, _kqs(stats, cfg)) as h:
        got = perplexity(model, ids, seqlen=128)[0]
    assert abs(got - ref) / ref < 1e-4 and h.e3["e3_v_rows_skipped"] == 0
    # sharpen the random model's attention so that tokens can exit
    import copy
    sharp = copy.deepcopy(model)
    for n, m in sharp.named_modules():
        if hasattr(m, "q_proj") and hasattr(m, "k_proj"):
            m.q_proj.weight.data *= 40
            m.q_proj.bias.data *= 40
    # small tau drops tokens; a zero mass cap drops nothing again
    lo = KVQuantConfig("omni", 3, 3, k_quant="bcq", v_quant="bcuq", e3_tau=1.0)
    with KVHook(sharp, lo, _kqs(stats, lo)) as h:
        p_lo = perplexity(sharp, ids, seqlen=128)[0]
    assert h.e3["e3_v_rows_skipped"] > 0 and h.e3["e3_avg_k_planes"] < 3
    assert math.isfinite(p_lo)
    cap = KVQuantConfig("omni", 3, 3, k_quant="bcq", v_quant="bcuq", e3_tau=1.0, e3_mass_cap=0.0)
    with KVHook(sharp, cap, _kqs(stats, cap)) as h:
        perplexity(sharp, ids, seqlen=128)
    assert h.e3["e3_v_rows_skipped"] == 0
    assert "e3t1c0" in cap.label()
    # E1 tiers + E3: huge tau == E1 alone; small tau skips rows
    e1 = _e1(e1_sink_tokens=1, e1_recent=[[16, 4]], as_bit_frac=0.25)
    k1 = _kqs(stats, e1, 5)
    ref1 = _ppl(sharp, ids, e1, k1)
    both = _e1(e1_sink_tokens=1, e1_recent=[[16, 4]], as_bit_frac=0.25, e3_tau=1e9)
    with KVHook(sharp, both, k1) as h:
        got = perplexity(sharp, ids, seqlen=128)[0]
    assert abs(got - ref1) / ref1 < 1e-4 and h.e3["e3_v_rows_skipped"] == 0
    both = _e1(e1_sink_tokens=1, e1_recent=[[16, 4]], as_bit_frac=0.25, e3_tau=1.0)
    with KVHook(sharp, both, k1) as h:
        assert math.isfinite(perplexity(sharp, ids, seqlen=128)[0])
    assert h.e3["e3_v_rows_skipped"] > 0


@pytest.mark.parametrize("tiers", [{}, dict(e1=True, e1_sink_tokens=1, e1_recent=[[16, 4]])])
def test_e3_final_rule(tiny, tiers):
    """e3_rule final: nothing dropped at a huge tau (== no skipping), at least the
    bound rule's share at the same tau, and every key plane counted as read."""
    import copy
    from omnilut.eval.perplexity import perplexity
    model, ids, stats = tiny
    sharp = copy.deepcopy(model)
    sharp.model.decoder.layers = sharp.model.decoder.layers[:1]     # same inputs for both rules
    for n, m in sharp.named_modules():
        if hasattr(m, "q_proj") and hasattr(m, "k_proj"):
            m.q_proj.weight.data *= 40
            m.q_proj.bias.data *= 40
    out = {}
    for rule in ("bound", "final"):
        for tau in (2.0, 1e9):
            cfg = KVQuantConfig("omni", 3, 3, k_quant="bcq", v_quant="bcuq", as_bit_frac=0.25,
                                e3_tau=tau, e3_rule=rule, **tiers)
            kq = {k: v for k, v in _kqs(stats, cfg, *([5] if tiers else [])).items() if ".0." in k}
            with KVHook(sharp, cfg, kq) as h:
                ppl = perplexity(sharp, ids, seqlen=128)[0]
            out[rule, tau] = (ppl, h.e3)
    assert abs(out["final", 1e9][0] / out["bound", 1e9][0] - 1) < 1e-5
    assert out["final", 1e9][1]["e3_v_rows_skipped"] == 0
    b, f = out["bound", 2.0][1], out["final", 2.0][1]
    assert f["e3_v_rows_skipped"] > b["e3_v_rows_skipped"] > 0
    assert f["e3_avg_k_planes"] == f["e3_full_k_planes"]            # every key plane is read
    assert 0 < f["e3_dropped_mass_max"] < 1
    assert "final" in cfg.label()
    with pytest.raises(ValueError):
        KVQuantConfig("omni", 3, 3, k_quant="bcq", v_quant="bcuq", e3_tau=8, e3_rule="final", e3_mass_cap=0.01)


# ------------------------------------------------------------------ E1 / E3 on Llama (post-RoPE keys)

def _tiny_llama(kv_heads=4):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    return LlamaForCausalLM(LlamaConfig(
        vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=kv_heads, max_position_embeddings=256)).eval()


@pytest.fixture(scope="module")
def tiny_llama():
    from omnilut.calib.collect import CalibConfig, collect_calibration
    model = _tiny_llama()
    for m in model.modules():                       # peaked attention, so E3 can drop tokens
        if hasattr(m, "q_proj"):
            m.q_proj.weight.data *= 40
    torch.manual_seed(1)
    ids = torch.randint(0, 512, (1, 4 * 128))
    torch.manual_seed(2)
    cal = torch.randint(0, 512, (1, 2000))
    stats = collect_calibration(model, None, CalibConfig(nsamples=4, seqlen=128,
                                tokens_per_sample=64, key_rope="post"), ids=cal)
    return model, ids, stats


def test_llama_no_tiers_matches_post_rope_hook(tiny_llama):
    model, ids, stats = tiny_llama
    for kq in ("bcq", "bcuq"):
        kw = dict(k_quant=kq, v_group_size=16, as_bit_frac=0.25, key_rope="post")
        base = KVQuantConfig("omni", 3, 3, v_quant="bcuq", **kw)
        ref = _ppl(model, ids, base, _kqs(stats, base))
        for cfg in (_e1(**kw), KVQuantConfig("omni", 3, 3, v_quant="bcuq", e3_tau=1e9, **kw)):
            got = _ppl(model, ids, cfg, _kqs(stats, cfg))
            assert abs(got - ref) / ref < 1e-4, (cfg.label(), got, ref)


@torch.no_grad()
def test_llama_tiers_match_a_per_query_loop(tiny_llama):
    """First block's output against a loop over queries, each reading a cache
    of rotated keys at the plane count its tiers prescribe."""
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    model, ids, stats = tiny_llama
    T, H, D, L = 40, 4, 16, 24
    cfg = _e1(k_quant="bcq", v_group_size=16, as_bit_frac=0.25, key_rope="post",
              e1_sink_tokens=1, e1_recent=[[4, 5], [L, 4]], e1_old_planes=2)
    kqs = _kqs(stats, cfg, 5)
    name = next(iter(kqs))
    attn = dict(model.named_modules())[name]
    seen = {}
    h1 = attn.register_forward_hook(
        lambda m, a, kw, o: seen.update(h=kw["hidden_states"], rope=kw["position_embeddings"]),
        with_kwargs=True)
    with KVHook(model, cfg, kqs):
        h2 = attn.register_forward_hook(lambda m, a, o: seen.update(out=o[0]))
        model(ids[:, :T], use_cache=False)
        h2.remove()
    h1.remove()
    h = seen["h"]
    hd = lambda x: x.view(1, T, H, D).transpose(1, 2)                      # noqa: E731
    q, k = apply_rotary_pos_emb(hd(attn.q_proj(h)), hd(attn.k_proj(h)), *seen["rope"])
    k = k.transpose(1, 2).reshape(1, T, H * D)
    offs = [-1, 1, 2, 5]
    kh = decode_keys(k, kqs[name], kqs[name].ext, offs)
    vh = decode_values(attn.v_proj(h), 3, 16, 5, offs)
    out = torch.zeros(T, H, D)
    for t in range(T):
        d = [5 if s == 0 else 2 if t - s < 4 else 1 if t - s < L else -1 for s in range(t + 1)]
        ks = torch.stack([kh[d[s]][0, s] for s in range(t + 1)]).view(t + 1, H, D)
        vs = torch.stack([vh[d[s]][0, s] for s in range(t + 1)]).view(t + 1, H, D)
        p = torch.softmax(torch.einsum("hd,shd->hs", q[0, :, t], ks) * D ** -0.5, -1)
        out[t] = torch.einsum("hs,shd->hd", p, vs)
    assert torch.allclose(attn.o_proj(out.reshape(T, H * D)), seen["out"][0], atol=1e-5)


def test_llama_e1_with_e3(tiny_llama):
    model, ids, stats = tiny_llama
    from omnilut.eval.perplexity import perplexity
    kw = dict(v_group_size=16, as_bit_frac=0.25, key_rope="post", e1_sink_tokens=1,
              e1_recent=[[16, 4]])
    e1 = _e1(**kw)
    ref = _ppl(model, ids, e1, _kqs(stats, e1, 5))
    skipped = {}
    for tau in (1e9, 1.0):
        cfg = _e1(e3_tau=tau, **kw)
        with KVHook(model, cfg, _kqs(stats, cfg, 5)) as h:
            got = perplexity(model, ids, seqlen=128)[0]
        skipped[tau] = h.e3["e3_v_rows_skipped"]
        assert math.isfinite(got)
        if tau == 1e9:
            assert abs(got - ref) / ref < 1e-4
    assert skipped[1e9] == 0 and skipped[1.0] > 0


def test_e1_key_rope_must_fit_the_model(tiny, tiny_llama):
    model, _ids, stats = tiny_llama
    with pytest.raises(ValueError, match="needs key_rope 'post'"):
        with KVHook(model, _e1(), _kqs(stats, _e1())):
            pass
    opt, _ids, ostats = tiny
    post = _e1(key_rope="post")
    with pytest.raises(ValueError, match="needs a RoPE model"):
        with KVHook(opt, post, _kqs(ostats, post)):
            pass
