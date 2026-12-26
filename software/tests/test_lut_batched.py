"""omnilut.lut.batched: whole-model LUT arithmetic against the bit-exact golden model."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from omnilut.lut.batched import LutLinears, LutMath, group_bound, running_group_bound
from omnilut.lut.fixed import FP16, FixedPoint, lut_gemm_fixed, weight_bound
from omnilut.lut.golden_model import BitPlaneMatrix, key_quantizer_head, lut_gemm
from omnilut.patch_attention import KVHook, KVQuantConfig
from test_e4_fixed import case
from test_extensions import _kqs, _ppl, tiny  # noqa: F401  (fixture)


def gemm(lut, a, W):
    """a @ W with the batched planes, W a BitPlaneMatrix."""
    order = torch.sort(-W.bits, stable=True).indices
    s = torch.where(W.signs, 1.0, -1.0)
    lsb = lut.grid(a.abs().amax(-1), group_bound(W.alpha, W.zp, order))
    acc = sum(lut.plane(a, W.alpha[:, i], s[..., i], lsb, W.zp if i == 0 else None, order)
              for i in range(W.b_max))
    return lut.finish(acc, lsb)


@pytest.mark.parametrize("K", [4, 13, 64])
@pytest.mark.parametrize("bits", [8, 16, 24])
def test_integer_tables_equal_golden_bits(K, bits):
    for seed in range(4):
        a, W = case(seed, M=5, K=K, N=9)
        a = a * torch.logspace(-6, 1, 5)[:, None]             # FP16 subnormal products too
        want, acc, _ = lut_gemm_fixed(a, W, FixedPoint(bits, 32))
        lut = LutMath("int", bits)
        assert torch.equal(gemm(lut, a, W), want)
        assert lut.summary()["lut_acc_overflow"] is False
        order = torch.sort(-W.bits, stable=True).indices
        assert group_bound(W.alpha, W.zp, order).item() == weight_bound(W)


def test_integer_tables_stay_exact_beyond_8192_rows():
    """The second MLP layer of OPT-6.7B has 16384 inputs and that of LLaMA2-7B 11008."""
    K = 11008
    g = torch.Generator().manual_seed(0)
    a = torch.ones(2, K) - 0.3 * torch.rand(2, K, generator=g)
    signs = torch.ones(K, 3)                                  # all signs equal: the largest sums
    signs[:, 1] = torch.where(torch.rand(K, generator=g) > 0.5, 1.0, -1.0)
    alpha, zp = torch.full((K,), 1.0), torch.zeros(K)
    lut = LutMath("int")
    lsb = lut.grid(a.abs().amax(-1), group_bound(alpha[:, None], zp))
    c = torch.round(torch.ldexp(a.half().double(), -lsb[:, None])).long()
    want = c @ signs.long()
    assert want.abs().max() > 2 ** 32                         # far beyond what one FP32 sum holds
    assert torch.equal(lut.plane(a, alpha, signs, lsb), want)


def test_accumulator_wraps_like_the_hardware():
    a, W = case(1, M=4, K=64, N=9)
    want, _, st = lut_gemm_fixed(a, W, FixedPoint(16, 13))
    lut = LutMath("int", 16, acc_bits=13)
    assert st.out_overflow > 0
    assert torch.equal(gemm(lut, a, W), want)
    assert lut.summary()["lut_acc_overflow"] is True


@pytest.mark.parametrize("K", [4, 13, 64])
def test_fp16_tables_pick_the_golden_entries(K):
    for seed in range(4):
        a, W = case(seed, M=5, K=K, N=9)
        got, want = gemm(LutMath("fp16"), a, W), lut_gemm(a, W, FP16)[0]
        # entries are equal; the FP32 additions run in another order
        size = (a.abs() @ (W.alpha.sum(1) + W.zp.abs()))[:, None]
        assert ((got - want).abs() / size).max() < 1e-6
        assert (got - a @ W.dequant(torch.float32)).abs().max() > 0


def test_running_bound_is_the_bound_of_every_prefix():
    a, W = case(3, K=11, b=4)
    W.alpha = W.alpha.sort(-1, descending=True).values
    r = running_group_bound(W.alpha, W.zp)
    for t in range(11):
        assert r[t].item() == group_bound(W.alpha[:t + 1], W.zp[:t + 1]).item()


TIERS = dict(e1=True, e1_sink_tokens=1, e1_sink_planes=8, e1_recent=[[16, 4]])


def cfg(lut, **kw):
    return KVQuantConfig(**{**dict(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", v_quant="bcuq",
                                   v_group_size=16, as_bit_frac=0.25, e4_lut=lut), **kw})


@pytest.mark.parametrize("kw", [{}, TIERS, {**TIERS, "e3_tau": 0.05}, {"e3_tau": 0.05, "e3_rule": "final"}])
def test_model_run(tiny, kw):
    """Error of the first block's attention output against the run without table
    arithmetic: none for "exact", FP16-sized for "fp16" and 24-bit entries, large
    for 8-bit ones. Median over tokens: with E2 on this random model a few tokens
    sit right at the skip threshold and change sides with any rounding."""
    model, ids, stats = tiny
    kqs = _kqs(stats, cfg(None, **kw), 5)
    out = model.model.decoder.layers[0].self_attn.out_proj

    def attn(c):
        got = []
        h = out.register_forward_pre_hook(lambda _m, a: got.append(a[0][0]))
        with KVHook(model, c, kqs), torch.no_grad():
            model(ids[:, :128])
        h.remove()
        return got[-1]                          # the emulated output comes last
    ref = attn(cfg(None, **(kw or {"e1": True})))
    err = {}
    for k, b in (("exact", 24), ("fp16", 24), ("int", 24), ("int", 8)):
        d = (attn(cfg(k, e4_bits=b, **kw)) - ref).norm(dim=-1) / ref.norm(dim=-1)
        err[k, b] = d.median().item()
    assert err["exact", 24] < 1e-6
    assert 1e-5 < err["int", 24] < err["fp16", 24] < 1e-3
    assert err["int", 8] > 5 * err["fp16", 24]
    plain = _ppl(model, ids, cfg(None, **kw), kqs)
    for k in ("exact", "fp16", "int"):
        assert _ppl(model, ids, cfg(k, **kw), kqs) == pytest.approx(plain, rel=1e-3)


def test_attention_block_equals_golden_gemms(tiny):
    """One block: scores and P.V of single queries, computed with lut_gemm_fixed."""
    from omnilut.elastic import project_qkv
    model, ids, stats = tiny
    c = cfg("int", e4_bits=16)
    kqs = _kqs(stats, c)
    name, attn = next((n, m) for n, m in model.named_modules() if n in kqs)
    seen = {}

    def grab(_m, args, kwargs, out):
        seen.update(h=kwargs.get("hidden_states", args[0] if args else None))
    outp = attn.out_proj.register_forward_pre_hook(lambda _m, a: seen.update(o=a[0]))
    with KVHook(model, c, kqs), torch.no_grad():
        h1 = attn.register_forward_hook(grab, with_kwargs=True)
        model(ids[:, :64])
        h1.remove()
    outp.remove()
    with torch.no_grad():
        q, k, v = project_qkv(attn, seen["h"], {})
    fx = FixedPoint(16, 32)
    for t in (0, 5, 30, 63):
        for hh in (0, 3):
            sl = slice(hh * 16, (hh + 1) * 16)
            Wk = BitPlaneMatrix.from_keys(k[0, :t + 1, sl], key_quantizer_head(kqs[name], hh, 16))
            s = lut_gemm_fixed(q[0, hh, t:t + 1], Wk, fx)[0]
            Wv = BitPlaneMatrix.from_values_bcuq(v[0, :t + 1, sl], 3)
            want = lut_gemm_fixed(torch.softmax(s, -1), Wv, fx)[0][0]
            assert torch.allclose(seen["o"][0, t, sl], want, rtol=1e-4, atol=1e-6)


def test_weight_layers(tiny):
    """W4 weights with one scale set per input channel run on the tables too."""
    import copy
    from omnilut.quant.weights import WeightQuantConfig, quantize_model_weights
    model, ids, stats = tiny
    m = copy.deepcopy(model)
    w = WeightQuantConfig(4, "bcq", None, w_scale_dir="in", w_fit="comp")
    quantize_model_weights(m, w, verbose=False, windows=[ids[:, i * 128:(i + 1) * 128] for i in range(4)])
    lin = m.model.decoder.layers[0].fc1
    zp, alpha, code, _ = LutLinears.prepare(lin)
    signs = torch.stack([(code >> j) & 1 for j in range(4)], -1).bool()
    W = BitPlaneMatrix(signs, alpha, zp, torch.full((len(zp),), 4))
    assert torch.allclose(W.dequant(torch.float32), lin.weight.T, atol=1e-6)
    x = torch.randn(3, 64)
    with LutLinears(m, LutMath("int", 24)) as ll, torch.no_grad():
        assert len(ll.mods) == 12
        assert torch.equal(lin(x), lut_gemm_fixed(x, W, FixedPoint(24, 32))[0] + lin.bias)
    assert "forward" not in lin.__dict__
    kqs = _kqs(stats, cfg(None))
    plain = _ppl(m, ids, cfg(None), kqs)
    assert _ppl(m, ids, cfg("exact"), kqs) == pytest.approx(plain, rel=1e-5)
    assert _ppl(m, ids, cfg("int"), kqs) == pytest.approx(plain, rel=1e-4)


@pytest.mark.parametrize("tune", [0, 8])
def test_lut_scales_match_the_stored_weights(tune):
    """The scales the LUT reads are the final ones, also after refits and scale tuning."""
    pytest.importorskip("transformers")
    from transformers import OPTConfig, OPTForCausalLM
    from omnilut.quant.binary_coding import decode, optimal_encode
    from omnilut.quant.weights import WeightQuantConfig, quantize_model_weights, target_linears
    torch.manual_seed(0)
    m = OPTForCausalLM(OPTConfig(
        vocab_size=512, hidden_size=64, num_hidden_layers=2, ffn_dim=128,
        num_attention_heads=4, max_position_embeddings=256, word_embed_proj_dim=64)).eval()
    windows = [torch.randint(0, 512, (1, 64)) for _ in range(6 + tune)]
    cfg = WeightQuantConfig(4, "bcq", None, w_scale_dir="in", w_fit="comp", w_nsamples=6,
                            w_refine=1, w_tune=tune, w_tune_lr=0.005)
    quantize_model_weights(m, cfg, verbose=False, windows=windows[:6], tune_windows=windows[6:] or None)
    for _n, mod in target_linears(m):
        zp, alpha = mod.lut_scales
        w = mod.weight.T.float()
        back = decode(optimal_encode(w, zp, alpha), zp[:, None], alpha[:, None, :])
        assert torch.allclose(back, w, atol=1e-5)
