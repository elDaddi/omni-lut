"""E6 prompt-adapted key scales."""
import pytest
import torch

from omnilut.patch_attention import KVHook, KVQuantConfig
from omnilut.quant.e6_adapt import PromptAdaptedKey, calib_reference, summary
from omnilut.quant.key_channel import calibrate_key_quantizer


def _keys(n=512, c=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, c, generator=g) * torch.linspace(0.5, 3, c) + torch.linspace(-1, 1, c)


@pytest.mark.parametrize("method", ["bcq", "bcuq"])
def test_same_stats_is_identity(method):
    k = _keys()
    q = calibrate_key_quantizer(k, 3, method)
    ref = calib_reference(k, None, 0, skip=0)
    a = PromptAdaptedKey(q, ref, tokens=0, skip=0, stat="std")
    assert torch.allclose(a(k[None])[0], q(k), atol=1e-5)


@pytest.mark.parametrize("stat", ["std", "range"])
def test_scale_equivariance(stat):
    """Keys spread 1.5x around the calibrated zero point: the adapted quantizer
    gives exactly 1.5x the deviation of the calibrated one (greedy signs are
    scale invariant)."""
    k = _keys()
    q = calibrate_key_quantizer(k, 3, "bcq")
    ref = calib_reference(k, None, 0, skip=0)
    x = q.zp + 1.5 * (k - q.zp)
    a = PromptAdaptedKey(q, ref, tokens=0, skip=0, stat=stat)
    want = q.zp + 1.5 * (q(k) - q.zp)
    assert torch.allclose(a(x[None])[0], want, atol=1e-4)
    log = []
    PromptAdaptedKey(q, ref, tokens=0, skip=0, stat=stat, log=log)(x[None])
    assert summary(log)["e6_s_median"] == pytest.approx(1.5, rel=1e-3)


def test_first_tokens_only_and_clamp_and_head_pool():
    k = _keys(c=8)
    q = calibrate_key_quantizer(k, 3, "bcq")
    ref = calib_reference(k, None, 0, skip=0)
    x = k.clone()
    x[64:] = q.zp + 10 * (x[64:] - q.zp)          # later tokens must not count
    a = PromptAdaptedKey(q, ref, tokens=63, skip=1, stat="std", clamp=2.0)
    s, dz = a.scales(x)
    assert (s < 1.5).all() and (dz == 0).all()
    s, _ = PromptAdaptedKey(q, ref, tokens=0, skip=1, clamp=2.0).scales(x)
    assert torch.allclose(s, torch.full_like(s, 2.0))
    s, _ = PromptAdaptedKey(q, ref, tokens=63, pool="head", head_dim=4).scales(x)
    assert s[:4].unique().numel() == 1 and s[4:].unique().numel() == 1


def test_reference_drops_sink_rows():
    k = _keys(n=4 * 64)
    k[::64] += 100                                # sink row first in every window
    r0 = calib_reference(k, 64, keep_first=1, skip=1)
    r1 = calib_reference(k[torch.arange(k.shape[0]) % 64 != 0], None, 0, skip=0)
    assert torch.allclose(r0["std"], r1["std"], rtol=1e-4)


def test_config_label_and_checks():
    c = KVQuantConfig(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", as_bit_frac=0.25,
                      e6_tokens=256)
    assert c.label().endswith("-e6std256")
    c = KVQuantConfig(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", e6_tokens=0,
                      e6_stat="range", e6_center="prompt", e6_pool="head")
    assert c.label().endswith("-e6rangeallch")
    with pytest.raises(ValueError):
        KVQuantConfig(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", e6_tokens=256, e1=True)
    with pytest.raises(ValueError):
        KVQuantConfig(mode="uniform", k_bits=3, v_bits=3, e6_tokens=256)


def test_hook_end_to_end():
    transformers = pytest.importorskip("transformers")
    from omnilut.calib.collect import CalibConfig, collect_calibration
    from omnilut.eval.perplexity import perplexity
    from omnilut.runner import key_quantizers_for
    torch.manual_seed(0)
    m = transformers.OPTForCausalLM(transformers.OPTConfig(
        vocab_size=512, hidden_size=64, num_hidden_layers=2, ffn_dim=128,
        num_attention_heads=4, max_position_embeddings=256, word_embed_proj_dim=64)).eval()
    st = collect_calibration(m, None, CalibConfig(nsamples=4, seqlen=128, tokens_per_sample=64),
                             ids=torch.randint(0, 512, (1, 2000)))
    ids = torch.randint(0, 512, (1, 256))
    base = KVQuantConfig(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", as_bit_frac=0.25)
    kqs, _ = key_quantizers_for(base, st, {}, "cpu")
    with KVHook(m, base, kqs):
        p0, _ = perplexity(m, ids, seqlen=128)
    cfg = KVQuantConfig(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", as_bit_frac=0.25,
                        e6_tokens=64)
    kqs, _ = key_quantizers_for(cfg, st, {}, "cpu")
    with KVHook(m, cfg, kqs) as h:
        p1, _ = perplexity(m, ids, seqlen=128)
    assert len(h.e6_log) == 2 * 2                 # 2 layers x 2 chunks
    assert p1 > 0 and abs(p1 - p0) / p0 < 0.5


def test_calib_positions_match_sampler():
    """Rebuilt calibration positions equal the rows the sampler kept."""
    import torch.nn as nn
    from omnilut.calib.collect import CalibConfig, collect_calibration
    from omnilut.quant.e6_adapt import calib_positions

    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.k_proj, self.v_proj, self.q_proj = (nn.Linear(1, 1, bias=False) for _ in range(3))
            for l in (self.k_proj, self.v_proj, self.q_proj):
                nn.init.ones_(l.weight)

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = Attn()

        def forward(self, ids, use_cache=False):
            x = torch.arange(ids.shape[1], dtype=torch.float32)[None, :, None]
            self.attn.q_proj(x), self.attn.k_proj(x), self.attn.v_proj(x)

    cfg = CalibConfig(nsamples=3, seqlen=100, tokens_per_sample=20, seed=5, keep_first=1)
    st = collect_calibration(M(), None, cfg, ids=torch.zeros(1, 500, dtype=torch.long))
    pos = calib_positions(st.config)
    assert torch.equal(pos.float(), st.keys["attn"][:, 0].float())


def test_position_matched_reference():
    k = torch.randn(400, 4)
    pos = torch.arange(400) % 100
    k[pos >= 50] *= 4                               # later positions spread more
    r = calib_reference(k, 100, 0, skip=0, positions=pos, pos_range=(0, 50))
    assert (r["std"] < 1.5).all()
    assert (calib_reference(k, 100, 0, skip=0)["std"] > 2).all()
    c = KVQuantConfig(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", e6_tokens=256,
                      e6_ref="pos")
    assert c.label().endswith("-e6std256p")


def test_fixed_scale_control():
    k = _keys()
    q = calibrate_key_quantizer(k, 3, "bcq")
    a = PromptAdaptedKey(q, calib_reference(k, None, 0), tokens=0, fixed=1.5)
    x = q.zp + 1.5 * (k - q.zp)
    assert torch.allclose(a(x[None])[0], q.zp + 1.5 * (q(k) - q.zp), atol=1e-4)
    c = KVQuantConfig(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", e6_tokens=0, e6_fixed=1.3)
    assert c.label().endswith("-e6fix1.3")
