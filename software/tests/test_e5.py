"""E5 RoPE-aware key channel permutation for LUT groups / AS-Bit."""
import json
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pytest
import torch

from omnilut.calib.collect import CalibStats
from omnilut.patch_attention import KVQuantConfig
from omnilut.quant.e5_perm import (e5_groups_touched, e5_permutation, group_mask, groups_touched,
                                   layout_stats, packed_groups_touched, permuted_rope,
                                   rope_rotate_half)
from omnilut.quant.key_channel import ChannelBCQuant
from omnilut.runner import key_quantizers_for


def _rope_tables(T, D, base=10000.0):
    inv = 1.0 / base ** (torch.arange(0, D, 2).float() / D)
    ang = torch.arange(T).float()[:, None] * inv[None]
    emb = torch.cat([ang, ang], -1)
    return emb.cos(), emb.sin()


def test_group_mask_and_touched():
    torch.manual_seed(0)
    s = torch.rand(64)
    m = group_mask(s, 0.25, 4)
    assert int(m.sum()) == 16 and groups_touched(m) == pytest.approx(0.25)
    assert m.reshape(-1, 4).all(1).sum() == 4          # whole groups
    g = s.reshape(16, 4).sum(1)
    assert set(m.reshape(-1, 4).all(1).nonzero().flatten().tolist()) == \
        set(g.topk(4).indices.tolist())


@pytest.mark.parametrize("rope", [False, True])
def test_e5_packs_any_mask(rope):
    torch.manual_seed(1)
    D, H = 128, 3
    for _ in range(5):
        m = torch.zeros(H * D, dtype=torch.bool)
        m[torch.randperm(H * D)[:H * D // 4]] = True      # scattered, 25%
        nat = groups_touched(m)
        e5 = e5_groups_touched(m, D, rope)
        assert e5 == pytest.approx(packed_groups_touched(m, D, rope))
        assert nat > 0.5                                  # scattered: ~68% of groups
        # packed: 25% up to rounding (per head, per half with RoPE)
        assert e5 <= 0.25 + (2 if rope else 1) * H / (H * D / 4) + 1e-6
        perm, sign = e5_permutation(m, D, rope)
        assert sorted(perm.tolist()) == list(range(H * D))
        assert ((perm // D) == torch.arange(H * D) // D).all()   # stays in its head
        if not rope:
            assert (sign == 1).all()


def test_e5_rope_commutes_and_qk_unchanged():
    """Folding the E5 reorder into W_q/W_k rows and running RoPE with the
    permuted (and sign-flipped) tables gives the permuted post-RoPE vectors,
    so q.k after RoPE is unchanged."""
    torch.manual_seed(2)
    D, T, hid = 16, 7, 24
    m = torch.zeros(D, dtype=torch.bool)
    m[[1, 3, 9, 12, 14]] = True                     # pairs with one or two high members
    perm, sign = e5_permutation(m, D, rope=True)
    cos, sin = _rope_tables(T, D)
    Wq, Wk = torch.randn(D, hid), torch.randn(D, hid)
    h = torch.randn(T, hid)
    q, k = rope_rotate_half(h @ Wq.T, cos, sin), rope_rotate_half(h @ Wk.T, cos, sin)
    qp = permuted_rope(h @ Wq[perm].T, cos, sin, perm, sign)
    kp = permuted_rope(h @ Wk[perm].T, cos, sin, perm, sign)
    assert torch.allclose(qp, q[:, perm], atol=1e-5) and torch.allclose(kp, k[:, perm], atol=1e-5)
    assert torch.allclose(qp @ kp.T, q @ k.T, atol=1e-4)
    # the permuted tables are still RoPE tables: one frequency per pair (f, f + D/2)
    cp, sp = cos[:, perm], sin[:, perm] * sign
    assert torch.equal(cp[:, :D // 2], cp[:, D // 2:]) and torch.equal(sp[:, :D // 2], sp[:, D // 2:])
    # high-bit channels are in front of each half
    hi = m[perm]
    assert groups_touched(hi) == packed_groups_touched(m, D, True)


def test_rope_matches_hf():
    tr = pytest.importorskip("transformers")
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    torch.manual_seed(3)
    T, D = 5, 8
    cos, sin = _rope_tables(T, D)
    q, k = torch.randn(1, 2, T, D), torch.randn(1, 2, T, D)
    q2, k2 = apply_rotary_pos_emb(q, k, cos[None], sin[None])
    assert torch.allclose(q2, rope_rotate_half(q, cos, sin), atol=1e-6)


def test_permutation_is_accuracy_neutral():
    """Per-channel key quantizers are permutation-equivariant: E5 does not
    change the quantized keys, only where they sit."""
    torch.manual_seed(4)
    C = 32
    q = ChannelBCQuant(torch.randn(C), torch.rand(C, 4).sort(-1, descending=True).values,
                       torch.full((C,), 4, dtype=torch.long))
    m = torch.zeros(C, dtype=torch.bool)
    m[::3] = True
    perm, _ = e5_permutation(m, 16, rope=True)
    qp = ChannelBCQuant(q.zp[perm], q.alpha[perm], q.bits[perm])
    x = torch.randn(10, C)
    assert torch.equal(qp(x[:, perm]), q(x)[:, perm])


def _stats(c=32, n=256):
    torch.manual_seed(5)
    keys = {f"l{i}": (torch.randn(n, c) * torch.linspace(0.5, 4, c)).half() for i in range(2)}
    qe = {f"l{i}": torch.rand(c) + 0.5 for i in range(2)}
    return CalibStats(keys=keys, q_energy=qe, n_tokens=n)


def test_group_unit_config_and_stats():
    base = dict(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", as_bit_frac=0.25)
    ch = KVQuantConfig(**base)
    gr = KVQuantConfig(**base, as_bit_unit="group")
    assert gr.label() == ch.label().replace("-as25", "-as25grp4")
    st = _stats()
    kq_c, avg_c = key_quantizers_for(ch, st, {}, "cpu")
    kq_g, avg_g = key_quantizers_for(gr, st, {}, "cpu")
    assert avg_c == avg_g == pytest.approx(3.25)          # same bits
    for q in kq_g.values():
        hi = (q.bits == 4).reshape(-1, 4)
        assert (hi.all(1) | ~hi.any(1)).all()             # whole groups
    s = layout_stats(kq_g, 16, rope=False)
    assert s["groups_touched_natural"] == pytest.approx(0.25)
    s = layout_stats(kq_c, 16, rope=True)
    assert s["groups_touched_e5"] <= s["groups_touched_natural"]
    assert s["high_channel_frac"] == pytest.approx(0.25)


def test_group_unit_validation():
    with pytest.raises(ValueError):
        KVQuantConfig(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", as_bit_unit="group")
    with pytest.raises(ValueError):
        KVQuantConfig(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", as_bit_frac=0.25,
                      as_bit_unit="pair")
    # default unchanged
    assert KVQuantConfig().as_bit_unit == "channel" and not KVQuantConfig().e5_report


def test_ppl_rows_report_e5(tmp_path, fake_load):
    from test_runs import TEXT, _load_script
    import omnilut.runner as runner
    ppl = _load_script("ppl")
    data = tmp_path / "wiki.raw"
    data.write_text(TEXT, encoding="utf-8")
    pairs = runner.parse_entries([
        dict(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", as_bit_frac=0.25, e5_report=True),
        dict(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", as_bit_frac=0.25,
             as_bit_unit="group"),
    ], defaults=dict(v_group_size=16))
    from omnilut.calib.collect import CalibConfig
    out = tmp_path / "rows.jsonl"
    rows = ppl.run("tiny", pairs, seqlen=64, device="cpu", max_chunks=2, data_file=str(data),
                   calib_cfg=CalibConfig(nsamples=2, seqlen=64, tokens_per_sample=32,
                                         data_file=str(data)),
                   out=str(out))
    assert [r["as_bit_unit"] for r in rows] == ["channel", "group"]
    assert rows[1]["e5"]["groups_touched_natural"] == pytest.approx(0.25)
    assert rows[0]["e5"]["groups_touched_e5"] <= rows[0]["e5"]["groups_touched_natural"]
    assert len(out.read_text().splitlines()) == 2
    json.dumps(rows)


from test_runs import fake_load  # noqa: E402,F401  (fixture)


@torch.no_grad()
def test_group_unit_on_post_rope_llama():
    pytest.importorskip("transformers")
    from test_rope import ids, tiny_llama
    from omnilut.calib.collect import CalibConfig, collect_calibration
    from omnilut.calib.keys import build_key_quantizers
    from omnilut.patch_attention import KVHook
    m = tiny_llama()
    st = collect_calibration(m, None, CalibConfig(nsamples=2, seqlen=64, tokens_per_sample=16,
                                                  key_rope="post"), device="cpu",
                             ids=ids(T=400, seed=3))
    x, outs = ids(), {}
    for unit in ("channel", "group"):
        cfg = KVQuantConfig(mode="omni", k_bits=3, v_bits=3, k_quant="bcq", as_bit_frac=0.25,
                            key_rope="post", as_bit_unit=unit, e5_report=True)
        kqs = build_key_quantizers(st, cfg, verbose=False)
        with KVHook(m, cfg, kqs):
            outs[unit] = m(x).logits
        s = layout_stats(kqs, 16, rope=True)
        if unit == "group":
            assert s["groups_touched_natural"] == pytest.approx(0.25)
        assert s["groups_touched_e5"] <= 0.25 + 2 * 4 / 16 + 1e-6
    assert torch.isfinite(outs["group"]).all() and not torch.equal(outs["channel"], outs["group"])
