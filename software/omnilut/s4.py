"""S4: dNLL-gated, simulator-scored search over E1 elastic bit-plane settings
(extension study, not in the paper; nothing here runs unless called).

E1 (omnilut.elastic) has four hand-set knobs: how many sink tokens and how
many planes they keep, which recent windows get extra planes, and whether
tokens older than every window lose their last plane (ageing). S4 picks them
instead, in three stages (software/scripts/s4_search.py):

  1. proxy    every candidate of a grid is scored by a cheap estimate of the
              attention-output error it causes (below), from FP calibration
              windows, in milliseconds per candidate;
  2. cost     average stored K/V bits at the cache length, decode KV bytes
              and energy from the Track B simulator, and (YAML `limits`) time and
              energy of whole runs with long inputs, prefill included: a setting
              that costs more than the reference there is out;
  3. gate     the proxy's best candidates per bit budget (and the cost/proxy
              Pareto front) get a held-out NLL on WikiText-2 *validation*
              chunks; dNLL vs FP16 must stay <= eps. Only the picks are then
              run on the test split, so nothing is tuned on test.

The proxy is E7's attention-weighted error carried to the block output. For
one query t of one head, o = sum_s p_s v_s. A key score error delta_s moves
o by sum_s p_s (delta_s - mean delta)(v_s - o) and a value error dv_s by
sum_s p_s dv_s. Treating the per-token errors as independent,

    E|do|^2 ~= sum_s p_s^2 delta_s^2 |v_s - o|^2      (keys)
             + sum_s p_s^2 |dv_s|^2                    (values)

p, v and o come from the FP model; delta_s = q . (k_s - k_hat_s) and dv_s use
the actual quantized codes with the plane count of the pair. The plane count
depends only on the key's age t - s (and on whether s is a sink position), so
per layer and plane offset d the pair terms are summed once into tables by
age, A_d[age], plus per-column tables C_d[s, age] for the first S positions
(possible sink tokens). Any candidate's proxy is then an exact sum of table
entries: no model pass per candidate. Each layer is normalised by sum_t |o_t|^2
of that layer, so the proxy is a sum of relative output errors over layers.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from omnilut.elastic import (avg_planes, check_block, decode_keys, decode_values,
                             heads_of, kv_heads_of, project_qkv)
from omnilut.patch_attention import KVQuantConfig


# ---------------------------------------------------------------- candidates

@dataclass(frozen=True)
class Candidate:
    """One E1 setting on a native b-bit Omni-LUT quantizer (k_bits = v_bits = b)."""
    b: int
    as_bit_frac: float = 0.25
    sink_tokens: int = 0
    sink_planes: int = 8
    recent: tuple = ()            # ((window, planes), ...)
    old: int | None = None        # planes of tokens older than every window (None = b)
    prefill: int | None = None    # planes the prefill reads of every token (None = b)

    @property
    def plain(self) -> bool:
        return (not self.sink_tokens and not self.recent and self.old in (None, self.b)
                and self.prefill in (None, self.b))

    def prompt_config(self, prompt: int, defaults: dict | None = None) -> KVQuantConfig:
        """The candidate as the hardware runs a generation: `prompt` prefill
        queries with one plane count for all tokens, tiers for the rest."""
        d = dict(defaults or {}, e1=True, e1_prompt_tokens=prompt)
        return self.kv_config(d)

    def kv_dict(self) -> dict:
        d = dict(k_bits=self.b, v_bits=self.b, as_bit_frac=self.as_bit_frac)
        if self.plain:
            return d
        d.update(e1=True, e1_sink_tokens=self.sink_tokens, e1_sink_planes=self.sink_planes,
                 e1_recent=[list(x) for x in self.recent])
        if self.old not in (None, self.b):
            d["e1_old_planes"] = self.old
        if self.prefill not in (None, self.b):
            d["e1_prefill_planes"] = self.prefill
        return d

    def kv_config(self, defaults: dict | None = None) -> KVQuantConfig:
        base = dict(mode="omni", k_quant="bcq", v_quant="bcuq", v_group_size=64)
        base.update(defaults or {})
        base.update(self.kv_dict())
        return KVQuantConfig(**base)

    def offsets(self) -> set:
        """Plane offsets d = planes - b this candidate uses."""
        old = self.b if self.old is None else self.old
        out = {old - self.b}
        out |= {p - self.b for _w, p in self.recent}
        if self.sink_tokens:
            out.add(self.sink_planes - self.b)
        return out

    def name(self) -> str:
        if self.plain:
            return f"KV{self.b}"
        s = f"b{self.b}"
        if self.sink_tokens:
            s += f" s{self.sink_tokens}x{self.sink_planes}"
        for w, p in self.recent:
            s += f" r{w}x{p}"
        if self.old not in (None, self.b):
            s += f" o{self.old}"
        if self.prefill not in (None, self.b):
            s += f" p{self.prefill}"
        return s


def grid(spec: dict) -> list[Candidate]:
    """Candidates from a grid spec (YAML `grid:` block). Keys, all optional:

      bases          native bit widths b             [3]
      as_bit_fracs   AS-Bit fractions                [0.25]
      sink_tokens    sink positions (0 = no sink)    [0, 1, 4]
      sink_planes    planes as offsets from b, or "N" for absolute N planes
                                                     [1, 2, "8"]
      windows        recent windows                  [16, 32, 64, 128, 256, 512]
      recent_planes  planes of a one-tier window (as sink_planes) [1, 2]
      two_tier       also [[W1, b+2], [W2, b+1]] for W1 < W2   true;
                     or the plane pairs themselves, e.g. [[2, 1], ["6", "5"]]
      old            offsets of the oldest tokens    [0, -1]
      prefill        planes the prefill reads: "b" (all native planes) and / or
                     "old" (only those the old tokens keep)     ["b"]
    """
    def planes(b, x):
        return int(x) if isinstance(x, str) else b + int(x)

    out = []
    for b in spec.get("bases", [3]):
        for frac in spec.get("as_bit_fracs", [0.25]):
            sinks = [(0, 8)]
            for n in spec.get("sink_tokens", [0, 1, 4]):
                if n:
                    sinks += [(n, planes(b, p)) for p in spec.get("sink_planes", [1, 2, "8"])]
            ws = spec.get("windows", [16, 32, 64, 128, 256, 512])
            recents = [()]
            recents += [((w, planes(b, d)),) for w in ws for d in spec.get("recent_planes", [1, 2])]
            tt = spec.get("two_tier", True)
            for hi, lo in ([[2, 1]] if tt is True else tt or []):
                recents += [((w1, planes(b, hi)), (w2, planes(b, lo)))
                            for w1, w2 in itertools.combinations(ws, 2)]
            for (n, sp), rec, od, pf in itertools.product(sinks, recents, spec.get("old", [0, -1]),
                                                          spec.get("prefill", ["b"])):
                if pf not in ("b", "old"):
                    raise ValueError(f"grid prefill must be b or old, got {pf!r}")
                if b + od < 1 or (n and sp <= b + od and not rec):
                    continue
                out.append(Candidate(b, float(frac), n, sp if n else 8, rec, b + od,
                                     b + od if pf == "old" and od else None))
    seen, uniq = set(), []
    for c in out:
        k = (c.b, c.as_bit_frac, c.sink_tokens, c.sink_planes if c.sink_tokens else 0,
             c.recent, c.old, c.prefill)
        if k not in seen:
            seen.add(k)
            uniq.append(c)
    return uniq


def avg_kv_bits(c: Candidate, avg_k_bits: float, L: int) -> dict:
    """Average stored K/V bits per element (as ppl.py reports them): at
    context L (what a decode cache of L tokens holds) and averaged over the
    query positions of an L-token chunk. avg_k_bits includes AS-Bit."""
    if c.plain:
        v = (avg_k_bits + c.b) / 2
        return dict(at_L=round(v, 4), chunk_mean=round(v, 4))
    pl = avg_planes(c.kv_config(), L)
    base = (avg_k_bits + c.b) / 2
    return dict(at_L=round(base + pl["at_L"] - c.b, 4),
                chunk_mean=round(base + pl["chunk_mean"] - c.b, 4))


# ---------------------------------------------------------------- proxy tables

@dataclass
class ProxyTables:
    """Per plane offset d (index d - d_min): A (n_d, T) by key age over key
    positions s >= S, C (n_d, S, T) for key positions s < S by age; keys and
    values kept apart. Already normalised per layer and summed over layers."""
    d_min: int
    S: int
    T: int
    AK: torch.Tensor
    AV: torch.Tensor
    CK: torch.Tensor
    CV: torch.Tensor
    meta: dict = field(default_factory=dict)

    def offsets(self) -> range:
        return range(self.d_min, self.d_min + self.AK.shape[0])

    def proxy(self, c: Candidate, parts: bool = False):
        """Proxy of candidate c (sum over layers of relative output error)."""
        T, S = self.T, self.S
        cfg = c.kv_config()
        if c.sink_tokens > S:
            raise ValueError(f"sink_tokens {c.sink_tokens} > table columns {S}")
        if c.plain:
            d_age = torch.zeros(T, dtype=torch.long)
            d_col = torch.zeros(S, T, dtype=torch.long)
        else:
            d_age = age_offsets(cfg, T)
            d_col = d_age[None].repeat(S, 1)
            if c.sink_tokens:
                d_col[:c.sink_tokens] = c.sink_planes - c.b
        lo, hi = self.d_min, self.d_min + self.AK.shape[0] - 1
        if int(d_age.min()) < lo or int(d_age.max()) > hi or int(d_col.min()) < lo \
                or int(d_col.max()) > hi:
            raise ValueError(f"{c.name()}: offsets outside the tables ({lo}..{hi})")
        ia = (d_age - lo)[None]                                    # (1, T)
        ic = (d_col - lo)[None]                                    # (1, S, T)
        k = self.AK.gather(0, ia).sum() + self.CK.gather(0, ic).sum()
        v = self.AV.gather(0, ia).sum() + self.CV.gather(0, ic).sum()
        if parts:
            return float(k + v), float(k), float(v)
        return float(k + v)

    def save(self, path):
        torch.save(vars(self), path)

    @classmethod
    def load(cls, path):
        return cls(**torch.load(path, map_location="cpu"))


def age_offsets(cfg: KVQuantConfig, T: int) -> torch.Tensor:
    """(T,) plane offset of a non-sink key by age 0..T-1 (smallest window wins,
    as in omnilut.elastic.tier_matrix)."""
    old = cfg.e1_old_planes if cfg.e1_old_planes is not None else cfg.k_bits
    age = torch.arange(T)
    d = torch.full((T,), old - cfg.k_bits, dtype=torch.long)
    for w, p in sorted(cfg.e1_recent or [], key=lambda x: -x[0]):
        d = torch.where(age < w, torch.full_like(d, p - cfg.k_bits), d)
    return d


class _TableCollector:
    """Forward hooks (outputs untouched) that accumulate the proxy tables."""

    def __init__(self, model, cfg: KVQuantConfig, kqs: dict, offsets, S: int,
                 head_chunk: int = 4):
        self.model, self.cfg, self.kqs = model, cfg, kqs
        self.offs = sorted(offsets)
        self.S, self.hc = S, head_chunk
        self.handles = []
        self.layers = {}                 # name -> dict of accumulated tensors

    def _acc(self, name, T, dev):
        if name not in self.layers:
            n = len(self.offs)
            z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=dev)  # noqa: E731
            self.layers[name] = dict(AK=z(n, T), AV=z(n, T), CK=z(n, self.S, T),
                                     CV=z(n, self.S, T), norm=z(()))
        return self.layers[name]

    def hook_fn(self, name):
        cfg, kq = self.cfg, self.kqs[name]

        @torch.no_grad()
        def hook(mod, args, kwargs, output):
            h = kwargs.get("hidden_states", args[0] if args else None)
            B, T, _ = h.shape
            H, D = heads_of(mod), mod.head_dim
            dev = h.device
            acc = self._acc(name, T, dev)
            extra = max(0, max(self.offs))
            ext = getattr(kq, "ext", None)
            if ext is None:
                ext = torch.zeros(kq.channels, 0)
            if ext.shape[1] < extra:
                raise ValueError(f"key extension has {ext.shape[1]} planes, need {extra}")
            q, k_fp, v_fp = project_qkv(mod, h, kwargs)
            k_fp, v_fp = k_fp.float(), v_fp.float()
            kh = decode_keys(k_fp, kq, ext, self.offs)
            vh = decode_values(v_fp, cfg.v_bits, cfg.v_group_size, extra, self.offs)
            hd = lambda x: x.float().view(B, T, H, D).transpose(1, 2)        # noqa: E731
            k, v = hd(k_fp), hd(v_fp)
            dk = {d: k - hd(x) for d, x in kh.items()}
            dv2 = {d: (v - hd(x)).pow(2).sum(-1) for d, x in vh.items()}          # (B, H, T)
            t = torch.arange(T, device=dev)
            age = (t[:, None] - t[None, :])
            causal = age >= 0
            S = min(self.S, T)
            body = causal.clone()
            body[:, :S] = False
            age_body = age[body]
            for h0 in range(0, H, self.hc):
                sl = slice(h0, min(H, h0 + self.hc))
                s = (q[:, sl] @ k[:, sl].transpose(-1, -2)).masked_fill(~causal, float("-inf"))
                p = torch.softmax(s, -1)
                o = p @ v[:, sl]                                                  # (B, h, T, D)
                acc["norm"] += o.pow(2).sum().double()
                vo = (v[:, sl].pow(2).sum(-1)[:, :, None, :]
                      - 2 * o @ v[:, sl].transpose(-1, -2)
                      + o.pow(2).sum(-1)[..., None]).clamp(min=0)                 # (B, h, T, T)
                p2 = p.pow(2)
                wk = p2 * vo
                for i, d in enumerate(self.offs):
                    delta = q[:, sl] @ dk[d][:, sl].transpose(-1, -2)
                    mk = (wk * delta.pow(2)).sum((0, 1))                          # (T, T)
                    mv = (p2 * dv2[d][:, sl][:, :, None, :]).sum((0, 1))
                    for m, A, C in ((mk, acc["AK"], acc["CK"]), (mv, acc["AV"], acc["CV"])):
                        A[i].index_add_(0, age_body, m[body].double())
                        for c in range(S):
                            col = m[c:, c].double()                               # ages 0..T-1-c
                            C[i, c, :col.shape[0]] += col
            return None
        return hook

    def __enter__(self):
        mods = dict(self.model.named_modules())
        for name in self.kqs:
            attn = mods[name]
            check_block(name, attn, self.cfg.key_rope)
            if kv_heads_of(attn) != heads_of(attn):
                raise ValueError(f"the E1 policy search has no grouped K/V heads ({name})")
            self.handles.append(attn.register_forward_hook(self.hook_fn(name), with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        return False

    def tables(self) -> ProxyTables:
        tot = None
        for acc in self.layers.values():
            nrm = acc["norm"].clamp(min=1e-30)
            part = {k: (acc[k] / nrm).float().cpu() for k in ("AK", "AV", "CK", "CV")}
            tot = part if tot is None else {k: tot[k] + part[k] for k in tot}
        T = tot["AK"].shape[1]
        return ProxyTables(d_min=self.offs[0], S=self.S, T=T, **tot,
                           meta=dict(layers=len(self.layers)))


@torch.no_grad()
def collect_tables(model: nn.Module, windows: list, cfg: KVQuantConfig, kqs: dict,
                   offsets, S: int = 4, head_chunk: int = 4, log=print) -> ProxyTables:
    """Run the FP model on `windows` (list of (1, T) id tensors of equal length)
    and build the proxy tables for plane offsets `offsets` (must be
    contiguous). kqs: calibrated key quantizers with .ext (E1 extension
    alphas) wide enough for max(offsets)."""
    offs = sorted(offsets)
    if offs != list(range(offs[0], offs[-1] + 1)):
        offs = list(range(offs[0], offs[-1] + 1))
    dev = next(model.parameters()).device
    with _TableCollector(model, cfg, kqs, offs, S, head_chunk) as col:
        for i, w in enumerate(windows):
            model(w.to(dev), use_cache=False)
            if log:
                log(f"  S4 proxy window {i + 1}/{len(windows)}")
    return col.tables()


# ---------------------------------------------------------------- selection

def spearman(x, y) -> float:
    """Spearman rank correlation (average ranks for ties)."""
    def ranks(a):
        a = list(a)
        order = sorted(range(len(a)), key=lambda i: a[i])
        r = [0.0] * len(a)
        i = 0
        while i < len(a):
            j = i
            while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    if len(x) < 3:
        return float("nan")
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def within(row: dict, budget: dict) -> bool:
    """budget: {at: max bits at L, chunk: max chunk-mean bits} (either optional).
    A row over the whole-run limits (over_limit, s4_search.py) fits no budget."""
    return (not row.get("over_limit") and row["bits_at_L"] <= budget.get("at", float("inf")) + 1e-9
            and row["bits_chunk_mean"] <= budget.get("chunk", float("inf")) + 1e-9)


def pareto(rows: list, x: str, y: str) -> list:
    """Rows not dominated in (x, y), both lower-is-better, sorted by x."""
    out, best = [], float("inf")
    for r in sorted(rows, key=lambda r: (r[x], r[y])):
        if r[y] < best - 1e-15:
            out.append(r)
            best = r[y]
    return out


def shortlist(rows: list, budgets: list, top_k: int = 4, n_front: int = 6,
              cost: str = "bits_at_L") -> list:
    """Candidates worth a held-out NLL: the top_k by proxy within each budget,
    plus up to n_front points spread along the (cost, proxy) Pareto front."""
    pick, seen = [], set()

    def add(r):
        if r["name"] not in seen:
            seen.add(r["name"])
            pick.append(r)
    for bud in budgets:
        for r in sorted((r for r in rows if within(r, bud)), key=lambda r: r["proxy"])[:top_k]:
            add(r)
    front = pareto([r for r in rows if not r.get("over_limit")], cost, "proxy")
    if front and n_front:
        step = max(1, len(front) / n_front)
        for i in range(min(n_front, len(front))):
            add(front[int(i * step)])
    return pick
