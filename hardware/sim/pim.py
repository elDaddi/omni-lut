"""PIM study (first-order): decode Q.K^T computed next to the DRAM banks.

Option 1 ("pim"): the key cache stays in DRAM. It is stored as BCQ / BC-UQ
sign bit-planes, so q.k_t = sum over planes and 4-channel groups of
LUT[plane, group][4 sign bits of token t]. The accelerator's LGUs build
these LUTs from the query (alpha folded in, half-LUT of 8 entries per group
and plane, the same LUTs the PE array would use) and write them to a small
lookup + adder unit next to each bank. Every bank scores its own tokens at
internal (all-bank) bandwidth and only one score per token and head comes
back over the external bus. Softmax and P.V stay on the accelerator.

Option 1 + E2 ("pim+e2"): the bank also applies E2's value-row skip rule.
Banks first report their local maximum score per head; the accelerator
broadcasts the threshold; banks return only the surviving (token id, score)
pairs, and the accelerator reads only the surviving value rows (as E2 on
the accelerator). In-bank scoring here reads every key plane (no plane-wise
early exit inside the bank: the running maximum is not known there yet),
which is conservative.

Option 3 + E2 ("pimfull+e2"): P.V in the banks as well. The accelerator
computes the probabilities of the surviving tokens, builds one P.V LUT per
4-token group (8 entries, per-token step size folded in; the planes of
BC-UQ values are powers of two of one step, so one LUT serves every plane
by a shift) and writes it to the bank that holds those value rows. Each
bank looks up its value nibbles (4 tokens x 1 channel x 1 plane: needs a
token-group-major value layout, written 4 tokens at a time) and returns
one partial output vector (head_dim x 32 bit) per head. The zero-point
term (sum_t p_t zp_t) is done on the accelerator from the per-token zp.

Everything outside Q.K^T (and P.V for pimfull) (the linear layers, P.V, the VPU) is the normal
Track B model (workload.py, simulate.py), with the same dataflows.

Parameters with their source (PimConfig below). The memory side follows
LPDDR5-PIM, because the Omni-LUT baseline uses LPDDR5 at 51.2 GB/s:
  internal_bw_x      all-bank internal / external bandwidth. 8 = LP-Spec
                     (arXiv 2508.07227: 409.6 GB/s internal for one x64
                     LPDDR5 chip at 51.2 GB/s external) and Samsung
                     LPDDR5X-PIM (Hot Chips 2026: 614 vs 76.8 GB/s).
                     4 = Samsung LPDDR5-PIM as cited there (51.2 GB/s per
                     die, 4 dies per rank).
  internal_energy_x  energy of one bit read inside the bank / one bit moved
                     off chip. 0.15 = "in-DRAM transfers use about 15% of
                     the energy of off-DRAM transfers" (LP-Spec citing
                     Samsung). 0.45 = HBM2 breakdown of O'Connor et al.,
                     MICRO'17, Table 3: pre-GSA 1.51 of 1.51+1.17+0.80 pJ/b
                     (activation not counted), used as the pessimistic case.
  logic_energy_x     energy of one in-bank lookup+add relative to the same
                     event on the accelerator (DRAM-process logic is slower
                     and less dense). 2.0 = ASSUMPTION.
  lanes_per_bank     lookups per cycle per bank unit, at pim_freq_mhz.
                     ASSUMPTION: 64 lanes at 200 MHz (LP-Spec PIM clock):
                     one 256-bit column read = 64 four-bit nibbles = 64
                     lookups, so the unit keeps up with 8x internal bandwidth.
                     With E3 integer LUT entries (EB24) each lane is a table
                     read + 24/32-bit integer add, no multiplier.
  banks              64 = 16 banks/die x 4 dies (x64 LPDDR5 rank).
  sync_ns            per layer and request: local-max report + threshold
                     broadcast round trip (pim+e2 only). ASSUMPTION ~ 2 tRC.
Area is not modelled; see the report for the per-bank unit's size estimate.
"""
from dataclasses import dataclass, replace

from .energy import COMPONENTS, static_energy_pj
from .simulate import simulate_op
from .vpu import decode_layer as vpu_decode_layer, cycles as vpu_cycles, energy_pj as vpu_energy_pj
from .workload import decode_layer_ops, key_bits_per_vector, key_static_bits, key_steps

VARIANTS = ("omni", "omni+e2", "pim", "pim+e2", "pimfull+e2")


@dataclass
class PimConfig:
    internal_bw_x: float = 8.0
    internal_energy_x: float = 0.15
    logic_energy_x: float = 2.0
    lanes_per_bank: int = 64
    pim_freq_mhz: float = 200.0
    banks: int = 64
    score_bits: int = 16
    id_bits: int = 16
    sync_ns: float = 100.0
    lut_copies: int = None        # LUT copies written per head; None = banks holding a head's tokens


def _lut_copies(model, pim):
    if pim.lut_copies is not None:
        return pim.lut_copies
    return max(1, pim.banks // model.n_kv_heads)


def pim_qk(model, quant, hw, etable, T, batch, pim, e2_skip=0.0, lgu_pj=0.0):
    """Latency (s) and energy (pJ per component) of decode Q.K^T in the banks,
    one layer, all `batch` requests. lgu_pj: the accelerator's LUT-building
    energy for this op (taken from the normal qk op, LUTs are built the same way)."""
    hd = model.head_dim
    e = {k: 0.0 for k in COMPONENTS}
    e["pim_logic"] = 0.0
    e["dram_internal"] = 0.0
    k_vec = key_bits_per_vector(hd, quant)
    steps = key_steps(hd, quant, hw.group_size)                 # LUTs per (query head, token)
    k_int_bits = batch * model.n_kv_heads * T * k_vec            # key planes read inside the banks
    lut_bits = batch * model.n_heads * steps * hw.lut_entries * hw.act_bits * _lut_copies(model, pim)
    alpha_bits = model.n_kv_heads * key_static_bits(hd, quant, hw.weights_scale_bits)  # read by the LGU
    q_bits = batch * model.n_heads * hd * hw.act_bits if hw.activations_in_dram else 0
    keep = 1.0 - e2_skip
    per_score = pim.score_bits + (pim.id_bits if e2_skip else 0)
    out_bits = batch * model.n_heads * T * keep * per_score
    if e2_skip:
        out_bits += batch * model.n_heads * pim.banks * pim.score_bits * 2    # local max up, threshold down
    lookups = batch * model.n_heads * T * steps

    ext_bits = lut_bits + out_bits + alpha_bits + q_bits
    ext_s = ext_bits / 8 / (hw.dram_gbps * 1e9)
    int_s = k_int_bits / 8 / (hw.dram_gbps * pim.internal_bw_x * 1e9)
    logic_s = lookups / (pim.banks * pim.lanes_per_bank * pim.pim_freq_mhz * 1e6)
    sync_s = batch * pim.sync_ns * 1e-9 if e2_skip else 0.0
    latency_s = ext_s + max(int_s, logic_s) + sync_s             # bus phases and the bank phase do not overlap

    lookup = etable.get("rac_lookup", etable["lut_read"] + etable["fp16_add"])
    e["lgu"] = lgu_pj
    e["dram"] = ext_bits * etable["dram_bit"]
    e["dram_internal"] = k_int_bits * etable["dram_bit"] * pim.internal_energy_x
    # LUT entries written into the bank unit's buffer + one lookup+add per step
    e["pim_logic"] = (lut_bits * etable["sram_write_bit"] + lookups * lookup) * pim.logic_energy_x
    # accelerator side: LUTs and q leave through SRAM, alphas/q/scores come in through SRAM
    e["sram"] = (lut_bits + q_bits) * etable["sram_read_bit"] + (out_bits + alpha_bits + q_bits) * etable["sram_write_bit"]
    cycles = latency_s * hw.freq_mhz * 1e6
    e["static"] = static_energy_pj(cycles, etable, hw)
    return latency_s, e, dict(ext_bytes=ext_bits / 8, int_bytes=k_int_bits / 8, int_s=int_s, logic_s=logic_s,
                              ext_s=ext_s, lookups=lookups)


def pim_pv(model, quant, hw, etable, T, batch, pim, e2_skip=0.0):
    """Latency (s) and energy (pJ) of decode P.V in the banks (pimfull), one layer."""
    hd, g = model.head_dim, hw.group_size
    e = {k: 0.0 for k in COMPONENTS}
    e.update(pim_logic=0.0, dram_internal=0.0)
    keep = 1.0 - e2_skip
    groups = batch * model.n_heads * T * keep / g                   # surviving 4-token groups
    v_int_bits = batch * model.n_kv_heads * T * keep * hd * quant.v_bits
    lut_bits = groups * hw.lut_entries * hw.act_bits
    zp_bits = batch * model.n_kv_heads * T * keep * 2 * hw.weights_scale_bits   # zp + step per token, read out
    banks_per_head = max(1, pim.banks // model.n_kv_heads)
    part_bits = batch * model.n_heads * banks_per_head * hd * 32
    out_bits = batch * model.n_heads * hd * hw.act_bits if hw.activations_in_dram else 0
    lookups = groups * hd * quant.v_bits
    lut_builds = groups
    ext_bits = lut_bits + zp_bits + part_bits + out_bits
    ext_s = ext_bits / 8 / (hw.dram_gbps * 1e9)
    int_s = v_int_bits / 8 / (hw.dram_gbps * pim.internal_bw_x * 1e9)
    logic_s = lookups / (pim.banks * pim.lanes_per_bank * pim.pim_freq_mhz * 1e6)
    latency_s = ext_s + max(int_s, logic_s)
    lookup = etable.get("rac_lookup", etable["lut_read"] + etable["fp16_add"])
    per_lut = etable.get("lgu_lut_build", g * etable["fp16_mul"] + 12 * etable["fp16_add"])
    e["lgu"] = lut_builds * per_lut
    e["accumulator"] = (groups * g * 2 + part_bits / 32) * etable.get("accum_add", etable["fp16_add"])  # zp term + merge partials
    e["dram"] = ext_bits * etable["dram_bit"]
    e["dram_internal"] = v_int_bits * etable["dram_bit"] * pim.internal_energy_x
    e["pim_logic"] = (lut_bits * etable["sram_write_bit"] + lookups * lookup) * pim.logic_energy_x
    e["sram"] = (lut_bits + out_bits) * etable["sram_read_bit"] + (zp_bits + part_bits) * etable["sram_write_bit"]
    e["static"] = static_energy_pj(latency_s * hw.freq_mhz * 1e6, etable, hw)
    return latency_s, e, dict(ext_bytes=ext_bits / 8, int_bytes=v_int_bits / 8)


def decode_step(cfg, etable, T, variant, pim=None, e2=(0.33, 0.90)):
    """One decode step (all layers, all cfg.workload.batch requests) with T
    cached tokens. Returns latency (s), energy (J, by component) and bytes."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    pim = pim or PimConfig()
    model, hw, B = cfg_model(cfg), cfg.hardware, cfg.workload.batch
    use_e2 = variant.endswith("+e2")
    q = cfg.quant
    if use_e2:
        q = replace(q, e3_v_skip=e2[0], e3_k_read_frac=e2[1])
    f = hw.freq_mhz * 1e6
    lat_s = 0.0
    en = {k: 0.0 for k in COMPONENTS}
    en.update(pim_logic=0.0, dram_internal=0.0)
    by_op = {}
    ext_bytes = int_bytes = 0.0
    for op in decode_layer_ops(model, q, hw, T, B):
        r = simulate_op(op, model, cfg, etable)
        if op.name == "qk" and variant.startswith("pim"):
            if use_e2:   # in the bank every key plane is scored, so the LGU builds every LUT
                full = [o for o in decode_layer_ops(model, cfg.quant, hw, T, B) if o.name == "qk"][0]
                r = simulate_op(full, model, cfg, etable)
            s, epj, info = pim_qk(model, cfg.quant, hw, etable, T, B, pim,
                                  e2_skip=e2[0] if use_e2 else 0.0, lgu_pj=r.energy_pj["lgu"])
            ext_bytes += info["ext_bytes"]
            int_bytes += info["int_bytes"]
        elif op.name == "av" and variant.startswith("pimfull"):
            s, epj, info = pim_pv(model, cfg.quant, hw, etable, T, B, pim, e2_skip=e2[0] if use_e2 else 0.0)
            ext_bytes += info["ext_bytes"]
            int_bytes += info["int_bytes"]
        else:
            s, epj = r.latency_cycles / f, r.energy_pj
            ext_bytes += r.dram_bytes
        lat_s += s
        for k, v in epj.items():
            en[k] = en.get(k, 0.0) + v
        by_op[op.name if op.kind == "AA" else "linear"] = by_op.get(op.name if op.kind == "AA" else "linear", 0.0) + s
    # non-GEMM work (softmax over the T scores, layernorm, ...) on the VPU
    w = vpu_decode_layer(model, T)
    vc = vpu_cycles(w, hw) * B
    v_op, v_sram = vpu_energy_pj(w, etable)
    lat_s += vc / f
    en["vpu"] += v_op * B
    en["sram"] += v_sram * B
    en["static"] += static_energy_pj(vc, etable, hw)
    by_op["vpu"] = vc / f
    L = model.n_layers
    return dict(latency_s=lat_s * L, energy_j={k: v * L * 1e-12 for k, v in en.items()},
                ext_bytes=ext_bytes * L, int_bytes=int_bytes * L,
                by_op_s={k: v * L for k, v in by_op.items()})


def cfg_model(cfg):
    from .models import get_model
    return get_model(cfg.model)
