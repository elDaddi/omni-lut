"""Write golden-model test vectors for the LUT datapath RTL.

    python hardware/scripts/export_test_vectors.py                 # default cases
    python hardware/scripts/export_test_vectors.py --lut fp16 --acc fp32 --out results/test_vectors

Each case gets a folder results/test_vectors/<case>/ with:
    meta.json     shapes, number formats, conventions, step list, stats
    a.hex         activations as the array consumes them (padded, AS-Bit
                  packed), M x Kp, row-major, one lut-format word per line
    alpha.hex     scaling factors, Kp x b (row-major), lut format
    zp.hex        zero points, Kp, lut format
    bits.txt      bit-planes used by each row, Kp (decimal)
    signs.hex     one hex digit per (step, column n): 4-bit pattern s0s1s2s3,
                  s0 = MSB = first row of the group, 1 = +1
    lut.hex       per (step, activation row m): the 8 half-LUT entries,
                  index 0..7 left to right, lut format
    z.hex         per (group, activation row m): zero-point term, lut format
    lut16.hex     per (step, activation row m): the LGU output word, 16
                  entries left to right: plane 0 = full LUT with z folded in
                  (entry p = pattern s0s1s2s3), other planes = half-LUT in
                  entries 0..7 and 0000 in 8..15
    acc.hex       per (step, m): the N partial sums after that step, acc format
    out.hex       final outputs M x N, row-major, acc format (= last acc rows)
    out_ws_r<R>.hex  final outputs in the WS (prefill) reduction order of an
                  RTL array with R PE rows: folds of R steps + output
                  accumulator (golden.lut_gemm_folded), for each R in
                  --ws-rows (default 32 = the paper's array, 4 = the small
                  array used for quick tests); out.hex is the OS-V order
    steps.txt     one step per line: "group plane", in execution order
    dims.txt      "M K_padded N b_max n_steps n_groups" (for the Verilog testbenches)
    case.pt       the same tensors for Python
Weights with one scale set per block of outputs (option, 128 outputs in the full array)
go to results/test_vectors/sets/<case>/, see export_sets_case.
Steps are listed in meta.json["steps"] as [group, plane] in execution order.

Synthetic data only (no model download needed): keys with outlier channels
calibrated through the real Key quantizer (BC-UQ / BCQ + AS-Bit), softmax
probabilities and per-token BC-UQ values. Head dim 64, as in OPT.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # hardware/
sys.path[:0] = [HW, os.path.join(os.path.dirname(HW), "software")]  # sim, omnilut

import torch

from omnilut.lut.golden_model import BitPlaneMatrix, lut_gemm, lut_gemm_folded, lut_gemm_sets
from omnilut.lut.golden_model.golden import pattern_bits, prepare
from omnilut.lut.numerics import Numerics, dtype_name
from omnilut.quant.key_channel import calibrate_key_quantizer


def to_hex(x: torch.Tensor, dt: torch.dtype) -> list[str]:
    x = x.to(dt).contiguous().reshape(-1)
    if dt in (torch.float16, torch.bfloat16):
        return [f"{v & 0xFFFF:04x}" for v in x.view(torch.int16).tolist()]
    if dt == torch.float32:
        return [f"{v & 0xFFFFFFFF:08x}" for v in x.view(torch.int32).tolist()]
    if dt == torch.float64:
        return [f"{v & 0xFFFFFFFFFFFFFFFF:016x}" for v in x.view(torch.int64).tolist()]
    raise ValueError(dt)


def write_lines(path, lines):
    with open(path, "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def synth_keys(T, d, g):
    scale = torch.ones(d)
    scale[torch.randperm(d, generator=g)[:4]] = 8.0
    return torch.randn(T, d, generator=g) * scale + torch.randn(d, generator=g)


def make_cases(seed: int):
    g = torch.Generator().manual_seed(seed)
    d = 64
    cases = {}

    # 1. LGU / PE unit test: small random bit-planes, 4 planes, K not padded
    K, N, b = 16, 8, 4
    s = torch.randint(0, 2, (K, N, b), generator=g) * 2 - 1
    alpha = torch.rand(K, b, generator=g) * 2.0 ** -torch.arange(b)
    W = BitPlaneMatrix.from_pm1(s, alpha, torch.randn(K, generator=g))
    cases["unit_k16_n8_b4"] = (torch.randn(4, K, generator=g), W, "random bit-planes")

    # 2-4. Q·Kᵀ, decode (1 query) and prefill (8 queries)
    keys_cal = synth_keys(1024, d, g)
    q_cal = torch.randn(512, d, generator=g)
    keys = synth_keys(64, d, g)
    for name, bits, method, frac, M in [("qk_bcuq_k4_decode", 4, "bcuq", 0.0, 1),
                                        ("qk_bcq_k3_as25_decode", 3, "bcq", 0.25, 1),
                                        ("qk_bcuq_k3_as25_prefill", 3, "bcuq", 0.25, 8)]:
        kq = calibrate_key_quantizer(keys_cal, bits, method, rounds=10, as_bit_frac=frac,
                                     q_energy=q_cal.pow(2).mean(0))
        q = torch.randn(M, d, generator=g)
        cases[name] = (q, BitPlaneMatrix.from_keys(keys, kq),
                       f"Q·Kᵀ, keys {method} {bits}-bit, AS-Bit {frac:.0%}")

    # 5-6. P·V with online per-token BC-UQ values
    T = 64
    v = torch.randn(T, d, generator=g) * torch.rand(T, 1, generator=g) * 3
    for name, bits, M in [("pv_bcuq_v4_decode", 4, 1), ("pv_bcuq_v3_prefill", 3, 8)]:
        p = torch.softmax(torch.randn(M, T, generator=g) * 3, -1)
        cases[name] = (p, BitPlaneMatrix.from_values_bcuq(v, bits),
                       f"P·V, values per-token BC-UQ {bits}-bit")

    # 7-8. AW-GEMM with W4 bit-planes, sized for the whole 32x4 array:
    # decode fills all 4096 OS-V columns, prefill needs 2 WS column tiles and
    # 4 folds of 32 steps.
    for name, M, K, N in [("aw_w4_decode", 1, 128, 4096), ("aw_w4_prefill", 8, 128, 256)]:
        s = torch.randint(0, 2, (K, N, 4), generator=g) * 2 - 1
        # wide per-row scale range, so FP32 sums really round and the WS and
        # OS-V reduction orders give different bits
        row_scale = 2.0 ** torch.randint(-10, 6, (K, 1), generator=g)
        alpha = torch.rand(K, 4, generator=g) * row_scale * 2.0 ** -torch.arange(4)
        W = BitPlaneMatrix.from_pm1(s, alpha, torch.randn(K, generator=g) * 0.01)
        cases[name] = (torch.randn(M, K, generator=g), W, "AW-GEMM, random W4 bit-planes")
    return cases


def export_case(out_dir, name, a, W, desc, num: Numerics, pack: bool, ws_rows=(32, 4)):
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    L, A = num.lut_dtype, num.acc_dtype
    out, st = lut_gemm(a, W, num, pack_as_bit=pack, trace=True)
    ap, Wp, order = prepare(a, W, pack)
    M, Kp = ap.shape
    N, b = Wp.shape[1], Wp.b_max

    write_lines(os.path.join(d, "a.hex"), to_hex(ap, L))
    write_lines(os.path.join(d, "alpha.hex"), to_hex(Wp.alpha, L))
    write_lines(os.path.join(d, "zp.hex"), to_hex(Wp.zp, L))
    write_lines(os.path.join(d, "bits.txt"), [str(v) for v in Wp.bits.tolist()])
    signs, luts, zs, accs, tabs = [], [], [], [], []
    for t in st.trace:
        signs += [f"{v:x}" for v in t["pattern"].tolist()]
        h = to_hex(t["lut"], L)
        luts += [" ".join(h[m * 8:(m + 1) * 8]) for m in range(M)]
        h = to_hex(t["table"], L)
        tabs += [" ".join(h[m * 16:(m + 1) * 16]) for m in range(M)]
        if t["z"] is not None:
            zs += to_hex(t["z"], L)
        h = to_hex(t["acc"], A)
        accs += [" ".join(h[m * N:(m + 1) * N]) for m in range(M)]
    write_lines(os.path.join(d, "signs.hex"), signs)
    write_lines(os.path.join(d, "lut.hex"), luts)
    write_lines(os.path.join(d, "z.hex"), zs)
    write_lines(os.path.join(d, "lut16.hex"), tabs)
    write_lines(os.path.join(d, "acc.hex"), accs)
    write_lines(os.path.join(d, "out.hex"), to_hex(out, A))
    for R in ws_rows:
        write_lines(os.path.join(d, f"out_ws_r{R}.hex"),
                    to_hex(lut_gemm_folded(a, W, R, num, pack_as_bit=pack), A))
    write_lines(os.path.join(d, "steps.txt"), [f"{t['group']} {t['plane']}" for t in st.trace])
    n_groups = sum(t["z"] is not None for t in st.trace)
    write_lines(os.path.join(d, "dims.txt"), [f"{M} {Kp} {N} {b} {len(st.trace)} {n_groups}"])

    ref = a.double() @ W.dequant()
    meta = dict(
        case=name, description=desc, M=M, K=W.shape[0], K_padded=Kp, N=N, b_max=b,
        lut_format=dtype_name(L), acc_format=dtype_name(A), pack_as_bit=pack, ws_rows=list(ws_rows),
        row_order=order.tolist(),
        steps=[[t["group"], t["plane"]] for t in st.trace],
        stats=dict(groups=st.groups, lut_steps=st.lut_steps, skipped_steps=st.skipped_steps,
                   lookups=st.lookups),
        rel_error_vs_float64=((out.double() - ref).norm() / ref.norm()).item(),
        conventions=dict(
            group="4 consecutive rows of the (padded, packed) K axis",
            half_lut_index="k = (s1<<2)|(s2<<1)|s3, entry e[k] = c0 ±c1 ±c2 ±c3 (c0 always +)",
            lut_build="p=c0+c1, m=c0-c1, P=c2+c3, Q=c2-c3; e=[m-P,m-Q,m+Q,m+P,p-P,p-Q,p+Q,p+P]",
            scaling="c_j = a_j * alpha_j (lut format)",
            zero_point="z = (a0*zp0 + a1*zp1) + (a2*zp2 + a3*zp3), added on plane 0 only",
            read="s0=1: v=e[k]; s0=0: v=-e[~k&7]; plane 0: v=v+z (lut format)",
            lgu_output="plane 0: 16 entries f[p] = read(p) + z, z folded in the LGU (RAC reads f[p]); "
                       "other planes: e[0..7], entries 8..15 = 0",
            accumulate="acc = acc + v (acc format), acc starts at +0",
            order="groups in order; planes 0..b-1 within a group; skipped steps omitted",
        ),
    )
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    torch.save(dict(a=ap, signs=Wp.signs, alpha=Wp.alpha, zp=Wp.zp, bits=Wp.bits,
                    order=order, out=out, trace=st.trace), os.path.join(d, "case.pt"))
    return meta


def export_sets_case(out_dir, name, a, sets, desc, num, rows):
    """A GEMM whose output blocks have their own scales (golden.lut_gemm_sets).
    Files as in export_case; alpha.hex and zp.hex hold one set after the other,
    and dims.txt has the number of sets as a 7th value. rows: PE rows of the
    array it is for (its WS folds)."""
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    ps = [prepare(a, W, True) for W in sets]
    ap, W0 = ps[0][0], ps[0][1]
    M, Kp = ap.shape
    b = W0.b_max
    signs = torch.cat([p[1].signs for p in ps], 1)
    steps = [(g, i) for g in range(Kp // 4) for i in range(b)]
    write_lines(os.path.join(d, "a.hex"), to_hex(ap, num.lut_dtype))
    write_lines(os.path.join(d, "alpha.hex"), sum([to_hex(p[1].alpha, num.lut_dtype) for p in ps], []))
    write_lines(os.path.join(d, "zp.hex"), sum([to_hex(p[1].zp, num.lut_dtype) for p in ps], []))
    write_lines(os.path.join(d, "signs.hex"),
                [f"{v:x}" for g, i in steps for v in pattern_bits(signs[4 * g:4 * g + 4, :, i].T).tolist()])
    write_lines(os.path.join(d, "steps.txt"), [f"{g} {i}" for g, i in steps])
    write_lines(os.path.join(d, "out.hex"), to_hex(lut_gemm_sets(a, sets, num), num.acc_dtype))
    write_lines(os.path.join(d, f"out_ws_r{rows}.hex"), to_hex(lut_gemm_sets(a, sets, num, rows), num.acc_dtype))
    write_lines(os.path.join(d, "dims.txt"), [f"{M} {Kp} {signs.shape[1]} {b} {len(steps)} {Kp // 4} {len(sets)}"])
    print(f"{name:28s} M={M:2d} K={a.shape[1]:3d} N={signs.shape[1]:4d} b={b} steps={len(steps):3d} scale sets={len(sets)}  {desc}")


def sets_cases(seed):
    """4-bit weights with one scale set per input row and block of outputs. A block
    is the columns of one PE row: 128 on the 32x4x32 array (cases full_*), 16 on
    the small 4x2x8 test array and 8 on 32x4x2 (the tests' other array sizes).
    Yields (name, PE rows, a, sets, description)."""
    g = torch.Generator().manual_seed(seed + 100)
    for name, rows, blk, M, K, N in [("small_decode", 4, 16, 1, 30, 150), ("small_prefill", 4, 16, 5, 32, 56),
                                     ("tall_prefill", 32, 8, 40, 48, 30),
                                     ("full_decode", 32, 128, 1, 32, 5000), ("full_prefill", 32, 128, 8, 60, 300)]:
        w = torch.randn(K, N, generator=g) * (0.3 + 3 * torch.rand(1, N, generator=g))
        sets = [BitPlaneMatrix.from_values_bcuq(w[:, n:n + blk], 4) for n in range(0, N, blk)]
        yield name, rows, torch.randn(M, K, generator=g), sets, f"one scale set per {blk} outputs"


def make_sets_cases(out_dir, num, seed):
    for name, rows, a, sets, desc in sets_cases(seed):
        export_sets_case(os.path.join(out_dir, "sets"), name, a, sets, desc, num, rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="results/test_vectors")
    ap.add_argument("--lut", default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--acc", default="fp32", choices=["fp16", "fp32"])
    ap.add_argument("--no-pack", action="store_true", help="do not pack AS-Bit rows")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ws-rows", type=int, nargs="+", default=[32, 4],
                    help="PE row counts (= steps per WS fold) to write out_ws_r<R>.hex for")
    args = ap.parse_args()
    num = Numerics.make(args.lut, args.acc)
    for name, (a, W, desc) in make_cases(args.seed).items():
        m = export_case(args.out, name, a, W, desc, num, not args.no_pack, args.ws_rows)
        print(f"{name:28s} M={m['M']:2d} K={m['K']:3d} N={m['N']:3d} b={m['b_max']} "
              f"steps={m['stats']['lut_steps']:3d} rel.err={m['rel_error_vs_float64']:.2e}")
    make_sets_cases(args.out, num, args.seed)
    print(f"written to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
