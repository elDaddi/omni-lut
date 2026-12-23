"""E4 (extension): golden-model test vectors for the integer LUT / RAC RTL
(lgu/rac/pe/lut_array/lut_core #(.INT_LUT(1), .EB, .AB, .PREINV)).

    python hardware/scripts/export_e4_vectors.py                    # EB 16 and 24, AB 32
    python hardware/scripts/export_e4_vectors.py --eb 16 --preinv   # pre-inverted patterns

-> results/test_vectors/e4_eb<EB>[_pi]/<case>/ with the file names of
hardware/scripts/export_test_vectors.py, so the same testbenches read them:
    a.hex alpha.hex zp.hex bits.txt steps.txt dims.txt   as there (FP16)
    signs.hex   4-bit patterns (fixed.preinv_pattern'ed with --preinv)
    lut16.hex   LGU output words, 16 EB-bit integer entries (plane-0 table
                re-ordered with --preinv, fixed.preinv_table16)
    acc.hex     partial sums after each step: AB-bit integers sign-extended to 32 bits
    out.hex     final integers (= out_ws_r<R>.hex: integer sums do not depend
                on the order)
    lsb.hex     the grid exponent of each activation row (8-bit two's complement)
    out_fp32.hex  out * 2^lsb rounded to FP32 (fix_to_fp32)
sets/<case>/ holds the cases of 4-bit weights with one scale set per block of
outputs (in OS-V every PE row then uses its own LGU). The grid of an activation
row is the same for all sets: the coarsest one any set needs.
plus results/test_vectors/e4_conv/ for tb_fix (fp16_to_fix, fix_to_fp32).
Same synthetic cases as the FP16 vectors (export_test_vectors.make_cases).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # hardware/
sys.path[:0] = [HW, os.path.join(os.path.dirname(HW), "software")]

import torch

from omnilut.lut.fixed import (FixedPoint, choose_lsb, fix, lut_gemm_fixed, preinv_pattern, preinv_table16,
                               to_fp32, bits_needed)
from omnilut.lut.golden_model import lut_gemm
from omnilut.lut.golden_model.golden import prepare
from omnilut.lut.fixed import FP16
from scripts.export_test_vectors import export_sets_case, make_cases, sets_cases, to_hex, write_lines


def ihex(x: torch.Tensor, bits: int) -> list[str]:
    w = (bits + 3) // 4
    m = (1 << bits) - 1
    return [f"{v & m:0{w}x}" for v in x.reshape(-1).tolist()]


def export_case(out_dir, name, a, W, desc, fx: FixedPoint, preinv: bool, ws_rows=(32, 4)):
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    out, acc, st = lut_gemm_fixed(a, W, fx, trace=True)
    assert st.entry_overflow == 0 and st.out_overflow == 0, (name, st.entry_overflow, st.out_overflow)
    ap, Wp, order = prepare(a, W, True)
    M, Kp = ap.shape
    N, b = Wp.shape[1], Wp.b_max
    write_lines(os.path.join(d, "a.hex"), to_hex(ap, torch.float16))
    write_lines(os.path.join(d, "alpha.hex"), to_hex(Wp.alpha, torch.float16))
    write_lines(os.path.join(d, "zp.hex"), to_hex(Wp.zp, torch.float16))
    write_lines(os.path.join(d, "bits.txt"), [str(v) for v in Wp.bits.tolist()])
    signs, tabs, accs, steps = [], [], [], []
    from omnilut.lut.pe_rac import pattern_bits
    for t in st.trace:
        g, i = t["group"], t["plane"]
        pat = pattern_bits(Wp.signs[g * 4:(g + 1) * 4, :, i].T)
        tab = t["table"]
        if preinv:
            pat = preinv_pattern(pat)
            if i == 0:
                tab = preinv_table16(tab)
        signs += [f"{v:x}" for v in pat.tolist()]
        h = ihex(tab, fx.entry_bits)
        tabs += [" ".join(h[m * 16:(m + 1) * 16]) for m in range(M)]
        h = ihex(t["acc"], 32)
        accs += [" ".join(h[m * N:(m + 1) * N]) for m in range(M)]
        steps.append(f"{g} {i}")
    write_lines(os.path.join(d, "signs.hex"), signs)
    write_lines(os.path.join(d, "lut16.hex"), tabs)
    write_lines(os.path.join(d, "acc.hex"), accs)
    write_lines(os.path.join(d, "out.hex"), ihex(acc, 32))
    for R in ws_rows:
        write_lines(os.path.join(d, f"out_ws_r{R}.hex"), ihex(acc, 32))
    write_lines(os.path.join(d, "lsb.hex"), ihex(st.lsb, 8))
    write_lines(os.path.join(d, "out_fp32.hex"), to_hex(out, torch.float32))
    write_lines(os.path.join(d, "steps.txt"), steps)
    n_groups = sum(1 for s in steps if s.endswith(" 0"))
    write_lines(os.path.join(d, "dims.txt"), [f"{M} {Kp} {N} {b} {len(steps)} {n_groups}"])
    ref = a.double() @ W.dequant()
    o16, _ = lut_gemm(a, W, FP16)
    meta = dict(case=name, description=desc, M=M, K=W.shape[0], K_padded=Kp, N=N, b_max=b,
                fixed=dict(entry_bits=fx.entry_bits, acc_bits=fx.acc_bits, convert=fx.convert,
                           lsb_rule=fx.lsb_rule, preinv=preinv),
                lsb=st.lsb.tolist(), max_entry=st.max_entry, entry_bits_used=bits_needed(st.max_entry),
                max_acc=st.max_acc, acc_bits_used=bits_needed(st.max_acc),
                rel_error_vs_float64=((out.double() - ref).norm() / ref.norm()).item(),
                rel_error_fp16_lut_vs_float64=((o16.double() - ref).norm() / ref.norm()).item())
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def export_sets_int(out_dir, name, rows, a, sets, desc, fx: FixedPoint):
    """The inputs of export_test_vectors.export_sets_case with integer outputs and lsb.hex."""
    export_sets_case(out_dir, name, a, sets, desc, FP16, rows)
    d = os.path.join(out_dir, name)
    lsb = torch.stack([choose_lsb(a, W, fx) for W in sets]).amax(0)
    acc = []
    for W in sets:
        _, x, st = lut_gemm_fixed(a, W, fx, lsb=lsb)
        assert st.entry_overflow == 0 and st.out_overflow == 0, name
        acc.append(x)
    acc = torch.cat(acc, 1)
    write_lines(os.path.join(d, "out.hex"), ihex(acc, 32))
    write_lines(os.path.join(d, f"out_ws_r{rows}.hex"), ihex(acc, 32))
    write_lines(os.path.join(d, "lsb.hex"), ihex(lsb, 8))


def export_conv(out_dir, ebs, seed=0, n=4000):
    """Random FP16 values (normals, subnormals, zeros, ties) for fp16_to_fix,
    and random accumulators for fix_to_fp32."""
    g = torch.Generator().manual_seed(seed)
    d = os.path.join(out_dir, "e4_conv")
    os.makedirs(d, exist_ok=True)
    bits = torch.randint(0, 0x7C00, (n,), generator=g, dtype=torch.int32)        # finite, positive
    bits[: n // 8] = torch.randint(0, 0x400, (n // 8,), generator=g, dtype=torch.int32)  # subnormals
    bits[:4] = torch.tensor([0, 1, 0x3C00, 0x3E00])
    sgn = torch.randint(0, 2, (n,), generator=g, dtype=torch.int32) << 15
    a = (bits | sgn).to(torch.int16).view(torch.float16)
    for eb in ebs:
        # lsb so that |a| / 2^lsb < 2^(EB-1), from 0 to 14 bits of headroom
        e = torch.frexp(a.double().abs().clamp(min=2.0 ** -24))[1]
        lsb = e - (eb - 1) + torch.randint(0, 15, (n,), generator=g)
        y = fix(a.reshape(n, 1), lsb).reshape(n)
        assert int(y.abs().max()) < (1 << (eb - 1))
        lines = [f"{h} {l} {yy}" for h, l, yy in zip(to_hex(a, torch.float16), ihex(lsb, 8), ihex(y, eb))]
        write_lines(os.path.join(d, f"fix_eb{eb}.txt"), lines)
    acc = torch.randint(-(1 << 31), 1 << 31, (n,), generator=g, dtype=torch.int64)
    acc[: n // 4] = acc[: n // 4] >> torch.randint(0, 31, (n // 4,), generator=g)
    acc[:4] = torch.tensor([0, 1, -1, -(1 << 31)])
    lsb = torch.randint(-60, 40, (n,), generator=g)
    y = to_fp32(acc.reshape(n, 1), lsb).reshape(n)
    lines = [f"{h} {l} {yy}" for h, l, yy in zip(ihex(acc, 32), ihex(lsb, 8), to_hex(y, torch.float32))]
    write_lines(os.path.join(d, "tofp.txt"), lines)
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eb", type=int, nargs="+", default=[16, 24])
    ap.add_argument("--ab", type=int, default=32)
    ap.add_argument("--preinv", action="store_true")
    ap.add_argument("--out", default="results/test_vectors")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    for eb in args.eb:
        fx = FixedPoint(eb, args.ab)
        out = os.path.join(args.out, f"e4_eb{eb}" + ("_pi" if args.preinv else ""))
        for name, (a, W, desc) in make_cases(args.seed).items():
            m = export_case(out, name, a, W, desc, fx, args.preinv)
            print(f"EB={eb} {name:26s} M={m['M']:2d} N={m['N']:4d} entry bits used {m['entry_bits_used']:2d} "
                  f"acc bits used {m['acc_bits_used']:2d} rel.err {m['rel_error_vs_float64']:.2e} "
                  f"(FP16 LUT {m['rel_error_fp16_lut_vs_float64']:.2e})")
        if not args.preinv:
            for name, rows, a, sets, desc in sets_cases(args.seed):
                export_sets_int(os.path.join(out, "sets"), name, rows, a, sets, desc, fx)
    print("conv vectors:", export_conv(args.out, args.eb, args.seed))


if __name__ == "__main__":
    main()
