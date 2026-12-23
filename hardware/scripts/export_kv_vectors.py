"""Write end-to-end test vectors for the KV-cache write path (C3b):

    K tokens -> BQU (Key path, calibrated) -> Key cache  -> Q·Kᵀ on the LUT array
    V tokens -> BQU (Value path, TSE)      -> Value cache -> P·V on the LUT array

    python hardware/scripts/export_kv_vectors.py [--out results/test_vectors/kv]

One folder per case:
    k.hex, v.hex     T tokens each (BQU input format, see export_bqu_vectors.py)
    key_zp.hex       Key calibration, channel order (BQU input format)
    key_alpha.hex
    dims.txt         "T D BMAX bits_v M T0"  (T0 prompt tokens, then one token at a time up to T)
    perm.txt         packed row k of the Key matrix = channel perm[k] (AS-Bit packing)
    qk_<t>/, pv_<t>/ for t = T0 .. T: the two LUT GEMMs with t tokens in the cache, as
                     standard golden cases (export_test_vectors.py format; M rows for
                     the prompt, 1 row for every decode step). The RTL test takes a.hex, alpha.hex (Keys), zp.hex
                     (Keys), steps.txt and dims.txt from them and compares out*.hex;
                     signs.hex (and alpha/zp for Values) must come out of BQU + writer.
Everything golden here is FP16 BQU (golden_model/bqu.py) + LUT GEMM (golden.py).
"""
from __future__ import annotations

import argparse
import os
import sys

HW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # hardware/
sys.path[:0] = [HW, os.path.join(os.path.dirname(HW), "software")]  # sim, omnilut

import torch

from omnilut.lut.golden_model import BitPlaneMatrix
from omnilut.lut.golden_model.bqu import bqu_key, bqu_value
from omnilut.lut.golden_model.golden import prepare
from omnilut.lut.numerics import HW
from omnilut.quant.key_channel import calibrate_key_quantizer

import export_bqu_vectors as bv
import export_test_vectors as tv

BMAX = bv.BMAX


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="results/test_vectors/kv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    g = torch.Generator().manual_seed(args.seed)
    # kv_k4as25_v4_opt6.7b: the KV4 shape of OPT-6.7B (head dim 128, 5 key planes, 136 steps)
    for name, D, T0, T, kbits, kmethod, frac, vbits, M in [
            ("kv_k3as25_v3", 64, 58, 63, 3, "bcuq", 0.25, 3, 1),
            ("kv_k4bcq_v4", 64, 61, 64, 4, "bcq", 0.0, 4, 8),
            ("kv_k4as25_v4_opt6.7b", 128, 58, 63, 4, "bcq", 0.25, 4, 4)]:
        scale = torch.ones(D)
        scale[torch.randperm(D, generator=g)[:4]] = 8.0
        keys = (torch.randn(2000 + T, D, generator=g) * scale + torch.randn(D, generator=g))
        kq = calibrate_key_quantizer(keys[:2000], kbits, kmethod, rounds=10, as_bit_frac=frac,
                                     q_energy=torch.ones(D))
        kz = kq.zp.half().float()
        ka = torch.zeros(D, BMAX)
        ka[:, :kq.alpha.shape[1]] = kq.alpha.half().float()
        k = keys[2000:].half()
        v = (torch.randn(T, D, generator=g) * torch.rand(T, 1, generator=g) * 3).half()
        q = torch.randn(M, D, generator=g)

        d = os.path.join(args.out, name)
        os.makedirs(d, exist_ok=True)
        # Key cache: W = Kᵀ (rows = channels, columns = tokens)
        sk = bqu_key(k, kz, ka)                                       # (T, D, BMAX) bool
        bits_k = kq.bits.clone()
        # Value cache: W = V (rows = tokens, columns = channels)
        sv, zv, av = bqu_value(v, vbits, vbits)                      # (T, D, b), (T,), (T, b)
        for t in range(T0, T + 1):
            m = M if t == T0 else 1
            Wk = BitPlaneMatrix(sk[:t].permute(1, 0, 2).contiguous(), ka, kz, bits_k)
            tv.export_case(d, f"qk_{t}", q[:m], Wk, f"Q·Kᵀ from BQU keys ({kmethod} {kbits}-bit, AS {frac:.0%})",
                           HW, True)
            Wv = BitPlaneMatrix(sv[:t], av[:t].float(), zv[:t].float(), torch.full((t,), vbits))
            p = torch.softmax(torch.randn(m, t, generator=g) * 3, -1)
            tv.export_case(d, f"pv_{t}", p, Wv, f"P·V from BQU values ({vbits}-bit)", HW, True)
        _, _, order = prepare(q, Wk, True)

        h16 = bv.h16
        bv.write(os.path.join(d, "k.hex"), [bv.word(h16(k[t]), 16) for t in range(T)])
        bv.write(os.path.join(d, "v.hex"), [bv.word(h16(v[t]), 16) for t in range(T)])
        bv.write(os.path.join(d, "key_zp.hex"), [bv.word(h16(kz), 16)])
        bv.write(os.path.join(d, "key_alpha.hex"), [bv.word(h16(ka.reshape(-1)), 16)])
        bv.write(os.path.join(d, "perm.txt"), [str(i) for i in order.tolist()])
        bv.write(os.path.join(d, "dims.txt"), [f"{T} {D} {BMAX} {vbits} {M} {T0}"])
        print(f"{name:24s} T={T0}..{T} D={D} keys {kmethod} {kbits}b AS{frac:.0%}, values {vbits}b, M={M}")
    print(f"written to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
