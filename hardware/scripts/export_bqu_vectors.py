"""Write test vectors for the BQU RTL (C3) from the FP16 golden model.

    python hardware/scripts/export_bqu_vectors.py [--out results/test_vectors/bqu]

One folder per case with:
    dims.txt       "T D BMAX path bits sets"   (path 0 = Value / TSE, 1 = Key)
    set.txt        T lines, the calibration set (head) of each token
    x.hex          T lines, one token: 16*D-bit word, channel c at bits [16c+15:16c]
    key_zp.hex     1 word (16*D bits) per set, Key path per-channel zero points
    key_alpha.hex  1 word (16*D*BMAX bits) per set, channel c plane i at [16(c*BMAX+i) +: 16]
    signs.hex      T words (D*BMAX bits), plane i at [D*i +: D], bit c = channel c, 1 = +1
    zp.hex         T words, Value path zero point (0 on the Key path)
    alpha.hex      T words (16*BMAX bits), Value path alpha_i at [16i +: 16]
Hex words are written most significant digit first, as $readmemh reads them.
"""
from __future__ import annotations

import argparse
import os
import sys

HW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # hardware/
sys.path[:0] = [HW, os.path.join(os.path.dirname(HW), "software")]  # sim, omnilut

import torch

from omnilut.lut.golden_model.bqu import bqu_key, bqu_value
from omnilut.quant.key_channel import calibrate_key_quantizer

BMAX = 5                # planes built in hardware: 4-bit keys with AS-Bit need 5


def word(fields, width):
    """Pack a list of ints (field 0 at the LSB) of `width` bits each into one hex word."""
    v = 0
    for k, f in enumerate(fields):
        v |= (int(f) & ((1 << width) - 1)) << (width * k)
    return f"{v:0{len(fields) * width // 4}x}"


def h16(t):
    return t.to(torch.float16).contiguous().view(torch.int16).reshape(-1).tolist()


def write(path, lines):
    with open(path, "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def pad_planes(alpha):
    al = torch.zeros(alpha.shape[0], BMAX)
    al[:, :alpha.shape[1]] = alpha
    return al


def export(out, name, x, path, bits, kzp, kalpha, sets=None):
    """kzp (S, D), kalpha (S, D, BMAX): S calibration sets; sets[t] = the one token t uses."""
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    T, D = x.shape
    x = x.half()
    if path == 0:
        s, zp, alpha = bqu_value(x, bits, BMAX)
    else:
        s = torch.cat([bqu_key(x[t:t + 1], kzp[sets[t]], kalpha[sets[t]]) for t in range(T)])
        zp, alpha = torch.zeros(T, dtype=torch.float16), torch.zeros(T, BMAX, dtype=torch.float16)
    write(os.path.join(d, "dims.txt"), [f"{T} {D} {BMAX} {path} {bits} {len(kzp)}"])
    write(os.path.join(d, "set.txt"), [str(0 if sets is None else sets[t]) for t in range(T)])
    write(os.path.join(d, "x.hex"), [word(h16(x[t]), 16) for t in range(T)])
    write(os.path.join(d, "key_zp.hex"), [word(h16(z), 16) for z in kzp])
    write(os.path.join(d, "key_alpha.hex"), [word(h16(al.reshape(-1)), 16) for al in kalpha])
    bitsw = [word([int(s[t, c, i]) for i in range(BMAX) for c in range(D)], 1) for t in range(T)]
    write(os.path.join(d, "signs.hex"), bitsw)
    write(os.path.join(d, "zp.hex"), [word(h16(zp[t:t + 1]), 16) for t in range(T)])
    write(os.path.join(d, "alpha.hex"), [word(h16(alpha[t]), 16) for t in range(T)])
    print(f"{name:24s} T={T} D={D} path={'key' if path else 'value'} bits={bits}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="results/test_vectors/bqu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    g = torch.Generator().manual_seed(args.seed)
    T = 64
    z = lambda D: (torch.zeros(1, D), torch.zeros(1, D, BMAX))
    for D, bits in [(64, 2), (64, 3), (64, 4), (128, 3), (128, 4), (64, 5)]:
        x = torch.randn(T, D, generator=g) * torch.rand(T, 1, generator=g) * 3
        x[0] = 1.25                                   # constant token: delta = 0
        x[1] = 0.0                                    # all zeros
        x[2] *= 1e-4                                  # tiny values (FP16 subnormal steps)
        x[3] = x[3].round()                           # values on exact grid ties
        export(args.out, f"value_d{D}_v{bits}", x, 0, bits, *z(D))
    D = 64
    scale = torch.ones(D)
    scale[torch.randperm(D, generator=g)[:4]] = 8.0
    keys = torch.randn(2000 + T, D, generator=g) * scale + torch.randn(D, generator=g)
    for method, bits, frac in [("bcuq", 3, 0.25), ("bcq", 4, 0.0), ("bcq", 2, 0.25)]:
        kq = calibrate_key_quantizer(keys[:2000], bits, method, rounds=10, as_bit_frac=frac,
                                     q_energy=torch.ones(D))
        export(args.out, f"key_{method}_k{bits}_as{int(frac * 100)}", keys[2000:], 1, bits,
               kq.zp[None], pad_planes(kq.alpha)[None], [0] * T)
    # OPT-6.7B shape (D = 128, 4-bit keys, 25 % of the channels at 5 bits), 3 heads
    # whose tokens follow each other in the pipeline
    D, heads = 128, []
    for method in ("bcq", "bcuq", "bcq"):
        scale = 1 + 7 * (torch.rand(D, generator=g) < 0.05).float()
        x = torch.randn(1000 + T, D, generator=g) * scale + torch.randn(D, generator=g)
        heads.append((x[1000:], calibrate_key_quantizer(x[:1000], 4, method, rounds=10, as_bit_frac=0.25,
                                                        q_energy=torch.ones(D))))
    sets = [t % 3 for t in range(T)]
    export(args.out, "key_d128_k4_as25_3heads", torch.stack([heads[s][0][t] for t, s in enumerate(sets)]), 1, 4,
           torch.stack([kq.zp for _, kq in heads]), torch.stack([pad_planes(kq.alpha) for _, kq in heads]), sets)
    print(f"written to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
