"""Random + corner-case vectors for the RTL floating-point units (Track C).

    python scripts/gen_fp_vectors.py [--n 200000] [--out results/test_vectors/fp]

Writes one file per unit, one test per line, hex words separated by spaces:
    fp16_add.hex   a b y      (y = a + b, FP16)
    fp16_mul.hex   a b y      (y = a * b, FP16)
    fp32_add.hex   a b y      (y = a + b, FP32)
    fp16_to_fp32.hex  a y
The reference is NumPy, which computes in a wider format and rounds once; for
add/mul that equals the correctly rounded (round-to-nearest-even) result,
the same arithmetic the golden model gets from PyTorch.
"""
from __future__ import annotations

import argparse
import os

import numpy as np


def corner_bits(width: int) -> np.ndarray:
    if width == 16:
        v = [0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x0401, 0x07ff, 0x3c00, 0xbc00,
             0x3bff, 0x3c01, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00, 0x7c01, 0x0200, 0x3555]
        return np.array(v, dtype=np.uint16)
    v = [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007fffff, 0x00800000, 0x00800001,
         0x3f800000, 0xbf800000, 0x3f7fffff, 0x3f800001, 0x7f7fffff, 0xff7fffff, 0x7f800000,
         0xff800000, 0x7fc00000, 0x7f800001, 0x33800000, 0x4b800000]
    return np.array(v, dtype=np.uint32)


def operand_pairs(rng, n: int, width: int):
    """Mix of operand pairs that stresses alignment, cancellation and rounding."""
    ut, ft = (np.uint16, np.float16) if width == 16 else (np.uint32, np.float32)
    mw, ew = (10, 5) if width == 16 else (23, 8)
    k = n // 5
    rand = lambda m: rng.integers(0, 2 ** width, m, dtype=np.uint64).astype(ut)
    # 1. fully random bit patterns
    a1, b1 = rand(k), rand(k)
    # 2. finite values with nearby exponents (most rounding cases)
    def near(m, emin, emax):
        e = rng.integers(emin, emax, m)
        de = rng.integers(-mw - 3, mw + 4, m)
        e2 = np.clip(e + de, 0, 2 ** ew - 2)
        f1 = rng.integers(0, 2 ** mw, m); f2 = rng.integers(0, 2 ** mw, m)
        s1 = rng.integers(0, 2, m); s2 = rng.integers(0, 2, m)
        mk = lambda s, e, f: ((s << (width - 1)) | (e << mw) | f).astype(ut)
        return mk(s1, e, f1), mk(s2, e2, f2)
    a2, b2 = near(k, 1, 2 ** ew - 1)
    # 3. small exponents: subnormal inputs and outputs
    a3, b3 = near(k, 0, mw + 4)
    # 4. near-cancellation: b = -(a with a few low bits changed)
    a4 = rand(k) & ut(~(1 << (width - 1)) & (2 ** width - 1))
    b4 = (a4 ^ ut(rng.integers(0, 16, k))) | ut(1 << (width - 1))
    sw = rng.integers(0, 2, k).astype(bool)
    a4[sw], b4[sw] = b4[sw].copy(), a4[sw].copy()
    # 5. corner values against each other and against random values
    c = corner_bits(width)
    ca, cb = np.meshgrid(c, c)
    a5 = np.concatenate([ca.ravel(), rng.choice(c, k), rand(k)])
    b5 = np.concatenate([cb.ravel(), rand(k), rng.choice(c, k)])
    a = np.concatenate([a1, a2, a3, a4, a5]).astype(ut)
    b = np.concatenate([b1, b2, b3, b4, b5]).astype(ut)
    return a, b, ft


def hexs(x: np.ndarray, width: int):
    f = "{:04x}" if width == 16 else "{:08x}"
    return [f.format(int(v)) for v in x]


def write(path, cols, width_per_col):
    cols = [hexs(c, w) for c, w in zip(cols, width_per_col)]
    with open(path, "w", newline="\n") as f:
        for row in zip(*cols):
            f.write(" ".join(row) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results/test_vectors/fp")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    with np.errstate(all="ignore"):
        a, b, _ = operand_pairs(rng, args.n, 16)
        fa, fb = a.view(np.float16), b.view(np.float16)
        write(os.path.join(args.out, "fp16_add.hex"), [a, b, (fa + fb).view(np.uint16)], [16] * 3)
        write(os.path.join(args.out, "fp16_mul.hex"), [a, b, (fa * fb).view(np.uint16)], [16] * 3)
        allh = np.arange(2 ** 16, dtype=np.uint16)                   # exhaustive
        write(os.path.join(args.out, "fp16_to_fp32.hex"),
              [allh, allh.view(np.float16).astype(np.float32).view(np.uint32)], [16, 32])
        a, b, _ = operand_pairs(rng, args.n, 32)
        fa, fb = a.view(np.float32), b.view(np.float32)
        y = (fa.astype(np.float64) + fb.astype(np.float64)).astype(np.float32)
        write(os.path.join(args.out, "fp32_add.hex"), [a, b, y.view(np.uint32)], [32] * 3)
    print(f"written to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
