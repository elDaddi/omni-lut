"""Event counts of the Binary-coding Quantization Unit (Sec. IV-B, Fig. 6).

The BQU is 128 wide, so one key or value head vector is quantized in one
pass and the paper states online quantization adds no cycles. The
simulator therefore charges the BQU energy only, no latency.

Key path (per-channel, offline alpha and zero point):
  BEA: r0 = x - zp (d subtractions), then for every bit-plane of every
  channel one sign test and one add/sub (Eq. 8-9).
Value path (per-token, online):
  TSE: min/max reduction tree, 2*(d-1) comparisons; zp = (max+min)/2 and
  delta = (max-min)/(2^b - 1): 2 add/sub + 2 multiplies (Eq. 6).
  alphas = delta x powers of two: exponent shifts, counted as free.
  BEA: d subtractions + d*b add/sub.
"""
from dataclasses import dataclass

from .workload import key_bits_per_vector


@dataclass
class BquCost:
    compares: float = 0.0
    addsubs: float = 0.0
    muls: float = 0.0
    vectors: float = 0.0       # head vectors quantized (for a per-vector energy, e.g. from synthesis)

    def __iadd__(self, o):
        self.compares += o.compares
        self.addsubs += o.addsubs
        self.muls += o.muls
        self.vectors += o.vectors
        return self


def key_vector(head_dim, quant):
    return BquCost(addsubs=head_dim + key_bits_per_vector(head_dim, quant))


def value_vector(head_dim, quant):
    return BquCost(compares=2 * (head_dim - 1),
                   addsubs=2 + head_dim + head_dim * quant.v_bits,
                   muls=2)


def op_cost(op, head_dim, quant):
    c = BquCost()
    if op.bqu_key_vectors:
        k = key_vector(head_dim, quant)
        c += BquCost(k.compares * op.bqu_key_vectors, k.addsubs * op.bqu_key_vectors, k.muls * op.bqu_key_vectors,
                     op.bqu_key_vectors)
    if op.bqu_value_vectors:
        v = value_vector(head_dim, quant)
        n = op.bqu_value_vectors
        c += BquCost(v.compares * n, v.addsubs * n, v.muls * n, n)
    return c
