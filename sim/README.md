# Track B: Omni-LUT simulator

An analytical cycle and energy model of the Omni-LUT accelerator
(paper Sec. IV and V-C). It does not simulate signals cycle by cycle:
for each GEMM it computes how many cycles the 32x4 LUT array needs, how
many bytes move to and from DRAM, and how many of each hardware event
happen (LUT lookups, LUT builds, FIFO bits, ...). Energy is
events x energy-per-event from a YAML table.

Needs only `pyyaml` (no torch). A full OPT-6.7B run takes well under a second.

```
python scripts/run_sim.py configs/sim/omni_opt6.7b.yaml       # per-layer tables + totals
python scripts/run_sim.py configs/sim/omni_kv3_opt6.7b.yaml   # KV3
python scripts/sim_fig10.py                                   # WS vs OS vs OS-V (Fig. 10), calibrated
python scripts/sim_fig10.py --uncalibrated                    # same with code defaults
python -m pytest -q tests/test_sim.py
```

## How a run flows

```
configs/sim/*.yaml ──> config.py (SimConfig: model, workload, quant, hardware)
                         │
models.py  ──────────────┤  model shape (layers, heads, head_dim, FFN)
                         ▼
workload.py (B1)   list of GEMMs for one layer: prefill, and one decode step
                   + DRAM bytes of each (weights, KV cache, activations)
                         ▼
array.py (B2)      cycles + event counts on the PE array (WS / OS / OS-V)
bqu.py             BQU event counts (no cycles: Sec. IV-B)
                         ▼
energy.py (B3)     events x pJ from configs/sim/energy_pratyush.yaml
                         ▼
simulate.py        roofline per op: latency = max(compute, DRAM time),
                   x n_layers, prefill + every decode step
                         ▼
scripts/run_sim.py tables, totals, Table VII-style breakdown, JSON
```

## Files

| File | What it does | Paper |
|---|---|---|
| `config.py` | Every setting, with defaults. Fields marked ASSUMPTION are not in the paper. | Table I, Sec. V-C |
| `models.py` | Model shapes (OPT-125m … 30b, LLaMA2/3, Mistral). Add a model here or pass a dict in the YAML. | |
| `workload.py` | B1. The GEMMs of one decoder layer: 6–7 weight GEMMs (AW) and the two attention GEMMs (AA: `qk` = Q·Kᵀ, `av` = P·V). Prefill attention is cut into FlashAttention tiles of 256; causal tiles above the diagonal are skipped. Also the DRAM bytes. | Sec. V-C |
| `array.py` | B2. Cycles and events for the three dataflows. | Sec. IV-D, Fig. 9–10 |
| `bqu.py` | BQU events: TSE min/max tree and BEA add/subs. | Sec. IV-B, Eq. 6–9 |
| `energy.py` | B3. Prices the events; components follow Table VII (PE array, LGU, BQU, FIFOs) plus accumulator, SRAM, DRAM, leakage. | Table VII, Fig. 11 |
| `simulate.py` | Runs prefill and all decode steps; sums per phase. | |

## The one idea to understand: "LUT steps"

Every GEMM is `y[M×N] = a[M×K] · w[K×N]`.
`a` is FP16 (activations, Q, or the softmax output P) and goes through the LGU.
`w` is binary-coded (weights, Kᵀ or V) and is stored as ±1 bit-planes.

The reduction `K` is cut into groups of 4. For each group and each
bit-plane the LGU builds one LUT (4 scaled activations → 8 half-LUT
entries). So the reduction costs

```
steps = sum over groups of (bit-planes of that group)
```

One step is one LUT consumed by a PE. Each PE does 32 lookups per cycle
(32 RAC units), one per output column. So the work of a GEMM is
`M × steps × N` lookups, and the array can do `32 rows × 4 PEs × 32 RACs = 4096`
lookups per cycle. With 4-bit weights that is 4096 × 4 / 4 = 4096 MAC/cycle =
4.1 TOPS at 500 MHz, and with 3 bits 5.46 TOPS: both match Table I (a unit test checks this).

AS-Bit enters only through `steps`: for keys with head_dim 128, K4, 25 %
of channels at 5 bits, a q·k product needs 8 groups × 5 + 24 × 4 = 136
steps instead of 128. (We assume the high-bit channels are permuted
next to each other offline; `as_bit_layout: scattered` gives the worst case.)

## The three dataflows (array.py)

* **WS (prefill)**: rows hold reduction steps, columns hold blocks of 32
  outputs; binary weights stay in the PEs; tokens stream through. Cycle
  count per fold follows SCALE-Sim's WS formula (weight load + M + rows + cols − 2).
* **OS**: conventional output-stationary, for the Fig. 10 comparison.
  Rows hold tokens, so in decode (M = 1) only 1 of 32 rows works.
* **OS-V (decode)**: row 0's LGU broadcasts one LUT to all rows, each row
  reads its own weights from its FIFO, the whole array is one 1×4096 output tile.

## B2 calibration against Fig. 10

The paper does not say how the array handles the boundary between two
folds, or how fast output-stationary psums leave the array. These two
choices set the Fig. 10 ratios, so they are options in `HardwareConfig`
(both NOT in the paper):

| Option | Code default (SCALE-Sim style) | Calibrated (`configs/sim/*.yaml`) | Meaning |
|---|---|---|---|
| `fold_pipelining` | `false` | `true` | Consecutive folds overlap: WS loads the next fold's weights while the current one streams; OS/OS-V drain one fold's psums while the next computes. Fill/drain is paid once per op. |
| `psum_drain_per_cycle` | 128 | 4 | Outputs read out of OS / OS-V PEs per cycle at the end of a fold. 4 = one value per column per cycle. WS has no drain (outputs flow out of the columns while streaming). |

Fig. 10 check (`python scripts/sim_fig10.py`, OPT-6.7B, 4096 in / 512 out, roofline):

| Ratio | Code defaults | Calibrated | Paper |
|---|---|---|---|
| prefill WS / OS | 1.00 | 1.43 | 1.30 |
| decode OS-V / OS | 1.57 | 1.52 | 1.49 |
| decode OS-V / WS | 3.24 | 1.54 | 1.68 |

Why these two: WS's prefill advantage over OS can only come from OS
paying something WS does not; with OS holding 32 psums in every PE, the
psum read-out is that cost (draining 4096 outputs at 4/cycle costs ~25 %
on a 4096-step fold). In decode everything is DRAM-bound except what the
array makes slow; without fold pipelining WS's weight reload makes it 3x
slower than OS-V, with it the gap is 1.5x, close to the paper's 1.68x.
Fig. 10's decode ratios only come out with the roofline (DRAM included):
compute-only ratios are 6x or more, so the paper's figure must include memory time.
`psum_drain_per_cycle: 5` would put prefill at 1.30 exactly, but 4 has a
physical reading, so we keep 4. Paper-only settings: `--uncalibrated`.

## First results (placeholder energies, so only cycles and ratios mean anything)

OPT-6.7B, 8192 in / 512 out, W4 KV4 (AS-Bit 25 %), calibrated config:
* Prefill 30.9 s, decode 47.2 s, total 78.1 s. Sanity check against the
  paper: Table VI gives 64 J at 0.76 W average power ≈ 84 s for this setting.
* Every decode op except `av` is DRAM-bound: decode reads 2.26 TB
  (weights every step + the growing KV cache).

## Open questions (for the supervisor / the paper)

1. **P·V in decode with OS-V.** With one broadcast LUT, P·V of one head has
   only 128 outputs (head_dim) for a 4096-wide output tile, so the array
   runs at ~3 % and `av` becomes the one compute-bound decode op. The paper
   says the other LGUs are gated in OS-V. If instead each row ran a
   different head with its own LGU and FIFO (`osv_attention_mapping:
   per_row_heads`, our reading, not in the paper), `av` would fill the array.
2. **"32×4"**: we read it as 32 rows (each with an LGU) × 4 PEs per row, so
   one WS tile covers 128 reduction steps × 128 outputs. Change `rows`/`cols` to test the other reading.
3. **Fold overlap and psum read-out** (`fold_pipelining`, `psum_drain_per_cycle`):
   calibrated to Fig. 10 above, not stated in the paper.
4. **Half-LUT + zero point**: adding the zero-point term to every entry
   breaks the sign symmetry the half-LUT relies on. This matters for the A5 golden model, not for the cycle count.
5. **AS-Bit channel layout**: are high-bit channels grouped together (our default)?

## What is next

* **Energy values (B3)**: `configs/sim/energy_pratyush.yaml` is all PLACEHOLDER
  (mostly Horowitz ISSCC 2014, 45 nm) until you replace them with your values; then set `placeholder: false`.
* **B2**: first calibration done (above). Remaining: the paper calibrates
  with gate-level runs; we can only check against Fig. 10 and Table VI.
* **B4 baselines**: FPE (64×64 FP16) and FIGLUT (LUT for AW, FP backend for AA).
* **Join with Track A**: sweep `as_bit_frac` and bit widths here, take PPL from Track A, plot PPL vs energy (Fig. 15).
