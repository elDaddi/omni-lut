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
python scripts/sim_compare.py --all                           # B4: vs FPE and FIGLUT (Table VI, Fig. 11, Fig. 12)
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
| `models.py` | Model shapes (OPT-125m … 30b, LLaMA2/3, Mistral, Qwen3-8B, Qwen3-30B-A3B MoE). Add a model here or pass a dict in the YAML. | |
| `workload.py` | B1. The GEMMs of one decoder layer: 6–7 weight GEMMs (AW) and the two attention GEMMs (AA: `qk` = Q·Kᵀ, `av` = P·V). Prefill attention is cut into FlashAttention tiles of 256; causal tiles above the diagonal are skipped. Also the DRAM bytes. | Sec. V-C |
| `array.py` | B2. Cycles and events for the three dataflows. | Sec. IV-D, Fig. 9–10 |
| `bqu.py` | BQU events: TSE min/max tree and BEA add/subs. | Sec. IV-B, Eq. 6–9 |
| `energy.py` | B3. Prices the events; components follow Table VII (PE array, LGU, BQU, FIFOs) plus accumulator, SRAM, DRAM, leakage. | Table VII, Fig. 11 |
| `fp_array.py` | B4. The 64×64 FP16 systolic array (FPE, and FIGLUT's FP backend for attention), and FIGLUT's LUT path. | Sec. V-D, Table I |
| `simulate.py` | Runs prefill and all decode steps; sums per phase, per GEMM kind (`by_kind`: AW / AA) and, separately, the non-GEMM VPU work (`vpu`, `system_total`). | Fig. 14 |
| `vpu.py` | Non-GEMM operators (softmax, LayerNorm, residual, activation, RoPE) on a VPU that is the same for every design. Only used for end-to-end numbers. | Sec. VI-C |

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

## B4: FPE and FIGLUT baselines

`design:` in a config (or `scripts/sim_compare.py`, which runs all four)
picks the accelerator. All share the same workload, DRAM, SRAM and energy
table, so only ratios are meaningful.

| Design | AW-GEMM (weights) | AA-GEMM (attention) | KV cache |
|---|---|---|---|
| `omni` | LUT array, scale-aware LGU | LUT array | 3/4-bit + AS-Bit |
| `figlut` | same 32×4 LUT array, but LUT built from raw activations (14 adds, no multipliers) and each bit-plane's psum × alpha after the lookup, offset added at the end | 64×64 FP16 backend | FP16 |
| `fpe` | 64×64 FP16 array, INT4 weights dequantized (1 mul + 1 add each) | same array | FP16 |

FIGLUT details are from the FIGLUT paper (Park et al., HPCA 2025,
arXiv 2503.06862): weight-stationary 2D array, 32 RACs per PE, half-LUT,
14-addition LUT generator, alpha applied per bit-plane after the lookup.
Not stated anywhere, so options: `baseline_decode_dataflow` (default `ws`,
no OS-V for the baselines), and leakage scaled by Table I area
(`area_mm2_*`: FPE 0.64, FIGLUT 1.03, Omni 0.53 mm²). Not modelled: FIGLUT's FP32 accumulation, Tender.

First comparison (OPT-6.7B, 8192 in / 512 out, Pratyush's energy values of 7 Dec):

| | Ours | Paper |
|---|---|---|
| compute energy FPE / Omni-KV4 | 2.47 | 2.55 (163.3 / 64 J) |
| compute energy FIGLUT / Omni-KV4 | 1.21 | 1.46 (93.4 / 64 J) |
| compute energy Omni-KV3 / KV4 | 0.96 | 0.94 |
| total energy, Omni-KV4 vs FPE | −44 % | −50 % |
| total energy, Omni-KV4 vs FIGLUT | −42 % | −38 % |

Fig. 12 (TOPS/W, Omni-KV4 / FIGLUT, paper 1.25–1.91×): ours is 1.05–1.33×
on compute energy. The gap shrinks with more time-proportional power:
with `static_power_mw` 100 mW the total-energy ratio for OPT-6.7B is 1.25×
at 1K input and 1.81× at 8K. The paper's average GEMM power (0.76 W vs
1.65 W peak, Table VI) suggests a large clock/idle share, which a per-event
model only captures through `static_power_mw`.

## End-to-end additions (paper Fig. 13, 14, 15)

Plotted by `scripts/make_figures.py` (fig8_area_efficiency, fig9_end_to_end,
fig10_accuracy_efficiency). What was added, all ASSUMPTIONS where the paper is silent:

* **VPU** (`vpu.py`, `vpu_lanes: 64`): FP16 element-ops per cycle; softmax 5,
  LayerNorm 5, residual 1, ReLU 1 / SiLU·up 5, RoPE 3 ops per element; one SRAM
  read + write per element; VPU time adds to GEMM time (no overlap). The
  GEMM-only `total` is unchanged, so Table VI / Fig. 11 / Fig. 12 numbers do not move.
* **MoE** (`n_experts`, `top_k` in `ModelShape`): batch 1, routing assumed
  balanced. Decode runs top_k experts (M = 1 each); prefill spreads
  T·top_k token-expert pairs over all experts, so every expert's weights are
  read once. A router GEMM (d_model × n_experts) is added.
* **Area efficiency** uses Table I areas (FPE 0.64, FIGLUT 1.03, Omni 0.53 mm²)
  so it compares throughput on the paper's footing; our synthesized core is 0.943 mm².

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
* **B4**: first version done (above). Open: idle/clock power per design; Tender is not modelled.
* **Join with Track A**: done for Fig. 15 (fig10_accuracy_efficiency); LLaMA2-7B KV2 perplexity not run.

## Energy from synthesis (`energy_synth_asap7.yaml`)

`scripts/synth_to_energy.py` turns `syn/results.json` (Yosys + ASAP7, C4b z-fold) into an
energy table: energy per event = estimated block power x 2 ns (one operation per cycle).
It uses block-level keys that `energy.py` takes when present (`rac_lookup`, `lgu_lut_build`,
`lgu_zp_extra`, `accum_add`, `bqu_vector`, and for the baselines `fp_mac`, `figlut_lut_build`);
`energy_pratyush.yaml` has none of them, so its results are unchanged. SRAM, DRAM and the
weight register are copied from `energy_pratyush.yaml`. Static power is the core's summed cell
leakage (0.77 mW): no clock tree, no SRAM, unlike the 100 mW chosen in `energy_pratyush.yaml`.

```
python scripts/sim_compare.py --all --energy configs/sim/energy_synth_asap7.yaml
```

The baselines are synthesized in the same flow (`rtl/baseline/`, synthesis only):
`fpe_pe` is one PE of the 64x64 FP16 array (FP16 multiply + FP32 accumulate + registers,
0.49 pJ per MAC, 248 um2), used for FPE and FIGLUT's FP backend; `figlut_lgu` is FIGLUT's
adder-only LUT generator (14 FP16 adds, 3 stages, 1.87 pJ per LUT, 849 um2). FIGLUT's
lookups use the Omni-LUT RAC energy; its post-lookup alpha scaling uses the FP16 multiplier
and the FP32 accumulator add. 4096 FPE PEs are 1.02 mm2 in this flow (paper Table I 0.64 mm2,
1.6x), close to the 1.8x of the Omni-LUT core, so the flow is about equally pessimistic for both.

The power is an ESTIMATE (OpenSTA default input activity 0.1 on every block, ideal clock,
no gate sizing). Real activity differs per block (a RAC accumulator toggles more than 10%).

OPT-6.7B, 8192 in / 512 out (Table VI setting):

| | Paper | energy_pratyush (100 mW static) | synth, Omni only | synth, Omni + baselines |
|---|---:|---:|---:|---:|
| Compute J: FPE / FIGLUT / Omni-KV4 / Omni-KV3 | 163.3 / 93.4 / 64.0 / 59.9 | 14.0 / 6.9 / 5.7 / 5.5 | 16.3 / 22.5 / 25.5 / 24.5 | 33.8 / 25.5 / 25.5 / 24.5 |
| Compute ratio FPE / Omni-KV4 | 2.55 | 2.47 | 0.64 | 1.33 |
| Compute ratio FIGLUT / Omni-KV4 | 1.46 | 1.21 | 0.88 | 1.00 |
| Total energy Omni-KV4 vs FPE | -50% | -46% | -32% | -39% |
| Total energy Omni-KV4 vs FIGLUT | -38% | -45% | -35% | -36% |
| Fig. 12 Omni-KV4 / FIGLUT TOPS/W, total energy | 1.25-1.91x | 1.12-2.12x | 1.01-1.83x | 1.01-1.87x |
| Fig. 12 Omni-KV4 / FIGLUT TOPS/W, compute only | 1.25-1.91x | 1.06-1.33x | 0.83-0.92x | 0.93-1.02x |

"Omni only" is the first version of the table, where the baselines were still priced as a bare
combinational FP16 mul + add (0.23 pJ per MAC). Latency and TOPS do not depend on the energy
table (Omni-KV4 78.1 s, 1.70 TOPS).

Why compute does not reach the paper's ratios: per 4-bit MAC Omni-LUT spends one RAC lookup
(0.28 pJ, mostly the FP32 accumulate add) plus its PE register share (0.05 pJ), against 0.49 pJ
for an FP16 MAC: a 1.5x saving, not 2.5x. The LGU (5.4 pJ per LUT, with the z-fold hardware)
is 2.9x FIGLUT's generator (1.9 pJ), which eats the gain from dropping FIGLUT's post-lookup
scaling. Activity-annotated power (PrimeTime PX) and optimized FP adders would change both.
