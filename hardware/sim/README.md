# sim: Omni-LUT simulator

An analytical cycle and energy model of the Omni-LUT accelerator (paper Sec. IV and
V-C). It does not simulate signals cycle by cycle: for each GEMM it computes how many
cycles the 32×4 LUT array needs, how many bytes move to and from DRAM, and how many
of each hardware event occur (LUT lookups, LUT builds, FIFO bits, ...). Energy is
event count × energy per event from a YAML table.

Requires only `pyyaml` (no PyTorch). A full OPT-6.7B run takes well under a second.

```
python hardware/scripts/run_sim.py hardware/configs/omni_opt6.7b.yaml       # per-layer tables and totals
python hardware/scripts/run_sim.py hardware/configs/omni_kv3_opt6.7b.yaml   # KV3
python hardware/scripts/sim_fig10.py                                   # WS vs OS vs OS-V (Fig. 10)
python hardware/scripts/sim_fig10.py --config hardware/configs/omni_opt6.7b_fig10.yaml   # older settings, tuned to Fig. 10
python hardware/scripts/sim_compare.py --all                           # vs FPE and FIGLUT (Table VI, Fig. 11, Fig. 12)
python hardware/scripts/sim_compare.py --all --energy hardware/configs/energy_synth_asap7_mem_clk.yaml
python -m pytest -q hardware/tests/test_sim.py
```

## Pipeline

```
hardware/configs/*.yaml ──> config.py (SimConfig: model, workload, quant, hardware)
                         │
models.py  ──────────────┤  model shape (layers, heads, head_dim, FFN, MoE)
                         ▼
workload.py        GEMMs of one layer for prefill and one decode step,
                   plus DRAM bytes (weights, KV cache, activations)
                         ▼
array.py           cycles and event counts on the PE array (WS / OS / OS-V)
bqu.py             BQU event counts
                         ▼
energy.py          events × pJ from the energy table
                         ▼
simulate.py        roofline per op: latency = max(compute, DRAM time),
                   × n_layers, prefill + every decode step
                         ▼
hardware/scripts/run_sim.py tables, totals, Table VII-style breakdown, JSON
```

## Files

| File | Description | Paper |
|---|---|---|
| `config.py` | All settings with defaults. Fields marked ASSUMPTION are not specified in the paper. | Table I, Sec. V-C |
| `models.py` | Model shapes (OPT-125m to 30B, LLaMA2/3, Mistral, Qwen3-8B, Qwen3-30B-A3B MoE). Add a model here or pass a dict in the YAML. | |
| `workload.py` | The GEMMs of one decoder layer: 6–7 weight GEMMs (AW) and the two attention GEMMs (AA: `qk` = Q·Kᵀ, `av` = P·V). Prefill attention is tiled FlashAttention-style with tiles of 256; causal tiles above the diagonal are skipped. Also the DRAM traffic. | Sec. V-C |
| `array.py` | Cycles and events for the three dataflows. | Sec. IV-D, Fig. 9–10 |
| `rtl_timing.py` | Cycle formulas of our Verilog design, the default (see "Array cycles"). | |
| `bqu.py` | BQU events: TSE min/max tree and BEA additions / subtractions. | Sec. IV-B, Eq. 6–9 |
| `energy.py` | Prices the events. Components follow Table VII (PE array, LGU, BQU, FIFOs) plus accumulator, SRAM, DRAM and leakage. | Table VII, Fig. 11 |
| `fp_array.py` | The 64×64 FP16 systolic array (FPE, and FIGLUT's FP backend for attention) and FIGLUT's LUT path. | Sec. V-D, Table I |
| `simulate.py` | Runs prefill and all decode steps; sums per phase, per GEMM kind (`by_kind`: AW / AA) and, separately, the non-GEMM VPU work (`vpu`, `system_total`). | Fig. 14 |
| `pim.py` | Extension study: attention computed next to the DRAM banks (`hardware/scripts/pim_study.py`). Not adopted. | |
| `vpu.py` | Non-GEMM operators (softmax, LayerNorm, residual, activation, RoPE) on a VPU shared by all designs. Used only for end-to-end numbers. | Sec. VI-C |

## Core concept: LUT steps

Every GEMM is `y[M×N] = a[M×K] · w[K×N]`. `a` is FP16 (activations, Q, or the softmax
output P) and goes through the LGU. `w` is binary-coded (weights, Kᵀ or V) and stored
as ±1 bit-planes.

The reduction dimension K is split into groups of 4. For each group and each bit-plane
the LGU builds one LUT (4 scaled activations → 8 half-LUT entries), so the reduction
costs

```
steps = Σ over groups of (bit-planes of that group)
```

One step is one LUT consumed by a PE. Each PE performs 32 lookups per cycle (32 RAC
units), one per output column. A GEMM therefore needs `M × steps × N` lookups, and the
array performs `32 rows × 4 PEs × 32 RACs = 4096` lookups per cycle. With 4-bit weights
that is 4096 × 4 / 4 = 4096 MAC/cycle = 4.1 TOPS at 500 MHz, and 5.46 TOPS with 3 bits,
both matching Table I (checked by a unit test).

AS-Bit enters only through `steps`: for keys with head_dim 128, K4 and 25 % of channels
at 5 bits, a q·k product needs 8 groups × 5 + 24 × 4 = 136 steps instead of 128. The
high-bit channels are assumed to be permuted next to each other offline;
`as_bit_layout: scattered` gives the worst case.

## Dataflows (`array.py`)

* **WS (prefill)**: rows hold reduction steps, columns hold blocks of 32 outputs;
  binary weights stay in the PEs while tokens stream through. Cycles: see "Array cycles".
* **OS**: conventional output-stationary, for the Fig. 10 comparison. Rows hold tokens,
  so in decode (M = 1) only 1 of 32 rows is active.
* **OS-V (decode)**: each row reads its own weights from its FIFO, and the whole array forms
  one 1×4096 output tile. One LGU sends its LUT to all rows, for the weight layers, Q·Kᵀ and
  P·V alike. Option `w_scale_group: 128` gives every block of 128 outputs its own scale set;
  each row then uses its own LGU in the weight layers.

The weight scales (one set of α and zp per input channel, shared by all outputs) are counted in the DRAM
and SRAM traffic. In WS, the partial sums of a fold are written to the SRAM and read back for the next fold;
that traffic is counted too.

## Array cycles: those of our Verilog

By default (`timing: rtl`) the simulator takes the cycles of WS and OS-V from `rtl_timing.py`. These formulas equal the clock
cycles counted when the Verilog runs in Verilator, exactly, in every run of `hardware/scripts/run_latency_check.py`:

| Dataflow | Cycles |
|---|---|
| WS, prefill | (folds − 1) × max(tokens, 32) + tokens + 75 |
| OS-V, decode | tokens × passes × (steps + 41) + 3 |

* **Overlapped folds** (`rtl_ws_overlap: true`): the next fold's weights load while the current fold runs. This is the option
  `WS_OVERLAP` of the Verilog, which is off there by default. It needs a second weight register in every PE, about 1 % more area,
  not contained in the 0.80 mm² core. Without it OPT-6.7B takes 79.7 s instead of 78.1 s.
* **Read-out:** OS-V sends 128 outputs per cycle, one per PE (32 of the 41 cycles).
* **OS** is not in the Verilog. Its cycles are an estimate with the same PE: steps + 34 cycles of fill + 32 of read-out per fold,
  and the next fold waits for the read-out, because a PE has one set of partial-sum registers.
* **DRAM** time is a bandwidth model.

Worked examples: `results/latency/latency_check.md`.
Batched decode (E4) needs the overlap for its full speedup:
`results/extensions/latency/latency_check_extensions.md`.

## The paper's Fig. 10

`python hardware/scripts/sim_fig10.py`, OPT-6.7B, 4096 in / 512 out, DRAM time included:

| Ratio | Ours | Paper |
|---|---:|---:|
| prefill WS / OS | 1.03 | 1.30 |
| decode OS-V / OS | 1.57 | 1.49 |
| decode OS-V / WS | 1.55 | 1.68 |

* **Decode agrees** within 8 %. The ratios appear only with DRAM time; the array alone gives 9× and more. The second
  one needs overlapped folds (3.82 without), and we chose the overlap after seeing this figure.
* **Prefill is not reproduced.** WS and OS are nearly equal here. The paper does not say what makes OS slower. A slow read-out
  would: with 4 outputs per cycle the ratio is 1.43 to 1.66. Our Verilog reads out 128.

**Older settings.** Until December 2026 the simulator used its own formulas (`timing: model`), with two settings tuned to this
figure: overlapped folds and a read-out of 4 outputs per cycle. They gave 1.43, 1.52 and 1.54, and the same total of 78.1 s. They are kept in
`hardware/configs/omni_opt6.7b_fig10.yaml`. The largest differences are in models whose keys are shared by several query heads
(LLaMA3, Qwen3): the slow read-out held up their Q·Kᵀ in decode, so at 8192 tokens LLaMA3-8B now reaches 3.5 % and Qwen3-30B-A3B 11 % more throughput.

## Baselines: FPE and FIGLUT

`design:` in a config (or `hardware/scripts/sim_compare.py`, which runs all four) selects the
accelerator. All designs share the same workload, DRAM, SRAM and energy table.

| Design | AW-GEMM (weights) | AA-GEMM (attention) | KV cache |
|---|---|---|---|
| `omni` | LUT array, scale-aware LGU | LUT array | 3/4-bit + AS-Bit |
| `figlut` | same 32×4 LUT array, but the LUT is built from raw activations (14 adds, no multipliers); each bit-plane's partial sum is scaled by α after the lookup, offset added at the end | 64×64 FP16 backend | FP16 |
| `fpe` | 64×64 FP16 array, INT4 weights dequantized (1 multiply + 1 add each) | same array | FP16 |

FIGLUT follows its paper (Park et al., HPCA 2025, arXiv 2503.06862): weight-stationary
2D array, 32 RACs per PE, half-LUT, 14-addition LUT generator, α applied per bit-plane
after the lookup. Unspecified details are options: `baseline_decode_dataflow` (default
`ws`; no OS-V for the baselines) and leakage scaled by Table I area (`area_mm2_*`: FPE
0.64, FIGLUT 1.03, Omni 0.53 mm²).
**Cycles of the baselines.** FIGLUT has the same 32×4 lookup array as ours, so its weight layers use the WS formula of our Verilog. The FP16 array is not in
Verilog at full size; it uses SCALE-Sim's WS formula. Folds overlap in all designs (`fold_pipelining` for the FP16 array), which favours the
baselines: without it FPE takes 448 instead of 178 s and FIGLUT 267 instead of 126 s. The baselines apply the weight scales after the lookup or the
multiplication. All designs are charged one scale set per weight matrix.
Not modelled: FIGLUT's FP32 accumulation, Tender.

## Energy tables

* `hardware/configs/energy_pratyush.yaml`: assumed per-event energies, mostly from
  M. Horowitz, "Computing's energy problem", ISSCC 2014 (45 nm), with 100 mW static
  power. The file documents each value and its share of the total.
* `hardware/configs/energy_synth_asap7.yaml`: generated by `hardware/scripts/synth_to_energy.py` from
  `hardware/syn/results_dc.json` (Design Compiler + PrimeTime, ASAP7). Energy per event = block power ×
  recorded time / operations in the recording. The power comes from a gate-level simulation with
  recorded inputs and gate delays. It uses block-level keys that `energy.py` takes when present
  (`rac_lookup`, `lgu_lut_build`, `lgu_zp_extra`, `accum_add`, `bqu_vector`, and for the
  baselines `fp_mac`, `figlut_lut_build`). SRAM, DRAM and the weight register are copied
  from the assumed table. Static power is the core's summed cell leakage (0.63 mW; no
  clock tree, no SRAM).
* `hardware/configs/energy_synth_asap7_mem.yaml`, **the main table**: the same logic energies with SRAM and DRAM values from
  CACTI, DRAMPower and a Micron LPDDR5 datasheet; see [hardware/memory/](../memory/README.md). It adds the
  keys `dram_read_bit`, `dram_write_bit`, `dram_background_mw` (standby power of 8 GB) and `dram_extra_8gb_mw` (of every
  further 8 GB that the weights and the KV cache need).
* `hardware/configs/energy_synth_asap7_mem_clk.yaml`: the main table plus the clock and weight-shift energy of PEs without
  work, for the comparison with FPE and FIGLUT. Keys `pe_clock`, `fp_pe_clock`, `lgu_clock`, `figlut_lgu_clock`,
  `fifo_clock`, `bqu_clock` (pJ per cycle) and `weight_hop_bit`; see [hardware/syn/clock_energy.md](../syn/clock_energy.md).
* `hardware/configs/energy_synth_asap7_mem_clk_noglitch.yaml`, only a check: the table above with logic energies without glitches; see
  [hardware/syn/README.md](../syn/README.md#check-energy-without-glitches).

The baselines are synthesized in the same flow (`hardware/rtl/baseline/`, synthesis only):
`fpe_pe` is one PE of the 64×64 FP16 array (FP16 multiply + FP32 accumulate + registers,
1.60 pJ per MAC, 275 µm²), used for FPE and FIGLUT's FP backend; `figlut_lgu` is FIGLUT's
adder-only LUT generator (14 FP16 adds, 3 stages, 4.43 pJ per LUT, 565 µm²). FIGLUT's
lookups use the Omni-LUT RAC energy; its post-lookup α scaling uses the FP16 multiplier
and the FP32 accumulator adder. 4096 FPE PEs take 1.13 mm² in this flow (paper Table I:
0.64 mm², 1.8×), against 1.5× for the Omni-LUT core.

The synthesis power has no wires and no clock tree, and very short glitches count as full swings. The
limits are listed in [results_dc.md](../syn/results_dc.md).

## Results: OPT-6.7B, 8192 in / 512 out (Table VI setting)

"Synthesis energies" is `energy_synth_asap7_mem_clk.yaml`. In brackets: the main table, which charges operations only.

| | Paper | Assumed energies | Synthesis energies |
|---|---:|---:|---:|
| Compute J: FPE / FIGLUT / Omni-KV4 / Omni-KV3 | 163.3 / 93.4 / 64.0 / 59.9 | 14.0 / 6.9 / 5.8 / 5.6 | 142.0 / 92.1 / 77.4 / 74.1 (108.9 / 77.7 / 76.7 / 73.9) |
| Compute ratio FPE / Omni-KV4 | 2.55 | 2.43 | 1.84 (1.42) |
| Compute ratio FIGLUT / Omni-KV4 | 1.46 | 1.19 | 1.19 (1.01) |
| Compute ratio Omni-KV3 / Omni-KV4 | 0.94 | 0.96 | 0.96 |
| Total energy Omni-KV4 vs FPE | −50 % | −45 % | −44 % (−38 %) |
| Total energy Omni-KV4 vs FIGLUT | −38 % | −44 % | −32 % (−28 %) |
| Fig. 12 Omni-KV4 / FIGLUT TOPS/W, total energy | 1.25–1.91× | 1.12–2.10× | 1.20–1.61× (1.10–1.56×) |
| Fig. 12 Omni-KV4 / FIGLUT TOPS/W, compute only | 1.25–1.91× | 1.05–1.31× | 1.14–2.49× (0.96–1.05×) |

Latency and throughput do not depend on the energy table: Omni-KV4 takes 78.1 s
(prefill 30.9 s, decode 47.2 s) at 1.70 TOPS. The paper's Table VI implies about 84 s
(64 J at 0.76 W). Every decode op except `av` is DRAM-bound; decode moves 2.26 TB
(all weights and their scales every step plus the growing KV cache).

The paper does not state whether Fig. 12 includes DRAM energy, so both are shown. The
paper's average GEMM power (0.76 W vs 1.65 W peak, Table VI) suggests a large clock and
idle share. `energy_synth_asap7_mem_clk.yaml` models it from the registers of each design; the assumed table only
through `static_power_mw`.

With synthesis energies the compute energy of Omni-KV4 is 77.4 J, 1.2× the paper's 64 J. FPE is lower than in the
paper (0.87×) and FIGLUT the same (0.99×), so the ratios are smaller. Per 4-bit MAC,
Omni-LUT spends one RAC lookup (0.81 pJ, mostly the FP32 accumulate add) plus its share of the
PE registers (0.24 pJ), against 1.60 pJ for an FP16 MAC: a 1.5× saving, not 2.5×. The LGU
(10.3 pJ per LUT including the zero-point fold hardware) costs 2.3× FIGLUT's generator (4.4 pJ),
which offsets the gain from dropping FIGLUT's post-lookup scaling.

## End-to-end figures (paper Fig. 13, 14, 15)

Plotted by `results/make_figures.py` (fig8_area_efficiency, fig9_end_to_end,
fig10_accuracy_efficiency). Additions, all assumptions where the paper is silent:

* **VPU** (`vpu.py`, `vpu_lanes: 64`): FP16 element operations per cycle; softmax 5,
  LayerNorm 5, residual 1, ReLU 1 / SiLU·up 5, RoPE 3 operations per element; one SRAM
  read and write per element; VPU time adds to GEMM time (no overlap). The GEMM-only
  `total` is unchanged, so Table VI, Fig. 11 and Fig. 12 numbers are unaffected.
* **MoE** (`n_experts`, `top_k` in `ModelShape`): batch 1, balanced routing. Decode runs
  top_k experts (M = 1 each); prefill spreads T·top_k token-expert pairs over all experts,
  so every expert's weights are read once. A router GEMM (d_model × n_experts) is added.
* **Area efficiency** uses Table I areas (FPE 0.64, FIGLUT 1.03, Omni 0.53 mm²) to compare
  throughput on the paper's footing; our synthesized core is 0.805 mm².

## Extensions (this branch)

All settings are off by default; the results above do not use them.

| Extension | Settings | What changes in the model |
|---|---|---|
| E1 elastic bit-planes | `e1_sink_tokens`, `e1_sink_planes`, `e1_recent`, `e1_old_planes` | LUT steps and DRAM bytes of Q·Kᵀ and P·V in decode, by token age |
| E2 value-row skipping | `e3_v_skip` (share of value rows skipped), `e3_k_read_frac` (share of key planes read) | DRAM bytes and steps of P·V and Q·Kᵀ in decode |
| E2 simple version (useful for longer context) | `e2_rule: final` with `e12_hw: true` | no segment read-outs, smaller skip logic; the skip share is entered in `e3_v_skip` |
| E3 integer LUT | energy table `energy_*_e4_eb24_ab32.yaml` | energy only; the cycles stay the same |
| E4 batched decode | `workload.batch`, `*_dataflow: auto`, `weight_buffer_kb` | see "Batch > 1" below |

The shares for E2 are measured in software on OPT-6.7B and entered as numbers. With
`e12_hw: true` the simulator follows the RTL of E1 and E2 (`sim/e12.py`): Q·Kᵀ as a main and a ring
pass, every key plane read (`e3_k_read_frac` is ignored), one more tile read-out per segment, FIFO
entries with a lane count, the second rounds of tokens with more than 5 planes in the BQU (energy and
waiting cycles), the energy of the added logic and the leakage of its area (both from
`hardware/syn/results_dc.json`). Without it E1 and E2 are averages and their logic is not counted.
`sim_e2_rules.py` compares E2 with its simple version.
`sim_combinations.py` uses `e12_hw` (`--average` for the averages).
`--e1-plan "b4 s4x8 r16x6 r64x5 o3"` simulates a plan picked by the search instead of the hand-set one.
A plan ending in `p3` has the prefill read only the first 3 stored planes of every token (`e1_prefill_planes`). Run all combinations with
`python hardware/scripts/sim_combinations.py`; results in
[results/extensions/README.md](../../results/extensions/README.md#all-combinations).

## Modelling assumptions

The full list, with the effect of each one: [ASSUMPTIONS.md](../../ASSUMPTIONS.md) (`python hardware/scripts/sim_assumptions.py`).

1. **P·V in decode with OS-V.** With one broadcast LUT, P·V of one head has only 128
   outputs (head_dim) for a 4096-wide output tile, so the array runs at about 3 % and
   `av` becomes the only compute-bound decode op. The paper says the other LGUs are gated
   in OS-V. An alternative mapping where each row runs a different head with its own LGU
   and FIFO is available as `osv_attention_mapping: per_row_heads` (not in the paper).
   **Batch > 1 (extension E4, code name M5).** `workload.batch` runs B identical requests together:
   linear layers see M = B tokens (prefill B×T) and read their weights once; attention is
   per request (count × B). `prefill_aw_dataflow`, `prefill_aa_dataflow`,
   `decode_aw_dataflow`, `decode_aa_dataflow` override the dataflow per kind of op;
   `auto` tries ws / os / osv and keeps the fastest (then lowest energy). With
   `weight_buffer_kb` set, an AW op whose weights do not fit on chip re-reads them from
   DRAM once per pass over the tokens: WS 1, OS ceil(M/rows), OS-V M. Unset (default) =
   the batch-1 model, unchanged.
2. **"32×4"** is read as 32 rows (each with an LGU) × 4 PEs per row, so one WS tile
   covers 128 reduction steps × 128 outputs. Change `rows` / `cols` to test other readings.
3. **Fold overlap** (`rtl_ws_overlap`, and `fold_pipelining` for the FP16 array): chosen, see "Array cycles".
4. **AS-Bit channel layout**: high-bit channels are grouped together (`as_bit_layout: packed`).
5. **Validation scope**: array cycles are verified against our RTL (`timing: rtl`), and the
   totals are compared with the paper's Fig. 10, Table I and Table VI. DRAM runs at its peak
   bandwidth, without refresh, and the clock is assumed to be 500 MHz.
