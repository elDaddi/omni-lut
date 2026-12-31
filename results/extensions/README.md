# Extension results

Result rows, logs and figures of the extension studies. The explanation, with the figures
embedded, is in [EXTENSIONS.md](../../EXTENSIONS.md).
Numbering: **E1** elastic bit-planes with an auto-tuned policy, **E2** value-row skipping
(contributions); **E2 simple version** (design choice, useful for longer context), **E3** integer LUT, **E4** batched decode (design choices). The code,
configs and file names below keep the study's working names (see the mapping in
[EXTENSIONS.md](../../EXTENSIONS.md#names-used-in-the-code)).

## Figures

```
python results/extensions/make_ext_figures.py      # -> results/extensions/figures/
python results/extensions/make_e3_stats_figures.py # figures/fig_e3_lut_stats.png
python hardware/scripts/plot_e2_m5.py              # fig_e2_m5_*.png (batched decode, both models)
python hardware/scripts/plot_pim_study.py          # pim/fig_pim_*.png
python software/scripts/attention_by_position.py --plot-only      # attention/fig_attention_opt-1.3b.png
python software/scripts/attention_by_position.py --compare results/extensions/attention/attention_{opt-1.3b,opt-6.7b,llama-2-7b-hf}.json  # attention/fig_attention_models.png
```

| Figure | Shows | Data |
|---|---|---|
| `figures/architecture_e1_e4.png` | the core and what E1 to E4 change | drawn from the Verilog |
| `figures/fig_e1_elastic_planes.png` | E1 (hand-set and auto-tuned policy) vs static allocations, PPL vs bits, OPT-1.3B, OPT-6.7B and LLaMA2-7B | `e1_e7_opt1.3b.jsonl`, `s3_*.jsonl`, `s4_e1_opt1.3b.log`, `hpc7-9_*_prajna.log`, `hpc13_*_prajna.log`, `hpc14_*_prajna.log` |
| `attention/fig_attention_opt-1.3b.png` | why E1 goes by position: attention share of the first, recent and old tokens | `attention/attention_opt-1.3b.json` |
| `attention/fig_attention_models.png` | the same measurement on OPT-1.3B, OPT-6.7B and LLaMA2-7B | `attention/attention_*.json` |
| `figures/fig_e2_bound.png` | how the bound drops tokens (illustration) | none |
| `figures/fig_e2_value_skip.png` | E2 value rows skipped and PPL per τ | `e3_vskip_asbit50_opt1.3b.jsonl` |
| `figures/fig_e1e2_energy.png` | E1 + E2 total energy vs KV4, 2K–32K context | `hardware/scripts/sim_extensions.py` |
| `figures/fig_e3_integer_lut.png` | E3 area, power, energy vs FP16 LUT | `e4_sim_eb24.json`, `hardware/syn/results_dc.md` |
| `figures/fig_e3_lut_stats.png` | how large the LUT entries are on real OPT-1.3B tensors (behind the choice of 24 bits) | `e3_lut_stats_opt1.3b.json` |
| `figures/fig_e4_batched_decode.png` | E4 decode throughput vs batch, OPT-6.7B | `fig_e2_m5_opt-6.7b.csv` |
| `fig_e2_m5_opt-6.7b.png`, `fig_e2_m5_llama2-7b.png` | E4 throughput and energy, both models | `fig_e2_m5_*.csv` |

## Data files

| Extension | Files |
|---|---|
| E1 elastic bit-planes | `e1_e7_opt1.3b.jsonl`, `e1e3_opt1.3b.jsonl`, `hpc7_e1e3_opt6.7b_prajna.log`, `hpc14_e1_e2_opt6.7b_prajna.log`, `hpc13_e1e2_llama2-7b_prajna.log`; static baselines `s3_static_opt1.3b.jsonl`, `s3_heads_opt1.3b.jsonl`, `hpc8_s3_opt6.7b_prajna.log`, `hpc9_s3h_opt6.7b_prajna.log` |
| E1, attention by token position (measurement behind the policy) | `attention/attention_by_position.md`, `attention/attention_{opt-1.3b,opt-6.7b,llama-2-7b-hf}.json` |
| E2 value-row skipping | `e3_vskip_asbit50_opt1.3b.jsonl`, `e3_exit_stats.jsonl`, `e3_log.txt`, `e1e3_opt1.3b.jsonl`, `hpc14_e1_e2_opt6.7b_prajna.log`, `hpc13_e1e2_llama2-7b_prajna.log` |
| E2 simple version (useful for longer context) | `hpc18_e1e2e3_prajna.log` (skip shares and PPL on OPT-1.3B, OPT-6.7B and LLaMA2-7B, full test set), `e2_final_rule_opt1.3b.jsonl` (first test, 8 windows), `e2_rules.json` (`hardware/scripts/sim_e2_rules.py`), `hardware/syn/results_dc.md` (area) |
| E1, E2, E3 on LLaMA3-8B, Llama-3.1-8B, Qwen3-8B, Qwen3-4B, Mistral-7B, 2K to 32K tokens | `hpc17_19_e1e2_more_models_prajna.log`; simulator `combinations_more_models.json` |
| E2 simple version on the same five models, 2K to 32K tokens | `hpc21_e2_simple_prajna.log`; simulator `combinations_e2_simple_more_models.json` (`--e2-rule final`; hand-set and auto-tuned E1 plan) |
| E1 auto-tuned policy | `s4_e1_opt1.3b.log`, `hpc13_s4_llama2-7b_prajna.log`; search with whole-run limits on OPT-1.3B, OPT-6.7B and LLaMA2-7B: `hpc20_e1_search_prajna.log`, simulator `combinations_e1_search.json` (`--e1-plan`; also the E2 simple version with the hand-set plan) |
| BCQ keys, starting point of the fit, nine models | `hpc22_bcq_start_prajna.log` |
| zero-shot accuracy of E1 + E2 | `hpc14_e1_e2_opt6.7b_prajna.log` |
| all combinations of E1 to E4 | `combinations.json` (`hardware/scripts/sim_combinations.py`), `combinations_mem_sram7.json` (higher SRAM energy) |
| results with the earlier assumed DRAM and SRAM energies | `before_sourced_memory/` |
| E3 integer LUT | `e4_accuracy_opt1.3b.log`, `e4_ppl_opt1.3b.jsonl` and `hpc18_e1e2e3_prajna.log` (perplexity with FP16 and with 24-bit tables), `e4_sim_eb24.json`; `e4_sim.json` (16-bit entries, open-source flow) |
| E3, other formats for the LUT entries | report `E3_lut_formats.md`; `e3_lut_formats_opt1.3b.log`, `e3_gsum_opt1.3b.log`, `e3_expb_opt1.3b.log`, `e3_formats_sim.json`, `e3_lut_stats_opt1.3b.json`, `e3_lut_stats_opt1.3b.log` |
| E4 batched decode | `e2_m5_pratyush.json/.log`, `e2_m5_synth.json/.log`, `fig_e2_m5_*.csv` |
| latency validation against the RTL (E4), and basis of the other latency figures | `latency/latency_check_extensions.md`, `latency/rtl_vs_sim_batched.json` |
| attention inside the DRAM banks (PIM, simulator study, not adopted) | reports `pim/PIM_study.md`, `pim/PIM_baselines.md`; `pim/*.json`, `pim/*.log` |
| wider key range | `e6v_val_opt1.3b.jsonl`, `e6v_test_opt1.3b.jsonl`, `e6v_test_c4_opt1.3b.jsonl` |
| failed ideas | `e6_opt1.3b.jsonl`, `e6_c4_opt1.3b.jsonl` (prompt-adapted scales), `e7p3_vclip_opt1.3b.jsonl`, `e9_e10_opt1.3b.jsonl`, `e10_hw_opt1.3b.jsonl` |

## All combinations

Simulator, OPT-6.7B with W4 weights, 512 output tokens, 500 MHz. Each cell gives the values at
**1K / 8K / 32K** input tokens, relative to the paper's design with KV4 at batch 1. Rows with E4 serve
16 requests together and are counted per request. "Whole run" is prefill plus decode. "Total energy" uses the main energy
table (`energy_synth_asap7_mem.yaml`: synthesis for the logic, sourced DRAM and SRAM values).

| Extensions | Decode speed | Whole-run speed | Total energy | Total energy, assumed energies |
|---|---|---|---|---|
| E1 | 1.01× / 1.07× / 1.18× | 1.01× / 1.06× / 1.13× | −1 % / −5 % / −11 % | −1 % / −6 % / −13 % |
| E2 | 1.02× / 1.11× / 1.26× | 1.02× / 1.07× / 1.07× | −1 % / −4 % / −4 % | −1 % / −6 % / −9 % |
| E3 | 1.00× / 1.00× / 1.00× | 1.00× / 1.00× / 1.00× | −10 % / −29 % / −43 % | −1 % / −4 % / −8 % |
| E4 | 6.28× / 2.62× / 1.48× | 4.30× / 1.60× / 1.12× | −73 % / −25 % / +36 % | −86 % / −58 % / −24 % |
| E1 + E2 | 1.01× / 1.13× / 1.33× | 1.01× / 1.09× / 1.17× | −2 % / −7 % / −13 % | −1 % / −8 % / −17 % |
| E1 + E3 | 1.01× / 1.07× / 1.18× | 1.01× / 1.06× / 1.13× | −11 % / −33 % / −49 % | −2 % / −9 % / −20 % |
| E1 + E4 | 6.54× / 3.20× / 1.91× | 4.42× / 1.75× / 1.28× | −74 % / −30 % / +7 % | −87 % / −64 % / −37 % |
| E2 + E3 | 1.02× / 1.11× / 1.26× | 1.02× / 1.07× / 1.07× | −11 % / −33 % / −46 % | −2 % / −9 % / −17 % |
| E2 + E4 | 7.24× / 3.56× / 2.13× | 4.68× / 1.77× / 1.21× | −74 % / −29 % / +28 % | −87 % / −64 % / −34 % |
| E3 + E4 | 6.28× / 2.62× / 1.48× | 4.30× / 1.60× / 1.12× | −83 % / −54 % / −7 % | −87 % / −62 % / −32 % |
| E1 + E2 + E3 | 1.01× / 1.13× / 1.33× | 1.01× / 1.09× / 1.17× | −11 % / −35 % / −51 % | −2 % / −11 % / −23 % |
| E1 + E2 + E4 | 6.81× / 3.72× / 2.33× | 4.53× / 1.84× / 1.34× | −74 % / −33 % / +4 % | −87 % / −66 % / −41 % |
| E1 + E3 + E4 | 6.54× / 3.20× / 1.91× | 4.42× / 1.75× / 1.28× | −84 % / −59 % / −32 % | −88 % / −67 % / −44 % |
| E2 + E3 + E4 | 7.24× / 3.56× / 2.13× | 4.68× / 1.77× / 1.21× | −84 % / −59 % / −14 % | −88 % / −67 % / −41 % |
| E1 + E2 + E3 + E4 | 6.81× / 3.72× / 2.33× | 4.53× / 1.84× / 1.34× | −84 % / −61 % / −35 % | −88 % / −70 % / −48 % |

How to reproduce (a few seconds):

    python hardware/scripts/sim_combinations.py --json results/extensions/combinations.json
    python hardware/scripts/sim_combinations.py --batch 8      # 8 requests instead of 16
    # another model, E1 plan and the E2 simple version, with their measured skip shares (JSON of the five newer models)
    python hardware/scripts/sim_combinations.py --model llama3-8b --contexts 8192 --batch 8 --e1-plan "b4 s1x8 r16x6 o3 p3" --e2-rule final --skip-kv4 0.9185 1 --skip-e1 0.9184 1

What the rows assume:

* **E1**: KV3 with 8 planes for the first token and 4 planes for the newest 64 (the hand-set policy).
  Its speed is about that of plain KV3; the gain is accuracy (OPT-6.7B: PPL 11.04 instead of 11.30).
* **E2**: τ = 8, value-row shares measured on OPT-6.7B with 2K tokens. Together with E1 it skips 33.3 % of
  the value rows (`hpc7_e1e3_opt6.7b_prajna.log`); without E1 (KV4) 54.0 %
  (`hpc14_e1_e2_opt6.7b_prajna.log`). Every key plane is read: the hardware has no key-plane early exit.
* **E3**: 24-bit entries and a 32-bit accumulator. It changes energy and area, not the cycle count.
* **E4**: needs overlapped folds (RTL option `WS_OVERLAP`). Head-parallel P·V is not used. The KV cache
  of 16 requests at 8K context takes 19.4 GB with KV4, more than a 16 GB memory holds; 8 requests fit. The standby
  power of the memory a run needs is charged in steps of 8 GB (24 GB here, 80 GB at 32K).
* **E1 and E2 as the RTL builds them** (`hardware/rtl/e12/`, `sim/e12.py`): main and ring Q·Kᵀ passes,
  a tile read-out per E2 test plane, the BQU's second rounds with their waiting cycles,
  and the energy and leakage of the added logic. Core area: E1 adds
  0.011 mm², E2 0.053 mm², both 0.064 mm² (on 0.805 mm², or 0.431 mm² with E3). `--average` gives the
  older model without these costs.

## Full details

Every study with its exact settings, numbers and code locations. Perplexity is
WikiText-2, OPT-1.3B unless noted, BCQ keys with AS-Bit 25 % and BC-UQ values; KV4 =
14.73 and KV3 = 15.27 (OPT-6.7B: 10.92 and 11.30; LLaMA2-7B with keys
quantized after RoPE: 5.63 and 5.87).

| Extension | What it does | Where | Result | Verdict |
|---|---|---|---|---|
| E1 elastic bit-planes (`e1*`) | per-token plane count: attention-sink and recent tokens get extra planes, old tokens fewer | `software/omnilut/elastic.py`; `e1*` options; `software/configs/e1_e7_opt1.3b.yaml`, `hpc14_e1_opt6.7b.yaml`, `e1_llama2-7b.yaml` | sink + 64 recent at 3.16 bits: 14.98 (closes 55 % of the KV3→KV4 gap; 69 % on OPT-6.7B, 11.04; 78 % on LLaMA2-7B, 5.68). Beats every static policy at the same bits: AS-Bit 50 % 15.04, best 3 layers +1 bit 15.08, best 96 heads +1 bit 15.05 (OPT-6.7B: 0.19–0.27 better; LLaMA2-7B: 0.15–0.17) | go |
| E1 + E2 in the simulator | decode KV traffic and energy with E1 and E2 | `hardware/scripts/sim_extensions.py`, `hardware/configs/ext_e1e3_opt6.7b.yaml` | KV3 + E1 + E2 on OPT-6.7B as the RTL builds it (`e12_hw`): total energy 0.97× of KV4 at 2K context, 0.92× at 8K, 0.83× at 32K (assumed energies); 0.97×, 0.93×, 0.87× (main energy table); RTL in `hardware/rtl/e12/`, bit-exact, logic +7.9 % core area (`hardware/syn/results_dc.md`). E2 shares measured on OPT-6.7B | supports E1 and E2 |
| E2 value-row skipping (code: `e3_*`) | bound each score after each key plane; skip tokens that cannot matter | `software/omnilut/early_exit.py`, `software/scripts/e3_exit_stats.py`; `e3_tau`, `e3_mass_cap` | as key-plane saving: only 3–8 % of tokens exit by plane 2 (no-go for key-plane exit). As V-row skipping: 34–54 % of P·V rows skipped with no perplexity loss (KV4 14.71, KV3 15.27); no extra loss on top of E1. OPT-6.7B KV4: 54.0 % skipped, 10.91 vs 10.92; LLaMA2-7B KV4: 57.3 %, 5.63 vs 5.63. Zero-shot average of E1 + E2 on OPT-6.7B 69.24 % (KV4 69.31 %, KV3 68.19 %) | go as V-row skipping |
| E2 simple version (code: `e3_rule: final`) | reads every key plane, then drops a token when its final score is more than τ below the best one; replaces E2's rule | `e3_rule`; `software/configs/hpc18_*_e2.yaml`; `hardware/rtl/e12/e2_final.v`; simulator `e2_rule: final`, `hardware/scripts/sim_e2_rules.py` | Full test set, τ = 8, rows skipped with E2 → simple: OPT-1.3B 54.1 → 64.6 % (KV4) and 37.8 → 64.4 % (KV3 + E1), OPT-6.7B 54.0 → 65.2 % and 33.3 → 65.0 %, LLaMA2-7B 57.3 → 77.3 % and 37.6 → 78.1 %; perplexity within 0.04 of no skipping; mean attention dropped per query 0.1–0.4 → 0.9–1.5 %. Simulator, OPT-6.7B, E1 + E2 vs KV4: decode 1.13 → 1.19× at 8K, 1.33 → 1.52× at 32K. E2 logic 0.053 → 0.002 mm² | design choice, useful for longer context; not novel, not the default |
| E1 auto-tuned policy (code: `S4`) | picks E1's sink / recent-window / ageing settings instead of setting them by hand: a cheap proxy (the attention-weighted error carried to the attention output, from FP calibration windows) scores ~780 grid points, the simulator gives each one's decode KV bytes and energy, the best per bit budget get a held-out NLL on WikiText-2 validation (gate: dNLL vs FP16 ≤ that of KV3 / KV4), and only the picks run on the test split | `software/omnilut/s4.py`, `software/scripts/s4_search.py`, `software/configs/s4_e1_opt1.3b.yaml` | Picks chosen on validation, PPL on test: at the r64 budget (≤ 3.16 bits at 2048 / 3.28 chunk mean) native 4-bit code aged to 3 planes, 4 sink tokens at 5 planes, 16 newest at 6 planes: **14.91 vs hand-set 14.98** at 3.152 bits; at the r256 budget (≤ 3.25 / 3.53) 4-bit aged to 3, sink 8 planes, 16 newest at 6, next 48 at 5: **14.87 vs 14.92** at 3.198 bits. Both also use less simulator decode energy than the hand-set rows. KV3 15.27, KV4 14.73. Cheapest setting with held-out dNLL ≤ KV3: 15.20 at 2.75 bits at 2048 (sim decode KV −8 % vs KV3; its chunk mean is 3.72, so the saving only shows at long contexts). No setting reached KV4's held-out dNLL. Proxy vs held-out dNLL Spearman 0.87 (14 settings). Log `results/extensions/s4_e1_opt1.3b.log`. On LLaMA2-7B (`s4_e1_llama2-7b.yaml`): **5.62 vs hand-set 5.68** at 3.151 bits and **5.61 vs 5.67** at 3.205 bits; the first has a held-out dNLL within KV4's (0.0243 vs 0.0246; KV4 PPL 5.63). KV3 quality: 5.74 at 2.29 bits. Spearman 0.99 (16 settings). Log `hpc13_s4_llama2-7b_prajna.log` | go (−0.05 to −0.07 PPL vs hand-set E1 at equal or fewer bits; the best E1 is the aged 4-bit code, not 3-bit + extension planes) |
| E3 integer LUT entries + integer RAC (code: `E4`) | the LGU converts its scaled activations to EB-bit integers on a per-row grid 2^lsb (lsb from an offline weight/key bound × max|a|), builds the table and folds z with integer adders; every RAC is an integer adder (−e as ~e + carry-in); one int → FP32 conversion per output. Integer sums are order-independent, so WS and OS-V give identical bits | `software/omnilut/lut/fixed.py`; `lgu`/`rac`/`pe`/`lut_array`/`lut_core #(.INT_LUT(1), .EB, .AB, .PREINV)`, `hardware/rtl/fix/`; `hardware/scripts/*e4*`, `software/scripts/e4_accuracy.py` | Accuracy on OPT-1.3B tensors (KV4 BCQ, W4): with the cheap bound exponent, 24-bit entries match the FP16-LUT datapath on QK, P·V and AW (0.56–1.17× its error); 16-bit entries are 2.5× (QK), 12× (AW) and 147× (P·V, as large as the KV4 quantization error) because one exponent per row wastes bits on small probabilities. Perplexity (KV4 BCQ, Q·Kᵀ and P·V on the tables): FP16 tables 14.7247, 24-bit 14.7273, 30 of 32 accumulator bits used at 2K tokens. OPT-6.7B, LLaMA2-7B, W4 weights on the tables and E1 + E2 + E3: within 0.06 % of the FP16 tables, up to 31 of 32 bits (`hpc18_e1e2e3_prajna.log`). Contexts over 2K not measured. Hardware (Design Compiler + PrimeTime, ASAP7), EB 24 / AB 32: RAC 137.5 → 56.5 µm², 32×4 core 0.805 → 0.431 mm² (−46 %), core power 1.90 → 0.74 W (−61 %, glitches included). Sim OPT-6.7B 8K/512 KV4: total energy −29 % (main energy table) / −3.6 % (assumed energies), mostly from prefill; decode −4 % (DRAM-bound); batched decode with M5 (B = 4–64): −23 to −41 % per request (main energy table). EB 16 was only run in the open-source flow (core −53 %, EB 24 there −48 %). Narrow AW entries and the pre-inverted index save ≤ 2.5 % more | go on hardware with EB = 24, AB = 32 (low novelty: a design choice) |
| E4 batched decode (code: `M5`, with `E2`) | serve B requests together; each kernel picks WS / OS / OS-V (M5, after MxGLUT's per-kernel mode switch), so batched decode linears run in the existing WS mode and read each weight once per step; E2 on top for P·V | `hardware/scripts/e2_m5_batch_dataflow.py`, `plot_e2_m5.py`; simulator `workload.batch`, `*_dataflow: auto`, `weight_buffer_kb` | OPT-6.7B / LLaMA2-7B KV4 vs paper at batch 1: the paper's OS-V gains nothing from batching (weights re-read per token). M5 at B=16: decode 6.3× tokens/s, 5.7× less energy/token (1K context); 2.6× / 2.4× at 8K (main energy table; 8.1× and 3.1× with assumed energies). E2 adds 1.03–1.23× throughput on top at B ≥ 4 (energy ±1 %). Both modes are in the RTL; the speedups need overlapped WS folds (`WS_OVERLAP`, about 1 % core area, estimated) | go (as a system feature, not a paper contribution) |
| wider key range (code: `e6_fixed`) | multiply every offline BCQ key alpha by one fixed factor (folds into the stored alphas: no hardware change, no run-time cost) | `e6_fixed` (with `e6_tokens: 0`); `software/configs/e6v_val_opt1.3b.yaml` (factor picked on WikiText-2 **validation**, `eval_data: wikitext2_val`), `e6v_test_opt1.3b.yaml`, `e6v_test_c4_opt1.3b.yaml` | Validation picks: KV3 ×1.15 (15.58 vs 15.79), KV4 ×1.05 (15.20 vs 15.24). Test, WikiText-2 / C4: KV3 **15.06 / 16.88** vs 15.27 / 17.06; KV4 **14.69 / 16.59** vs 14.73 / 16.65. Logs `results/extensions/e6v_*.jsonl` | go as a calibration tweak (−0.21 / −0.18 at KV3, −0.03 / −0.06 at KV4); off by default so main stays paper-faithful |
| head-parallel P·V alone (code: `E2`) | map several heads onto the PE rows for P·V in decode | `hardware/scripts/e2_head_parallel.py`; simulator `per_row_heads` | P·V utilization 3 % → 99 %; decode 1.03–1.15× faster at batch 1 (7B, 4K–32K), energy unchanged (decode is weight-bound at batch 1) | small gain at batch 1 |
| E3, other formats for the LUT entries | 20-bit and 16-bit integers with other rules for the grid, block floating point (one exponent per table), mini-floats, power-of-two entries, several accumulators by magnitude | `software/omnilut/lut/lut_formats.py`, `software/scripts/e3_lut_formats.py`, `e3_lut_stats.py`; `lgu`/`rac`/`pe #(.BFP_S)`; `hardware/scripts/run_synth_formats.py`, `run_synth_pclass.py`, `formats_energy.py`, `run_bfp_rtl_tests.py` | best alternative: 20-bit entries, −2.7 % core area and under 0.5 % energy once its exponent unit is counted. Block floating point: +0.8 % area, +6.6 % power. Full tables in [E3_lut_formats.md](E3_lut_formats.md) | keep 24-bit integers |
| attention inside the DRAM banks (PIM) | Q·Kᵀ and P·V next to the DRAM banks with bit-plane lookup tables | `hardware/sim/pim.py`, `hardware/scripts/pim_study.py`, `hardware/rtl/pim/` | faster than Omni-LUT (1.6–4.4× tokens/s at batch 16), but a 4-bit multiplier unit in the bank gets the same gain with 14× less area. [PIM_study.md](pim/PIM_study.md), [PIM_baselines.md](pim/PIM_baselines.md) | no-go |
| failed: attention-weighted key fit, value clipping (code: `E7`) | weight the BCQ fit by attention mass; clip value ranges; drop the key zero point | `k_fit_weight`, `k_fit_mix`, `v_clip`, `k_drop_zp`; `software/omnilut/quant/vclip.py` | weighted fit hurts (KV4 15.13 vs 14.73); best value clipping KV3 15.28; dropping the zero point is exact | no-go |
| failed: FP16 outlier slots (code: `E9`) | keep the m worst K/V elements per token in FP16 | `software/omnilut/quant/outliers.py`; `e9_*` options | 1 slot KV3 15.12–15.17; 2 slots 15.03 at about 3.8 bits, worse than E1 | no-go |
| failed: mantissa-limited scales (code: `E10`) | all scales that enter the LGU on an m-bit mantissa grid, so its scale multipliers become shift-adds | `k_scale_mant`, `v_scale_mant`, `w_scale_mant`; `lgu #(.ALPHA_MB(m))`, `fp_mul #(.BW(m))`; `hardware/scripts/*e10*` | K/V only, m = 3: free (within 0.02). With the W4 weights also on the grid (needed, the LGU is shared): +0.07. Hardware: scale multiplier −47 %, LGU −7.8 %, core −0.7 % area, ~−0.1 % energy; bit-exact RTL | no-go (cost > saving) |
| failed: prompt-adapted key scales (code: `E6`) | keep each key channel's offline BCQ shape, rescale its alphas per prompt by spread(prompt) / spread(calibration), measured over the first 256 prompt tokens after the sink (one multiplier per channel or per head, loaded once per request) | `software/omnilut/quant/e6_adapt.py`; `e6_*` options (`e6_ref pos` = calibration rows at the same positions, `e6_fixed` = static-scale control); `software/configs/e6*_opt1.3b.yaml` (WikiText-2) and `e6*_c4_opt1.3b.yaml` (C4 validation, 128 chunks, `eval_data: c4`) | OPT-1.3B KV3 BCQ AS25, WikiText-2 / C4: baseline 15.27 / 17.06. Against all calibration rows the first-256-token scales come out 0.71x (OPT's early positions have narrower keys): 24.8 / 24.8. Position-matched reference: std 15.46 / 17.15, std per head 15.46 / 17.20, std over 1024 tokens 15.29 / 17.12, range 15.24 / 16.97 (its scales average 1.33x). Whole-chunk oracle 15.17 / 17.03. Static control, every key alpha × 1.15 with no prompt statistics: **15.06 / 16.88**; × 1.33: 15.18 / 16.87. KV4 baseline 14.73 / 16.65, std 14.88 / 16.74, range 14.81 / 16.59. Logs `results/extensions/e6_opt1.3b.jsonl`, `e6_c4_opt1.3b.jsonl` | no-go for prompt adaptation (no adaptive row beats a fixed scale) |
