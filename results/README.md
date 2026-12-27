# Results

Raw logs of the large-model runs, the result figures, and the script that draws them.

```
results/
  *.log                  raw output of the large-model runs (see Logs)
  fig4_asbit_opt.jsonl   data for fig7 (AS-Bit sweep)
  figures/               PNG + CSV of every figure, and the architecture drawing of the top-level README
  latency/               latency validation: simulator cycles against the RTL
  extensions/            extension result rows, figures/ and make_ext_figures.py (extensions branch; see extensions/README.md)
  make_figures.py        draws the figures from the logs, the synthesis results and the simulator
  test_vectors/          RTL test vectors (generated, not committed)
```

New perplexity and zero-shot runs append JSON lines to `results/*.jsonl` (not committed).

## Logs

The result tables are in [software/README.md](../software/README.md#results).

| Log | Rows it backs | Machine |
|---|---|---|
| `w4_comp_opt1.3b.log` | OPT-1.3B perplexity, rows with 4-bit weights | laptop GPU |
| `a6_zeroshot_opt6.7b_prajna.log` | OPT-6.7B zero-shot, FP16 row | L40S |
| `hpc5_opt6.7b_prajna.log` | OPT-6.7B zero-shot, KV-only rows | L40S |
| `w4_comp_opt6.7b_prajna.log` | OPT-6.7B zero-shot, rows with 4-bit weights | L40S |
| `hpc2_llama2-7b_prajna.log` | LLaMA2-7B, FP16 row | L40S |
| `hpc3_llama2-7b_prajna.log` | LLaMA2-7B, weight-quantizer and before/after-RoPE ablations | L40S |
| `hpc4_llama2-7b_prajna.log` | LLaMA2-7B, weight-fit ablation (scales per output row) | L40S |
| `hpc5_llama2-7b_prajna.log` | LLaMA2-7B, KV-only rows and key/value ablations | L40S |
| `w4_tuned_llama2-7b_prajna.log` | LLaMA2-7B, rows with 4-bit weights | A40 |
| `w4_fit_search_llama2-7b_prajna.log` | LLaMA2-7B, choice of the weight fit on validation text | A40 |
| `w4_comp_llama2-7b_prajna.log` | LLaMA2-7B, compensated weight fit without refits and scale tuning | L40S |

## Figures

```
python results/make_figures.py                          # all figures -> results/figures/
python results/make_figures.py --zeroshot-log job.out   # add zero-shot rows from a log
python software/scripts/fig_qkv.py                      # fig6: Q/K/V magnitudes (loads OPT-1.3B)
python software/scripts/ppl.py --config software/configs/fig4_asbit_opt.yaml   # data for fig7 (AS-Bit sweep)
```

`figures/` holds each PNG and the CSV behind it:

| Figure | Content | Paper |
|---|---|---|
| fig1 | OPT-1.3B perplexity | Tables II, III |
| fig2 | OPT-6.7B zero-shot | Tables II, III |
| fig3 | Core area breakdown | Table VII |
| fig4 | Energy and TOPS/W vs FPE and FIGLUT | Fig. 11, 12 |
| fig5 | LLaMA2-7B perplexity and zero-shot | Tables II, III |
| fig6 | Q/K/V magnitudes per channel and token | Fig. 3 |
| fig7 | AS-Bit sensitivity | Fig. 4 |
| fig8 | Area efficiency (TOPS/mm²) | Fig. 13 |
| fig9 | End-to-end latency and energy | Fig. 14 |
| fig10 | Perplexity vs TOPS/W | Fig. 15 |
