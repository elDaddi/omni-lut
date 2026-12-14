# Results

Raw logs of the large-model runs, the result figures, and the script that draws them.

```
results/
  *_prajna.log           raw output of the OPT-6.7B and LLaMA2-7B runs (one L40S GPU)
  fig4_asbit_opt.jsonl   data for fig7 (AS-Bit sweep)
  figures/               PNG + CSV of every figure
  make_figures.py        draws the figures from the logs (hardware figures: `main` branch)
```

New perplexity and zero-shot runs append JSON lines to `results/*.jsonl` (not committed).

## Figures

```
python results/make_figures.py                          # all figures -> results/figures/
python results/make_figures.py --zeroshot-log job.out   # add zero-shot rows from a log
python software/scripts/fig_qkv.py                               # fig6: Q/K/V magnitudes (loads OPT-1.3B)
python software/scripts/ppl.py --config software/configs/fig4_asbit_opt.yaml   # data for fig7 (AS-Bit sweep)
```

`figures/` holds each PNG and the CSV behind it:

| Figure | Content | Paper |
|---|---|---|
| fig1 | OPT-1.3B perplexity | Tables II, III |
| fig2 | OPT-6.7B zero-shot | Tables II, III |
| fig5 | LLaMA2-7B perplexity and zero-shot | Tables II, III |
| fig6 | Q/K/V magnitudes per channel and token | Fig. 3 |
| fig7 | AS-Bit sensitivity | Fig. 4 |
