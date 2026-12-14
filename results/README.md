# Results

The hardware result figures and the script that draws them.

```
results/
  hpc*_llama2-7b_prajna.log  LLaMA2-7B run logs (perplexities for fig10)
  figures/               PNG + CSV of every figure
  make_figures.py        draws the figures from the logs, the synthesis results and the simulator
  test_vectors/          RTL test vectors (generated, not committed)
```

## Figures

```
python results/make_figures.py                          # hardware figures -> results/figures/
```

`figures/` holds each PNG and the CSV behind it:

| Figure | Content | Paper |
|---|---|---|
| fig3 | Core area breakdown | Table VII |
| fig4 | Energy and TOPS/W vs FPE and FIGLUT | Fig. 11, 12 |
| fig8 | Area efficiency (TOPS/mm²) | Fig. 13 |
| fig9 | End-to-end latency and energy | Fig. 14 |
| fig10 | Perplexity vs TOPS/W | Fig. 15 |
