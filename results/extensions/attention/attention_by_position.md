# Where attention goes: share by token position

E1 stores the first token and the newest tokens with more bit-planes than old tokens.
That only makes sense if those tokens matter more. This report measures it directly on
the full-precision model.

It covers three models: OPT-1.3B in detail, then OPT-6.7B and LLaMA2-7B. The OPT models behave
the same way. On LLaMA2-7B the sink and the newest tokens stand out as well, but attention does not
keep falling with age.

## Terms

* **Query**: the token being processed. It gives every earlier token (and itself) an
  attention weight; the weights of one query sum to 100 %.
* **Age**: how many tokens back a cached token is from the query.
* **First token / sink**: position 0 of the text window. It is counted on its own and
  left out of every age group.
* **Total share**: the attention a whole group gets. **Share per token**: total share
  divided by the number of tokens in the group. The old group has over 1,000 tokens, so
  only the per-token share says how much one token matters.
* **Equal share**: what each token would get if attention were spread evenly
  (0.068 % here).

## How it was measured

* OPT-1.3B, OPT-6.7B and LLaMA2-7B in FP16, no quantization, WikiText-2 test split, the first 20 windows of 2,048
  tokens used by the perplexity runs.
* Queries at positions 1,024 to 2,047, so every age group has tokens for every query.
* Average over all queries, 32 heads, all layers (24 on OPT-1.3B, 32 on the
  other two) and 20 windows.
* Checks: in the first window the block output recomputed from the measured attention
  weights matches the model's own to a relative error of 4e-4 (OPT-1.3B), 5e-4 (OPT-6.7B) and
  1.5e-3 (LLaMA2-7B), which is FP16 rounding.
  `software/tests/test_attention_by_position.py` compares every number with the attention
  weights the model itself reports, on small random OPT and Llama models.

## Result, OPT-1.3B

![Attention by token position, OPT-1.3B](fig_attention_opt-1.3b.png)

| Tokens | Number of tokens (mean) | Total share | Share per token | vs equal share |
|---|---|---|---|---|
| First token | 1 | 16.2 % | 16.2 % | 240× |
| The query itself | 1 | 2.8 % | 2.8 % | 41× |
| 1–16 back | 16 | 17.1 % | 1.07 % | 16× |
| 17–64 back | 48 | 12.2 % | 0.25 % | 3.8× |
| 65–512 back | 448 | 33.3 % | 0.074 % | 1.1× |
| 513 or more back | 1,022 | 18.3 % | 0.018 % | 0.27× |

**What holds**

* Per token, attention falls with age. The order 1–16 > 17–64 > 65–512 > 513+ holds in all
  24 layers, and tokens 1–64 back get more per token than those 513+ back in 759 of 768
  heads. The average token drops below an equal share about 270 tokens back.
* The first token is a strong sink. It gets more than a token 1–16 back in 23 of 24
  layers, and 62–65 % of all attention in the last two layers.
* The tokens E1's smallest hand-set schedule protects (first token + newest 64) are 65 of
  about 1,540 cached tokens, 4 %, and get 48 % of the attention. With the newest 256
  it is 69 %.

**What does not hold, or only partly**

* Layer 0 has no strong sink: the first token gets 0.19 % there, less than a token 1–16
  back.
* Only position 0 is a sink. Positions 1 to 7 get 0.03–0.04 % each, below an equal
  share. The auto-tuned policy for the lowest bit budget treats the first 4 tokens as sinks;
  attention share does not support tokens 2 to 4.
* Old tokens are not ignored as a group: tokens more than 64 back get 52 % of all
  attention together. Each one gets little.
* A few old tokens matter a lot. For each query, the 10 most attended tokens hold 55 % of
  the 513+ group's attention. A policy based on age alone cannot single them out.

## All three models

![Attention by token position, three models](fig_attention_models.png)

Total share, with the share per token in brackets:

| Tokens | OPT-1.3B | OPT-6.7B | LLaMA2-7B |
|---|---|---|---|
| First token | 16.2 % | 18.9 % | 31.5 % |
| The query itself | 2.8 % | 2.5 % | 2.7 % |
| 1–16 back | 17.1 % (1.07 %) | 15.0 % (0.94 %) | 9.2 % (0.58 %) |
| 17–64 back | 12.2 % (0.25 %) | 12.2 % (0.25 %) | 4.8 % (0.10 %) |
| 65–512 back | 33.3 % (0.074 %) | 32.6 % (0.073 %) | 10.8 % (0.024 %) |
| 513 or more back | 18.3 % (0.018 %) | 18.8 % (0.018 %) | 41.0 % (0.040 %) |
| First token + newest 64 | 48.2 % | 48.4 % | 48.1 % |
| First token + newest 256 | 68.9 % | 68.8 % | 54.8 % |
| Share of the 513+ group held by its top 10 tokens | 55 % | 55 % | 85 % |
| Layers where 1–16 > 17–64 > 65–512 > 513+ per token | 24 of 24 | 32 of 32 | 5 of 32 |
| Layers where the first token beats a token 1–16 back | 23 of 24 | 31 of 32 | 30 of 32 |
| Heads where 1–64 back beat 513+ back per token | 759 of 768 | 1,006 of 1,024 | 963 of 1,024 |

* **OPT-6.7B** repeats OPT-1.3B: attention per token falls with age in every layer, and only position 0
  is a sink.
* **LLaMA2-7B** has a stronger sink: 24–48 % in every layer from the third on, against less than 20 % in
  the first half of the OPT models. Positions 2 and 5 also get 1.6 % each, about 24 times an equal share, so
  a few early tokens act as smaller sinks.
* On LLaMA2-7B the newest tokens still get the most per token, in the order 1–16 > 17–64 > 65–512 in all
  32 layers. The order breaks at the end: tokens 513 or more back get more than those 65–512 back in 27 of
  32 layers. Ten tokens per query hold 85 % of that group's attention, so a few old tokens matter and the
  rest matter little. Age alone cannot single those out.
* The first token plus the newest 64 get 48 % of the attention on all three models. E1 with this schedule
  closes 55 %, 69 % and 78 % of the KV3→KV4 perplexity gap, so this share does not explain the
  difference between the models.

Attention share is not the same as sensitivity to quantization error. That E1's
allocation helps is shown by the perplexity results in the top-level README; this
measurement shows why it is plausible.

## Reproduce

```
python software/scripts/attention_by_position.py               # measure and draw (OPT-1.3B)
python software/scripts/attention_by_position.py --plot-only   # redraw from attention_opt-1.3b.json
python software/scripts/attention_by_position.py --model facebook/opt-6.7b
python software/scripts/attention_by_position.py --model meta-llama/Llama-2-7b-hf
python software/scripts/attention_by_position.py --compare results/extensions/attention/attention_{opt-1.3b,opt-6.7b,llama-2-7b-hf}.json
```

`attention_opt-1.3b.json` holds the per-window, per-layer, per-head and per-age values. The files of the
other two models are shortened: four digits, ages up to 1,023, and head counts instead of per-head values.
