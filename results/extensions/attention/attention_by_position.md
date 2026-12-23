# Where attention goes: share by token position

E1 stores the first token and the newest tokens with more bit-planes than old tokens.
That only makes sense if those tokens matter more. This report measures it directly on
the full-precision model.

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

* OPT-1.3B in FP16, no quantization, WikiText-2 test split, the first 20 windows of 2,048
  tokens used by the perplexity runs.
* Queries at positions 1,024 to 2,047, so every age group has tokens for every query.
* Average over all queries, 32 heads, 24 layers and 20 windows.
* Checks: in the first window the block output recomputed from the measured attention
  weights matches the model's own to a relative error of 4e-4 (FP16 rounding).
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

Attention share is not the same as sensitivity to quantization error. That E1's
allocation helps is shown by the perplexity results in the top-level README; this
measurement shows why it is plausible.

## Reproduce

```
python software/scripts/attention_by_position.py               # measure and draw (OPT-1.3B)
python software/scripts/attention_by_position.py --plot-only   # redraw from attention_opt-1.3b.json
```

`attention_opt-1.3b.json` holds the per-window, per-layer, per-head and per-age values.
