"""WikiText-2 perplexity, the standard GPTQ/KIVI-style protocol.

Test split joined with "\n\n", tokenized once, cut into non-overlapping
seqlen-token chunks (the last partial chunk is dropped). PPL is
exp(mean over chunks of the mean token NLL); every chunk has the same length,
so this equals exp of the token-averaged NLL.
"""
from __future__ import annotations

import math
import time

import torch


def load_wikitext2_test(data_file: str | None = None, split: str = "test") -> str:
    """Text of the test split, on which every reported perplexity is measured.
    split "validation" is for choosing between settings before that."""
    if split not in ("test", "validation"):
        raise ValueError(f"unknown evaluation split {split!r}")
    if data_file:
        with open(data_file, encoding="utf-8") as f:
            return f.read()
    from datasets import load_dataset
    # Namespaced id: newer huggingface_hub rejects the bare "wikitext".
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return "\n\n".join(ds["text"])


def load_c4_validation_ids(tokenizer, n_tokens: int) -> torch.Tensor:
    """C4 validation as in the GPTQ protocol: the first 1100 documents of
    shard 0, joined with spaces, tokenized, cut to n_tokens (1, n_tokens).
    Used to evaluate off the WikiText-2 calibration domain (E6)."""
    from datasets import load_dataset
    ds = load_dataset("allenai/c4", data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
                      split="validation")
    ids = tokenizer(" ".join(ds[:1100]["text"]), return_tensors="pt").input_ids
    return ids[:, :n_tokens]


def tokenize_corpus(tokenizer, text: str) -> torch.Tensor:
    return tokenizer(text, return_tensors="pt").input_ids  # (1, N)


LOGIT_BLOCK = 2048


@torch.no_grad()
def chunk_nll(model, batch: torch.Tensor, start: int = 0) -> float:
    """Mean NLL of token t+1 given the tokens <= t, for one chunk (1, T), over the
    queries t >= start (start > 0: the first tokens are a prompt, not scored). Chunks
    longer than LOGIT_BLOCK go through the output layer in parts: the logits of
    32K tokens x 150K words do not fit next to the model on one GPU."""
    T = batch.shape[1]
    ce = torch.nn.functional.cross_entropy
    if T <= LOGIT_BLOCK:
        logits = model(batch, use_cache=False).logits.float()
        return ce(logits[0, start:-1], batch[0, start + 1:], reduction="mean").item()
    h = model.base_model(batch, use_cache=False).last_hidden_state[0]
    head = model.get_output_embeddings()
    tot = 0.0
    for a in range(start, T - 1, LOGIT_BLOCK):
        b = min(T - 1, a + LOGIT_BLOCK)
        tot += ce(head(h[a:b]).float(), batch[0, a + 1:b + 1], reduction="sum").item()
    return tot / (T - 1 - start)


@torch.no_grad()
def perplexity(model, input_ids: torch.Tensor, seqlen: int = 2048,
               max_chunks: int | None = None, device=None, log_every: int = 0,
               prompt: int = 0):
    """prompt > 0: the first prompt tokens of every chunk are read but not scored."""
    device = device or next(model.parameters()).device
    n_chunks = input_ids.shape[1] // seqlen
    if max_chunks is not None:
        n_chunks = min(n_chunks, max_chunks)
    if n_chunks == 0:
        raise ValueError("corpus shorter than one chunk")
    nlls = []
    t0 = time.time()
    for i in range(n_chunks):
        batch = input_ids[:, i * seqlen:(i + 1) * seqlen].to(device)
        nlls.append(chunk_nll(model, batch, prompt))
        if log_every and (i + 1) % log_every == 0:
            print(f"  chunk {i+1}/{n_chunks}  running ppl "
                  f"{math.exp(sum(nlls)/len(nlls)):.3f}  ({time.time()-t0:.0f}s)",
                  flush=True)
    return math.exp(sum(nlls) / len(nlls)), n_chunks
