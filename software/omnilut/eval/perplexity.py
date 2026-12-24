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


def tokenize_corpus(tokenizer, text: str) -> torch.Tensor:
    return tokenizer(text, return_tensors="pt").input_ids  # (1, N)


@torch.no_grad()
def perplexity(model, input_ids: torch.Tensor, seqlen: int = 2048,
               max_chunks: int | None = None, device=None, log_every: int = 0):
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
        logits = model(batch, use_cache=False).logits.float()
        # Predict token t+1 from tokens <= t.
        loss = torch.nn.functional.cross_entropy(
            logits[0, :-1], batch[0, 1:], reduction="mean")
        nlls.append(loss.item())
        if log_every and (i + 1) % log_every == 0:
            print(f"  chunk {i+1}/{n_chunks}  running ppl "
                  f"{math.exp(sum(nlls)/len(nlls)):.3f}  ({time.time()-t0:.0f}s)",
                  flush=True)
    return math.exp(sum(nlls) / len(nlls)), n_chunks
