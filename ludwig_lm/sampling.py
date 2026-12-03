"""How the trunk's samples choose each token (P38, P39), and how much a continuation repeats itself."""
from __future__ import annotations

import torch


def sample_candidates(logits: torch.Tensor, top_k: int, top_p: float, min_p: float):
    """The tokens llama.cpp's default chain leaves, from FP32 logits [V]: top-k, then top-p, then min-p (P39).

    Returns (their logits, their ids), the most likely first. Equal logits keep the order of their ids, as
    ``argmax`` does, so top-k 1 leaves exactly the greedy token. The most likely token always stays."""
    order = torch.sort(logits, descending=True, stable=True)
    k = min(top_k, logits.numel()) if top_k > 0 else logits.numel()
    vals, idx = order.values[:k], order.indices[:k]
    p = torch.softmax(vals, -1)
    keep = (p.cumsum(-1) - p) < top_p          # up to the token that crosses top_p, that one included
    keep &= p >= min_p * p[0]                  # and at least min_p of the most likely token's probability
    keep[0] = True
    return vals[keep], idx[keep]


def rep4(ids) -> float:
    """The share of a continuation's 4-grams that repeat an earlier one: 0 when none does."""
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    return round(1 - len(set(grams)) / len(grams), 3) if grams else 0.0
