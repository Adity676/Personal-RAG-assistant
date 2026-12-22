"""Retrieval metrics (hand-written): Recall@k (hit rate), MRR, nDCG@k."""
from __future__ import annotations

import math


def recall_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    """1.0 if any gold chunk appears in the top-k, else 0.0."""
    return float(any(c in gold for c in ranked[:k]))


def mrr(ranked: list[str], gold: set[str]) -> float:
    """Reciprocal rank of the first gold chunk (0.0 if absent)."""
    for i, c in enumerate(ranked, start=1):
        if c in gold:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    """Binary-relevance nDCG@k against the ideal ranking."""
    dcg = sum(
        1.0 / math.log2(i + 1) for i, c in enumerate(ranked[:k], start=1) if c in gold
    )
    ideal_hits = min(len(gold), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def percentile(values: list[float], pct: float) -> float:
    """Simple nearest-rank percentile (no numpy dependency in eval)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]
