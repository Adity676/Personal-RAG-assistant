"""Reciprocal Rank Fusion (hand-written).

``score(d) = sum over rankers of 1 / (k + rank(d))`` with 1-based ranks.
Dense cosine scores and BM25 scores live on incompatible scales; RRF only uses
ranks, so it needs no normalization or tuning. k=60 is the standard constant
from the original RRF paper.
"""

from __future__ import annotations

from collections import defaultdict


def rrf_scores(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Return the fused RRF score for every id appearing in any ranking."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return dict(scores)


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Fuse ranked id lists into one ranked list (best first). Deterministic on ties."""
    scores = rrf_scores(rankings, k=k)
    # Sort by score desc, then by id asc so ties are stable across runs/platforms.
    return sorted(scores, key=lambda d: (-scores[d], d))
