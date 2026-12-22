"""Unit tests for hand-written eval metrics (hand-computed expectations)."""

from __future__ import annotations

import pytest

from eval.metrics import mrr, ndcg_at_k, percentile, recall_at_k


def test_recall_at_k() -> None:
    ranked = ["a", "b", "c", "d"]
    assert recall_at_k(ranked, {"c"}, 2) == 0.0
    assert recall_at_k(ranked, {"c"}, 3) == 1.0
    assert recall_at_k(ranked, {"x"}, 10) == 0.0
    assert recall_at_k(ranked, set(), 10) == 0.0


def test_mrr() -> None:
    assert mrr(["a", "b", "c"], {"c"}) == pytest.approx(1.0 / 3.0)
    assert mrr(["a", "b", "c"], {"a", "c"}) == 1.0
    assert mrr(["a", "b"], {"z"}) == 0.0


def test_ndcg() -> None:
    # gold at rank 3: DCG = 1/log2(4) = 0.5; ideal (1 hit at rank 1) = 1/log2(2) = 1 -> 0.5
    assert ndcg_at_k(["a", "b", "c", "d"], {"c"}, 10) == pytest.approx(0.5)
    # perfect ranking
    assert ndcg_at_k(["a", "b"], {"a", "b"}, 10) == pytest.approx(1.0)
    # both golds at ranks 2 and 4: DCG=1/log2(3)+1/log2(5); IDCG=1+1/log2(3)
    import math

    expected = (1.0 / math.log2(3) + 1.0 / math.log2(5)) / (1.0 + 1.0 / math.log2(3))
    assert ndcg_at_k(["a", "b", "c", "d"], {"b", "d"}, 10) == pytest.approx(expected)
    assert ndcg_at_k(["a"], set(), 10) == 0.0


def test_percentile() -> None:
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert percentile(vals, 0) == 1.0
    assert percentile(vals, 100) == 5.0
    assert percentile(vals, 50) == 3.0
    assert percentile([], 50) == 0.0
