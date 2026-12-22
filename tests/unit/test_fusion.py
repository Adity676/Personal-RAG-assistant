"""Unit tests for hand-written Reciprocal Rank Fusion."""

from __future__ import annotations

from grounded_rag.retrieval.fusion import rrf_fuse, rrf_scores


def test_doc_first_in_both_lists_wins() -> None:
    fused = rrf_fuse([["a", "b", "c"], ["a", "d", "e"]], k=60)
    assert fused[0] == "a"
    scores = rrf_scores([["a", "b"], ["a", "c"]], k=60)
    # a: 1/61 + 1/61; b and c: 1/62 each
    assert scores["a"] == 2.0 / 61.0
    assert scores["b"] == scores["c"] == 1.0 / 62.0


def test_doc_first_in_one_list_loses_to_consistent_doc() -> None:
    # "x" is #1 in one list only; "y" is #2 in both -> y should outrank x.
    fused = rrf_fuse([["x", "y"], ["z", "y"]], k=60)
    assert fused.index("y") < fused.index("x")


def test_deterministic_and_complete() -> None:
    a = rrf_fuse([["d1", "d2"], ["d3", "d2"]])
    b = rrf_fuse([["d1", "d2"], ["d3", "d2"]])
    assert a == b
    assert set(a) == {"d1", "d2", "d3"}


def test_empty_rankings() -> None:
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []
    assert rrf_scores([]) == {}


def test_single_ranking_preserves_order() -> None:
    assert rrf_fuse([["m", "n", "o"]]) == ["m", "n", "o"]
