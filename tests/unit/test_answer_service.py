"""Unit tests for RAGService: relevance gate, citations, latency fields."""

from __future__ import annotations

from grounded_rag.config import Settings
from grounded_rag.generation.answer import REFUSAL, RAGService
from grounded_rag.models import Chunk, RetrievedChunk


class FakeReranker:
    def score(self, query: str, texts: list[str]) -> list[float]:
        return [1.0 for _ in texts]


class FakeRetriever:
    def __init__(self, results: list[RetrievedChunk]) -> None:
        self._results = results
        self.calls = 0

    def retrieve(self, question: str, mode: str = "hybrid_rerank") -> list[RetrievedChunk]:
        self.calls += 1
        return list(self._results)


def _rc(score: float) -> RetrievedChunk:
    c = Chunk(
        chunk_id="d:0:0",
        doc_id="d",
        doc_name="doc.pdf",
        section_path="1 Intro",
        page=3,
        text="The policy decision point makes access decisions.",
        embed_text="pdp",
    )
    return RetrievedChunk(chunk=c, score=score)


def _service(results: list[RetrievedChunk], min_relevance: float, answer_text: str):
    calls = {"n": 0}

    def fake_complete(messages):  # noqa: ANN001, ANN202 - test double
        calls["n"] += 1
        return answer_text, "fake-model"

    cfg = Settings(min_relevance=min_relevance)
    svc = RAGService(
        retriever=FakeRetriever(results),  # type: ignore[arg-type]
        reranker=FakeReranker(),
        router=None,
        cfg=cfg,
        complete_fn=fake_complete,
    )
    return svc, calls


def test_gate_refuses_without_llm_call() -> None:
    svc, calls = _service([_rc(score=-9.0)], min_relevance=0.0, answer_text="unused [1].")
    result = svc.answer("something entirely unrelated?")
    assert result.refused is True
    assert result.answer == REFUSAL
    assert result.citations == []
    assert calls["n"] == 0  # no LLM call was made


def test_empty_retrieval_refuses() -> None:
    svc, calls = _service([], min_relevance=-100.0, answer_text="unused [1].")
    result = svc.answer("anything?")
    assert result.refused is True
    assert calls["n"] == 0


def test_answer_with_citations_and_checks() -> None:
    svc, calls = _service(
        [_rc(score=2.5)],
        min_relevance=0.0,
        answer_text="The policy decision point makes access decisions [1].",
    )
    result = svc.answer("What is a PDP?")
    assert result.refused is False
    assert calls["n"] == 1
    assert result.citations[0].index == 1
    assert result.citations[0].page == 3
    assert result.checks[0].status == "supported"
    for key in ("retrieve_rerank_ms", "generate_ms", "verify_ms"):
        assert key in result.latency_ms
