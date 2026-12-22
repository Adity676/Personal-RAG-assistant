"""Unit tests for the citation verifier and prompt builder."""

from __future__ import annotations

from grounded_rag.generation.citations import split_sentences, verify
from grounded_rag.generation.prompts import build_messages
from grounded_rag.models import Chunk, RetrievedChunk


class OverlapReranker:
    """Fake reranker: score = fraction of query words present in the text."""

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(query.lower().split())
        out: list[float] = []
        for t in texts:
            words = set(t.lower().split())
            out.append(len(q & words) / max(len(q), 1))
        return out


def _sources() -> list[RetrievedChunk]:
    c1 = Chunk(
        chunk_id="d:0:0",
        doc_id="d",
        doc_name="doc.pdf",
        section_path="1 Intro",
        page=3,
        text="The policy decision point makes access decisions for each request.",
        embed_text="policy decision point",
    )
    c2 = Chunk(
        chunk_id="d:1:0",
        doc_id="d",
        doc_name="doc.pdf",
        section_path="2 Tenets",
        page=5,
        text="Zero trust has three tenets: verify explicitly and least privilege.",
        embed_text="zero trust tenets",
    )
    return [RetrievedChunk(chunk=c1, score=2.0), RetrievedChunk(chunk=c2, score=1.0)]


def test_split_sentences() -> None:
    text = "First claim here [1]. Second claim follows [2]. Third one!"
    assert split_sentences(text) == [
        "First claim here [1].",
        "Second claim follows [2].",
        "Third one!",
    ]


def test_supported_sentence() -> None:
    checks = verify(
        "The policy decision point makes access decisions [1].",
        _sources(),
        OverlapReranker(),
        threshold=0.5,
    )
    assert checks[0].status == "supported"
    assert checks[0].cited == [1]


def test_weak_sentence() -> None:
    checks = verify(
        "Quantum bananas orbit the moon silently [1].",
        _sources(),
        OverlapReranker(),
        threshold=0.5,
    )
    assert checks[0].status == "weak"


def test_uncited_sentence_flagged() -> None:
    checks = verify(
        "The policy decision point makes access decisions.",
        _sources(),
        OverlapReranker(),
        threshold=0.5,
    )
    assert checks[0].status == "uncited"
    assert checks[0].cited == []


def test_invalid_citation_flagged() -> None:
    checks = verify(
        "The policy decision point makes access decisions [9].",
        _sources(),
        OverlapReranker(),
        threshold=0.5,
    )
    assert checks[0].status == "invalid_citation"
    assert checks[0].cited == [9]


def test_refusal_sentence_passes() -> None:
    checks = verify(
        "I could not find this in the documents.",
        _sources(),
        OverlapReranker(),
        threshold=0.5,
    )
    assert checks[0].status == "supported"


def test_build_messages_numbers_sources() -> None:
    msgs = build_messages("What is a PDP?", _sources())
    assert msgs[0]["role"] == "system"
    assert "[1] (doc.pdf, page 3, 1 Intro)" in msgs[1]["content"]
    assert "[2] (doc.pdf, page 5, 2 Tenets)" in msgs[1]["content"]
    assert "Question: What is a PDP?" in msgs[1]["content"]
