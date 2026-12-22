"""End-to-end: tiny fixture PDF -> parse/chunk/index (Qdrant :memory:) -> cited answer.

Uses deterministic fakes for the embedder/reranker so the test is fast and
needs no model downloads (CI-safe), while exercising the real parser,
chunker, SQLite registry, vector store, hybrid retriever and RAGService.
"""

from __future__ import annotations

import hashlib
import re

import pytest


def _fitx_available() -> bool:
    try:
        import fitz  # noqa: F401
    except Exception:
        return False
    return True


pytestmark = pytest.mark.skipif(not _fitx_available(), reason="pymupdf not installed")


class WordTokenizer:
    """Word-level tokenizer with char offsets (same contract as FastTokenizer)."""

    def encode_offsets(self, text: str):
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        for m in re.finditer(r"\S+", text):
            ids.append(abs(hash(m.group())) % 100000)
            offsets.append((m.start(), m.end()))
        return ids, offsets


class FakeEmbedder:
    dim = 32

    def __init__(self) -> None:
        self._tok = WordTokenizer()

    def tokenizer(self):
        return self._tok

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for w in re.findall(r"\w+", text.lower()):
            v[hashlib.sha256(w.encode()).digest()[0] % self.dim] += 1.0
        norm = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / norm for x in v]

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, q: str) -> list[float]:
        return self._vec("Represent this sentence for searching relevant passages: " + q)


class OverlapReranker:
    def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(re.findall(r"\w+", query.lower()))
        out = []
        for t in texts:
            words = set(re.findall(r"\w+", t.lower()))
            out.append(len(q & words) / max(len(q), 1) * 10.0)
        return out


def _make_pdf(path) -> None:  # noqa: ANN001
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Introduction to Widgets", fontsize=20)
    page.insert_text((72, 110), "Widgets are useful tools for doing many jobs.", fontsize=11)
    page2 = doc.new_page()
    page2.insert_text((72, 72), "The Zurvanian Quokka Protocol", fontsize=20)
    page2.insert_text(
        (72, 110),
        "The zurvanian quokka protocol governs how quokka colonies synchronize their burrow schedules.",
        fontsize=11,
    )
    page2.insert_text(
        (72, 140),
        "Under the protocol, each colony appoints a burrow marshal to publish the schedule.",
        fontsize=11,
    )
    doc.save(str(path))


def test_end_to_end(tmp_path) -> None:  # noqa: ANN001
    from grounded_rag.config import Settings
    from grounded_rag.generation.answer import RAGService
    from grounded_rag.ingestion.pipeline import IngestionPipeline
    from grounded_rag.retrieval.hybrid import HybridRetriever
    from grounded_rag.storage.registry import Registry
    from grounded_rag.storage.vector_store import VectorStore

    pdf_path = tmp_path / "widgets.pdf"
    _make_pdf(pdf_path)

    cfg = Settings(
        sqlite_path=str(tmp_path / "app.db"),
        data_dir=str(tmp_path),
        embed_dim=32,
        chunk_tokens=50,
        chunk_overlap_tokens=10,
        min_relevance=-100.0,
    )
    embedder = FakeEmbedder()
    reranker = OverlapReranker()
    vs = VectorStore(":memory:", "chunks-test", 32)
    reg = Registry(str(tmp_path / "app.db"))
    pipe = IngestionPipeline(cfg, embedder, vs, reg)  # type: ignore[arg-type]

    doc_id = pipe.ingest_file(pdf_path)
    conn = reg.connection()
    n_sqlite = reg.chunk_count(conn)
    chunks = reg.get_chunks(conn, reg.all_chunk_ids(conn))
    conn.close()
    assert n_sqlite > 0
    assert vs.count() == n_sqlite  # both stores agree
    needle = [c for c in chunks if "zurvanian" in c.text.lower()]
    assert needle, "needle chunk missing"
    assert all(c.page >= 1 for c in chunks)

    # re-ingest is idempotent
    assert pipe.ingest_file(pdf_path) == doc_id
    conn = reg.connection()
    assert reg.chunk_count(conn) == n_sqlite
    conn.close()

    retriever = HybridRetriever(embedder, reranker, vs, reg, cfg)  # type: ignore[arg-type]
    hits = retriever.retrieve("What governs the zurvanian quokka protocol?", mode="hybrid_rerank")
    assert hits
    assert "zurvanian" in hits[0].chunk.text.lower()

    def fake_complete(messages):  # noqa: ANN001, ANN202
        return "The zurvanian quokka protocol governs burrow schedules [1].", "fake-model"

    svc = RAGService(retriever, reranker, router=None, cfg=cfg, complete_fn=fake_complete)  # type: ignore[arg-type]
    result = svc.answer("What governs the zurvanian quokka protocol?")
    assert result.refused is False
    assert result.citations
    assert result.citations[0].page == 2  # the needle lives on page 2
    assert result.checks and result.checks[0].status == "supported"
