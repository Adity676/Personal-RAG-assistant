"""API tests with FastAPI TestClient and fake services (no models, no Qdrant)."""

from __future__ import annotations

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from grounded_rag.api.main import create_app
from grounded_rag.config import Settings
from grounded_rag.models import AnswerResult, Chunk, Citation, SentenceCheck
from grounded_rag.storage.registry import Registry


class FakeRAGService:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def _result(self, question: str) -> AnswerResult:
        chunk = Chunk(
            chunk_id="d:0:0",
            doc_id="d",
            doc_name="doc.pdf",
            section_path="1 Intro",
            page=3,
            text="The policy decision point makes access decisions.",
            embed_text="pdp",
        )
        return AnswerResult(
            question=question,
            answer="The policy decision point makes access decisions [1].",
            refused=False,
            citations=[
                Citation(
                    index=1,
                    doc_name="doc.pdf",
                    page=3,
                    section_path="1 Intro",
                    snippet=chunk.text[:300],
                    score=2.0,
                )
            ],
            checks=[
                SentenceCheck(
                    text="The policy decision point makes access decisions [1].",
                    status="supported",
                    cited=[1],
                )
            ],
            latency_ms={"retrieve_rerank_ms": 10.0, "generate_ms": 20.0, "verify_ms": 1.0},
        )

    def answer(self, question: str, mode: str = "hybrid_rerank") -> AnswerResult:
        self.queries.append(question)
        return self._result(question)

    def answer_stream(self, question: str, mode: str = "hybrid_rerank"):
        self.queries.append(question)
        yield {"type": "token", "delta": "The policy decision point "}
        yield {"type": "token", "delta": "makes access decisions [1]."}
        yield {"type": "final", "result": self._result(question).model_dump()}


class FakePipeline:
    def __init__(self, registry=None) -> None:  # noqa: ANN001 - test double
        self.ingested: list[tuple[str, str | None]] = []
        self.deleted: list[str] = []
        self._registry = registry

    def ingest_file(self, path, doc_name=None):  # noqa: ANN001 - test double
        self.ingested.append((str(path), doc_name))
        return "f" * 64

    def delete_document(self, doc_id: str) -> int:
        self.deleted.append(doc_id)
        if self._registry is not None:
            conn = self._registry.connection()
            try:
                self._registry.delete_document(conn, doc_id)
            finally:
                conn.close()
        return 3


@pytest.fixture(scope="module")
def client_and_fakes(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api")
    cfg = Settings(sqlite_path=str(tmp / "app.db"), data_dir=str(tmp))
    registry = Registry(str(tmp / "app.db"))
    rag = FakeRAGService()
    pipeline = FakePipeline(registry)
    app = create_app(cfg, rag_service=rag, pipeline=pipeline, registry=registry, vector_store=None)
    with TestClient(app) as client:
        yield client, rag, pipeline, registry


def test_health(client_and_fakes) -> None:
    client, *_ = client_and_fakes
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) == {"status", "qdrant", "ollama"}
    assert body["status"] in ("ok", "degraded")


def test_query(client_and_fakes) -> None:
    client, rag, *_ = client_and_fakes
    resp = client.post("/query", json={"question": "What is a policy decision point?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is False
    assert "[1]" in body["answer"]
    assert body["citations"][0]["page"] == 3
    assert body["checks"][0]["status"] == "supported"
    assert rag.queries[-1].startswith("What is a PDP") or rag.queries[-1].startswith(
        "What is a policy"
    )


def test_query_validation(client_and_fakes) -> None:
    client, *_ = client_and_fakes
    assert client.post("/query", json={"question": "hi"}).status_code == 422
    assert client.post("/query", json={"question": "x" * 1001}).status_code == 422


def test_query_stream(client_and_fakes) -> None:
    client, *_ = client_and_fakes
    with client.stream("POST", "/query/stream", json={"question": "What is a PDP?"}) as resp:
        assert resp.status_code == 200
        events = []
        for line in resp.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                events.append(json.loads(line.removeprefix("data: ")))
    types = [e["type"] for e in events]
    assert types[0] == "token"
    assert types[-1] == "final"
    final = events[-1]["result"]
    assert final["refused"] is False
    assert final["citations"][0]["page"] == 3


def test_upload_validation_and_happy_path(client_and_fakes) -> None:
    client, _rag, pipeline, _reg = client_and_fakes
    # wrong extension
    resp = client.post("/documents", files={"file": ("notes.txt", b"%PDF-1.4 fake", "text/plain")})
    assert resp.status_code == 400
    # right extension, bad magic bytes
    resp = client.post(
        "/documents", files={"file": ("fake.pdf", b"not a pdf at all", "application/pdf")}
    )
    assert resp.status_code == 400
    # valid minimal PDF payload
    payload = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF"
    resp = client.post("/documents", files={"file": ("ok.pdf", payload, "application/pdf")})
    assert resp.status_code == 202
    body = resp.json()
    assert body["status"] == "processing"
    assert body["doc_id"] == hashlib.sha256(payload).hexdigest()
    # background task ran (TestClient waits for it)
    assert pipeline.ingested and pipeline.ingested[-1][1] == "ok.pdf"


def test_documents_crud(client_and_fakes) -> None:
    client, _rag, pipeline, _reg = client_and_fakes
    payload = b"%PDF-1.4\ncrud test\n%%EOF"
    resp = client.post("/documents", files={"file": ("crud.pdf", payload, "application/pdf")})
    doc_id = resp.json()["doc_id"]

    listed = client.get("/documents").json()
    assert any(d["doc_id"] == doc_id for d in listed)

    got = client.get(f"/documents/{doc_id}")
    assert got.status_code == 200
    assert got.json()["filename"] == "crud.pdf"

    assert client.get("/documents/" + "0" * 64).status_code == 404

    deleted = client.delete(f"/documents/{doc_id}")
    assert deleted.status_code == 200
    assert deleted.json()["deleted_chunks"] == 3
    assert pipeline.deleted[-1] == doc_id
    assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_metrics_endpoint(client_and_fakes) -> None:
    client, *_ = client_and_fakes
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "rag_" in resp.text or "http_request" in resp.text
