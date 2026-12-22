"""REST + SSE routes.

Upload validation: ``.pdf`` extension, 50 MB cap, ``%PDF`` magic bytes.
Document text is treated as untrusted data downstream (see prompts.py).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, BackgroundTasks, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse

from grounded_rag.api.schemas import (
    DeleteResponse,
    DocumentOut,
    HealthOut,
    QueryRequest,
    QueryResponse,
    UploadResponse,
)
from grounded_rag.generation.answer import RAGService
from grounded_rag.observability import get_logger, record_answer_metrics

router = APIRouter()
logger = get_logger(__name__)

UPLOAD_MAX_BYTES = 50 * 1024 * 1024
PDF_MAGIC = b"%PDF"


def _rag(request: Request) -> RAGService:
    return request.app.state.rag_service  # type: ignore[no-any-return]


def _record(result: Any) -> None:
    record_answer_metrics(
        dict(result.get("latency_ms") or {}),
        bool(result.get("refused")),
        [c.get("status", "") for c in (result.get("checks") or [])],
    )


# ── Documents ──────────────────────────────────────────────
@router.post("/documents", response_model=UploadResponse, status_code=202)
async def upload_document(
    request: Request, background: BackgroundTasks, file: UploadFile = File(...)
) -> UploadResponse:
    filename = file.filename or ""
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf uploads are accepted")
    content = await file.read()
    if len(content) > UPLOAD_MAX_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds the 50 MB limit")
    if content[:4] != PDF_MAGIC:
        raise HTTPException(status_code=400, detail="File is not a valid PDF (bad magic bytes)")

    doc_id = hashlib.sha256(content).hexdigest()
    settings = request.app.state.settings
    raw_dir = Path(settings.data_dir) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{doc_id}.pdf"
    if not path.exists():
        path.write_bytes(content)

    registry = request.app.state.registry
    conn = registry.connection()
    try:
        registry.upsert_document(conn, doc_id, filename, "processing")
    finally:
        conn.close()

    pipeline = request.app.state.pipeline
    background.add_task(pipeline.ingest_file, path, filename)
    logger.info("document_upload_accepted", doc_id=doc_id[:12], filename=filename)
    return UploadResponse(doc_id=doc_id, status="processing")


@router.get("/documents", response_model=list[DocumentOut])
def list_documents(request: Request) -> list[DocumentOut]:
    registry = request.app.state.registry
    conn = registry.connection()
    try:
        rows = registry.list_documents(conn)
    finally:
        conn.close()
    return [DocumentOut(**row) for row in rows]


@router.get("/documents/{doc_id}", response_model=DocumentOut)
def get_document(request: Request, doc_id: str) -> DocumentOut:
    registry = request.app.state.registry
    conn = registry.connection()
    try:
        row = registry.get_document(conn, doc_id)
    finally:
        conn.close()
    if row is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return DocumentOut(**row)


@router.delete("/documents/{doc_id}", response_model=DeleteResponse)
def delete_document(request: Request, doc_id: str) -> DeleteResponse:
    registry = request.app.state.registry
    conn = registry.connection()
    try:
        exists = registry.get_document(conn, doc_id) is not None
    finally:
        conn.close()
    if not exists:
        raise HTTPException(status_code=404, detail="Document not found")

    pipeline = request.app.state.pipeline
    n = pipeline.delete_document(doc_id)
    raw_path = Path(request.app.state.settings.data_dir) / "raw" / f"{doc_id}.pdf"
    raw_path.unlink(missing_ok=True)
    return DeleteResponse(doc_id=doc_id, deleted_chunks=int(n))


# ── Query ──────────────────────────────────────────────────
@router.post("/query", response_model=QueryResponse)
def query(request: Request, req: QueryRequest) -> QueryResponse:
    try:
        result = _rag(request).answer(req.question, mode=req.mode)
    except Exception as exc:  # noqa: BLE001 - surface LLM/infra failures as 502
        logger.error("query_failed", error=str(exc)[:300])
        raise HTTPException(status_code=502, detail="Generation failed") from exc
    _record(result.model_dump())
    return QueryResponse(**result.model_dump())


@router.post("/query/stream")
def query_stream(request: Request, req: QueryRequest) -> StreamingResponse:
    def events() -> Iterator[str]:
        for event in _rag(request).answer_stream(req.question, mode=req.mode):
            if event.get("type") == "final":
                _record(event["result"])
            yield f"data: {json.dumps(event)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


# ── Health ─────────────────────────────────────────────────
@router.get("/health", response_model=HealthOut)
def health(request: Request) -> HealthOut:
    settings = request.app.state.settings
    qdrant_ok = False
    vs = getattr(request.app.state, "vector_store", None)
    if vs is not None:
        try:
            vs.count()
            qdrant_ok = True
        except Exception:  # noqa: BLE001 - health must never raise
            qdrant_ok = False

    ollama_ok = False
    try:
        resp = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=2.0)
        ollama_ok = resp.status_code == 200
    except Exception:  # noqa: BLE001 - health must never raise
        ollama_ok = False

    status = "ok" if (qdrant_ok and ollama_ok) else "degraded"
    return HealthOut(status=status, qdrant=qdrant_ok, ollama=ollama_ok)
