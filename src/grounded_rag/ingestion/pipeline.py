"""Ingestion orchestration: SHA-256 dedupe -> parse -> chunk -> embed -> index (Qdrant + SQLite).

Re-ingesting a previously indexed document is a no-op (idempotent). Failures mark the document
``failed`` with the error so the API can surface them.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from grounded_rag.config import Settings
from grounded_rag.ingestion.chunker import chunk_sections
from grounded_rag.ingestion.parser import build_sections, parse_pdf_pages
from grounded_rag.retrieval.embedder import Embedder
from grounded_rag.storage.registry import Registry
from grounded_rag.storage.vector_store import VectorStore


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


class IngestionPipeline:
    def __init__(
        self,
        settings: Settings,
        embedder: Embedder,
        vector_store: VectorStore,
        registry: Registry,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.vs = vector_store
        self.registry = registry

    def ingest_file(self, path: str | Path, doc_name: str | None = None) -> str:
        path = Path(path)
        data = path.read_bytes()
        doc_id = hashlib.sha256(data).hexdigest()
        doc_name = doc_name or path.name

        conn = self.registry.connection()
        try:
            existing = self.registry.get_document(conn, doc_id)
            if existing and existing["status"] == "indexed":
                return doc_id  # already indexed -> idempotent skip

            self.registry.upsert_document(conn, doc_id, doc_name, "processing")

            pages = parse_pdf_pages(str(path))
            sections = build_sections(pages, doc_id, doc_name)
            chunks = chunk_sections(
                sections,
                self.embedder.tokenizer(),
                self.settings.chunk_tokens,
                self.settings.chunk_overlap_tokens,
            )
            vectors = self.embedder.embed_passages([c.embed_text for c in chunks])

            self.vs.ensure_collection()
            self.vs.upsert(chunks, vectors)
            self.registry.insert_chunks(conn, chunks)
            self.registry.upsert_document(conn, doc_id, doc_name, "indexed", n_chunks=len(chunks))
            return doc_id
        except Exception as exc:  # noqa: BLE001 - record any failure in the registry
            self.registry.upsert_document(conn, doc_id, doc_name, "failed", error=str(exc)[:500])
            raise
        finally:
            conn.close()

    def delete_document(self, doc_id: str) -> int:
        conn = self.registry.connection()
        try:
            n = self.registry.delete_document(conn, doc_id)
        finally:
            conn.close()
        self.vs.delete_document(doc_id)
        return n
