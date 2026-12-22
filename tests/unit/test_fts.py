"""Unit tests for the FTS5 sanitizer and the SQLite registry."""

from __future__ import annotations

import tempfile
from pathlib import Path

from grounded_rag.models import Chunk
from grounded_rag.storage.registry import Registry, fts_query


def test_fts_query_sanitizer() -> None:
    assert fts_query("") == '""'
    assert fts_query("What is zero trust?") == '"What" OR "is" OR "zero" OR "trust"'
    assert fts_query('policy "enforcement" point!') == '"policy" OR "enforcement" OR "point"'


def _make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="doc1",
        doc_name="doc.pdf",
        section_path="S",
        page=1,
        text=text,
        embed_text=text,
    )


def test_insert_and_search() -> None:
    with tempfile.TemporaryDirectory() as d:
        reg = Registry(str(Path(d) / "app.db"))
        conn = reg.connection()
        try:
            reg.upsert_document(conn, "doc1", "doc.pdf", "indexed", n_chunks=1)
            reg.insert_chunks(
                conn, [_make_chunk("doc1:0:0", "A policy enforcement point mediates access.")]
            )
            hits = reg.fts_search(conn, "enforcement", k=5)
            assert hits and hits[0][0] == "doc1:0:0"
        finally:
            conn.close()


def test_reingest_is_idempotent() -> None:
    with tempfile.TemporaryDirectory() as d:
        reg = Registry(str(Path(d) / "app.db"))
        conn = reg.connection()
        try:
            reg.upsert_document(conn, "doc1", "doc.pdf", "indexed", n_chunks=1)
            reg.insert_chunks(conn, [_make_chunk("doc1:0:0", "first chunk text here")])
            before = reg.chunk_count(conn)
            # second insert of the same chunk_id replaces, not duplicates
            reg.insert_chunks(conn, [_make_chunk("doc1:0:0", "first chunk text here")])
            after = reg.chunk_count(conn)
            assert after == before == 1
        finally:
            conn.close()
