"""SQLite registry: document status, chunk store, and FTS5 BM25 index.

Connections are created per operation (safe across FastAPI threads). Re-ingestion is
idempotent: inserting a chunk replaces any existing row and refreshes its FTS entry, so the
chunk count never grows on a second pass over the same file.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from grounded_rag.models import Chunk

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  doc_id    TEXT PRIMARY KEY,
  filename  TEXT NOT NULL,
  status    TEXT NOT NULL,
  error     TEXT,
  n_chunks  INTEGER DEFAULT 0,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS chunks (
  chunk_id TEXT PRIMARY KEY,
  payload  TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  chunk_id UNINDEXED, text, tokenize = 'porter unicode61'
);
"""


def fts_query(question: str) -> str:
    """Sanitize free text for FTS5 MATCH: quote each word and OR them together."""
    words = re.findall(r"\w+", question)
    return " OR ".join(f'"{w}"' for w in words) if words else '""'


class Registry:
    def __init__(self, sqlite_path: str) -> None:
        self._path = Path(sqlite_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript(SCHEMA)
        conn.commit()
        return conn

    # ── documents ───────────────────────────────────────────
    def get_document(self, conn: sqlite3.Connection, doc_id: str) -> dict[str, Any] | None:
        row = conn.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        return dict(row) if row else None

    def upsert_document(
        self,
        conn: sqlite3.Connection,
        doc_id: str,
        filename: str,
        status: str,
        n_chunks: int = 0,
        error: str | None = None,
    ) -> None:
        conn.execute(
            "INSERT OR REPLACE INTO documents(doc_id, filename, status, error, n_chunks) "
            "VALUES(?,?,?,?,?)",
            (doc_id, filename, status, error, n_chunks),
        )
        conn.commit()

    def list_documents(self, conn: sqlite3.Connection) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in conn.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
        ]

    # ── chunks ──────────────────────────────────────────────
    def insert_chunks(self, conn: sqlite3.Connection, chunks: list[Chunk]) -> None:
        for c in chunks:
            conn.execute(
                "INSERT OR REPLACE INTO chunks(chunk_id, payload) VALUES(?, ?)",
                (c.chunk_id, c.to_payload()),
            )
            conn.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (c.chunk_id,))
            conn.execute(
                "INSERT INTO chunks_fts(chunk_id, text) VALUES(?, ?)", (c.chunk_id, c.text)
            )
        conn.commit()

    def get_chunk(self, conn: sqlite3.Connection, chunk_id: str) -> Chunk | None:
        row = conn.execute("SELECT payload FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        return Chunk.from_payload(row["payload"]) if row else None

    def get_chunks(self, conn: sqlite3.Connection, chunk_ids: list[str]) -> list[Chunk]:
        if not chunk_ids:
            return []
        placeholders = ",".join("?" * len(chunk_ids))
        rows = conn.execute(
            f"SELECT payload FROM chunks WHERE chunk_id IN ({placeholders})", chunk_ids
        ).fetchall()
        by_id = {c.chunk_id: c for c in (Chunk.from_payload(r["payload"]) for r in rows)}
        return [by_id[cid] for cid in chunk_ids if cid in by_id]

    def all_chunk_ids(self, conn: sqlite3.Connection) -> list[str]:
        return [r["chunk_id"] for r in conn.execute("SELECT chunk_id FROM chunks").fetchall()]

    def chunk_count(self, conn: sqlite3.Connection) -> int:
        return int(conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def fts_search(
        self, conn: sqlite3.Connection, question: str, k: int
    ) -> list[tuple[str, float]]:
        rows = conn.execute(
            "SELECT chunk_id, bm25(chunks_fts) AS score FROM chunks_fts "
            "WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?",
            (fts_query(question), k),
        ).fetchall()
        # FTS5 bm25() is lower-is-better; negate so higher == more relevant.
        return [(r["chunk_id"], -float(r["score"])) for r in rows]

    def delete_document(self, conn: sqlite3.Connection, doc_id: str) -> int:
        ids = [
            r["chunk_id"]
            for r in conn.execute(
                "SELECT chunk_id FROM chunks WHERE chunk_id LIKE ?", (doc_id + ":%",)
            ).fetchall()
        ]
        for cid in ids:
            conn.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (cid,))
            conn.execute("DELETE FROM chunks WHERE chunk_id=?", (cid,))
        conn.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))
        conn.commit()
        return len(ids)
