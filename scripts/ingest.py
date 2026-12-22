"""CLI ingestion: ``uv run python scripts/ingest.py data/raw/*.pdf`` (or a directory).

Uses the same IngestionPipeline as the API: SHA-256 dedupe makes re-runs no-ops.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from grounded_rag.config import get_settings  # noqa: E402
from grounded_rag.ingestion.pipeline import IngestionPipeline  # noqa: E402
from grounded_rag.retrieval.embedder import Embedder  # noqa: E402
from grounded_rag.storage.registry import Registry  # noqa: E402
from grounded_rag.storage.vector_store import VectorStore  # noqa: E402


def collect(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            out.extend(sorted(path.glob("*.pdf")))
        elif path.exists():
            out.append(path)
        else:
            print(f"skip (not found): {p}", file=sys.stderr)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest PDFs into Qdrant + SQLite (BM25).")
    parser.add_argument("paths", nargs="+", help="PDF files or directories containing PDFs")
    args = parser.parse_args()

    cfg = get_settings()
    embedder = Embedder(cfg.embed_model, cfg.embed_backend, cfg.embed_onnx_dir, cfg.embed_dim)
    vector_store = VectorStore(cfg.qdrant_url, cfg.qdrant_collection, cfg.embed_dim)
    registry = Registry(cfg.sqlite_path)
    pipeline = IngestionPipeline(cfg, embedder, vector_store, registry)

    files = collect(args.paths)
    if not files:
        print("no PDFs to ingest", file=sys.stderr)
        return 1

    for f in files:
        t0 = time.time()
        doc_id = pipeline.ingest_file(f)
        conn = registry.connection()
        row = registry.get_document(conn, doc_id)
        conn.close()
        n = (row or {}).get("n_chunks", "?")
        print(f"indexed {f.name}: doc_id={doc_id[:12]} chunks={n} in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
