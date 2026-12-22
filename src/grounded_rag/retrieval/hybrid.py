"""Hybrid retrieval orchestration: dense + BM25 -> RRF -> cross-encoder rerank.

The ``mode`` argument selects the ablation configuration so the evaluation
script and the UI toggle exercise exactly the same code path as production:

- ``"dense"``         dense vectors only
- ``"sparse"``        BM25 (SQLite FTS5) only
- ``"hybrid"``        dense + BM25 fused with RRF
- ``"hybrid_rerank"`` hybrid + cross-encoder reranking (production default)
"""

from __future__ import annotations

from typing import Literal

from grounded_rag.config import Settings
from grounded_rag.models import RetrievedChunk
from grounded_rag.retrieval.embedder import Embedder
from grounded_rag.retrieval.fusion import rrf_fuse
from grounded_rag.retrieval.reranker import Reranker
from grounded_rag.storage.registry import Registry
from grounded_rag.storage.vector_store import VectorStore

Mode = Literal["dense", "sparse", "hybrid", "hybrid_rerank"]

_MODE_FLAGS: dict[str, tuple[bool, bool]] = {
    # mode -> (use_sparse, use_rerank); dense is used unless mode == "sparse"
    "dense": (False, False),
    "sparse": (True, False),
    "hybrid": (True, False),
    "hybrid_rerank": (True, True),
}


class HybridRetriever:
    def __init__(
        self,
        embedder: Embedder,
        reranker: Reranker | None,
        vector_store: VectorStore,
        registry: Registry,
        cfg: Settings,
        rerank_text_field: str = "embed_text",
    ) -> None:
        self.embedder = embedder
        self.reranker = reranker
        self.vs = vector_store
        self.registry = registry
        self.cfg = cfg
        # Which chunk field feeds the reranker. The eval's no-header ablation
        # sets this to "text" together with headerless embeddings.
        self.rerank_text_field = rerank_text_field

    # ── ranking ─────────────────────────────────────────────
    def ranked_ids(
        self,
        question: str,
        mode: Mode = "hybrid_rerank",
        *,
        use_sparse: bool | None = None,
        use_rerank: bool | None = None,
    ) -> list[str]:
        """Full ranked chunk-id list for a question under the given mode (best first)."""
        ids, _scores = self._ranked(question, mode, use_sparse=use_sparse, use_rerank=use_rerank)
        return ids

    def _ranked(
        self,
        question: str,
        mode: Mode,
        *,
        use_sparse: bool | None = None,
        use_rerank: bool | None = None,
    ) -> tuple[list[str], dict[str, float]]:
        sparse_flag, rerank_flag = _MODE_FLAGS[mode]
        use_sparse = sparse_flag if use_sparse is None else use_sparse
        use_rerank = rerank_flag if use_rerank is None else use_rerank
        use_dense = mode != "sparse"

        rankings: list[list[str]] = []
        conn = self.registry.connection()
        try:
            if use_dense:
                qvec = self.embedder.embed_query(question)
                rankings.append([cid for cid, _ in self.vs.dense_search(qvec, self.cfg.dense_k)])
            if use_sparse:
                rankings.append(
                    [cid for cid, _ in self.registry.fts_search(conn, question, self.cfg.sparse_k)]
                )
        finally:
            conn.close()

        if not rankings:
            return [], {}
        fused = rrf_fuse(rankings, k=self.cfg.rrf_k) if len(rankings) > 1 else list(rankings[0])
        pool = fused[: self.cfg.rerank_pool]

        if use_rerank and self.reranker is not None and pool:
            conn = self.registry.connection()
            try:
                chunks = self.registry.get_chunks(conn, pool)
            finally:
                conn.close()
            by_id = {c.chunk_id: c for c in chunks}
            ordered_pool = [cid for cid in pool if cid in by_id]
            scores = self.reranker.score(
                question,
                [getattr(by_id[cid], self.rerank_text_field) for cid in ordered_pool],
            )
            score_by_id = dict(zip(ordered_pool, scores, strict=True))
            ranked = sorted(ordered_pool, key=lambda cid: (-score_by_id[cid], cid))
            return ranked, score_by_id

        pseudo = {cid: 1.0 / (i + 1) for i, cid in enumerate(pool)}
        return pool, pseudo

    # ── production entry point ──────────────────────────────
    def retrieve(
        self,
        question: str,
        mode: Mode = "hybrid_rerank",
        *,
        use_sparse: bool | None = None,
        use_rerank: bool | None = None,
        final_k: int | None = None,
    ) -> list[RetrievedChunk]:
        ranked, scores = self._ranked(question, mode, use_sparse=use_sparse, use_rerank=use_rerank)
        top = ranked[: final_k or self.cfg.final_k]
        if not top:
            return []
        conn = self.registry.connection()
        try:
            chunks = self.registry.get_chunks(conn, top)
        finally:
            conn.close()
        by_id = {c.chunk_id: c for c in chunks}
        return [
            RetrievedChunk(chunk=by_id[cid], score=float(scores.get(cid, 0.0)))
            for cid in top
            if cid in by_id
        ]
