"""FastAPI application factory.

Models are loaded once in the lifespan handler and stored on ``app.state`` —
loading per request would make latency unusable. Tests inject fakes via
``create_app(rag_service=..., pipeline=..., ...)`` to skip model loading.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from grounded_rag.api.routes import router
from grounded_rag.config import Settings, get_settings
from grounded_rag.observability import configure_logging, get_logger

logger = get_logger(__name__)


def build_services(cfg: Settings) -> dict[str, Any]:
    """Load all models and stores (the expensive, once-at-startup path)."""
    from grounded_rag.generation.answer import RAGService
    from grounded_rag.generation.llm import make_router
    from grounded_rag.ingestion.pipeline import IngestionPipeline
    from grounded_rag.retrieval.embedder import Embedder
    from grounded_rag.retrieval.hybrid import HybridRetriever
    from grounded_rag.retrieval.reranker import Reranker
    from grounded_rag.storage.registry import Registry
    from grounded_rag.storage.vector_store import VectorStore

    embedder = Embedder(cfg.embed_model, cfg.embed_backend, cfg.embed_onnx_dir, cfg.embed_dim)
    reranker = Reranker(cfg.rerank_model, cfg.rerank_backend, cfg.rerank_onnx_dir)
    vector_store = VectorStore(cfg.qdrant_url, cfg.qdrant_collection, cfg.embed_dim)
    vector_store.ensure_collection()
    registry = Registry(cfg.sqlite_path)
    registry.connection().close()  # ensure schema exists
    retriever = HybridRetriever(embedder, reranker, vector_store, registry, cfg)
    rag_service = RAGService(retriever, reranker, make_router(cfg), cfg)
    pipeline = IngestionPipeline(cfg, embedder, vector_store, registry)
    logger.info("services_ready", embed_model=cfg.embed_model, rerank_model=cfg.rerank_model)
    return {
        "embedder": embedder,
        "reranker": reranker,
        "vector_store": vector_store,
        "registry": registry,
        "retriever": retriever,
        "rag_service": rag_service,
        "pipeline": pipeline,
    }


def create_app(
    cfg: Settings | None = None,
    rag_service: Any = None,
    pipeline: Any = None,
    registry: Any = None,
    vector_store: Any = None,
) -> FastAPI:
    cfg = cfg or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(logging.INFO)
        app.state.settings = cfg
        if rag_service is not None:
            app.state.rag_service = rag_service
            app.state.pipeline = pipeline
            app.state.registry = registry
            app.state.vector_store = vector_store
        else:
            services = build_services(cfg)
            for key, value in services.items():
                setattr(app.state, key, value)
        yield

    app = FastAPI(title="Grounded RAG", version="2.0.0", lifespan=lifespan)
    app.state.settings = cfg  # available even before lifespan (e.g. in tests)
    Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)
    app.include_router(router)
    return app


app = create_app()
