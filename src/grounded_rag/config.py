"""Typed application configuration, loaded from environment / .env.

The defaults are chosen to run on CPU-only hardware (ONNX int8 embedder + reranker and a
small local LLM). Swapping to the spec's larger models is a pure environment change.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ── Storage ───────────────────────────────────────────────
    data_dir: str = "data"
    sqlite_path: str = "data/app.db"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "chunks"

    # ── Embedding ─────────────────────────────────────────────
    embed_model: str = "Xenova/bge-base-en-v1.5"
    embed_dim: int = 768
    embed_backend: str = "onnx"  # "onnx" | "torch"
    embed_onnx_dir: str | None = None  # local dir with tokenizer.json + **/*.onnx

    # ── Reranking ─────────────────────────────────────────────
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_backend: str = "onnx"
    rerank_onnx_dir: str | None = None

    # ── LLM routing (LiteLLM) ────────────────────────────────
    primary_llm: str = "ollama/qwen2.5:0.5b"
    ollama_base_url: str = "http://localhost:11434"
    fallback_llm: str | None = None
    llm_timeout_s: int = 60
    llm_temperature: float = 0.1
    llm_context: int = 8192
    llm_max_tokens: int = 512

    # ── Chunking ──────────────────────────────────────────────
    chunk_tokens: int = 400
    chunk_overlap_tokens: int = 60

    # ── Retrieval ─────────────────────────────────────────────
    dense_k: int = 30
    sparse_k: int = 30
    rrf_k: int = 60
    rerank_pool: int = 30
    final_k: int = 5
    min_relevance: float = 0.0
    use_dense: bool = True
    use_sparse: bool = True
    use_rerank: bool = True

    # ── Verification ──────────────────────────────────────────
    citation_support_threshold: float = 0.0

    # ── Server / UI ───────────────────────────────────────────
    host: str = "0.0.0.0"
    port: int = 8000
    api_url: str = "http://localhost:8000"
    hf_cache: str = ""

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)

    @property
    def sqlite_path_obj(self) -> Path:
        return Path(self.sqlite_path)


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings: Settings = get_settings()
