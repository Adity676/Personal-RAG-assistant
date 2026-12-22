"""Smoke tests that the configuration loads with sane defaults."""

from __future__ import annotations

from grounded_rag.config import Settings, get_settings


def test_defaults() -> None:
    s = Settings()
    assert s.chunk_tokens == 400
    assert s.chunk_overlap_tokens == 60
    assert s.embed_dim == 768
    assert s.embed_backend == "onnx"
    assert s.rerank_backend == "onnx"
    assert s.final_k == 5
    assert s.use_dense and s.use_sparse and s.use_rerank


def test_cached_settings_singleton() -> None:
    assert get_settings() is get_settings()
