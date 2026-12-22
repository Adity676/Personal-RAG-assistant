"""Structured logging and small timing helpers.

Privacy: query logs record a hash of the question, never the raw text.
"""

from __future__ import annotations

import hashlib
import logging
import time

import structlog


def configure_logging(level: int = logging.INFO) -> None:
    """Configure structlog to emit JSON lines."""
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name)


def time_ms() -> float:
    return time.perf_counter() * 1000.0


def question_hash(question: str) -> str:
    """Stable, non-reversible identifier for a question (privacy in logs)."""
    return hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]


class Timer:
    """Minimal stopwatch for per-stage latency reporting."""

    def __init__(self) -> None:
        self._start = time.perf_counter()

    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._start) * 1000.0


# ── Prometheus metrics ───────────────────────────────────────
# Defined at import time; the FastAPI app exposes them via
# prometheus-fastapi-instrumentator's /metrics endpoint plus these customs.
from prometheus_client import Counter, Histogram  # noqa: E402

rag_retrieve_seconds = Histogram(
    "rag_retrieve_seconds",
    "Retrieval + reranking latency",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)
rag_generate_seconds = Histogram(
    "rag_generate_seconds",
    "LLM generation latency",
    buckets=(0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
)
rag_verify_seconds = Histogram(
    "rag_verify_seconds",
    "Citation verification latency",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)
rag_refusals_total = Counter("rag_refusals_total", "Queries refused by the relevance gate or LLM")
rag_queries_total = Counter("rag_queries_total", "Queries answered (not refused)")
rag_citation_status_total = Counter(
    "rag_citation_status_total", "Sentence checks by status", ["status"]
)


def record_answer_metrics(
    latency_ms: dict[str, float], refused: bool, check_statuses: list[str]
) -> None:
    """Record per-stage histograms/counters for one answered query."""
    if "retrieve_rerank_ms" in latency_ms:
        rag_retrieve_seconds.observe(latency_ms["retrieve_rerank_ms"] / 1000.0)
    if "generate_ms" in latency_ms:
        rag_generate_seconds.observe(latency_ms["generate_ms"] / 1000.0)
    if "verify_ms" in latency_ms:
        rag_verify_seconds.observe(latency_ms["verify_ms"] / 1000.0)
    if refused:
        rag_refusals_total.inc()
    else:
        rag_queries_total.inc()
    for status in check_statuses:
        rag_citation_status_total.labels(status=status).inc()
