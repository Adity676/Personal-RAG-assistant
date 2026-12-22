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
