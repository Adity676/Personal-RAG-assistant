"""Pydantic request/response schemas for the API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from grounded_rag.models import Citation, SentenceCheck

RetrievalMode = Literal["dense", "sparse", "hybrid", "hybrid_rerank"]


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    mode: RetrievalMode = "hybrid_rerank"


class QueryResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    citations: list[Citation]
    checks: list[SentenceCheck]
    latency_ms: dict[str, float]


class UploadResponse(BaseModel):
    doc_id: str
    status: str


class DocumentOut(BaseModel):
    doc_id: str
    filename: str
    status: str
    error: str | None = None
    n_chunks: int = 0


class DeleteResponse(BaseModel):
    doc_id: str
    deleted_chunks: int


class HealthOut(BaseModel):
    status: str  # "ok" | "degraded"
    qdrant: bool
    ollama: bool
