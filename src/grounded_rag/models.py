"""Core data models shared across ingestion, retrieval, generation and the API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Section(BaseModel):
    doc_id: str
    doc_name: str
    section_path: str  # "Chapter 2 > Warranty > Exclusions"
    page: int  # first page of the section
    text: str
    # Per-character page marks (char_offset, page) within `text`, used by the chunker to
    # assign the correct page to each window. Excluded from serialization.
    page_marks: list[tuple[int, int]] = Field(default_factory=list, exclude=True)


class Chunk(BaseModel):
    chunk_id: str  # deterministic: f"{doc_id}:{section_idx}:{window_idx}"
    doc_id: str
    doc_name: str
    section_path: str
    page: int
    text: str  # raw text shown to the user and the LLM
    embed_text: str  # contextual header + text, used for embedding and reranking

    def to_payload(self) -> str:
        return self.model_dump_json()

    @classmethod
    def from_payload(cls, payload: str) -> Chunk:
        return cls.model_validate_json(payload)


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float  # reranker score (or rank-based pseudo score when rerank is disabled)


class Citation(BaseModel):
    index: int
    doc_name: str
    page: int
    section_path: str
    snippet: str  # first ~300 chars of the cited chunk
    score: float


class SentenceCheck(BaseModel):
    text: str
    status: str  # "supported" | "weak" | "uncited" | "invalid_citation"
    cited: list[int] = Field(default_factory=list)


class AnswerResult(BaseModel):
    question: str
    answer: str
    refused: bool
    citations: list[Citation]
    checks: list[SentenceCheck]
    latency_ms: dict[str, float]
