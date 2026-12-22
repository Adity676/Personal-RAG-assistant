"""RAG orchestration: retrieve -> relevance gate -> generate -> verify citations.

The relevance gate refuses out-of-scope questions *before* any LLM call when
the best rerank score is below ``min_relevance`` — cheaper and safer than
asking the LLM to refuse. Thresholds are calibrated on the eval set
(see ``eval/``); the reranker score is a raw logit.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from grounded_rag.config import Settings
from grounded_rag.generation.citations import verify
from grounded_rag.generation.llm import complete_detailed
from grounded_rag.generation.prompts import build_messages
from grounded_rag.models import AnswerResult, Citation
from grounded_rag.observability import get_logger, question_hash
from grounded_rag.retrieval.hybrid import HybridRetriever, Mode

REFUSAL = "I could not find this in the documents."
logger = get_logger(__name__)


class RAGService:
    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: Any,
        router: Any,
        cfg: Settings,
        complete_fn: Callable[[list[dict[str, str]]], tuple[str, str]] | None = None,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.router = router
        self.cfg = cfg
        # Injectable for tests (fake LLM); defaults to the LiteLLM router.
        self._complete_fn = complete_fn

    def _generate(self, messages: list[dict[str, str]]) -> tuple[str, str]:
        if self._complete_fn is not None:
            return self._complete_fn(messages)
        return complete_detailed(self.router, messages, temperature=self.cfg.llm_temperature)

    def answer(self, question: str, mode: Mode = "hybrid_rerank") -> AnswerResult:
        t: dict[str, float] = {}
        t0 = time.perf_counter()
        ctx = self.retriever.retrieve(question, mode=mode)
        t["retrieve_rerank_ms"] = (time.perf_counter() - t0) * 1000
        top_score = ctx[0].score if ctx else float("-inf")

        if not ctx or top_score < self.cfg.min_relevance:  # relevance gate
            logger.info(
                "rag_refused",
                question_hash=question_hash(question),
                top_score=None if not ctx else top_score,
                mode=mode,
            )
            return AnswerResult(
                question=question,
                answer=REFUSAL,
                refused=True,
                citations=[],
                checks=[],
                latency_ms=t,
            )

        t1 = time.perf_counter()
        raw, provider = self._generate(build_messages(question, ctx))
        t["generate_ms"] = (time.perf_counter() - t1) * 1000

        t2 = time.perf_counter()
        checks = verify(raw, ctx, self.reranker, self.cfg.citation_support_threshold)
        t["verify_ms"] = (time.perf_counter() - t2) * 1000

        if raw.strip().startswith("I could not find"):
            # The LLM itself refused (gate passed but sources lack the answer):
            # surface the same semantics as a gate refusal.
            logger.info(
                "rag_refused_by_llm",
                question_hash=question_hash(question),
                top_score=top_score,
                provider=provider,
                mode=mode,
                latency_ms=t,
            )
            return AnswerResult(
                question=question,
                answer=REFUSAL,
                refused=True,
                citations=[],
                checks=checks,
                latency_ms=t,
            )

        citations = [
            Citation(
                index=i,
                doc_name=rc.chunk.doc_name,
                page=rc.chunk.page,
                section_path=rc.chunk.section_path,
                snippet=rc.chunk.text[:300],
                score=rc.score,
            )
            for i, rc in enumerate(ctx, start=1)
        ]
        logger.info(
            "rag_answered",
            question_hash=question_hash(question),
            n_candidates=len(ctx),
            top_score=top_score,
            provider=provider,
            mode=mode,
            refused=False,
            latency_ms=t,
        )
        return AnswerResult(
            question=question,
            answer=raw,
            refused=False,
            citations=citations,
            checks=checks,
            latency_ms=t,
        )
