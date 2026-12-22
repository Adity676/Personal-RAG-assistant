"""Citation parsing + verification (hand-written).

Every sentence of the generated answer is checked:

- no ``[n]`` citation            -> ``uncited``
- citation index out of range    -> ``invalid_citation``
- cross-encoder score of (sentence, cited chunk) below threshold -> ``weak``
- otherwise                      -> ``supported``

The refusal sentence ("I could not find ...") is exempt: it needs no citation.

Limitation: the reranker is a *proxy* for entailment, not proof. The upgrade
path is an NLI model (e.g. ``cross-encoder/nli-deberta-v3-base``) or an LLM
judge applied to a sample.
"""

from __future__ import annotations

import re
from typing import Protocol

from grounded_rag.models import RetrievedChunk, SentenceCheck

CITE = re.compile(r"\[(\d+)\]")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[])")


class _Scorer(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(text.strip()) if s.strip()]


def verify(
    answer: str,
    sources: list[RetrievedChunk],
    reranker: _Scorer,
    threshold: float,
) -> list[SentenceCheck]:
    checks: list[SentenceCheck] = []
    for sent in split_sentences(answer):
        if sent.startswith("I could not find"):
            checks.append(SentenceCheck(text=sent, status="supported"))
            continue
        ids = [int(x) for x in CITE.findall(sent)]
        clean = CITE.sub("", sent).strip()
        if not ids:
            checks.append(SentenceCheck(text=sent, status="uncited"))
            continue
        valid = [i for i in ids if 1 <= i <= len(sources)]
        if not valid:
            checks.append(SentenceCheck(text=sent, status="invalid_citation", cited=ids))
            continue
        scores = reranker.score(clean, [sources[i - 1].chunk.text for i in valid])
        status = "supported" if scores and max(scores) >= threshold else "weak"
        checks.append(SentenceCheck(text=sent, status=status, cited=valid))
    return checks
