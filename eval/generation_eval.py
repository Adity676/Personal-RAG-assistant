"""Generation metrics over the golden dataset subset.

Metrics: refusal accuracy on negative questions, false-refusal rate on
answerable ones, citation support rate, uncited-sentence rate, end-to-end
latency percentiles. Optional LLM-judge faithfulness (``--judge``): the judge
model scores how well each answer claim is supported by the cited sources.
With a 0.5B default model the judge is indicative only — say so in the report.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from grounded_rag.config import get_settings  # noqa: E402
from grounded_rag.generation.answer import RAGService  # noqa: E402
from grounded_rag.generation.llm import complete, make_router  # noqa: E402
from grounded_rag.retrieval.embedder import Embedder  # noqa: E402
from grounded_rag.retrieval.hybrid import HybridRetriever  # noqa: E402
from grounded_rag.retrieval.reranker import Reranker  # noqa: E402
from grounded_rag.storage.registry import Registry  # noqa: E402
from grounded_rag.storage.vector_store import VectorStore  # noqa: E402

from eval.metrics import percentile  # noqa: E402
from eval.reporting import RESULTS, build_report  # noqa: E402
from eval.retrieval_eval import load_dataset  # noqa: E402

JUDGE_PROMPT = """You are grading an answer against its cited sources.
Score faithfulness from 0.0 to 1.0: the fraction of the answer's claims directly supported by the sources. Ignore uncited formatting.

Sources:
{sources}

Answer:
{answer}

Respond with exactly one number between 0 and 1, like: 0.8"""


def judge_faithfulness(router, result) -> float | None:  # noqa: ANN001, ANN202
    if result.refused or not result.citations:
        return None
    sources = "\n\n".join(
        f"[{c.index}] {c.snippet}" for c in result.citations
    )
    try:
        text = complete(
            router,
            [{"role": "user", "content": JUDGE_PROMPT.format(sources=sources, answer=result.answer)}],
            temperature=0.0,
        )
    except Exception:  # noqa: BLE001
        return None
    m = re.search(r"0\.\d+|1(?:\.0+)?", text)
    return float(m.group()) if m else None


def main() -> int:
    ap = argparse.ArgumentParser(description="Generation metrics over a golden-dataset subset")
    ap.add_argument("--dataset", default="eval/dataset.jsonl")
    ap.add_argument("--limit", type=int, default=20, help="answerable questions")
    ap.add_argument("--neg-limit", type=int, default=20, help="negative questions")
    ap.add_argument("--judge", action="store_true", help="also run LLM-judge faithfulness")
    args = ap.parse_args()

    cfg = get_settings()
    records = load_dataset(Path(args.dataset))
    positives = [r for r in records if not r["should_refuse"]][: args.limit]
    negatives = [r for r in records if r["should_refuse"]][: args.neg_limit]
    selected = positives + negatives
    if not selected:
        print("empty selection", file=sys.stderr)
        return 1

    embedder = Embedder(cfg.embed_model, cfg.embed_backend, cfg.embed_onnx_dir, cfg.embed_dim)
    reranker = Reranker(cfg.rerank_model, cfg.rerank_backend, cfg.rerank_onnx_dir)
    vs = VectorStore(cfg.qdrant_url, cfg.qdrant_collection, cfg.embed_dim)
    registry = Registry(cfg.sqlite_path)
    retriever = HybridRetriever(embedder, reranker, vs, registry, cfg)
    router = make_router(cfg)
    svc = RAGService(retriever, reranker, router, cfg)

    neg_refused = 0
    pos_refused = 0
    supported = weak = uncited = invalid = 0
    latencies: list[float] = []
    faith_scores: list[float] = []

    for i, rec in enumerate(selected, start=1):
        t0 = time.perf_counter()
        try:
            result = svc.answer(rec["question"])
        except Exception as exc:  # noqa: BLE001
            print(f"[{i}/{len(selected)}] ERROR {exc}", flush=True)
            continue
        latencies.append((time.perf_counter() - t0) * 1000)
        if rec["should_refuse"]:
            neg_refused += int(result.refused)
        else:
            pos_refused += int(result.refused)
        for chk in result.checks:
            if chk.status == "supported":
                supported += 1
            elif chk.status == "weak":
                weak += 1
            elif chk.status == "uncited":
                uncited += 1
            elif chk.status == "invalid_citation":
                invalid += 1
        if args.judge and not rec["should_refuse"]:
            score = judge_faithfulness(router, result)
            if score is not None:
                faith_scores.append(score)
        print(
            f"[{i}/{len(selected)}] refused={result.refused} "
            f"(should_refuse={rec['should_refuse']}) checks="
            f"{[c.status for c in result.checks]}",
            flush=True,
        )

    n_neg = max(len(negatives), 1)
    n_pos = max(len(positives), 1)
    cited = supported + weak
    total_checks = cited + uncited + invalid
    payload = {
        "n_questions": len(selected),
        "n_negative": len(negatives),
        "refusal_accuracy": neg_refused / n_neg,
        "false_refusal_rate": pos_refused / n_pos,
        "citation_support_rate": (supported / cited) if cited else 0.0,
        "uncited_sentence_rate": (uncited / total_checks) if total_checks else 0.0,
        "invalid_citations": invalid,
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "faithfulness": (sum(faith_scores) / len(faith_scores)) if faith_scores else None,
        "faithfulness_n": len(faith_scores),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "generation_results.json").write_text(json.dumps(payload, indent=2))
    report = build_report()
    print(json.dumps(payload, indent=2))
    print(f"wrote results + {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
