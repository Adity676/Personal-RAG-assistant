"""Retrieval ablation: same golden questions through every retrieval mode.

Modes: dense, sparse (BM25), hybrid (RRF), hybrid_rerank — plus an optional
no-contextual-header variant (headerless embeddings + raw-text reranking)
behind ``--include-noheader``. Writes results/retrieval_results.json and
regenerates REPORT.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from grounded_rag.config import get_settings  # noqa: E402
from grounded_rag.retrieval.embedder import Embedder  # noqa: E402
from grounded_rag.retrieval.hybrid import HybridRetriever  # noqa: E402
from grounded_rag.retrieval.reranker import Reranker  # noqa: E402
from grounded_rag.storage.registry import Registry  # noqa: E402
from grounded_rag.storage.vector_store import VectorStore  # noqa: E402

from eval.metrics import mrr, ndcg_at_k, percentile, recall_at_k  # noqa: E402
from eval.reporting import RESULTS, build_report  # noqa: E402

MODES = ["dense", "sparse", "hybrid", "hybrid_rerank"]


def load_dataset(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def evaluate(retriever: HybridRetriever, questions: list[dict], mode: str) -> dict:
    recalls5, recalls10, mrrs, ndcgs, lat_ms = [], [], [], [], []
    for rec in questions:
        gold = set(rec["gold_chunk_ids"])
        t0 = time.perf_counter()
        ranked = retriever.ranked_ids(rec["question"], mode=mode)  # type: ignore[arg-type]
        lat_ms.append((time.perf_counter() - t0) * 1000)
        recalls5.append(recall_at_k(ranked, gold, 5))
        recalls10.append(recall_at_k(ranked, gold, 10))
        mrrs.append(mrr(ranked, gold))
        ndcgs.append(ndcg_at_k(ranked, gold, 10))
    n = max(len(questions), 1)
    return {
        "recall@5": sum(recalls5) / n,
        "recall@10": sum(recalls10) / n,
        "mrr": sum(mrrs) / n,
        "ndcg@10": sum(ndcgs) / n,
        "p95_ms": percentile(lat_ms, 95),
        "n": len(questions),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Retrieval ablation over the golden dataset")
    ap.add_argument("--dataset", default="eval/dataset.jsonl")
    ap.add_argument("--include-noheader", action="store_true",
                    help="also run the headerless-embedding ablation (re-embeds corpus)")
    args = ap.parse_args()

    cfg = get_settings()
    questions = [r for r in load_dataset(Path(args.dataset)) if not r["should_refuse"]]
    if not questions:
        print("no answerable questions in dataset", file=sys.stderr)
        return 1

    embedder = Embedder(cfg.embed_model, cfg.embed_backend, cfg.embed_onnx_dir, cfg.embed_dim)
    reranker = Reranker(cfg.rerank_model, cfg.rerank_backend, cfg.rerank_onnx_dir)
    vs = VectorStore(cfg.qdrant_url, cfg.qdrant_collection, cfg.embed_dim)
    registry = Registry(cfg.sqlite_path)
    retriever = HybridRetriever(embedder, reranker, vs, registry, cfg)

    results: dict[str, dict] = {}
    for mode in MODES:
        results[mode] = evaluate(retriever, questions, mode)
        m = results[mode]
        print(f"{mode:16s} R@5={m['recall@5']:.3f} R@10={m['recall@10']:.3f} "
              f"MRR={m['mrr']:.3f} nDCG@10={m['ndcg@10']:.3f} p95={m['p95_ms']:.0f}ms")

    if args.include_noheader:
        print("building headerless index (ablation)…")
        conn = registry.connection()
        try:
            all_chunks = registry.get_chunks(conn, registry.all_chunk_ids(conn))
        finally:
            conn.close()
        vs2 = VectorStore(cfg.qdrant_url, "chunks_noheader_eval", cfg.embed_dim)
        vs2.ensure_collection()
        headerless = [
            c.model_copy(update={"embed_text": c.text}) for c in all_chunks
        ]
        vectors = embedder.embed_passages([c.text for c in headerless])
        vs2.upsert(headerless, vectors)
        retriever2 = HybridRetriever(
            embedder, reranker, vs2, registry, cfg, rerank_text_field="text"
        )
        results["hybrid_rerank_noheader"] = evaluate(retriever2, questions, "hybrid_rerank")
        m = results["hybrid_rerank_noheader"]
        print(f"{'noheader':16s} R@5={m['recall@5']:.3f} R@10={m['recall@10']:.3f} "
              f"MRR={m['mrr']:.3f} nDCG@10={m['ndcg@10']:.3f} p95={m['p95_ms']:.0f}ms")

    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {"n_questions": len(questions), "modes": results}
    (RESULTS / "retrieval_results.json").write_text(json.dumps(payload, indent=2))
    report = build_report()
    print(f"wrote {RESULTS / 'retrieval_results.json'} and {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
