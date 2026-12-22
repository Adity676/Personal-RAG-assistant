"""Calibrate the two score thresholds from the golden dataset.

- ``min_relevance`` (relevance gate): sweep candidate thresholds over the top
  rerank scores of answerable vs negative questions; pick the one maximizing
  balanced accuracy (TPR + TNR).
- ``citation_support_threshold``: 10th percentile of reranker scores between
  reference-answer sentences and their gold chunks (things that SHOULD be
  called "supported").

Scores are raw cross-encoder logits, so the defaults (0.0) are meaningless
until calibrated like this. Writes results/calibration.json and prints the
env values to set.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from grounded_rag.config import get_settings  # noqa: E402
from grounded_rag.generation.citations import split_sentences  # noqa: E402
from grounded_rag.retrieval.embedder import Embedder  # noqa: E402
from grounded_rag.retrieval.hybrid import HybridRetriever  # noqa: E402
from grounded_rag.retrieval.reranker import Reranker  # noqa: E402
from grounded_rag.storage.registry import Registry  # noqa: E402
from grounded_rag.storage.vector_store import VectorStore  # noqa: E402

from eval.metrics import percentile  # noqa: E402
from eval.reporting import RESULTS, build_report  # noqa: E402
from eval.retrieval_eval import load_dataset  # noqa: E402


def best_gate_threshold(pos_tops: list[float], neg_tops: list[float]) -> float:
    candidates = sorted(set(pos_tops + neg_tops))
    if not candidates:
        return 0.0
    # candidate thresholds: midpoints between consecutive observed scores
    mids = [(a + b) / 2 for a, b in zip(candidates, candidates[1:], strict=False)]
    mids += [candidates[0] - 1.0, candidates[-1] + 1.0]
    best_thr, best_bal = mids[0], -1.0
    for thr in mids:
        tpr = sum(s >= thr for s in pos_tops) / max(len(pos_tops), 1)
        tnr = sum(s < thr for s in neg_tops) / max(len(neg_tops), 1)
        bal = (tpr + tnr) / 2
        if bal > best_bal:
            best_bal, best_thr = bal, thr
    return best_thr


def main() -> int:
    ap = argparse.ArgumentParser(description="Calibrate gate + citation thresholds")
    ap.add_argument("--dataset", default="eval/dataset.jsonl")
    args = ap.parse_args()

    cfg = get_settings()
    records = load_dataset(Path(args.dataset))
    positives = [r for r in records if not r["should_refuse"]]
    negatives = [r for r in records if r["should_refuse"]]
    if not positives or not negatives:
        print("need both positive and negative questions", file=sys.stderr)
        return 1

    embedder = Embedder(cfg.embed_model, cfg.embed_backend, cfg.embed_onnx_dir, cfg.embed_dim)
    reranker = Reranker(cfg.rerank_model, cfg.rerank_backend, cfg.rerank_onnx_dir)
    vs = VectorStore(cfg.qdrant_url, cfg.qdrant_collection, cfg.embed_dim)
    registry = Registry(cfg.sqlite_path)
    retriever = HybridRetriever(embedder, reranker, vs, registry, cfg)

    conn = registry.connection()
    try:
        def top_score(question: str) -> float:
            ids = retriever.ranked_ids(question, mode="hybrid")[: cfg.final_k]
            chunks = registry.get_chunks(conn, ids)
            if not chunks:
                return float("-inf")
            scores = reranker.score(question, [c.embed_text for c in chunks])
            return max(scores) if scores else float("-inf")

        pos_tops = [top_score(r["question"]) for r in positives]
        neg_tops = [top_score(r["question"]) for r in negatives]

        # citation threshold: reference sentences vs their gold chunks
        cit_scores: list[float] = []
        for r in positives:
            gold_chunks = registry.get_chunks(conn, r["gold_chunk_ids"])
            if not gold_chunks:
                continue
            for sent in split_sentences(r["reference_answer"]):
                clean = sent.strip()
                if len(clean.split()) < 4:
                    continue
                scores = reranker.score(clean, [c.text for c in gold_chunks])
                if scores:
                    cit_scores.append(max(scores))
    finally:
        conn.close()

    gate = best_gate_threshold(pos_tops, neg_tops)
    cit_thr = percentile(cit_scores, 10) if cit_scores else 0.0

    payload = {
        "min_relevance": gate,
        "citation_support_threshold": cit_thr,
        "pos_top_min": min(pos_tops),
        "pos_top_p10": percentile(pos_tops, 10),
        "neg_top_max": max(neg_tops),
        "neg_top_p90": percentile(neg_tops, 90),
        "n_pos": len(pos_tops),
        "n_neg": len(neg_tops),
        "n_cit_samples": len(cit_scores),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "calibration.json").write_text(json.dumps(payload, indent=2))
    build_report()
    print(json.dumps(payload, indent=2))
    print("\nSet in .env:")
    print(f"MIN_RELEVANCE={gate:.3f}")
    print(f"CITATION_SUPPORT_THRESHOLD={cit_thr:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
