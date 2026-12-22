"""Build the golden evaluation dataset (eval/dataset.jsonl).

For sampled chunks (stratified by document), the LLM writes one question that
only the passage can answer, plus a reference answer. Multi-hop questions
pair two chunks from the same document. Negative questions (should_refuse)
are a curated list of plausible-but-absent topics — manually confirmed by
construction.

NOTE (spec §6.1): generated questions should be spot-reviewed by a human and
the worst ~10% removed. Run ``--review`` to print the dataset for review.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from grounded_rag.config import get_settings  # noqa: E402
from grounded_rag.generation.llm import complete  # noqa: E402
from grounded_rag.generation.llm import make_router  # noqa: E402
from grounded_rag.storage.registry import Registry  # noqa: E402

QA_RE = re.compile(r"Question:\s*(.+?)\nAnswer:\s*(.+)", re.DOTALL | re.IGNORECASE)

# Plausible but absent from a typical NIST SP 800-series corpus. Manually confirmed.
NEGATIVE_QUESTIONS = [
    "How many meals should an astronaut eat per spacewalk?",
    "What is the correct torque specification for a bicycle derailleur?",
    "Which chess opening refutes the King's Indian Attack?",
    "What does SP 800-207 say about quantum key distribution timelines?",
    "How do I calibrate a spectrophotometer for ultraviolet measurements?",
    "What is the capital of the country that invented paper money?",
    "How long should sourdough starter ferment at room temperature?",
    "What are the side effects of metformin according to the documents?",
    "Which football team won the 1998 World Cup final?",
    "How do I propagate a monstera deliciosa from a cutting?",
    "What is the boiling point of mercury at standard pressure?",
    "How does a diesel engine injector atomize fuel?",
    "What salary should a junior data analyst expect in Ohio?",
    "Which violin maker invented the Stradivarius pattern in 1714?",
    "How many calories are in a Greek salad with feta?",
    "What does the document say about GDPR right-to-erasure procedures?",
    "How do I tune a piano's tempered scale by ear?",
    "What is the function of a carburetor float bowl?",
    "Which deep-sea fish bioluminesces in the Mariana Trench?",
    "How long does epoxy resin take to fully cure at 20°C?",
    "What is the translation of 'zero trust' into Japanese?",
    "How do I read a nautical chart's soundings?",
    "What does SP 800-88 say about degaussing cassette tapes?",
    "Which programming language has the most GitHub stars in 2026?",
    "How do I season a cast-iron skillet for the first time?",
    "What visa does a self-employed designer need to work in Portugal?",
    "How many symphonies did Beethoven compose in his deaf period?",
    "What is the weather forecast for Alwar tomorrow?",
    "How do I replace a timing belt on a 2012 sedan?",
    "What are the ingredients of a proper bouillabaisse?",
]

SINGLE_PROMPT = """Write ONE specific question that can be answered ONLY from the passage below, plus the reference answer taken from the passage.

Respond in exactly this format:
Question: <the question>
Answer: <the answer, one or two sentences>

Passage:
{passage}"""

MULTI_PROMPT = """Write ONE question whose answer requires combining BOTH passages below, plus the reference answer.

Respond in exactly this format:
Question: <the question>
Answer: <the answer, one or two sentences>

Passage 1:
{p1}

Passage 2:
{p2}"""


def _parse_qa(text: str) -> tuple[str, str] | None:
    m = QA_RE.search(text)
    if not m:
        return None
    q, a = m.group(1).strip(), m.group(2).strip()
    if len(q) < 10 or len(a) < 10:
        return None
    return q, a


def _stratified(chunks_by_doc: dict[str, list], seed: int) -> list:
    rng = random.Random(seed)
    pools = {d: rng.sample(cs, len(cs)) for d, cs in chunks_by_doc.items()}
    ordered: list = []
    while any(pools.values()):
        for d in sorted(pools):
            if pools[d]:
                ordered.append(pools[d].pop())
    return ordered


def main() -> int:
    ap = argparse.ArgumentParser(description="Build eval/dataset.jsonl from indexed chunks")
    ap.add_argument("--single", type=int, default=150)
    ap.add_argument("--multi", type=int, default=30)
    ap.add_argument("--negatives", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--out", default="eval/dataset.jsonl")
    ap.add_argument("--review", action="store_true", help="print dataset and exit")
    args = ap.parse_args()

    out_path = Path(args.out)
    if args.review:
        for line in out_path.read_text().splitlines():
            if line.strip():
                print(line)
        return 0

    cfg = get_settings()
    registry = Registry(cfg.sqlite_path)
    conn = registry.connection()
    try:
        chunks = registry.get_chunks(conn, registry.all_chunk_ids(conn))
    finally:
        conn.close()
    chunks = [c for c in chunks if len(c.text) >= args.min_chars and len(c.text.split()) >= 40]
    by_doc: dict[str, list] = {}
    for c in chunks:
        by_doc.setdefault(c.doc_id, []).append(c)
    ordered = _stratified(by_doc, args.seed)
    print(f"corpus chunks={len(chunks)} docs={len(by_doc)}")

    # Gold expansion: overlapping windows of the same section can all contain
    # the answer, so gold = every chunk from the source chunk's section(s).
    by_section: dict[tuple[str, str], list[str]] = {}
    chunk_by_id = {c.chunk_id: c for c in chunks}
    for c in chunks:
        by_section.setdefault((c.doc_id, c.section_path), []).append(c.chunk_id)

    def expand_gold(ids: list[str]) -> list[str]:
        out: list[str] = []
        for gid in ids:
            src = chunk_by_id.get(gid)
            if src is None:
                continue
            for cid in by_section.get((src.doc_id, src.section_path), [gid]):
                if cid not in out:
                    out.append(cid)
        return out

    router = make_router(cfg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen_q: set[str] = set()
    written = {"single": 0, "multi": 0, "negative": 0}

    with out_path.open("w") as fh:

        def emit(rec: dict, kind: str) -> None:
            key = rec["question"].strip().lower()
            if key in seen_q:
                return
            seen_q.add(key)
            if not rec["should_refuse"]:
                rec["gold_chunk_ids"] = expand_gold(rec["gold_chunk_ids"])
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            written[kind] += 1

        # single-hop
        for chunk in ordered:
            if written["single"] >= args.single:
                break
            prompt = SINGLE_PROMPT.format(passage=chunk.text[:1500])
            try:
                text = complete(router, [{"role": "user", "content": prompt}], temperature=0.3)
            except Exception as exc:  # noqa: BLE001
                print(f"LLM error (single): {exc}", file=sys.stderr)
                continue
            parsed = _parse_qa(text)
            if not parsed:
                continue
            q, a = parsed
            emit(
                {
                    "question": q,
                    "reference_answer": a,
                    "gold_chunk_ids": [chunk.chunk_id],
                    "should_refuse": False,
                    "kind": "single",
                },
                "single",
            )
            print(f"single {written['single']}/{args.single}", end="\r", flush=True)
        print()

        # multi-hop: pair each sampled chunk with another from the same doc
        rng = random.Random(args.seed + 1)
        attempts = 0
        while written["multi"] < args.multi and attempts < args.multi * 4 and ordered:
            attempts += 1
            a = rng.choice(ordered)
            same_doc = [c for c in by_doc[a.doc_id] if c.chunk_id != a.chunk_id]
            if not same_doc:
                continue
            b = rng.choice(same_doc)
            prompt = MULTI_PROMPT.format(p1=a.text[:1200], p2=b.text[:1200])
            try:
                text = complete(router, [{"role": "user", "content": prompt}], temperature=0.3)
            except Exception as exc:  # noqa: BLE001
                print(f"LLM error (multi): {exc}", file=sys.stderr)
                continue
            parsed = _parse_qa(text)
            if not parsed:
                continue
            q, ans = parsed
            emit(
                {
                    "question": q,
                    "reference_answer": ans,
                    "gold_chunk_ids": [a.chunk_id, b.chunk_id],
                    "should_refuse": False,
                    "kind": "multi",
                },
                "multi",
            )
            print(f"multi {written['multi']}/{args.multi}", end="\r", flush=True)
        print()

        for q in NEGATIVE_QUESTIONS[: args.negatives]:
            emit(
                {
                    "question": q,
                    "reference_answer": "",
                    "gold_chunk_ids": [],
                    "should_refuse": True,
                    "kind": "negative",
                },
                "negative",
            )

    print(f"wrote {out_path}: {written}")
    print("Reminder: spot-review generated questions and delete the worst ~10% (see README).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
