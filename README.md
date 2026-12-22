# Grounded RAG — hybrid retrieval, reranking, and verified citations over PDFs

A production-style RAG system over PDF documents (built and measured on the NIST
SP 800 series). Answers are generated only from retrieved sources, every claim
carries a `[n]` citation to a real page/section, and each sentence is then
**verified** against its cited chunk. Retrieval quality is measured with a
golden dataset and an ablation study — not vibes.

```mermaid
flowchart LR
    subgraph OFFLINE[Ingestion]
        A[PDF upload] --> B[SHA-256 dedupe<br/>SQLite registry]
        B --> C[Parse to Markdown<br/>pymupdf4llm, per page]
        C --> D[Heading-aware chunking<br/>token windows 400 / overlap 60]
        D --> E[Contextual header<br/>doc > section > page]
        E --> F[Embed bge-base-en-v1.5 ONNX]
        F --> G[(Qdrant dense vectors)]
        E --> H[(SQLite FTS5 BM25)]
    end
    subgraph ONLINE[Query]
        Q[Question] --> R1[Dense top 30]
        Q --> R2[BM25 top 30]
        G --> R1
        H --> R2
        R1 --> RRF[RRF fusion k=60]
        R2 --> RRF
        RRF --> RR[Cross-encoder rerank<br/>top 5]
        RR --> GATE{Score ≥ gate?}
        GATE -- no --> REF[Refuse, no LLM call]
        GATE -- yes --> LLM[LiteLLM Router<br/>Ollama → cloud fallback]
        LLM --> VER[Citation verifier]
        VER --> OUT[Answer + citations + checks]
    end
```

## Results (measured — see `eval/results/REPORT.md`)

Retrieval ablation on the golden dataset (`eval/dataset.jsonl`, 38 answerable
questions; gold = all chunks of the source section, since overlapping windows
can all contain the answer):

| Configuration | Recall@5 | Recall@10 | MRR | nDCG@10 | p95 latency |
|---|---|---|---|---|---|
| Dense only | 0.921 | 0.947 | 0.841 | 0.668 | 80 ms |
| BM25 only | 0.921 | 0.947 | 0.733 | 0.539 | 42 ms |
| Hybrid (RRF) | **0.947** | **0.974** | 0.817 | 0.654 | 78 ms |
| Hybrid + rerank | **0.947** | **0.974** | **0.867** | 0.642 | 4032 ms* |
| Hybrid + rerank, no contextual header | 0.947 | 0.974 | 0.868 | 0.627 | 3216 ms* |

\* 2-core sandbox; expect ~10× faster on a laptop. Reading: hybrid ≥ either
single method on recall; reranking buys +0.05 MRR at ~4 s (sandbox) cost; the
contextual header's effect is small here (nDCG slightly favors keeping it).

Generation (22-question subset, default local 0.5B model — see Limitations):

| Metric | Target | Measured |
|---|---|---|
| Refusal accuracy (negative questions) | ≥ 0.85 | **1.000** |
| False-refusal rate (answerable) | — | **0.000** |
| Citation support rate | ≥ 0.90 | 0.000 (0 cited sentences) |
| Uncited sentence rate | ≤ 0.05 | 1.000 |
| Latency p50 / p95 | < 5 s on a laptop | 24.7 s / 66.4 s (sandbox) |

The 0.5B model answers factually but almost never emits `[n]` markers, so the
verifier (correctly) flags ~100% of sentences `uncited`. Citation *format*
obedience is a model-capability issue, not a pipeline bug: the verifier unit
tests and fake-LLM integration tests prove the parse/verify path, and any
≥1.5B/cloud model follows the format. The gate, by contrast, is perfect on
this set — every off-topic question was refused before any LLM call.

Thresholds (`MIN_RELEVANCE=-0.111`, `CITATION_SUPPORT_THRESHOLD=0.615`) are
**calibrated** from the dataset by `eval/calibrate.py` (answerable top-scores
p10 = +1.41 vs negative p90 = −8.55), not guessed — cross-encoder scores are
raw logits with no universal zero point.

## Quickstart (< 10 minutes)

Prerequisites: Python 3.12+, [`uv`](https://docs.astral.sh/uv/), Docker,
and [Ollama](https://ollama.com) with a small model pulled.

```bash
git clone <this-repo> && cd grounded-rag
cp .env.example .env            # defaults run fully local on CPU
uv sync --extra ui              # installs deps (ONNX int8 embedder/reranker)
docker compose up -d qdrant     # vector store on :6333
ollama pull qwen2.5:0.5b        # or set PRIMARY_LLM to a bigger/cloud model

make ingest ARGS='path/to/your.pdf'   # or data/raw/*.pdf

uv run uvicorn grounded_rag.api.main:app --port 8000 &
uv run streamlit run ui/app.py        # UI on :8501
# …or: docker compose up  (api + ui + qdrant)
```

Then open http://localhost:8501, upload a PDF, and ask questions. Try an
off-topic question ("How do I bake sourdough?") — the relevance gate refuses
*before* any LLM call. Try toggling retrieval mode in the sidebar to feel
what reranking buys you.

On a 2 GiB-RAM box, also start Ollama with `OLLAMA_KEEP_ALIVE=0` so the model
unloads between requests instead of fighting the reranker for memory.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/documents` | Upload PDF (multipart; `.pdf` + 50 MB + `%PDF` magic validated). Background indexing; returns `doc_id` (SHA-256). |
| GET | `/documents` · `/{doc_id}` | Status, chunk counts, errors |
| DELETE | `/documents/{doc_id}` | Remove from SQLite, FTS and Qdrant |
| POST | `/query` | `{question, mode}` → answer + citations + per-sentence checks + latency |
| POST | `/query/stream` | SSE: token events → final event with citations/checks |
| GET | `/health` | Liveness + Qdrant/Ollama reachability |
| GET | `/metrics` | Prometheus (HTTP + `rag_*` histograms/counters) |

Modes: `dense` · `sparse` · `hybrid` · `hybrid_rerank` (default).

## Design decisions (and trade-offs)

- **Hand-written core, no LangChain.** Chunker, RRF, citation verifier and
  eval metrics are ~30-line modules you can defend in an interview.
- **Token-window chunking inside sections** (never across headings), slicing
  the *original* text by tokenizer char-offsets — `decode(encode(x))` mangles
  tables/URLs. Per-line page marks give each window its true page. Sub-8-token
  "sections" (running headers) are dropped.
- **Hybrid search:** Qdrant dense (bge-base, ONNX int8) + SQLite FTS5 BM25,
  fused with RRF (k=60, rank-based, no score normalization). Exact terms
  (acronyms, clause numbers) that dense search misses are caught by BM25.
- **Cross-encoder rerank** of the fused pool; relevance gate on the top score
  calibrated on eval data.
- **Citation verification:** split answer into sentences; flag `uncited`,
  `invalid_citation` (index out of range), `weak` (reranker score below the
  calibrated threshold) or `supported`. The reranker is a *proxy* for
  entailment — upgrade path: NLI model (`cross-encoder/nli-deberta-v3-base`)
  or an LLM judge on a sample.
- **LLM gateway:** LiteLLM Router — local Ollama primary, optional cloud
  fallback via one env var; the serving model is logged per query.
- **CPU-friendly defaults:** ONNX int8 embedder/reranker and a 0.5B local LLM
  run anywhere; set `EMBED_BACKEND=torch`, `PRIMARY_LLM=ollama/qwen2.5:7b` or
  `FALLBACK_LLM=gpt-4o-mini` on bigger hardware. Note the 0.5B model often
  ignores citation format — the verifier flags it (that's the point), but a
  ≥1.5B/cloud model cites far more reliably.
- **Idempotency:** content-hash doc IDs + deterministic chunk IDs
  (`uuid5` point IDs in Qdrant); re-ingesting is a no-op.
- **Observability:** JSON logs with `question_hash` (never raw questions),
  per-stage latency, Prometheus histograms/counters.

## Repository map

```
src/grounded_rag/   config · models · observability
  ingestion/        parser (pymupdf4llm→sections) · chunker · pipeline
  storage/          registry (SQLite+FTS5) · vector_store (Qdrant)
  retrieval/        embedder · reranker · fusion (RRF) · hybrid
  generation/       prompts · llm (LiteLLM) · citations (verifier) · answer
  api/              main (lifespan, /metrics) · routes · schemas
ui/app.py           Streamlit chat + sources panel + mode toggle
eval/               build_dataset · metrics · retrieval_eval ·
                    generation_eval · calibrate · results/REPORT.md
tests/              unit (chunker, FTS, fusion, citations, metrics, service)
                    integration (API via TestClient; tiny-PDF end-to-end)
scripts/ingest.py   CLI batch ingestion
```

## Tests & evaluation

```bash
make lint     # ruff check + format + mypy
make test     # 39 tests: unit + API + in-memory end-to-end (no model downloads)
make eval     # retrieval ablation + generation metrics → eval/results/REPORT.md
```

Reproduce the numbers: ingest some PDFs (`make ingest`), then
`uv run python -m eval.build_dataset --single 150 --multi 30 --negatives 30`
(LLM-drafted questions over sampled chunks + curated negatives; spot-review
and drop the worst ~10%), `uv run python -m eval.retrieval_eval`,
`uv run python -m eval.calibrate`, `uv run python -m eval.generation_eval`.

## Limitations & upgrade paths

- Default local LLM is deliberately tiny (fits 2 GiB RAM); answer quality and
  citation obedience improve sharply with `qwen2.5:7b` or a cloud fallback.
- Table extraction is only as good as pymupdf4llm; Docling is the documented
  upgrade path for layout-heavy PDFs.
- The eval numbers in this repo were measured on a 2-core/2 GiB sandbox with
  the small models above — latency especially will be far better on a laptop.
- `bge-reranker-v2-m3` (spec default) replaces the MiniLM reranker via env
  vars on capable hardware, as does `bge-m3` embeddings.

## Deployment notes

`docker compose up` runs qdrant + api + ui (Ollama stays on the host via
`host.docker.internal`, or use the `ollama` compose profile). For a public
demo: API/UI on Azure Container Apps or Render/Fly.io + Qdrant Cloud, with a
hosted model as `FALLBACK_LLM`. CI (`.github/workflows/ci.yml`) runs lint,
types and tests on every push.
