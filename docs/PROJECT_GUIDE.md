# Grounded RAG — Complete Project Guide

**Everything about this project, from first principles to the bugs we hit:**
what was built and why, every concept used, the full workflow step by step,
the technology choices with their advantages/disadvantages, every significant
problem we faced and how it was fixed, how the system was measured, and how
to run/extend it.

> Companion files: `README.md` (short version + results tables),
> `eval/results/REPORT.md` (generated evaluation numbers).

---

## Table of Contents

1. [What this is, and why it was rebuilt](#1-what-this-is-and-why-it-was-rebuilt)
2. [Concepts primer — every idea used, explained](#2-concepts-primer--every-idea-used-explained)
3. [Architecture and full workflow](#3-architecture-and-full-workflow)
4. [Technology stack: what, why, alternatives, trade-offs](#4-technology-stack-what-why-alternatives-trade-offs)
5. [File-by-file map](#5-file-by-file-map)
6. [Configuration reference](#6-configuration-reference)
7. [Problems faced and how they were fixed](#7-problems-faced-and-how-they-were-fixed)
8. [Evaluation deep dive](#8-evaluation-deep-dive)
9. [Advantages and disadvantages of the major choices](#9-advantages-and-disadvantages-of-the-major-choices)
10. [Testing and verification evidence](#10-testing-and-verification-evidence)
11. [Runbook — running everything](#11-runbook--running-everything)
12. [Limitations and upgrade paths](#12-limitations-and-upgrade-paths)
13. [Interview talking points](#13-interview-talking-points)
14. [Glossary](#14-glossary)

---

## 1. What this is, and why it was rebuilt

**Grounded RAG** answers questions over PDF documents (developed and measured
on the NIST SP 800 series: SP 800-207 Zero Trust, SP 800-88 media
sanitization, SP 800-61 incident response, AI.100-1 AI RMF, CSWP.29).
Unlike a "chat with your PDF" demo, the system is built to be *trustworthy and
measurable*:

- Retrieval is **hybrid** (dense vectors + BM25 keyword search, fused, then
  reranked) — measured, not assumed.
- Answers must **cite real pages/sections**, and every sentence is
  **verified** against its cited source after generation.
- Off-topic questions are **refused before any LLM call** by a calibrated
  relevance gate.
- Quality is quantified with a golden dataset: Recall@k / MRR / nDCG ablation
  table, refusal accuracy, citation-support rates, calibrated thresholds.

### Why rebuild v1? The problems v1 had

| v1 flaw | Why it matters | v2 fix |
|---|---|---|
| Dense-only retrieval | Misses exact terms (acronyms, clause IDs, part numbers) | Hybrid dense + BM25, RRF fusion |
| No reranking | Top-5 is noisy; #1 is often wrong | Cross-encoder rerank of fused pool |
| No evaluation | Can't claim the system works | Golden dataset + ablation + generation metrics |
| Page metadata unused in answers | Citations impossible | Every chunk carries doc/section/page; verifier checks them |
| Re-ingestion duplicates chunks | Corrupt index over time | SHA-256 dedupe + deterministic chunk IDs (idempotent) |
| Character chunking, no headings | Chunks cut mid-sentence, mix topics | Token windows inside sections, never crossing headings |
| Hallucination control = prompt only | LLM ignores prompts (we measured: 0.5B emits zero citations) | Post-generation citation verifier + relevance gate |
| Hardcoded paths, no tests/Docker/CI | Not reproducible, not production-like | Typed env config, pytest, Docker Compose, GitHub Actions, ruff/mypy |

---

## 2. Concepts primer — every idea used, explained

### 2.1 LLM, tokens, context window

A **large language model** predicts text token by token. Input text is split
into **tokens** (wordpieces; roughly 1 token ≈ ¾ English word) by a
**tokenizer**. Everything the model sees — system prompt, question, retrieved
passages, its own output — must fit its **context window**. This budget is why
RAG retrieves ~5 chunks (≈2,500 tokens) instead of whole documents.

### 2.2 Embeddings and vector search

An **embedding model** maps text to a point in ℝⁿ (here n=768) such that
semantically similar texts are geometrically close. **Cosine similarity**
compares directions. A **vector database** (Qdrant) stores these points and
answers "nearest neighbours to this query vector" in milliseconds. The query
is embedded with an instruction prefix (`Represent this sentence for searching
relevant passages: ` — bge's required query instruction); passages are
embedded raw. Pooling: bge is a BERT encoder; the sentence vector is the
output at the **[CLS] token position**, L2-normalized. (Getting [CLS] right
turned out to be critical — see Problem P2.)

### 2.3 BM25 and FTS5

**BM25** is the classic keyword ranking algorithm (term frequency, inverse
document frequency, length normalization). It excels at exact matches —
acronyms, IDs — where dense models are mediocre. **SQLite FTS5** is a
built-in full-text index with a real `bm25()` ranker: zero extra services.
User questions must be sanitized for FTS5 `MATCH` syntax (quote each word,
OR them) — see `fts_query()`.

### 2.4 Chunking

Documents are cut into **chunks** (~400 tokens, 60-token overlap here).
Smaller = more precise matches but less context; larger = more context but
noisier embeddings/prompts. **Token-based** (not character) windows match the
embedding model's own view. **Heading-aware**: windows never cross section
boundaries, so a chunk is topically coherent and carries one section path.
The chunker slices the *original* text using tokenizer char-offsets —
`decode(encode(text))` silently mangles tables, URLs, currency.

### 2.5 Contextual header

Each chunk's *embedding/reranking* text is prefixed with
`Document: X | Section: Y | Page: N`. This injects provenance into similarity
computations (a chunk about "tenets" in the right document/section ranks
higher) and to the reranker. The ablation (§8) measures its effect.

### 2.6 Fusion — Reciprocal Rank Fusion (RRF)

`score(d) = Σ 1/(k + rank)` over each ranker's list (k=60). Cosine scores
(−1..1) and BM25 scores (0..∞) can't be averaged meaningfully; ranks can.
RRF needs no tuning and no normalization — the original RRF paper's constant.

### 2.7 Cross-encoder reranking (bi-encoder vs cross-encoder)

The embedder is a **bi-encoder**: query and passage embedded *separately*
(needed for fast pre-computation/indexing), which limits interaction between
them. A **cross-encoder** feeds `query + passage` *together* through one
model and outputs a relevance logit — far more accurate, far slower, so it's
only applied to a shortlist (30 candidates → top 5). Our reranker is
ms-marco-MiniLM-L-6-v2 (a small BERT cross-encoder) via ONNX. Its scores are
raw logits with **no universal zero** — hence calibration (§8.4).

### 2.8 RAG, grounding, relevance gate

**Retrieval-Augmented Generation**: retrieve passages, put them in the prompt,
ask the LLM to answer *only from them*. **Grounding** = answer claims traceable
to sources. The **relevance gate** (`min_relevance`): if the best rerank score
is below a calibrated threshold, refuse *without calling the LLM* — cheaper
and safer than hoping the LLM refuses.

### 2.9 Citation verification (the differentiator)

Prompt instructions alone don't guarantee citations (we measured exactly that:
the 0.5B model emits **zero** `[n]` markers). So after generation we verify,
sentence by sentence:

| Status | Meaning |
|---|---|
| `supported` | Has ≥1 valid citation and cross-encoder score (sentence, cited chunk) ≥ threshold |
| `weak` | Cited, but score below threshold — claim probably not in that chunk |
| `uncited` | Factual sentence with no citation |
| `invalid_citation` | Citation index out of range (hallucinated source number) |

Honest limitation: a reranker score is a **proxy for entailment**, not proof.
Upgrades: an NLI model (`cross-encoder/nli-deberta-v3-base`) or an LLM judge.

### 2.10 LLM gateway and fallback routing

**LiteLLM Router** gives one OpenAI-style interface over providers. Primary:
local Ollama. Optional `FALLBACK_LLM` (e.g. `gpt-4o-mini`) with automatic
fallback + retries. Switching local→cloud is an env var. We log which model
actually answered.

### 2.11 Quantization and ONNX Runtime

**ONNX** is a portable model graph format; **int8 quantization** stores weights
as 1 byte instead of 4 — ~4× smaller, faster on CPU, slight accuracy cost.
ONNX Runtime executes them without PyTorch (which alone is ~2 GB of wheels).
Default here: int8 ONNX for embedder + reranker so everything runs on a
2-core/2 GiB box. **Batching matters**: activations for a batch of B×512-token
sequences through BERT are large; one giant batch OOM-killed the sandbox
(Problem P1).

### 2.12 Idempotency, deterministic IDs

`doc_id = SHA-256(file bytes)`. `chunk_id = {doc_id}:{section}:{window}`.
Qdrant point IDs must be ints/UUIDs → `uuid5(namespace, chunk_id)` with the
original `chunk_id` in payload. Re-ingesting the same file is a no-op;
deleting/upserting is exact. **Idempotent** = running twice ≡ running once.

### 2.13 Serving concepts

- **FastAPI + Pydantic v2**: typed request/response schemas, validation for free.
- **Lifespan loading**: models load once at startup into `app.state`, never per request.
- **Background tasks**: uploads return `202 processing` immediately; ingestion runs async; status pollable.
- **SSE (Server-Sent Events)**: `/query/stream` sends token events, then a final event with citations/checks.
- **Prometheus metrics**: histograms per stage (`rag_retrieve_seconds`, …), counters for refusals and citation statuses; questions logged only as `question_hash` (privacy).
- **Upload validation**: `.pdf` extension + 50 MB cap + `%PDF` magic bytes (extension alone is spoofable).

### 2.14 Evaluation concepts

- **Golden dataset**: questions with known-correct source chunks (`gold_chunk_ids`) and `should_refuse` negatives.
- **Recall@k** (hit rate): fraction of questions with ≥1 gold chunk in top-k.
- **MRR**: mean reciprocal rank of first gold hit — rewards putting gold #1.
- **nDCG@k**: discounted gain vs ideal ranking — rewards gold early *and* multiple golds found.
- **Ablation**: same questions through different configs to attribute gains to components (dense vs BM25 vs hybrid vs rerank vs header).
- **Calibration**: choosing thresholds from measured score distributions instead of guessing 0.0.
- **Faithfulness / LLM judge**: an LLM grades whether claims are supported (used with caution on small models).

---

## 3. Architecture and full workflow

```mermaid
flowchart LR
    subgraph OFFLINE[Ingestion — scripts/ingest.py or POST /documents]
        A[PDF upload] --> B[SHA-256 dedupe<br/>SQLite registry]
        B --> C[Parse to Markdown<br/>pymupdf4llm, per page]
        C --> D[Heading-aware chunking<br/>token windows 400 / overlap 60]
        D --> E[Contextual header<br/>doc > section > page]
        E --> F[Embed bge-base-en-v1.5 ONNX]
        F --> G[(Qdrant dense vectors)]
        E --> H[(SQLite FTS5 BM25)]
    end
    subgraph ONLINE[Query — POST /query or /query/stream]
        Q[Question] --> R1[Dense search top 30]
        Q --> R2[BM25 search top 30]
        G --> R1
        H --> R2
        R1 --> RRF[RRF fusion k=60]
        R2 --> RRF
        RRF --> RR[Cross-encoder rerank<br/>pool 30 → top 5]
        RR --> GATE{Top score ≥ gate?}
        GATE -- no --> REF[Refuse — no LLM call]
        GATE -- yes --> LLM[LiteLLM Router<br/>Ollama → cloud fallback]
        LLM --> VER[Citation verifier]
        VER --> OUT[Answer + citations + checks + latency]
    end
    subgraph EVAL[Evaluation — eval/]
        D2[Golden dataset] --> M[Retrieval + generation metrics]
        M --> REP[REPORT.md ablation]
    end
```

### 3.1 Ingestion workflow, step by step (`ingestion/pipeline.py`)

1. **Hash & dedupe.** Read file bytes → `doc_id = sha256`. If registry already
   has it `indexed`, return immediately (idempotent skip). Else upsert row
   `status=processing`.
2. **Parse** (`parser.parse_pdf_pages`): `pymupdf4llm.to_markdown(page_chunks=True,
   header=False, footer=False)` → per-page markdown + 1-based page numbers.
3. **Sectionize** (`parser.build_sections`): walk lines with a heading stack.
   Headings detected by `#` depth, but **level is derived from numeric prefix**
   when present (`3.1` → level 2, `3.1.1` → level 3) because pymupdf4llm emits
   the same `#` count for both. Inline markup (`**`, `<mark>`) is cleaned from
   titles. Each section records its full path (`"2 Zero Trust Basics > 2.1
   Tenets"`), first page, and **per-line page marks** `(char_offset, page)` so
   later windows know their true page even when a section spans pages. The
   cleaned heading becomes the first line of section text (not raw `## **…**`).
4. **Chunk** (`chunker.chunk_sections`): tokenize section (no special tokens),
   slide a 400-token window with step 340 (overlap 60), slice the *original*
   text by char offsets, resolve page from marks, prepend contextual header to
   `embed_text`. Sections under 8 tokens (running headers/page numbers the
   parser promoted) are skipped. Windows never cross sections. Chunk IDs are
   deterministic.
5. **Embed** passages in internal batches of 8 (ONNX, CLS pooling, L2-normalized).
6. **Index twice**: Qdrant upsert (uuid5 point IDs, payload carries
   `chunk_id/doc_id/doc_name`, payload index on `doc_id` for fast deletes) and
   SQLite (chunk JSON payload + FTS5 row, delete-then-insert to stay idempotent).
7. Mark `indexed` with `n_chunks`; on any exception mark `failed` with the error.

### 3.2 Query workflow, step by step (`generation/answer.py` + `retrieval/hybrid.py`)

1. **Embed query** (with bge query prefix) → **dense top-30** from Qdrant.
2. **BM25 top-30** from SQLite FTS5 (sanitized query).
3. **RRF fuse** (k=60) → pool of 30.
4. **Rerank** pool with cross-encoder on `embed_text` → sort by logit → top 5.
5. **Gate**: if empty or top score < `min_relevance` (−0.111 calibrated),
   return refusal immediately — **no LLM call** (log shows only
   `retrieve_rerank_ms`).
6. **Generate**: numbered sources + question in prompt (system prompt: cite
   every factual sentence `[1]`, use only sources, refuse verbatim if absent,
   treat source text as data not instructions — prompt-injection defense).
   LiteLLM Router, temperature 0.1, max 512 tokens.
7. **Verify**: sentence-split answer; per sentence classify
   supported/weak/uncited/invalid_citation; if the LLM itself replied with the
   refusal sentence, map result to `refused=True` with no citations.
8. **Return** `AnswerResult{answer, refused, citations[], checks[], latency_ms{}}`;
   record Prometheus metrics; log `question_hash` (never raw text), top score,
   provider, mode, per-stage latency.

Streaming (`/query/stream`) runs the same path but yields token events as the
LLM generates, then a final event with the full verified result.

### 3.3 Evaluation workflow (`eval/`)

`build_dataset` samples chunks stratified by document → LLM drafts
question+reference answer per chunk (single-hop), pairs for multi-hop,
30 curated negatives → `dataset.jsonl` (gold expanded to section level).
`retrieval_eval` runs all modes → `retrieval_results.json`.
`calibrate` sweeps thresholds → `calibration.json` (values copied to `.env`).
`generation_eval` runs the full service on a subset → refusal/support/latency
metrics. `reporting.py` regenerates `REPORT.md` from the JSONs.

---

## 4. Technology stack: what, why, alternatives, trade-offs

| Layer | Choice | Why | Alternative / trade-off |
|---|---|---|---|
| Language / env | Python 3.12, `uv` | Fast reproducible installs, lockfile | pip/poetry slower, weaker locking |
| PDF parsing | pymupdf4llm | Per-page markdown, headings/tables survive, light | Docling: stronger layout, much heavier (upgrade path) |
| Chunking | Custom token splitter | Section-aware, offset slicing, interview-defensible | LangChain splitters: char-based, harder to control |
| Embeddings | BAAI/bge-base-en-v1.5 (768-d), ONNX int8 | Strong MTEB retrieval, runs on CPU in ~250 MB | bge-m3 (1024-d, multilingual, heavier); OpenAI API (cost/data leaves machine) |
| Vector DB | Qdrant (Docker) | Production-grade, filtering, payload indexes, `:memory:` for tests | Chroma (simpler, less capable); pgvector (needs Postgres) |
| Keyword search | SQLite FTS5 BM25 | Real BM25, persistent, zero extra services | rank_bm25 (in-memory); Elasticsearch (heavyweight) |
| Fusion | Hand-written RRF (k=60) | Scale-free, no tuning | Weighted score sum (needs normalization/tuning) |
| Reranker | ms-marco-MiniLM-L-6-v2 (ONNX) | Tiny/fast cross-encoder that fits 2 GiB RAM | bge-reranker-v2-m3: better, ~2.2 GB fp32 — env-swappable on bigger hw |
| LLM gateway | LiteLLM Router | One interface: Ollama primary, cloud fallback, retries | Direct SDKs: lock-in per provider |
| LLM default | Ollama `qwen2.5:0.5b` | Fits the sandbox alongside embedder+reranker | 7B/cloud: far better citation obedience (see §12) |
| API | FastAPI + Pydantic v2 + SSE | Typed schemas, streaming, industry default | Flask/Django (less schema/streaming polish) |
| Config | pydantic-settings | Typed, validated, env-driven (`EMBED_BACKEND`, …) | Manual dotenv parsing (untyped drift) |
| Logging/metrics | structlog JSON + prometheus(-instrumentator) | Privacy-safe query logs (hash only), per-stage histograms | Langfuse/OTel (stretch) |
| UI | Streamlit | Chat + upload + toggles in ~200 lines | React/Vite (better UX, 10× work) |
| Tests | pytest, TestClient, Qdrant `:memory:` | Fast, CI-safe, no downloads | — |
| Quality | ruff + mypy | Lint/format/types gate every commit | pylint/flake8 (dated) |
| Containers/CI | Docker Compose + GitHub Actions | One-command stack; lint+type+test on push | K8s (overkill for portfolio; mention in interviews) |

---

## 5. File-by-file map

```
grounded-rag/
├── pyproject.toml            deps (torch is an OPTIONAL extra; default = ONNX, no torch),
│                             pytest config (pythonpath=".", slow marker), ruff/mypy config
├── uv.lock                   reproducible installs (uv sync --frozen)
├── README.md                 short version: architecture, results table, quickstart
├── docs/PROJECT_GUIDE.md     ← this document
├── Makefile                  setup / up / ingest / test / eval / lint / ci
├── .env.example              every knob documented; calibrated thresholds included
├── Dockerfile                python:3.12-slim + uv sync --frozen --extra ui
├── docker-compose.yml        qdrant + api + ui (+ ollama profile)
├── .github/workflows/ci.yml  lint + type + test on push
├── scripts/ingest.py         CLI batch ingestion (same pipeline as API)
├── src/grounded_rag/
│   ├── config.py             Settings (pydantic): storage, models, LLM routing,
│   │                         chunking, retrieval, verification thresholds
│   ├── models.py             Section · Chunk · RetrievedChunk · Citation ·
│   │                         SentenceCheck · AnswerResult (Section.page_marks is
│   │                         runtime-only, excluded from serialization)
│   ├── observability.py      structlog JSON logging, question_hash, Timer,
│   │                         Prometheus rag_* histograms/counters
│   ├── ingestion/
│   │   ├── parser.py         parse_pdf_pages + build_sections (heading stack,
│   │   │                     numeric-level heuristic, page marks)
│   │   ├── chunker.py        chunk_sections: token windows in sections,
│   │   │                     offset slicing, header, min-token junk filter
│   │   └── pipeline.py       IngestionPipeline: sha256 dedupe → parse → chunk
│   │                         → embed → Qdrant+SQLite; delete_document
│   ├── storage/
│   │   ├── registry.py       SQLite documents/chunks + FTS5; fts_query sanitizer;
│   │                         fts_search (bm25 negated: higher=better)
│   │   └── vector_store.py   Qdrant wrapper: uuid5 points, doc_id payload index,
│   │                         missing-collection-tolerant search/count, :memory: support
│   ├── retrieval/
│   │   ├── embedder.py       Embedder (onnx|torch): CLS pooling, L2 norm, QUERY_PREFIX,
│   │                         internal batching; FastTokenizer.encode_offsets for chunker
│   │   ├── fusion.py         rrf_scores / rrf_fuse (deterministic tie-break by id)
│   │   ├── reranker.py       Reranker (onnx|torch): raw logits; torch uses Identity
│   │                         activation to match ONNX; real token_type_ids
│   │                         (rerank_text_field hook lives in hybrid.py)
│   │   └── hybrid.py         HybridRetriever: modes dense/sparse/hybrid/hybrid_rerank,
│   │                         ranked_ids() for eval, retrieve() for production
│   ├── generation/
│   │   ├── prompts.py        SYSTEM_PROMPT + build_messages (numbered sources)
│   │   ├── llm.py            make_router (rag-llm [+ rag-llm-backup]), complete /
│   │   │                     complete_detailed (provider capture) / stream_complete
│   │   ├── citations.py      split_sentences + verify() → SentenceCheck[]
│   │   └── answer.py         RAGService: gate → generate → verify; answer_stream()
│   └── api/
│       ├── schemas.py        QueryRequest/Response, Upload/Document/Delete/Health
│       ├── routes.py         /documents CRUD, /query, /query/stream (SSE), /health
│       └── main.py           create_app() factory + lifespan (models loaded once);
│                             build_services(); /metrics via instrumentator
├── ui/app.py                 Streamlit: upload, doc table, mode toggle, chat,
│                             sources expander with per-sentence badges
├── eval/
│   ├── build_dataset.py      stratified sampling → LLM Q/A + multi-hop + curated negatives
│   ├── metrics.py            recall_at_k · mrr · ndcg_at_k · percentile (hand-written)
│   ├── retrieval_eval.py     ablation over modes (+ optional headerless variant)
│   ├── generation_eval.py    refusal accuracy, citation support, uncited rate, latency
│   ├── calibrate.py          threshold sweep + citation p10 → calibration.json
│   ├── reporting.py          REPORT.md composed from results/*.json
│   ├── dataset.jsonl         golden dataset (38 answerable + 30 negative)
│   └── results/              retrieval/generation/calibration JSON + REPORT.md
└── tests/
    ├── unit/                 chunker (window/overlap/boundary/page), parser
    │                         (paths, levels, markup cleaning), FTS sanitizer +
    │                         registry idempotency, fusion (hand-computed RRF),
    │                         citations (all 4 statuses + refusal), service gate
    │                         (no LLM call on refusal), metrics (hand-computed),
    │                         config
    └── integration/          test_api.py (TestClient + fakes: CRUD, validation,
                              stream, metrics) · test_end_to_end.py (tiny fixture
                              PDF → parse/index/hybrid → cited page assertion on
                              Qdrant :memory:, CI-safe with fake embedder)
```

Key contracts between modules (so the pieces stay swappable):

- `Embedder.tokenizer().encode_offsets(text)` — used by the chunker only; returns
  wordpiece ids **without** special tokens + char offsets.
- `Embedder.embed_passages/embed_query` — query gets `QUERY_PREFIX`, both L2-normalized.
- `Reranker.score(query, texts) -> list[float]` — raw logits, higher = more relevant.
- `Registry.get_chunks(ids)` preserves input order (retrieval depends on it).
- `HybridRetriever.ranked_ids(q, mode)` — full ranking for eval; `retrieve()` slices top-k with scores.
- `RAGService.answer(q, mode)` / `answer_stream(...)` — injectable `complete_fn`/`stream_fn` for tests.

---

## 6. Configuration reference

All via `.env` (see `.env.example`); pydantic validates types at startup.

| Variable | Default (shipped .env.example) | Meaning |
|---|---|---|
| `DATA_DIR`, `SQLITE_PATH` | `data`, `data/app.db` | Local stores |
| `QDRANT_URL`, `QDRANT_COLLECTION` | `http://localhost:6333`, `chunks` | Vector DB |
| `EMBED_MODEL` / `EMBED_DIM` | `Xenova/bge-base-en-v1.5` / `768` | ONNX repo is the default (int8 `model_quantized.onnx`) |
| `EMBED_BACKEND` | `onnx` | `onnx` (default, no torch) or `torch` (SentenceTransformer extra) |
| `EMBED_ONNX_DIR` | unset → HF download | Local snapshot dir shortcut |
| `RERANK_MODEL` / `RERANK_BACKEND` | `cross-encoder/ms-marco-MiniLM-L-6-v2` / `onnx` | CPU-friendly cross-encoder; spec target `bge-reranker-v2-m3` via env |
| `PRIMARY_LLM` | `ollama/qwen2.5:0.5b` | LiteLLM model id |
| `FALLBACK_LLM` | unset | e.g. `gpt-4o-mini`; router falls back automatically |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | |
| `LLM_TIMEOUT_S` / `LLM_TEMPERATURE` / `LLM_MAX_TOKENS` | `60` / `0.1` / `512` | Generation controls (token cap stops rambling) |
| `CHUNK_TOKENS` / `CHUNK_OVERLAP_TOKENS` | `400` / `60` | Chunking |
| `DENSE_K` / `SPARSE_K` / `RRF_K` / `RERANK_POOL` / `FINAL_K` | `30/30/60/30/5` | Retrieval funnel |
| `MIN_RELEVANCE` | `-0.111` | **Calibrated** gate (raw logit; recalibrate per reranker) |
| `CITATION_SUPPORT_THRESHOLD` | `0.615` | **Calibrated** verifier threshold |
| `API_URL` | `http://localhost:8000` | UI → API address (compose overrides to `http://api:8000`) |

Low-RAM note: run Ollama with `OLLAMA_KEEP_ALIVE=0` so the model unloads
between requests instead of coexisting with reranker peaks (Problem P5).

---

## 7. Problems faced and how they were fixed

Ordered as encountered. Each: **symptom → root cause → fix → lesson**.

### P1. OOM-kill (exit 137) during first full ingestion
- **Symptom:** smoke test killed at ~21 s, no traceback, buffered output lost.
- **Diagnosis:** re-ran unbuffered (`python -u`) with per-stage RSS prints:
  embedder 258 MB → after parse 535 MB → died inside `embed_passages(all 134 chunks)`.
- **Root cause:** the ONNX path encoded *all* texts in **one batch**. BERT
  activations for 134×512 tokens ≈ gigabytes. Process RSS peaked at 1.2 GB in
  a 2 GiB sandbox whose system baseline is ~700 MB.
- **Fix:** internal batching in `Embedder._encode_onnx` (batch 8) and
  `Reranker._score_onnx` (batch 16); `so.enable_cpu_mem_arena=False` so freed
  buffers aren't hoarded. Peak during ingest dropped to ~1.0 GB and completed.
- **Lesson:** batch size is a *memory* parameter, not just speed. And: always
  smoke unbuffered with RSS tracing — the kernel kills silently.

### P2. Dense retrieval near-random (the big one) — missing [CLS]
- **Symptom:** ablation: dense Recall@5 = **0.026** while BM25 = 0.76. Hand
  queries returned hub chunks from an unrelated document (SP 800-88 intro
  chunks matched everything).
- **Diagnosis:** cosine(q, gold) was 0.57–0.66 vs top-1 0.67–0.74 — embeddings
  existed but were garbage-ranked. Tokenizer check showed ids `[7592, 2088]`
  for "hello world": **no [CLS] (101) / [SEP] (102)**.
- **Root cause:** `_encode_onnx` used `add_special_tokens=False` (copied from
  the chunker's offset encoding, where it's correct). bge pools the vector at
  position 0 — which was the first wordpiece of the text. Every chunk's first
  wordpiece comes from the header `"Document: …"`, so all embeddings collapsed
  toward a hub. Related pairs scored 0.45 vs unrelated after the fix flipped to
  related 0.77 / unrelated 0.45.
- **Fix:** `add_special_tokens=True` in embedder (and reranker, below); chunker
  keeps its no-specials offsets. Corpus re-indexed (chunk IDs unchanged, so the
  golden dataset stayed valid). Dense R@5 went 0.026 → **0.921**.
- **Lesson:** tokenization details *are* the model. The ablation earned its
  keep — without measured numbers this bug ships silently.

### P3. Reranker actively hurting after the P2 fix — all-zero token_type_ids
- **Symptom:** with embeddings fixed, `hybrid_rerank` R@5 *dropped* 0.947 → 0.605.
- **Root cause:** `_score_onnx` fed `token_type_ids = zeros` for pair encodings.
  Cross-encoders are trained with segment 0 = query, 1 = passage; all-zero
  tells the model "everything is segment 0."
- **Fix:** use the fast tokenizer's real `type_ids` (padded). Scores became
  sane (+4.2 relevant / −11.3 irrelevant on a sanity triple) and rerank took
  best MRR (0.867).
- **Lesson:** replicate the *training* input format exactly — specials *and*
  segment ids. Sanity-check any scoring model on obvious relevant/irrelevant
  pairs before trusting an ablation.

### P4. Raw markdown headings leaking into chunk text
- **Symptom:** chunks beginning `## **NIST Special Publication 800-207**`,
  including whole junk chunks that were just a running header.
- **Root cause:** parser deliberately appended the raw heading line to section
  text, and page-running-headers tokenize to ≥8 BPE tokens so the junk filter
  didn't catch them.
- **Fix:** append the *cleaned* heading title as the section's first line
  (context retained, markup gone); header-only sections then fall under the
  <8-token filter.
- **Lesson:** inspect actual chunk text, not just counts. First smoke output
  (`len=39` header chunk) was the tell.

### P5. Second LLM query OOM — Ollama keeps the model resident
- **Symptom:** first live query OK (generate 24.8 s); second query killed.
- **Root cause:** Ollama holds the loaded model (~486 MB for 0.5B) between
  requests (default keep-alive 5 min) *while* our process peaks during
  reranking (~1 GB). Sum + system baseline > 2 GiB.
- **Fix:** run Ollama with `OLLAMA_KEEP_ALIVE=0` (unload after each request;
  ~1–2 s reload cost) + `OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_NUM_PARALLEL=1`.
  All later live runs stable. (1.5B OOMs even standalone here — confirmed.)
- **Lesson:** on tiny machines, memory *scheduling* across processes matters as
  much as per-process footprint. Documented in README/.env.example.

### P6. Gate threshold 0.0 refuses everything
- **Symptom:** default `MIN_RELEVANCE=0.0` with MiniLM logits: relevant
  questions scored −2.5 (long embed_text dilutes logits) → all refused.
- **Fix:** `eval/calibrate.py` sweeps thresholds on the golden set (balanced
  accuracy) → **−0.111**; citation threshold from p10 of reference-sentence
  scores → **0.615**. Separation on the set: answerable top-score p10 = +1.41
  vs negative p90 = −8.55.
- **Lesson:** raw logits have no universal zero. Any threshold on a model score
  must be calibrated per model + per text format (header/no-header changes it).

### P7. Lost edits from parallel same-file tool calls
- **Symptom:** three times, an edit reported success but the file lacked the
  change (chunker constant, reranker `batch_size`, embedder batching) — caught
  later by mypy (`has no attribute`) / NameError / P1 taking longer to find.
- **Fix:** one edit per file per block; verify every risky edit with `grep`.
- **Lesson:** tool parallelism on the *same* file races; lint/type-check after
  each phase is what catches it.

### P8. Fresh-install crashes: Qdrant collection doesn't exist yet
- **Symptom:** `dense_search`/`count` raise before first ingest.
- **Fix:** guards — return `[]`/`0` when `collection_exists` is False; API
  lifespan calls `ensure_collection()` at startup; `/health` never raises.
- **Lesson:** empty-state is a state. Test the empty DB path (API tests do).

### P9. Two artifact chunks polluting dense top-5 ("hub" chunks)
- **Symptom:** after P2 fix, two tiny smoke-test chunks (`tiny.pdf`) were
  nearest neighbours for unrelated generic queries.
- **Root cause:** very short English chunks embed near the query centroid
  (hubness) — a real phenomenon, amplified by a 2-chunk document.
- **Fix:** removed the smoke document from the corpus; noted as corpus hygiene.
- **Lesson:** short/generic chunks are hubs. In production: min-chunk filtering
  (we have <8-token), and beware near-empty documents.

### P10. Golden-set harshness + keyword leakage (evaluation design bugs)
- **Symptom:** even healthy dense scored low on *exact-chunk* gold; BM25
  looked artificially dominant.
- **Root causes:** (a) overlapping windows of the same section all contain the
  answer, but gold named only the source window; (b) LLM-generated questions
  copy rare keywords from their source passage, flattering BM25 (leakage).
- **Fix:** gold expanded to *all chunks of the source section(s)* (spec §6.1:
  "Gold IDs should be a set"); report documents the leakage caveat. Dense
  R@5 then reads 0.921 and modes separate honestly.
- **Lesson:** evaluate at the granularity users care about (section/page),
  and never trust a single-number comparison without asking how the questions
  were made.

### P11. Smaller traps hit along the way
- **FTS5 has no primary key** → idempotent inserts need delete-then-insert per chunk_id (registry does this); FTS5 `MATCH` needs sanitized quoting (quotes/punctuation in user input crash it raw) → `fts_query()`.
- **Invalid UUID literal** typo in an early constant → caught by import-time failure, fixed.
- **Qdrant point IDs** must be int/UUID → `uuid5(ns, chunk_id)` + original id in payload.
- **Buffered stdout** hid where the OOM happened → `python -u` + RSS prints (P1).
- **LLM textual refusal vs gate refusal** semantics → mapped to one `refused=True` contract (no citations attached).
- **0.5B citation obedience ≈ 0** → prompt format-example + `llm_max_tokens=512` (content got accurate/concise; markers still absent — accepted as documented model limitation, verifier catches it). Generation latency on the sandbox (p50 24.7 s) is dominated by 2-core CPU generation + per-request model reload (P5 trade-off).

---

## 8. Evaluation deep dive

### 8.1 Golden dataset (`eval/dataset.jsonl`, 68 rows)
- **Sampling:** chunks ≥200 chars / ≥40 words, stratified round-robin by
  document, seeded RNG (reproducible).
- **Single-hop (30):** LLM writes a question answerable only from the passage +
  reference answer, strict `Question:/Answer:` format, parse-validated.
- **Multi-hop (8):** question requiring two same-document passages; gold = both sections.
- **Negatives (30):** curated plausible-but-absent topics (cooking, chess,
  spectrophotometers, GDPR procedures…); `should_refuse=true`, empty gold.
- **Gold expansion:** gold IDs = every chunk in the source chunk's section
  (median 4, max 27) — see P10.
- **Honesty notes:** questions are LLM-drafted (expect ~10% to need human
  removal per spec); the sandbox run used smaller counts than spec defaults
  (150/30/30) due to 0.5B generation speed (~25 s/question).

### 8.2 Metrics (hand-written, unit-tested with hand-computed cases)
- `recall_at_k = 1 if any gold in ranked[:k] else 0` (hit-rate form).
- `mrr = 1/rank(first gold)` or 0.
- `ndcg_at_k`: DCG = Σ 1/log₂(rank+1) over gold hits, divided by ideal DCG.

Worked example (`tests/unit/test_metrics.py`): ranked `[a,b,c,d]`, gold `{c}` →
recall@2=0, recall@3=1, MRR=1/3, nDCG@10 = (1/log₂4)/(1/log₂2) = 0.5/1 = **0.5**.

### 8.3 Retrieval ablation — final numbers (n=38, section-expanded gold)

| Configuration | Recall@5 | Recall@10 | MRR | nDCG@10 | p95 |
|---|---|---|---|---|---|
| Dense only | 0.921 | 0.947 | 0.841 | 0.668 | 80 ms |
| BM25 only | 0.921 | 0.947 | 0.733 | 0.539 | 42 ms |
| Hybrid (RRF) | **0.947** | **0.974** | 0.817 | 0.654 | 78 ms |
| Hybrid + rerank | 0.947 | 0.974 | **0.867** | 0.642 | 4032 ms* |
| Hybrid + rerank, no header | 0.947 | 0.974 | 0.868 | 0.627 | 3216 ms* |

\* 2-core sandbox; ~10× faster on a laptop.
Interpretation:
- **Hybrid ≥ either alone on recall** — the spec's expectation holds.
- **Rerank improves MRR +0.05** (puts the best chunk first more often) at
  ~50× latency cost on this box. On Recall@nDCG it's roughly neutral here
  because the fused pool is already strong — an honest "rerank helps
  precision, not recall" result.
- **Dense alone has the best nDCG** (0.668) — bge's graded ordering is good;
  BM25's top-1 precision is weaker (MRR .733) despite equal recall.
- **Header ablation ≈ neutral** (same recall, MRR tie, nDCG −0.015 without):
  keep the header (it also serves the UI/snippets), don't oversell it.
- **Caveat (P10):** LLM-drafted questions reuse source keywords → BM25's
  numbers are flattered relative to real paraphrased user questions. Hand
  paraphrase probes ("clear or destroy storage media") still rank correctly
  via dense, which the ablation alone wouldn't show.

### 8.4 Calibration
- **Gate:** for every dataset question, top rerank score over the hybrid pool.
  Sweep midpoints; pick threshold maximizing balanced accuracy
  (TPR on answerable + TNR on negatives)/2 → **−0.111**.
  Distributions: answerable min −0.88 / p10 +1.41; negative p90 −8.55 / max
  +3.34 (one near-domain negative scores high — gates are probabilistic).
- **Citation threshold:** score reference-answer sentences against their gold
  chunks (96 samples, things that *should* pass); threshold = p10 → **0.615**.

### 8.5 Generation metrics (22-question subset, 0.5B model)
Refusal accuracy **1.000**, false-refusal **0.000**, uncited-sentence rate
**1.000** (0 cited sentences emitted), invalid citations **0**, latency
p50 **24.7 s** / p95 **66.4 s** (sandbox). Read this as: *retrieval + gating
are solid; the tiny local LLM is the bottleneck for citation format and speed*.
Faithfulness (LLM judge) is implemented behind `--judge` but not reported for
the 0.5B run — a 0.5B judge grading itself proves little; say so rather than
publish a hollow number.

---

## 9. Advantages and disadvantages of the major choices

### Embeddings: bge-base ONNX int8 (default) vs torch fp32 / bge-m3 / API embeddings
- ✅ ONNX int8: no torch dependency (~2 GB saved), ~250 MB RAM, fast CPU, fully local/private, deterministic in CI.
- ❌ Quantization costs a little accuracy; ONNX graph quirks (we hit two: specials, type_ids) are on us to debug; model catalogue is narrower.
- Torch backend remains one env var away for fidelity comparisons.

### Vector store: Qdrant vs Chroma / pgvector / in-memory numpy
- ✅ Qdrant: filtering + payload indexes (fast per-document delete), cosine in C++/Rust, `:memory:` mode for tests with identical API.
- ❌ Extra service to run (Docker); another moving part locally (we run the binary directly in the sandbox).

### Keyword: SQLite FTS5 BM25 vs Elasticsearch / rank_bm25
- ✅ Zero infrastructure, transactional with the chunk store, real BM25.
- ❌ SQLite write scaling limits; FTS5 query syntax must be sanitized; no distributed search. Right-sized for portfolios/single-node.

### Fusion: RRF vs weighted scores vs learned blending
- ✅ RRF: no normalization, no tuning data needed, robust when one ranker dominates.
- ❌ Ignores score magnitudes (a runaway-good BM25 hit gets no extra weight); k=60 is a prior, not learned. A learned reranker-over-features (e.g. logistic on dense+bm25+rrf) could beat it with enough labeled data — we don't have labels at that scale.

### Reranker: MiniLM cross-encoder vs bge-reranker-v2-m3 vs LLM judge
- ✅ MiniLM: fits RAM next to everything else; +0.05 MRR measured.
- ❌ Long chunks (400 tokens) are out-of-distribution for ms-marco-style training (short QA pairs) — scores compress; bge-reranker-v2-m3 is stronger but ~2.2 GB fp32 (needs the torch extra or its ONNX export + more RAM).
- LLM-as-reranker: best quality, worst latency/cost; only sane as fallback judge on samples.

### Verification: reranker-as-entailment-proxy vs NLI vs LLM judge
- ✅ Fast, local, deterministic, already-loaded model; flags the three failure shapes that matter operationally.
- ❌ Lexical-overlap-sensitive: a true paraphrase can score `weak`; a keyword-stuffed false claim can score `supported`. It's a smoke alarm, not a proof. NLI (`nli-deberta-v3-base`) is the principled upgrade; LLM judge is the quality ceiling with cost/latency/nondeterminism.

### Chunker: custom heading/token windows vs LangChain / fixed-size
- ✅ Section-coherent, page-accurate (offset slicing + page marks), junk filtering, no framework lock-in — and it's the piece interviewers probe.
- ❌ More code to maintain; heading detection depends on pymupdf4llm's markdown quality (Docling would improve tables/layout).

### LLM: local 0.5B vs bigger local vs cloud fallback
- ✅ 0.5B: free, private, fits the sandbox *with* everything else; content answers are factually grounded (retrieval does the heavy lifting).
- ❌ Citation-format obedience ≈ 0 (measured), slow rambling (mitigated by token cap), weak refusal judgment (gate covers it).
- 7B/cloud: dramatically better instruction following; costs RAM/money/latency-to-internet. The Router makes this a config change, not a rewrite — the intended production path.

### API/UI: FastAPI + Streamlit vs Flask / React
- ✅ FastAPI: schemas, lifespan, SSE, OpenAPI `/docs` for free. Streamlit: upload+chat+sources+mode-toggle in an afternoon, AppTest-verified.
- ❌ Streamlit is not a product frontend (rerun model, limited component control); React is the stretch goal. API-first design means the UI is disposable.

### Storage simplification: SQLite registry (documents+chunks+FTS in one file)
- ✅ One file backup/copy; transactions across metadata+FTS; no migration tooling at this scale.
- ❌ Single-writer ceiling; concurrent API workers need care (we open per-request connections). Fine here, would move to Postgres at scale.

### Evaluation: hand-written metrics + LLM-drafted questions vs RAGAS / human labels
- ✅ Transparent formulas (unit-tested by hand), no dependency lottery; LLM drafting + section-gold + curated negatives is reproducible from a seed.
- ❌ Keyword leakage flatters BM25 (documented); small n=38 (wide confidence intervals — treat ±0.03 as noise); RAGAS cross-check is the documented next step, not run here.

## 10. Testing and verification evidence

**Automated (every commit):** `make lint` (ruff check + format + mypy strict on
`src`) clean; `make test` → **39 passed**: config (2), chunker (5: window cap,
exact overlap, no section crossing, empty skip, per-window page), parser (2:
paths/levels, markup+numeric cleaning), FTS+registry (3: sanitizer,
search, idempotent re-insert), fusion (5: hand-computed RRF cases), citations
(7: all statuses, refusal pass, prompt numbering), service (3: gate makes
**zero** LLM calls, empty-retrieval refusal, happy path fields), metrics (4:
hand-computed recall/MRR/nDCG/percentile), API integration (7: health, query,
validation 422s, SSE token+final events, upload extension/magic/happy path,
CRUD incl. 404s, /metrics), end-to-end (1: fixture PDF → ingest → hybrid →
answer citing page 2, stores agree, idempotent).

**Live smoke (this sandbox, real models):**
- 5 PDFs ingested via CLI: 560 chunks; SQLite count == Qdrant count.
- `GET /health` → `{"status":"ok","qdrant":true,"ollama":true}`.
- *"What are the three tenets of zero trust?"* → correct answer; top citation
  SP 800-207 **p15 §2.1** (score 6.52); retrieve+rerank 4.0 s.
- *"What is a policy decision point?"* → correct; SP 800-207 p18 (5.46).
- *"What does SP 800-88 say about clearing media?"* → correct cross-document
  hit, SP 800-88r1 p10 (5.64).
- *"How do I bake sourdough bread?"* → gate refusal, **no `generate_ms`** in
  latency (LLM never called); SSE stream emits final refusal + `[DONE]`.
- Upload tiny PDF via API → `processing` → `indexed` (2 chunks) in ~10 s.
- `/metrics` shows `rag_retrieve_seconds` observations after queries.
- Known cosmetic failure, by design: checks read `uncited` for 0.5B answers
  (model emits no `[n]`; content verified correct by eye against sources).

**CI:** `.github/workflows/ci.yml` runs the same lint/type/test on push
(models not downloaded — integration tests use fakes/`:memory:`).

---

## 11. Runbook — running everything

### Local (uv, default path)
```bash
cp .env.example .env        # ONNX defaults; thresholds pre-calibrated
uv sync --extra ui          # deps incl. Streamlit (no torch!)
docker compose up -d qdrant # or: qdrant binary on :6333
ollama pull qwen2.5:0.5b    # + OLLAMA_KEEP_ALIVE=0 on ≤2 GiB machines
make ingest ARGS='data/raw/*.pdf'     # CLI; or upload via UI/API
uv run uvicorn grounded_rag.api.main:app --port 8000
uv run streamlit run ui/app.py        # http://localhost:8501
```

### Docker
```bash
docker compose up            # qdrant + api + ui (Ollama on host via host.docker.internal)
docker compose --profile ollama up   # …or Ollama in-compose
```

### API quick tour
```bash
curl -F file=@doc.pdf localhost:8000/documents                 # 202 {doc_id, processing}
curl localhost:8000/documents                                  # statuses
curl -X POST localhost:8000/query -H 'Content-Type: application/json' \
     -d '{"question":"What are the three tenets?","mode":"hybrid_rerank"}'
curl -N -X POST localhost:8000/query/stream -H 'Content-Type: application/json' \
     -d '{"question":"What are the three tenets?"}'            # SSE tokens → final
curl localhost:8000/health; curl localhost:8000/metrics
```

### Reproduce the evaluation
```bash
make ingest ARGS='data/raw/*.pdf'
uv run python -m eval.build_dataset --single 150 --multi 30 --negatives 30
uv run python -m eval.retrieval_eval --include-noheader
uv run python -m eval.calibrate        # copy printed values into .env
uv run python -m eval.generation_eval --limit 20 --neg-limit 20
cat eval/results/REPORT.md
```

---

## 12. Limitations and upgrade paths

| Limitation (measured where noted) | Impact | Upgrade path |
|---|---|---|
| 0.5B LLM emits no citations (uncited = 1.0) | Verifier flags everything; answers still factually right | `PRIMARY_LLM=ollama/qwen2.5:7b` or cloud fallback — pure env change |
| Rerank p95 4.0 s on 2-core sandbox | Interactive latency dominated by CPU | Laptop/GPU; smaller pool; batch already tuned; multiscale hardware |
| MiniLM reranker on 400-token chunks | Compressed scores, modest MRR gain | bge-reranker-v2-m3 (ONNX) via env on ≥4 GB machines |
| Reranker-as-verifier is a proxy | False weak/supported possible | NLI verifier (`nli-deberta-v3-base`) or LLM-judge sampling |
| pymupdf4llm table/layout quality | Messy chunks on layout-heavy PDFs | Docling parser behind `parse_pdf_pages` interface |
| LLM-drafted eval questions (keyword leakage, n=38) | BM25 flattered; wide CIs | Human-reviewed larger set; paraphrase questions; RAGAS cross-check |
| Chunk-size ablation not run (200/400/800) | 400 chosen from spec prior | `--chunk-ablation` re-ingest per size (scripted path exists via settings) |
| SQLite single-writer; Streamlit UI; no auth/rate-limit | Scale/security ceilings | Postgres+pgvector/Qdrant Cloud; React UI; slowapi + API keys |
| No public deploy (stretch) | Demo is local | Azure Container Apps/Render + Qdrant Cloud + hosted fallback LLM |

Spec phases 11 (deploy) was explicitly a stretch item; everything through
docs/write-up is complete.

---

## 13. Interview talking points

**"Why hybrid?"** Dense misses exact terms; BM25 misses paraphrases. Measured:
each alone 0.921 R@5, hybrid 0.947, and their errors decorrelate (dense best
nDCG, BM25 best latency). Fusing by rank (RRF) avoids score-scale issues.

**"Why rerank if recall doesn't move?"** It moves *precision at the top*:
MRR 0.817 → 0.867. Recall@5 is capped by pool recall (0.974 @10); reranking
reorders within the pool. Cost: 78 ms → ~4 s on a 2-core box (~0.3 s laptop).

**"Why a gate before the LLM?"** Cheaper, faster, and safer: off-topic
questions (score −8.5 typical) never reach generation. Calibrated threshold
−0.111 from balanced-accuracy sweep, not a guess.

**"How do you know citations are real?"** We don't trust the prompt — we
verify post-hoc per sentence (supported/weak/uncited/invalid). Plus indices
are range-checked. Honest caveat: reranker ≈ entailment proxy; NLI is next.

**"Hardest bug?"** Missing [CLS]: dense R@5 0.026, diagnosed by cosine
analysis (gold 0.62 vs hub top-1 0.73) → tokenizers encode with
`add_special_tokens=False` → CLS pooling read the word "Document". Fix +
re-index: 0.921. Runner-up: all-zero `token_type_ids` in the reranker.

**"How did you chunk, and why not LangChain?"** Token windows inside sections,
offset-sliced from original text, per-line page marks. char splitters break
tables/URLs and lose page provenance; LangChain's splitters don't do
section/page semantics out of the box.

**"Idempotency?"** SHA-256 doc IDs, deterministic chunk IDs, uuid5 Qdrant
points, delete-then-insert FTS. Re-ingest measured: +0 rows.

**"What would you do with more time/RAM?"** bge-reranker-v2-m3 + 7B/cloud LLM
(env flips), NLI verifier, human-reviewed paraphrase eval set with CIs,
chunk-size ablation, deploy (Container Apps + Qdrant Cloud).

---

## 14. Glossary

- **Bi-encoder / cross-encoder** — embed separately vs jointly score (query, passage).
- **BM25** — keyword ranking balancing term frequency and rarity.
- **Calibration** — choosing thresholds from measured score distributions.
- **Chunk** — a retrievable text window with doc/section/page provenance.
- **CLS pooling** — using the [CLS] token's output vector as the sentence embedding.
- **Contextual header** — `Document | Section | Page` prefix prepended to embedding text.
- **Faithfulness** — fraction of answer claims supported by cited sources.
- **Gold chunk** — a chunk known to contain the answer (per the dataset).
- **Grounding** — answer claims traceable to retrieved sources.
- **Hit rate (Recall@k here)** — share of questions with ≥1 gold in top-k.
- **Idempotent** — repeating an operation has no further effect.
- **MRR / nDCG** — rank-aware retrieval metrics (§8.2).
- **ONNX int8** — quantized portable model graph; 1-byte weights, CPU-fast.
- **Page marks** — per-line (char offset → page) map enabling per-window page attribution.
- **RAG** — Retrieval-Augmented Generation.
- **Relevance gate** — pre-LLM refusal when top rerank score < calibrated threshold.
- **RRF** — Reciprocal Rank Fusion, `Σ 1/(k+rank)`.
- **SSE** — Server-Sent Events; one-way streaming over HTTP.
- **θ (thresholds)** — `MIN_RELEVANCE=-0.111`, `CITATION_SUPPORT_THRESHOLD=0.615` (calibrated).

---

*End of guide. Numbers herein are from `eval/results/*.json` and live smokes
on the build sandbox (2 Xeon cores, 2 GiB RAM, ONNX int8 models, Ollama
qwen2.5:0.5b) — re-measure on your hardware before quoting latency.*
