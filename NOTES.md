# Grounded RAG — Build Notes & Decisions

## Hardware reality (the sandbox this is built and tested on)
- Debian, 2× Xeon (AVX512-VNNI), **1982 MB RAM, no swap**. ~1224 MB free when idle.
- No Docker/root; Qdrant + Ollama run as background processes. Models live in `/var/tmp/rag`.
- This box is RAM/latency constrained; the "p95 < 5s" generation target is **not** met here
  (small Ollama models generate at 6–13 tok/s → 10–25s for a cited answer). Documented as a
  hardware constraint; a capable machine or the cloud fallback meets it.

## Benchmark results (measured 2026-12-22)
Embedding (load + 30 passages, 290-tok each):
- bge-base **ONNX int8** (`Xenova/bge-base-en-v1.5`): load 0.5s, **232 ms / 30 passages**,
  seqlen 512, RSS ~520 MB.  ✅ default
- bge-base torch (`BAAI/bge-base-en-v1.5`): load 11.8s, 0.8s/30, RSS ~442 MB. (optional)

Reranking (30 query/passage pairs):
- MiniLM **ONNX int8** (`cross-encoder/ms-marco-MiniLM-L-6-v2`, avx512_vnni): **72 ms/pair →
  ~2.2s/30**, RSS ~368 MB. ✅ default
- same, avx2 quint8: 104 ms/pair.
- `bge-reranker-v2-m3` ONNX int8: 760 ms/pair → **~22.7s/30**, RSS ~992 MB. ❌ too slow/RAM-heavy
  for this box (the spec's headline reranker; documented upgrade for capable machines).

LLM (Ollama CPU):
- `qwen2.5:0.5b`: gen 12.5 tok/s, cold load 31s.
- `qwen2.5:1.5b`: gen 6.3 tok/s, warm load 3s. ✅ better quality, but 1191 MB resident.
- With both ONNX models resident (~888 MB) only `0.5b` (531 MB) fits alongside in 2 GB.
  `1.5b` fits only with short Ollama keep-alive and is borderline. Default in `.env` = `0.5b`
  for guaranteed runnability here; README documents `1.5b`/`7b` upgrades.

## Model decision
- Embedder: `Xenova/bge-base-en-v1.5` (ONNX int8), `embed_backend=onnx`. torch path kept.
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` (ONNX int8), `rerank_backend=onnx`.
  `bge-reranker-v2-m3` selectable via settings for capable hardware (spec target).
- LLM: `ollama/qwen2.5:0.5b` default (this box); `1.5b`/`7b` documented upgrade.

## Loader strategy
- `EMBED_ONNX_DIR` / `RERANK_ONNX_DIR` (optional) point at a dir containing `tokenizer.json`
  and `**/*.onnx` (works with an HF snapshot dir). If unset, files are pulled from HF via
  `huggingface_hub` (repo id from `*_MODEL`). Keeps the repo portable for strangers.
- Chunking slices the **original** text by tokenizer char offsets (never `decode(encode(text))`,
  which lowercases and mangles `$1,250.50`, tables, URLs).

## Known spec gaps to handle while building (from earlier analysis)
- `page` is only the section's first page → track page per window.
- Ablation needs BM25-only and dense-only; `retrieve()` needs use_dense/use_sparse/use_rerank flags.
  nDCG@10 needs 10 results while final_k=5 → return a separate ranked list for eval.
- `SENT_SPLIT` regex splits before `[` → detach citations; fixed.
- Refusal written by LLM leaves `refused=False`; pass `top_k` through to `answer()`.
- Dockerfile must copy `ui/`; `uv sync` must run before `src` copy; Linux needs `extra_hosts`
  for host.docker.internal; add the missing ollama profile service.
- SQLite connection shared across FastAPI threads → use a connection per request (or check_same_thread=False + WAL).
- bge-base/MiniLM truncate at 512 tokens → the 800-token chunk ablation is truncated; document.

## Phase status
- Phase 0: in progress (this file + scaffolding).
- Phases 1–12: pending.
