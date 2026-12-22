"""Cross-encoder reranker wrapper (ONNX Runtime default; torch/SentenceTransformer optional).

The ONNX models return raw logits, so relevance comparisons use those directly. When the
torch backend is selected we force an identity activation so the scores are also logits
(matching the ONNX behaviour and keeping the calibration thresholds consistent).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from grounded_rag.retrieval.embedder import (
    FastTokenizer,
    _find_onnx,
    _load_hf_tokenizer,
    _resolve_model_dir,
)


class Reranker:
    def __init__(
        self,
        model_name: str,
        backend: str = "onnx",
        onnx_dir: str | None = None,
        prefer_onnx: str | None = "qint8_avx512",
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.backend = backend
        self.batch_size = batch_size
        self._onnx_dir = _resolve_model_dir(onnx_dir, model_name)
        self._sess: Any = None
        self._tokenizer: Any = None
        self._ce: Any = None
        if backend == "onnx":
            self._tokenizer = FastTokenizer(_load_hf_tokenizer(self._onnx_dir))
            self._sess = self._load_onnx(_find_onnx(self._onnx_dir, prefer=prefer_onnx))
        else:
            self._load_torch()

    def score(self, query: str, texts: list[str]) -> list[float]:
        if self.backend == "onnx":
            return self._score_onnx(query, texts)
        return self._score_torch(query, texts)

    def _load_onnx(self, onnx_path: Path) -> Any:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False  # don't hoard freed buffers on small machines
        return ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])

    def _score_onnx(self, query: str, texts: list[str]) -> list[float]:
        assert self._sess is not None and self._tokenizer is not None
        if not texts:
            return []
        names = {i.name for i in self._sess.get_inputs()}
        scores: list[float] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            # Cross-encoders are trained with [CLS] query [SEP] passage [SEP];
            # omitting special tokens measurably degrades relevance scores.
            encs = [self._tokenizer._tok.encode(query, t, add_special_tokens=True) for t in batch]
            max_len = min(max((len(e.ids) for e in encs), default=0), 512)
            if max_len == 0:
                scores.extend(0.0 for _ in batch)
                continue
            input_ids = np.array(
                [e.ids[:max_len] + [0] * (max_len - len(e.ids[:max_len])) for e in encs],
                dtype=np.int64,
            )
            attn = np.array(
                [
                    e.attention_mask[:max_len] + [0] * (max_len - len(e.attention_mask[:max_len]))
                    for e in encs
                ],
                dtype=np.int64,
            )
            # Pair encodings carry real segment ids (0 = query, 1 = passage);
            # feeding all-zero type ids corrupts cross-encoder scoring.
            type_ids = np.array(
                [
                    e.type_ids[:max_len] + [0] * (max_len - len(e.type_ids[:max_len]))
                    for e in encs
                ],
                dtype=np.int64,
            )
            feed = {"input_ids": input_ids, "attention_mask": attn, "token_type_ids": type_ids}
            feed = {k: v for k, v in feed.items() if k in names}
            out = self._sess.run(None, feed)[0]
            scores.extend(np.asarray(out, dtype=np.float32).reshape(-1).astype(float).tolist())
        return scores

    def _load_torch(self) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        self._ce = CrossEncoder(
            self.model_name,
            backend="torch",
            model_kwargs={"activation_fn": torch.nn.Identity()},
        )
        self._tokenizer = FastTokenizer(self._ce.tokenizer)

    def _score_torch(self, query: str, texts: list[str]) -> list[float]:
        assert self._ce is not None
        pairs = [(query, t) for t in texts]
        scores = self._ce.predict(pairs, batch_size=16)  # type: ignore[attr-defined]
        return [float(s) for s in scores]
