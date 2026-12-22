"""Embedding wrapper.

Default backend is ONNX Runtime (int8) for fast CPU inference. A torch/SentenceTransformer
backend is available via ``EMBED_BACKEND=torch`` for capable hardware.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np

try:
    from tokenizers import Tokenizer as _HfTokenizer
except Exception:  # pragma: no cover - optional dependency
    _HfTokenizer = None  # type: ignore

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class TokenEncoder(Protocol):
    def encode_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]: ...


def _resolve_model_dir(onnx_dir: str | None, repo_id: str) -> Path:
    if onnx_dir:
        p = Path(onnx_dir)
        if p.exists():
            return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id))


def _find_onnx(model_dir: Path, prefer: str | None = None) -> Path:
    files = sorted(model_dir.rglob("*.onnx"))
    if not files:
        raise FileNotFoundError(f"No ONNX model found under {model_dir}")
    if prefer:
        for f in files:
            if prefer in f.name:
                return f
    return files[0]


def _find_tokenizer(model_dir: Path) -> Path:
    files = list(model_dir.rglob("tokenizer.json"))
    if not files:
        raise FileNotFoundError(f"No tokenizer.json found under {model_dir}")
    return files[0]


def _load_hf_tokenizer(model_dir: Path) -> Any:
    if _HfTokenizer is None:
        raise RuntimeError("The 'tokenizers' package is required for the ONNX backend.")
    return _HfTokenizer.from_file(str(_find_tokenizer(model_dir)))


class FastTokenizer:
    """Thin wrapper around a fast HuggingFace tokenizer exposing char-offset encoding."""

    def __init__(self, hf_tokenizer: Any) -> None:
        self._tok = hf_tokenizer

    def encode_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        enc = self._tok.encode(text, add_special_tokens=False)
        return list(enc.ids), [(s, e) for s, e in enc.offsets]


class Embedder:
    def __init__(
        self,
        model_name: str,
        backend: str = "onnx",
        onnx_dir: str | None = None,
        dim: int = 768,
        max_length: int = 512,
        batch_size: int = 8,
    ) -> None:
        self.model_name = model_name
        self.backend = backend
        self.dim = dim
        self.max_length = max_length
        self.batch_size = batch_size
        self._onnx_dir = _resolve_model_dir(onnx_dir, model_name)
        self._sess: Any = None
        self._tokenizer: Any = None
        self._st: Any = None
        if backend == "onnx":
            self._tokenizer = FastTokenizer(_load_hf_tokenizer(self._onnx_dir))
            self._sess = self._load_onnx(_find_onnx(self._onnx_dir))
        else:
            self._load_torch()

    # ── public API ──────────────────────────────────────────
    def tokenizer(self) -> TokenEncoder:
        return self._tokenizer

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        if self.backend == "onnx":
            return self._encode_onnx(texts, "").tolist()
        return [list(map(float, v)) for v in self._encode_torch(texts, "")]

    def embed_query(self, q: str) -> list[float]:
        if self.backend == "onnx":
            return self._encode_onnx([q], QUERY_PREFIX)[0].tolist()
        return [float(x) for x in self._encode_torch([q], QUERY_PREFIX)[0]]

    # ── ONNX ────────────────────────────────────────────────
    def _load_onnx(self, onnx_path: Path) -> Any:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False  # don't hoard freed buffers on small machines
        return ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])

    def _encode_onnx(self, texts: list[str], prefix: str) -> np.ndarray:
        assert self._sess is not None and self._tokenizer is not None
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        names = {i.name for i in self._sess.get_inputs()}
        parts: list[np.ndarray] = []
        # Batch internally: one huge batch (e.g. every chunk of a document) blows up
        # activation memory and gets the process OOM-killed on small machines.
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            # add_special_tokens=True is ESSENTIAL: bge pooling reads the [CLS] vector
            # (out[:, 0]); without specials position 0 is the first wordpiece of the
            # text (every chunk starts with "Document:") and embeddings collapse
            # into hub-like near-duplicates. (The chunker uses the no-specials
            # offset encoding separately.)
            encs = [
                self._tokenizer._tok.encode(prefix + t, add_special_tokens=True) for t in batch
            ]
            max_len = min(max((len(e.ids) for e in encs), default=0), self.max_length)
            if max_len == 0:
                parts.append(np.zeros((len(batch), self.dim), dtype=np.float32))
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
            type_ids = np.zeros_like(input_ids)
            feed = {"input_ids": input_ids, "attention_mask": attn, "token_type_ids": type_ids}
            feed = {k: v for k, v in feed.items() if k in names}
            out = self._sess.run(None, feed)[0]
            emb = np.asarray(out[:, 0, :], dtype=np.float32)  # CLS pooling
            norm = np.linalg.norm(emb, axis=1, keepdims=True)
            norm[norm == 0] = 1.0
            parts.append(emb / norm)
        return np.concatenate(parts, axis=0)

    # ── torch ───────────────────────────────────────────────
    def _load_torch(self) -> None:
        from sentence_transformers import SentenceTransformer

        self._st = SentenceTransformer(self.model_name)
        self._tokenizer = FastTokenizer(self._st.tokenizer)

    def _encode_torch(self, texts: list[str], prefix: str) -> np.ndarray:
        assert self._st is not None
        return self._st.encode(  # type: ignore[attr-defined]
            [prefix + t for t in texts], normalize_embeddings=True, batch_size=32
        )
