"""Qdrant vector store wrapper (dense cosine vectors).

Point IDs must be UUIDs, so each deterministic ``chunk_id`` is hashed with uuid5 and the
original id is carried in the payload. A payload index on ``doc_id`` keeps document-scoped
deletes cheap.
"""

from __future__ import annotations

import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from grounded_rag.models import Chunk

_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00cf4a481625")


def point_id(chunk_id: str) -> uuid.UUID:
    return uuid.uuid5(_NAMESPACE, chunk_id)


class VectorStore:
    def __init__(self, url: str, collection: str, dim: int) -> None:
        self.url = url
        self.collection = collection
        self.dim = dim
        self._client: QdrantClient | None = None

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            if self.url in (":memory:", "memory"):
                self._client = QdrantClient(":memory:")
            else:
                self._client = QdrantClient(url=self.url)
        return self._client

    def ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            )
        self.client.create_payload_index(
            self.collection, "doc_id", field_schema=PayloadSchemaType.KEYWORD
        )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        points = [
            PointStruct(
                id=point_id(c.chunk_id),
                vector=v,
                payload={"chunk_id": c.chunk_id, "doc_id": c.doc_id, "doc_name": c.doc_name},
            )
            for c, v in zip(chunks, vectors, strict=True)
        ]
        self.client.upsert(self.collection, points=points)

    def dense_search(self, vector: list[float], k: int) -> list[tuple[str, float]]:
        if not self.client.collection_exists(self.collection):
            return []
        res = self.client.query_points(
            collection_name=self.collection, query=vector, limit=k, with_payload=True
        ).points
        out: list[tuple[str, float]] = []
        for p in res:
            cid = (p.payload or {}).get("chunk_id")
            if cid is not None:
                out.append((cid, float(p.score)))
        return out

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return int(self.client.count(self.collection).count)

    def delete_document(self, doc_id: str) -> None:
        self.client.delete(
            self.collection,
            points_selector=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
        )
