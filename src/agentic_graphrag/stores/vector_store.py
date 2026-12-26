"""Qdrant VectorStore implementation."""

from __future__ import annotations

from typing import Any
from uuid import NAMESPACE_URL, uuid5

from agentic_graphrag.core.ports.stores import ChunkRecord
from agentic_graphrag.core.tenancy import scoped_id, tenant_matches
from agentic_graphrag.stores.metadata_filter import (
    build_qdrant_filter,
    metadata_matches,
    validate_filters,
)


class QdrantVectorStore:
    def __init__(self, url: str, collection: str) -> None:
        from qdrant_client import QdrantClient

        self._client = QdrantClient(url=url)
        self._collection = collection
        self._dim: int | None = None

    def ping(self) -> None:
        """Raise if Qdrant is unreachable (used by the factory to fail fast)."""
        self._client.get_collections()

    def ensure_collection(self, dim: int) -> None:
        from qdrant_client.http import models as qm

        self._dim = dim
        names = {c.name for c in self._client.get_collections().collections}
        if self._collection not in names:
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE),
            )

    def upsert(self, chunks: list[ChunkRecord]) -> int:
        from qdrant_client.http import models as qm

        if not chunks:
            return 0
        points = []
        for ch in chunks:
            if not ch.embedding:
                raise ValueError(f"Chunk {ch.chunk_id} missing embedding")
            if self._dim is None:
                self.ensure_collection(len(ch.embedding))
            point_id = str(uuid5(NAMESPACE_URL, scoped_id(ch.tenant_id, ch.chunk_id)))
            points.append(
                qm.PointStruct(
                    id=point_id,
                    vector=ch.embedding,
                    payload={
                        "chunk_id": ch.chunk_id,
                        "doc_id": ch.doc_id,
                        "text": ch.text,
                        "index": ch.index,
                        "metadata": ch.metadata or {},
                        "tenant_id": ch.tenant_id,
                    },
                )
            )
        self._client.upsert(collection_name=self._collection, points=points)
        return len(points)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        *,
        tenant_id: str | None = None,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[tuple[ChunkRecord, float]]:
        query_filter = build_qdrant_filter(tenant_id, filters)
        query_kwargs: dict[str, Any] = {
            "collection_name": self._collection,
            "query": query_vector,
            "query_filter": query_filter,
            "limit": top_k,
        }
        if score_threshold is not None:
            query_kwargs["score_threshold"] = score_threshold
        hits = self._client.query_points(**query_kwargs).points
        out: list[tuple[ChunkRecord, float]] = []
        for hit in hits:
            payload: dict[str, Any] = hit.payload or {}
            chunk = ChunkRecord(
                chunk_id=str(payload.get("chunk_id", hit.id)),
                doc_id=str(payload.get("doc_id", "")),
                text=str(payload.get("text", "")),
                index=int(payload.get("index", 0)),
                metadata=payload.get("metadata") or {},
                tenant_id=str(payload.get("tenant_id") or ""),
            )
            out.append((chunk, float(hit.score)))
        return out

    def delete_by_doc_id(self, doc_id: str, *, tenant_id: str | None = None) -> int:
        from qdrant_client.http import models as qm

        names = {c.name for c in self._client.get_collections().collections}
        if self._collection not in names:
            return 0
        delete_filter = _qdrant_doc_filter(doc_id, tenant_id=tenant_id)
        deleted = _qdrant_count(self._client, self._collection, delete_filter)
        self._client.delete(
            collection_name=self._collection,
            points_selector=qm.FilterSelector(filter=delete_filter),
        )
        return deleted

    def clear(self) -> None:
        from qdrant_client.http import models as qm

        names = {c.name for c in self._client.get_collections().collections}
        if self._collection in names:
            self._client.delete(
                collection_name=self._collection,
                points_selector=qm.FilterSelector(filter=qm.Filter(must=[])),
            )

    def close(self) -> None:
        self._client.close()


class InMemoryVectorStore:
    """Simple in-memory cosine store for tests / offline POC without Qdrant."""

    def __init__(self) -> None:
        self._items: list[ChunkRecord] = []
        self._dim: int | None = None

    def ensure_collection(self, dim: int) -> None:
        self._dim = dim

    def upsert(self, chunks: list[ChunkRecord]) -> int:
        for ch in chunks:
            if not ch.embedding:
                raise ValueError(f"Chunk {ch.chunk_id} missing embedding")
            key = scoped_id(ch.tenant_id, ch.chunk_id)
            self._items = [x for x in self._items if scoped_id(x.tenant_id, x.chunk_id) != key]
            self._items.append(ch)
        return len(chunks)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        *,
        tenant_id: str | None = None,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[tuple[ChunkRecord, float]]:
        validated = validate_filters(filters)
        scored: list[tuple[ChunkRecord, float]] = []
        for ch in self._items:
            if not tenant_matches(ch.tenant_id, tenant_id):
                continue
            if validated and not metadata_matches(ch.metadata, validated):
                continue
            if not ch.embedding:
                continue
            score = _cosine(query_vector, ch.embedding)
            if score_threshold is not None and score < score_threshold:
                continue
            scored.append((ch, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def delete_by_doc_id(self, doc_id: str, *, tenant_id: str | None = None) -> int:
        before = len(self._items)
        self._items = [
            ch
            for ch in self._items
            if not (ch.doc_id == doc_id and tenant_matches(ch.tenant_id, tenant_id))
        ]
        return before - len(self._items)

    def clear(self) -> None:
        self._items.clear()

    def close(self) -> None:
        return None


def _qdrant_doc_filter(doc_id: str, *, tenant_id: str | None) -> Any:
    from qdrant_client.http import models as qm

    must: list[Any] = [qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))]
    tenant_flt = build_qdrant_filter(tenant_id, None)
    if tenant_flt is not None:
        must.append(tenant_flt)
    return qm.Filter(must=must)


def _qdrant_count(client: Any, collection: str, flt: Any) -> int:
    count_fn = getattr(client, "count", None)
    if not callable(count_fn):
        return 0
    res = count_fn(collection_name=collection, count_filter=flt, exact=True)
    raw = getattr(res, "count", 0)
    return raw if isinstance(raw, int) else 0


def _cosine(a: list[float], b: list[float]) -> float:
    import math

    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
