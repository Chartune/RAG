"""Retrieval / answer caches with index-version invalidation (P3-PERF-04).

| Cache              | Key                                      | Invalidation              |
|--------------------|------------------------------------------|---------------------------|
| embedding          | text hash                                | content-addressed (none)  |
| sub-query retrieval| norm(query) + index_version              | bump index_version        |
| hot answers        | tenant+user+params+question+version      | bump + optional TTL       |
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_graphrag.core.evidence import Candidate
from agentic_graphrag.core.versioning import IndexVersion

_DEFAULT_TENANT = "default"
_DEFAULT_USER = "anonymous"


def normalize_query_key(text: str) -> str:
    return " ".join((text or "").lower().split())


def content_hash(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _normalize_filter_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _normalize_filter_value(v) for k, v in sorted(value.items())}
    if isinstance(value, (set, frozenset)):
        return sorted((_normalize_filter_value(v) for v in value), key=repr)
    if isinstance(value, (list, tuple)):
        return [_normalize_filter_value(v) for v in value]
    return value


def _normalize_filters(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    if not filters:
        return None
    return {k: _normalize_filter_value(v) for k, v in sorted(filters.items())}


def _normalize_threshold(score_threshold: float | None) -> float | None:
    return float(score_threshold) if score_threshold is not None else None


@dataclass
class CacheEntry:
    value: Any
    created_at: float
    ttl_seconds: float | None = None

    def expired(self, now: float | None = None) -> bool:
        if self.ttl_seconds is None:
            return False
        t = now if now is not None else time.time()
        return (t - self.created_at) > self.ttl_seconds


class MemoryCache:
    """Thread-safe in-process cache with optional TTL."""

    def __init__(self, *, max_entries: int = 10_000) -> None:
        self.max_entries = max_entries
        self._data: dict[str, CacheEntry] = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any | None:
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                self.misses += 1
                return None
            if entry.expired():
                del self._data[key]
                self.misses += 1
                return None
            self.hits += 1
            return entry.value

    def set(self, key: str, value: Any, *, ttl_seconds: float | None = None) -> None:
        with self._lock:
            if len(self._data) >= self.max_entries and key not in self._data:
                oldest = min(self._data.items(), key=lambda kv: kv[1].created_at)
                del self._data[oldest[0]]
            self._data[key] = CacheEntry(
                value=value, created_at=time.time(), ttl_seconds=ttl_seconds
            )

    def invalidate_prefix(self, prefix: str) -> int:
        with self._lock:
            keys = [k for k in self._data if k.startswith(prefix)]
            for k in keys:
                del self._data[k]
            return len(keys)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"size": len(self._data), "hits": self.hits, "misses": self.misses}


class RetrievalCache:
    """Sub-query retrieval + answer cache keyed by index version + tenant scope."""

    def __init__(
        self,
        *,
        index_version: IndexVersion | None = None,
        answer_ttl_seconds: float = 3600.0,
        cache_dir: Path | str | None = None,
    ) -> None:
        self.index_version = index_version or IndexVersion()
        self.answer_ttl_seconds = answer_ttl_seconds
        self.retrieval = MemoryCache()
        self.answers = MemoryCache()
        self.embeddings = MemoryCache(max_entries=50_000)
        self.cache_dir = Path(cache_dir) if cache_dir else None

    def retrieval_key(
        self,
        query: str,
        tools: str = "",
        *,
        tenant_id: str | None = None,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> str:
        """Tenant-scoped key — a tenant-scoped run must never read another's hits."""
        v = self.index_version.current()
        scope = json.dumps(
            [
                tenant_id,
                normalize_query_key(query),
                tools,
                _normalize_filters(filters),
                _normalize_threshold(score_threshold),
            ],
            sort_keys=True,
        )
        return f"ret:v{v}:{content_hash(scope)}"

    def answer_key(
        self,
        question: str,
        *,
        tenant_id: str = _DEFAULT_TENANT,
        user_id: str = _DEFAULT_USER,
        max_hops: int | None = None,
        force_agentic: bool = False,
        timeout_ms: int | None = None,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> str:
        """Tenant/user/params scoped key — never share answers across tenants."""
        v = self.index_version.current()
        scope = json.dumps(
            [
                tenant_id,
                user_id,
                max_hops,
                force_agentic,
                timeout_ms,
                normalize_query_key(question),
                _normalize_filters(filters),
                _normalize_threshold(score_threshold),
            ],
            sort_keys=True,
        )
        return f"ans:v{v}:{content_hash(scope)}"

    def embedding_key(self, text: str) -> str:
        return f"emb:{content_hash(text)}"

    def get_retrieval(
        self,
        query: str,
        tools: str = "",
        *,
        tenant_id: str | None = None,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> list[Candidate] | None:
        key = self.retrieval_key(
            query, tools, tenant_id=tenant_id, filters=filters, score_threshold=score_threshold
        )
        raw = self.retrieval.get(key)
        if raw is None:
            return None
        return [Candidate.model_validate(c) for c in raw]

    def set_retrieval(
        self,
        query: str,
        candidates: list[Candidate],
        tools: str = "",
        *,
        tenant_id: str | None = None,
        filters: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ) -> None:
        payload = [c.model_dump(mode="json") for c in candidates]
        key = self.retrieval_key(
            query, tools, tenant_id=tenant_id, filters=filters, score_threshold=score_threshold
        )
        self.retrieval.set(key, payload)

    def get_answer(self, question: str, **kwargs: Any) -> dict[str, Any] | None:
        return self.answers.get(self.answer_key(question, **kwargs))

    def set_answer(self, question: str, chain_payload: dict[str, Any], **kwargs: Any) -> None:
        self.answers.set(
            self.answer_key(question, **kwargs), chain_payload, ttl_seconds=self.answer_ttl_seconds
        )

    def get_embedding(self, text: str) -> list[float] | None:
        val = self.embeddings.get(self.embedding_key(text))
        return list(val) if isinstance(val, list) else None

    def set_embedding(self, text: str, vector: list[float]) -> None:
        self.embeddings.set(self.embedding_key(text), list(vector))

    def on_index_update(self) -> int:
        """Bump version so retrieval/answer keys naturally miss."""
        v = self.index_version.bump()
        self.retrieval.clear()
        self.answers.clear()
        return v

    def persist_cache_stats(self) -> None:
        """Write hit/miss/size counters for ops inspection."""
        if not self.cache_dir:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        stats = {
            "embeddings": self.embeddings.stats(),
            "retrieval": self.retrieval.stats(),
            "answers": self.answers.stats(),
            "index_version": self.index_version.current(),
        }
        (self.cache_dir / "cache_stats.json").write_text(json.dumps(stats), encoding="utf-8")
