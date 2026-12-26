"""Cached semantic relation similarity scorer for graph beam retrieval."""

from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path

from agentic_graphrag.config import resolve_path
from agentic_graphrag.core.ports.llm import LLMClient
from agentic_graphrag.knowledge.schema_check import load_schema
from agentic_graphrag.retrieval.graph_relation import RelationEmbedSim

_QUERY_CACHE_SIZE = 64


def _load_relation_descriptions(schema_path: str | Path) -> dict[str, str]:
    try:
        schema = load_schema(resolve_path(schema_path))
    except Exception:  # noqa: BLE001 — fall back to relation names if schema unavailable
        return {}
    out: dict[str, str] = {}
    for rel_type, meta in schema.relation_types.items():
        desc = str(meta.get("description", "")).strip() if isinstance(meta, dict) else ""
        if desc:
            out[rel_type.upper()] = desc
    return out


def _cosine_unit(a: list[float], b: list[float]) -> float | None:
    if not a or len(a) != len(b):
        return None
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return None
    return max(0.0, min(1.0, dot / (na * nb)))


class CachedRelationEmbedScorer:
    """Computes cosine similarity between a relation description and sub-question.

    Caches relation-type embeddings once per retriever instance and sub-question
    embeddings per query so scoring multiple edges does not repeat embed calls.
    Returns ``None`` on provider errors so callers degrade cleanly to lexical scores.
    """

    def __init__(
        self,
        llm: LLMClient,
        relation_descriptions: dict[str, str] | None = None,
        *,
        query_cache_size: int = _QUERY_CACHE_SIZE,
    ) -> None:
        self._llm = llm
        self._descriptions = {k.upper(): v for k, v in (relation_descriptions or {}).items()}
        self._query_cache_size = max(1, query_cache_size)
        self._rel_vecs: dict[str, list[float]] = {}
        self._query_vecs: OrderedDict[str, list[float] | None] = OrderedDict()

    def __call__(self, relation_type: str, sub_question: str | None) -> float | None:
        if not sub_question or not sub_question.strip():
            return None
        q_vec = self._query_vector(sub_question.strip())
        if q_vec is None:
            return None
        r_vec = self._relation_vector(relation_type)
        if r_vec is None:
            return None
        return _cosine_unit(r_vec, q_vec)

    def _relation_vector(self, relation_type: str) -> list[float] | None:
        key = relation_type.upper()
        if key in self._rel_vecs:
            return self._rel_vecs[key]
        label = key.replace("_", " ").lower()
        desc = self._descriptions.get(key, "")
        text = f"{label}: {desc}" if desc else label
        try:
            vec = list(self._llm.embed(text))
        except Exception:  # noqa: BLE001 — degrade cleanly to lexical scoring
            return None
        self._rel_vecs[key] = vec
        return vec

    def _query_vector(self, query: str) -> list[float] | None:
        if query in self._query_vecs:
            self._query_vecs.move_to_end(query)
            return self._query_vecs[query]
        try:
            vec: list[float] | None = list(self._llm.embed(query))
        except Exception:  # noqa: BLE001 — cache miss failure for this query
            vec = None
        self._query_vecs[query] = vec
        if len(self._query_vecs) > self._query_cache_size:
            self._query_vecs.popitem(last=False)
        return vec


def build_relation_embed_sim(
    llm: LLMClient,
    *,
    schema_path: str | Path = "configs/schema/domain_v0.yaml",
) -> RelationEmbedSim:
    """Build a cached semantic relation similarity callback from schema descriptions."""
    descriptions = _load_relation_descriptions(schema_path)
    return CachedRelationEmbedScorer(llm, descriptions)
