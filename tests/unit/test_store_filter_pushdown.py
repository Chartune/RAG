"""Tests for native metadata filter pushdown, score_threshold, cache keys, and chunk metadata."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agentic_graphrag.agent.executor import Executor, ExecutorConfig, ExecutorDeps
from agentic_graphrag.agent.fast_path import run_fast_path_with_evidence
from agentic_graphrag.agent.guardrails import GuardrailConfig
from agentic_graphrag.agent.options import QueryOptions
from agentic_graphrag.agent.pipeline import run_pipeline
from agentic_graphrag.app.contracts import QueryRequest
from agentic_graphrag.core.evidence import CandidateSource
from agentic_graphrag.core.ports.stores import ChunkRecord
from agentic_graphrag.retrieval.cache import RetrievalCache
from agentic_graphrag.retrieval.chunk_hits import candidates_from_chunk_hits
from agentic_graphrag.retrieval.fulltext import FulltextRetriever
from agentic_graphrag.retrieval.graph import GraphRetriever
from agentic_graphrag.retrieval.vector import VectorRetriever
from agentic_graphrag.stores.fulltext_shared import SharedFileBM25Store
from agentic_graphrag.stores.fulltext_store import BM25FulltextStore
from agentic_graphrag.stores.memory_graph import InMemoryGraphStore
from agentic_graphrag.stores.metadata_filter import build_qdrant_filter, metadata_matches
from agentic_graphrag.stores.vector_store import InMemoryVectorStore, QdrantVectorStore


class _FixedEmbedLLM:
    def __init__(self, vec: list[float]) -> None:
        self.vec = vec

    def embed(self, text: str) -> list[float]:
        return list(self.vec)

    def complete(self, messages, **kwargs) -> str:
        return ""


def test_in_memory_vector_store_applies_score_threshold_and_metadata_filters() -> None:
    store = InMemoryVectorStore()
    store.upsert(
        [
            ChunkRecord(
                "c_match",
                "d1",
                "quarterly earnings",
                0,
                metadata={"category": "finance", "year": 2025, "tags": ["q4", "audited"]},
                embedding=[1.0, 0.0],
                tenant_id="default",
            ),
            ChunkRecord(
                "c_wrong_cat",
                "d2",
                "hr handbook",
                0,
                metadata={"category": "hr", "year": 2025},
                embedding=[1.0, 0.0],
                tenant_id="default",
            ),
            ChunkRecord(
                "c_orth",
                "d3",
                "orthogonal",
                0,
                metadata={"category": "finance", "year": 2025},
                embedding=[0.0, 1.0],
                tenant_id="default",
            ),
            ChunkRecord(
                "c_neg",
                "d4",
                "opposite",
                0,
                metadata={"category": "finance", "year": 2025},
                embedding=[-1.0, 0.0],
                tenant_id="default",
            ),
        ]
    )

    hits = store.search(
        [1.0, 0.0],
        top_k=10,
        tenant_id="default",
        filters={"category": "finance", "year": {"gte": 2024}, "tags": ["audited", "draft"]},
        score_threshold=0.2,
    )
    assert [ch.chunk_id for ch, _ in hits] == ["c_match"]
    assert all(score >= 0.2 for _, score in hits)


def test_bm25_and_shared_fulltext_stores_prefilter_by_metadata(tmp_path) -> None:
    chunks = [
        ChunkRecord(
            "c1",
            "d1",
            "revenue growth report",
            0,
            metadata={"category": "finance", "date": "2025-05-01"},
            tenant_id="default",
        ),
        ChunkRecord(
            "c2",
            "d2",
            "revenue growth memo",
            0,
            metadata={"category": "legal", "date": "2025-05-01"},
            tenant_id="default",
        ),
        ChunkRecord(
            "c3",
            "d3",
            "revenue growth archive",
            0,
            metadata={"category": "finance", "date": "2020-01-01"},
            tenant_id="default",
        ),
    ]
    mem = BM25FulltextStore()
    mem.index(chunks)
    shared = SharedFileBM25Store(tmp_path / "bm25.json")
    shared.index(chunks)

    filters = {"category": ["finance", "ops"], "date": {"gte": "2024-01-01", "lte": "2025-12-31"}}
    assert [
        c.chunk_id for c, _ in mem.search("revenue growth", tenant_id="default", filters=filters)
    ] == ["c1"]
    assert [
        c.chunk_id for c, _ in shared.search("revenue growth", tenant_id="default", filters=filters)
    ] == ["c1"]


def test_qdrant_filter_translation_and_validation() -> None:
    calls: list[dict[str, object]] = []

    class Client:
        def query_points(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(points=[])

    store = QdrantVectorStore.__new__(QdrantVectorStore)
    store._client = Client()
    store._collection = "test"

    store.search(
        [1.0, 0.0],
        top_k=5,
        tenant_id="acme",
        filters={"category": "finance", "region": ["us", "eu"], "year": {"gte": 2024}},
        score_threshold=0.25,
    )
    assert calls[0]["score_threshold"] == 0.25
    qf = calls[0]["query_filter"]
    assert qf.must[0].key == "tenant_id"
    assert qf.must[0].match.value == "acme"
    keys = {cond.key for cond in qf.must[1:]}
    assert keys == {"metadata.category", "metadata.region", "metadata.year"}

    with pytest.raises(ValueError, match="Invalid metadata filter field"):
        build_qdrant_filter("acme", {"bad field; DROP": "x"})
    with pytest.raises(ValueError, match="Invalid metadata filter field"):
        build_qdrant_filter("acme", {"a..b": "x"})
    with pytest.raises(ValueError, match="Unsupported filter operator"):
        build_qdrant_filter("acme", {"year": {"$where": "1==1"}})


def test_candidates_from_chunk_hits_preserves_chunk_metadata() -> None:
    chunk = ChunkRecord(
        "c1",
        "d1",
        "hello world",
        0,
        metadata={"category": "finance", "author": "alice"},
        tenant_id="default",
    )
    cands = candidates_from_chunk_hits([(chunk, 0.9)], source=CandidateSource.VECTOR_CHUNK)
    assert cands[0].metadata == {"category": "finance", "author": "alice", "rank": 0}


def test_executor_pipeline_and_cache_thread_filters_and_score_threshold() -> None:
    vec = InMemoryVectorStore()
    ft = BM25FulltextStore()
    chunks = [
        ChunkRecord(
            "c_fin",
            "d1",
            "quantum revenue projection",
            0,
            metadata={"category": "finance"},
            embedding=[1.0, 0.0],
            tenant_id="default",
        ),
        ChunkRecord(
            "c_eng",
            "d2",
            "quantum revenue architecture",
            0,
            metadata={"category": "engineering"},
            embedding=[1.0, 0.0],
            tenant_id="default",
        ),
        ChunkRecord(
            "c_low",
            "d3",
            "orthogonal embedding only",
            0,
            metadata={"category": "finance"},
            embedding=[0.0, 1.0],
            tenant_id="default",
        ),
    ]
    vec.upsert(chunks)
    ft.index(chunks)
    cache = RetrievalCache()
    executor = Executor(
        GraphRetriever(InMemoryGraphStore()),
        deps=ExecutorDeps(
            vector=VectorRetriever(vec, _FixedEmbedLLM([1.0, 0.0])),
            fulltext=FulltextRetriever(ft),
        ),
        config=ExecutorConfig(cache=cache),
    )

    fin_hits, _ = executor.run(
        "quantum revenue",
        allow_llm=False,
        tenant_id="default",
        filters={"category": "finance"},
        score_threshold=0.2,
    )
    assert {c.id for c in fin_hits} == {"c_fin"}
    assert all(c.metadata.get("category") == "finance" for c in fin_hits)

    eng_hits, _ = executor.run(
        "quantum revenue",
        allow_llm=False,
        tenant_id="default",
        filters={"category": "engineering"},
        score_threshold=0.2,
    )
    assert {c.id for c in eng_hits} == {"c_eng"}

    # Cache keys normalize order and distinguish filters / thresholds
    assert cache.retrieval_key(
        "q", "v", tenant_id="default", filters={"a": 1, "b": 2}, score_threshold=0
    ) == cache.retrieval_key(
        "q", "v", tenant_id="default", filters={"b": 2, "a": 1}, score_threshold=0.0
    )
    assert cache.retrieval_key(
        "q", "v", tenant_id="default", filters={}, score_threshold=None
    ) == cache.retrieval_key("q", "v", tenant_id="default")
    assert cache.retrieval_key(
        "q", "v", tenant_id="default", filters={"category": "finance"}
    ) != cache.retrieval_key("q", "v", tenant_id="default", filters={"category": "engineering"})
    assert cache.answer_key("q", score_threshold=0.2) != cache.answer_key("q", score_threshold=0.5)

    # QueryRequest + fast_path + agentic pipeline thread filters and score_threshold
    req = QueryRequest(
        question="quantum revenue", filters={"category": "finance"}, score_threshold=0.2
    )
    fast_chain, fast_cands = run_fast_path_with_evidence(
        req.question,
        executor,
        None,
        allow_llm=False,
        tenant_id="default",
        filters=req.filters,
        score_threshold=req.score_threshold,
    )
    assert fast_chain.steps
    assert {c.id for c in fast_cands} == {"c_fin"}
    assert "c_eng" not in fast_chain.steps[0].evidence_ids

    agentic_chain = run_pipeline(
        req.question,
        executor,
        None,
        options=QueryOptions(
            guard_cfg=GuardrailConfig(max_hops=2),
            allow_llm=False,
            force_agentic=True,
            tenant_id="",
            filters=req.filters,
            score_threshold=req.score_threshold,
        ),
    )
    assert agentic_chain.steps
    assert all("c_eng" not in step.evidence_ids for step in agentic_chain.steps)
    assert metadata_matches({"nested": {"k": "v"}}, {"nested.k": "v"}) is True
