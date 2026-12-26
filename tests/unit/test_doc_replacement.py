"""Unit tests for tenant-scoped delete_by_doc_id and IngestWorker doc replacement."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from agentic_graphrag.core.ports.stores import (
    ChunkRecord,
    DocumentRecord,
    FulltextStore,
    VectorStore,
)
from agentic_graphrag.knowledge.ingest_tasks import IngestStatus, IngestTaskStore
from agentic_graphrag.knowledge.ingest_worker import IngestWorker, IngestWorkerConfig
from agentic_graphrag.stores.doc_store import InMemoryDocStore
from agentic_graphrag.stores.fulltext_shared import SharedFileBM25Store
from agentic_graphrag.stores.fulltext_store import BM25FulltextStore
from agentic_graphrag.stores.vector_store import InMemoryVectorStore, QdrantVectorStore


def _bump(path: Path) -> None:
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))


def _make_chunks(
    doc_id: str, tenant_id: str, count: int, prefix: str = "chunk"
) -> list[ChunkRecord]:
    return [
        ChunkRecord(
            chunk_id=f"{doc_id}:{i}",
            doc_id=doc_id,
            text=f"{prefix} token_{i} for {tenant_id or 'default'}",
            index=i,
            embedding=[1.0, float(i + 1)],
            tenant_id=tenant_id,
        )
        for i in range(count)
    ]


def test_stores_implement_delete_by_doc_id_protocol(tmp_path: Path) -> None:
    assert isinstance(InMemoryVectorStore(), VectorStore)
    assert isinstance(BM25FulltextStore(), FulltextStore)
    assert isinstance(SharedFileBM25Store(tmp_path / "bm25.json"), FulltextStore)


def test_in_memory_vector_store_delete_by_doc_id_is_tenant_scoped() -> None:
    store = InMemoryVectorStore()
    store.upsert(_make_chunks("policy.md", "alpha", 4))
    store.upsert(_make_chunks("policy.md", "beta", 2))
    store.upsert(_make_chunks("other.md", "alpha", 1))

    removed = store.delete_by_doc_id("policy.md", tenant_id="alpha")
    assert removed == 4
    assert [c.chunk_id for c, _ in store.search([1.0, 1.0], tenant_id="alpha")] == ["other.md:0"]
    assert {c.chunk_id for c, _ in store.search([1.0, 1.0], tenant_id="beta")} == {
        "policy.md:0",
        "policy.md:1",
    }


def test_bm25_and_shared_bm25_delete_by_doc_id_is_tenant_scoped(tmp_path: Path) -> None:
    snap = tmp_path / "shared_bm25.json"
    mem = BM25FulltextStore()
    writer = SharedFileBM25Store(snap)
    reader = SharedFileBM25Store(snap)

    for store in (mem, writer):
        store.index(_make_chunks("policy.md", "alpha", 4, prefix="deprecated_clause"))
        store.index(_make_chunks("policy.md", "beta", 2, prefix="deprecated_clause"))
        removed = store.delete_by_doc_id("policy.md", tenant_id="alpha")
        assert removed == 4
        assert store.search("deprecated_clause", tenant_id="alpha") == []
        beta_ids = {c.chunk_id for c, _ in store.search("deprecated_clause", tenant_id="beta")}
        assert beta_ids == {"policy.md:0", "policy.md:1"}

    _bump(snap)
    assert reader.search("deprecated_clause", tenant_id="alpha") == []
    assert {c.chunk_id for c, _ in reader.search("deprecated_clause", tenant_id="beta")} == {
        "policy.md:0",
        "policy.md:1",
    }


def test_qdrant_delete_by_doc_id_builds_tenant_and_doc_filter() -> None:
    store = QdrantVectorStore.__new__(QdrantVectorStore)
    client = MagicMock()
    client.get_collections.return_value = SimpleNamespace(
        collections=[SimpleNamespace(name="chunks")]
    )
    client.count.return_value = SimpleNamespace(count=3)
    store._client = client
    store._collection = "chunks"

    # Named tenant
    deleted = store.delete_by_doc_id("policy.md", tenant_id="alpha")
    assert deleted == 3
    flt = client.delete.call_args.kwargs["points_selector"].filter
    assert flt.must[0].key == "doc_id"
    assert flt.must[0].match.value == "policy.md"
    assert flt.must[1].must[0].key == "tenant_id"
    assert flt.must[1].must[0].match.value == "alpha"

    # Default/empty tenant matches default, "", and missing tenant_id
    store.delete_by_doc_id("policy.md", tenant_id="")
    default_flt = client.delete.call_args.kwargs["points_selector"].filter
    assert default_flt.must[0].match.value == "policy.md"
    assert default_flt.must[1].should[0].match.any == ["default", ""]

    # Missing collection returns 0 without calling delete
    client.delete.reset_mock()
    client.get_collections.return_value = SimpleNamespace(collections=[])
    assert store.delete_by_doc_id("policy.md", tenant_id="alpha") == 0
    client.delete.assert_not_called()


def test_worker_reingest_shortened_doc_purges_trailing_chunks(tmp_path: Path) -> None:
    doc_store = InMemoryDocStore()
    vector_store = InMemoryVectorStore()
    fulltext_store = SharedFileBM25Store(tmp_path / "bm25.json")
    worker = IngestWorker(
        doc_store=doc_store,
        vector_store=vector_store,
        fulltext_store=fulltext_store,
        embed_fn=lambda _t: [1.0, 0.0],
        config=IngestWorkerConfig(chunk_size_chars=120, chunk_overlap_chars=20),
    )

    long_policy = "\n\n".join(
        [
            "# Policy\n\nSection one active baseline rules for employee onboarding.",
            "Section two details standard travel reimbursement limits for domestic trips.",
            "Section three covers equipment procurement approvals and vendor registration.",
            "Section four contains retracted_zombie_term that will be deleted soon.",
        ]
    )
    for tenant in ("alpha", "beta"):
        doc_store.save(DocumentRecord("policy.md", "Policy", long_policy, tenant_id=tenant))
        res = worker.process_doc("policy.md", tenant_id=tenant)
        assert res.chunks_created >= 4

    assert fulltext_store.search("retracted_zombie_term", tenant_id="alpha")
    assert fulltext_store.search("retracted_zombie_term", tenant_id="beta")

    # Shorten policy.md for tenant alpha to 1 chunk
    short_policy = "# Policy\n\nUpdated short policy with active_new_term only."
    doc_store.save(DocumentRecord("policy.md", "Policy", short_policy, tenant_id="alpha"))
    res = worker.process_doc("policy.md", tenant_id="alpha")
    assert res.chunks_created == 1
    assert res.chunks_indexed == 1

    # Alpha has only policy.md:0 and zero hits for retracted term
    alpha_vec_ids = [c.chunk_id for c, _ in vector_store.search([1.0, 0.0], tenant_id="alpha")]
    assert alpha_vec_ids == ["policy.md:0"]
    assert fulltext_store.search("retracted_zombie_term", tenant_id="alpha") == []
    assert [c.chunk_id for c, _ in fulltext_store.search("active_new_term", tenant_id="alpha")] == [
        "policy.md:0"
    ]

    # Beta's policy.md is completely untouched
    beta_vec_ids = {c.chunk_id for c, _ in vector_store.search([1.0, 0.0], tenant_id="beta")}
    assert len(beta_vec_ids) >= 4
    assert fulltext_store.search("retracted_zombie_term", tenant_id="beta")


def test_worker_reingest_empty_doc_purges_prior_chunks() -> None:
    doc_store = InMemoryDocStore()
    vector_store = InMemoryVectorStore()
    fulltext_store = BM25FulltextStore()
    worker = IngestWorker(
        doc_store=doc_store,
        vector_store=vector_store,
        fulltext_store=fulltext_store,
        embed_fn=lambda _t: [1.0, 0.0],
    )

    doc_store.save(DocumentRecord("notes.md", "Notes", "ephemeral_secret content", tenant_id="t1"))
    doc_store.save(DocumentRecord("notes.md", "Notes", "ephemeral_secret content", tenant_id="t2"))
    worker.process_doc("notes.md", tenant_id="t1")
    worker.process_doc("notes.md", tenant_id="t2")

    # Update t1's notes.md to whitespace-only
    doc_store.save(DocumentRecord("notes.md", "Notes", "   \n\t  ", tenant_id="t1"))
    res = worker.process_doc("notes.md", tenant_id="t1")
    assert res.chunks_created == 0
    assert res.error is None
    assert vector_store.search([1.0, 0.0], tenant_id="t1") == []
    assert fulltext_store.search("ephemeral_secret", tenant_id="t1") == []

    # t2 remains intact
    assert len(vector_store.search([1.0, 0.0], tenant_id="t2")) == 1
    assert len(fulltext_store.search("ephemeral_secret", tenant_id="t2")) == 1


def test_worker_preserves_existing_chunks_on_total_embed_failure() -> None:
    doc_store = InMemoryDocStore()
    vector_store = InMemoryVectorStore()
    fulltext_store = BM25FulltextStore()
    tasks = IngestTaskStore()

    should_fail = False

    def embed(text: str) -> list[float]:
        if should_fail:
            raise RuntimeError("embedding service unavailable")
        return [1.0, float(len(text))]

    worker = IngestWorker(
        doc_store=doc_store,
        vector_store=vector_store,
        fulltext_store=fulltext_store,
        embed_fn=embed,
        task_store=tasks,
    )

    # Initial valid ingest
    doc_store.save(DocumentRecord("policy.md", "Policy", "v1_valid_term active", tenant_id="t1"))
    t1 = tasks.create("t1", [{"doc_id": "policy.md"}]).id
    worker.run_once()
    assert tasks.get(t1).status == IngestStatus.DONE.value

    # Re-upload while embedder is down
    should_fail = True
    doc_store.save(DocumentRecord("policy.md", "Policy", "v2_new_term active", tenant_id="t1"))
    t2 = tasks.create("t1", [{"doc_id": "policy.md"}]).id
    worker.run_once()
    assert tasks.get(t2).status == IngestStatus.FAILED.value

    # Previous v1 chunks are preserved in both stores
    assert len(vector_store.search([1.0, 1.0], tenant_id="t1")) == 1
    assert "v1_valid_term" in vector_store.search([1.0, 1.0], tenant_id="t1")[0][0].text
    assert fulltext_store.search("v1_valid_term", tenant_id="t1")
    assert fulltext_store.search("v2_new_term", tenant_id="t1") == []

    # Retry succeeds once embedder recovers
    should_fail = False
    t3 = tasks.create("t1", [{"doc_id": "policy.md"}]).id
    worker.run_once()
    assert tasks.get(t3).status == IngestStatus.DONE.value
    assert fulltext_store.search("v1_valid_term", tenant_id="t1") == []
    assert fulltext_store.search("v2_new_term", tenant_id="t1")
