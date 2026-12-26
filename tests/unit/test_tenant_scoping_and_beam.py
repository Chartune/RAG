"""Tests for canonical tenant scoping, symmetric graph stores, and BeamExpander isolation."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agentic_graphrag.agent.executor import Executor
from agentic_graphrag.agent.guardrails import GuardrailConfig, Guardrails
from agentic_graphrag.agent.loop_handlers import ExecutorNodeCtx
from agentic_graphrag.agent.memory import MemoryState
from agentic_graphrag.agent.options import QueryOptions
from agentic_graphrag.agent.parallel_branches import retrieve_for_node
from agentic_graphrag.agent.pipeline import run_pipeline
from agentic_graphrag.agent.planner import SubQuestion
from agentic_graphrag.core.ports.stores import ChunkRecord, EntityRecord, RelationRecord
from agentic_graphrag.core.tenancy import (
    DEFAULT_TENANT,
    canonical_tenant,
    scoped_id,
    tenant_matches,
)
from agentic_graphrag.knowledge.graph_ingest import GraphIngestDeps, GraphIngestor
from agentic_graphrag.llm.provider import MockLLMProvider
from agentic_graphrag.retrieval.fulltext import FulltextRetriever
from agentic_graphrag.retrieval.graph import GraphRetriever
from agentic_graphrag.retrieval.graph_beam import BeamConfig, BeamExpander
from agentic_graphrag.retrieval.vector import VectorRetriever
from agentic_graphrag.stores.fulltext_store import BM25FulltextStore
from agentic_graphrag.stores.memory_graph import InMemoryGraphStore
from agentic_graphrag.stores.neo4j_mutation import _DELETE_ENTITY, _RELATION_TYPES, rewire_queries
from agentic_graphrag.stores.neo4j_queries import tenant_predicate
from agentic_graphrag.stores.neo4j_store import Neo4jGraphStore
from agentic_graphrag.stores.vector_store import InMemoryVectorStore, QdrantVectorStore


def test_canonical_tenant_normalizes_blank_and_whitespace() -> None:
    assert canonical_tenant(None) == DEFAULT_TENANT
    assert canonical_tenant("") == DEFAULT_TENANT
    assert canonical_tenant("   \t\n ") == DEFAULT_TENANT
    assert canonical_tenant("default") == DEFAULT_TENANT
    assert canonical_tenant(" acme ") == "acme"
    assert tenant_matches("", "default") is True
    assert tenant_matches("default", "") is True
    assert tenant_matches("   ", "default") is True
    assert tenant_matches("acme", "") is False
    assert tenant_matches("acme", "default") is False
    assert scoped_id("", "e1") == scoped_id("default", "e1")


@pytest.mark.parametrize("requested", ["", "   ", "default"])
def test_default_tenant_queries_match_legacy_and_exclude_acme(requested: str) -> None:
    vec = InMemoryVectorStore()
    ft = BM25FulltextStore()
    graph = InMemoryGraphStore()

    chunks = [
        ChunkRecord("c_legacy", "d1", "alpha budget report", 0, embedding=[1.0, 0.0], tenant_id=""),
        ChunkRecord(
            "c_default", "d2", "alpha budget summary", 0, embedding=[1.0, 0.0], tenant_id="default"
        ),
        ChunkRecord(
            "c_acme", "d3", "alpha budget secret", 0, embedding=[1.0, 0.0], tenant_id="acme"
        ),
    ]
    vec.upsert(chunks)
    ft.index(chunks)
    graph.upsert_entities(
        [
            EntityRecord("e_legacy", "LegacyCo", "Company", tenant_id=""),
            EntityRecord("e_default", "DefaultCo", "Company", tenant_id="default"),
            EntityRecord("e_acme", "AcmeSecretCo", "Company", tenant_id="acme"),
        ]
    )

    vec_ids = {c.chunk_id for c, _ in vec.search([1.0, 0.0], tenant_id=requested)}
    ft_ids = {c.chunk_id for c, _ in ft.search("alpha budget", tenant_id=requested)}
    ent_ids = {e.id for e in graph.list_entities(tenant_id=requested)}

    assert vec_ids == {"c_legacy", "c_default"}
    assert ft_ids == {"c_legacy", "c_default"}
    assert ent_ids == {"e_legacy", "e_default"}


def test_qdrant_default_tenant_filter_is_symmetric_for_blank_and_default() -> None:
    calls: list[dict[str, object]] = []

    class Client:
        def query_points(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(points=[])

    store = QdrantVectorStore.__new__(QdrantVectorStore)
    store._client = Client()
    store._collection = "test"

    store.search([1.0, 0.0], tenant_id="")
    store.search([1.0, 0.0], tenant_id="default")
    store.search([1.0, 0.0], tenant_id="   ")

    assert len(calls) == 3
    assert calls[0]["query_filter"] == calls[1]["query_filter"] == calls[2]["query_filter"]
    should = calls[0]["query_filter"].should
    assert should[0].match.any == ["default", ""]


def test_neo4j_predicates_and_mutations_are_symmetric_for_default() -> None:
    pred = tenant_predicate("e")
    assert "$tenant_id IN ['default', '']" in pred
    assert "coalesce(e.tenant_id, '') IN ['default', '']" in pred
    assert "coalesce(drop.tenant_id, '') IN ['default', '']" in _RELATION_TYPES
    assert "coalesce(entity.tenant_id, '') IN ['default', '']" in _DELETE_ENTITY

    outgoing, incoming = rewire_queries("CEO_OF")
    assert "coalesce(keep.tenant_id, '') IN ['default', '']" in outgoing
    assert "coalesce(edge.tenant_id, '') IN ['default', '']" in incoming

    store = Neo4jGraphStore.__new__(Neo4jGraphStore)
    store._driver = MagicMock()
    session = store._driver.session.return_value.__enter__.return_value
    session.run.return_value.single.return_value = {"c": 1}
    assert store.delete_relation("r1", tenant_id="default") is True
    delete_query = session.run.call_args.args[0]
    assert "coalesce(r.tenant_id, '') IN ['default', '']" in delete_query


def test_memory_graph_deduplicates_blank_and_default_and_mutates_legacy() -> None:
    graph = InMemoryGraphStore()
    graph.upsert_entities([EntityRecord("e1", "Alpha", "Company", tenant_id="")])
    graph.upsert_entities([EntityRecord("e1", "Alpha Updated", "Company", tenant_id="default")])
    assert graph.counts()["entities"] == 1
    ent = graph.get_entity_by_name("Alpha Updated", tenant_id="")
    assert ent is not None and ent.id == "e1"

    graph.upsert_relations(
        [
            RelationRecord(
                "r1", "CEO_OF", "e1", "e2", head_name="Alpha", tail_name="Beta", tenant_id=""
            ),
            RelationRecord(
                "r1", "CEO_OF", "e1", "e2", head_name="Alpha", tail_name="Beta", tenant_id="acme"
            ),
        ]
    )
    graph.rewire_entity("e1", "e_keep", keep_name="Keep", tenant_id="default")
    default_rels = [r for r in graph.list_relations() if tenant_matches(r.tenant_id, "default")]
    acme_rels = [r for r in graph.list_relations() if r.tenant_id == "acme"]
    assert default_rels[0].head_id == "e_keep"
    assert acme_rels[0].head_id == "e1"

    assert graph.delete_relation("r1", tenant_id="default") is True
    assert [r.tenant_id for r in graph.list_relations()] == ["acme"]


def test_pipeline_parallel_branches_and_graph_ingest_never_coerce_blank_to_none() -> None:
    graph = InMemoryGraphStore()
    graph.upsert_entities(
        [
            EntityRecord("e_def", "DefaultCo", "Company", tenant_id="default"),
            EntityRecord("e_acme", "AcmeSecret", "Company", tenant_id="acme"),
        ]
    )
    ingestor = GraphIngestor(GraphIngestDeps(graph=graph))
    known = ingestor._known_names("")
    assert "defaultco" in known
    assert "acmesecret" not in known

    seen_tenants: list[str | None] = []

    class _RecordingExecutor:
        known_entities: list[str] = []

        def run(self, text: str, *, entities_hint=None, allow_llm=True, tenant_id=None, **kw):
            seen_tenants.append(tenant_id)
            return [], []

    ctx = ExecutorNodeCtx(
        state={"question": "q", "tenant_id": "", "allow_llm": False},
        sq=SubQuestion(id="sq1", text="Who owns DefaultCo?"),
        sqs=[SubQuestion(id="sq1", text="Who owns DefaultCo?").model_dump()],
        idx=0,
        memory=MemoryState(),
        guards=Guardrails(GuardrailConfig()),
        executor=_RecordingExecutor(),  # type: ignore[arg-type]
        llm=None,
    )
    retrieve_for_node(ctx)
    assert seen_tenants == [DEFAULT_TENANT]

    vec = InMemoryVectorStore()
    ft = BM25FulltextStore()
    vec.upsert(
        [
            ChunkRecord(
                "c_def", "d1", "DefaultCo revenue is 10M", 0, embedding=[1.0, 0.0], tenant_id=""
            ),
            ChunkRecord(
                "c_acme",
                "d2",
                "AcmeSecret revenue is 999M",
                0,
                embedding=[1.0, 0.0],
                tenant_id="acme",
            ),
        ]
    )
    ft.index(
        [
            ChunkRecord("c_def", "d1", "DefaultCo revenue is 10M", 0, tenant_id=""),
            ChunkRecord("c_acme", "d2", "AcmeSecret revenue is 999M", 0, tenant_id="acme"),
        ]
    )
    llm = MockLLMProvider()
    executor = Executor(
        GraphRetriever(graph),
        vector=VectorRetriever(vec, llm),
        fulltext=FulltextRetriever(ft),
    )
    chain = run_pipeline(
        "What is the revenue?",
        executor,
        None,
        options=QueryOptions(allow_llm=False, enable_triage=True, tenant_id=""),
    )
    assert "AcmeSecret" not in chain.answer
    assert "999M" not in chain.answer


def test_beam_expander_scopes_hub_check_to_tenant_in_single_query() -> None:
    store = InMemoryGraphStore()
    rels: list[RelationRecord] = [
        RelationRecord(
            "a1",
            "PRODUCES",
            "hub",
            "pa1",
            head_name="SharedHub",
            tail_name="AlphaBridge1",
            tenant_id="tenant_a",
        ),
        RelationRecord(
            "a2",
            "PRODUCES",
            "hub",
            "pa2",
            head_name="SharedHub",
            tail_name="AlphaBridge2",
            tenant_id="tenant_a",
        ),
    ]
    for i in range(35):
        rels.append(
            RelationRecord(
                f"b{i}",
                "PRODUCES",
                "hub",
                f"pb{i}",
                head_name="SharedHub",
                tail_name=f"BetaNode{i}",
                tenant_id="tenant_b",
            )
        )
    store.upsert_relations(rels)

    calls: list[dict[str, object]] = []
    orig_neighbors = store.neighbors

    def counting_neighbors(entity_name: str, **kwargs):
        calls.append({"entity_name": entity_name, **kwargs})
        return orig_neighbors(entity_name, **kwargs)

    store.neighbors = counting_neighbors  # type: ignore[method-assign]
    expander = BeamExpander(store, BeamConfig(high_degree_threshold=30))

    assert expander.looks_high_degree("SharedHub", tenant_id="tenant_a") is False
    assert expander.looks_high_degree("SharedHub", tenant_id="tenant_b") is True

    calls.clear()
    edges = expander.layer_edges(
        "SharedHub",
        preferred_relations=["CEO_OF"],
        sub_question="Who is the CEO of SharedHub?",
        tenant_id="tenant_a",
    )
    assert len(calls) == 1
    assert calls[0]["tenant_id"] == "tenant_a"
    assert {ent.name for _, _, ent in edges} == {"AlphaBridge1", "AlphaBridge2"}


def test_beam_expand_deduplicates_frontier_by_normalized_node_name() -> None:
    store = InMemoryGraphStore()
    store.upsert_relations(
        [
            RelationRecord(
                "r1",
                "CEO_OF",
                "s",
                "t1",
                head_name="Start",
                tail_name="Apex Holdings",
                confidence=0.95,
                tenant_id="default",
            ),
            RelationRecord(
                "r2",
                "PARTNER_OF",
                "s",
                "t2",
                head_name="Start",
                tail_name="apex   holdings",
                confidence=0.5,
                tenant_id="default",
            ),
            RelationRecord(
                "r3",
                "SUBSIDIARY_OF",
                "s",
                "t3",
                head_name="Start",
                tail_name="Beta Corp",
                confidence=0.4,
                tenant_id="default",
            ),
        ]
    )
    expander = BeamExpander(store, BeamConfig(beam_width=2))
    frontier = expander.beam_expand(
        "Start",
        max_hops=1,
        preferred_relations=None,
        sub_question=None,
        tenant_id="default",
    )
    hop1 = [item for item in frontier if len(item.rels) == 1]
    assert len(hop1) == 2
    assert {item.node_name for item in hop1} == {"Apex Holdings", "Beta Corp"}
