"""Unit tests for native alias resolution across graph stores, ingestion, and resolution."""

from __future__ import annotations

from unittest.mock import MagicMock

from agentic_graphrag.core.enums import ResolutionMethod
from agentic_graphrag.core.ports.stores import ChunkRecord, EntityRecord, RelationRecord
from agentic_graphrag.knowledge.graph_ingest import GraphIngestDeps, GraphIngestor
from agentic_graphrag.knowledge.resolution import EntityResolver
from agentic_graphrag.knowledge.resolution_merge import MergeApply, apply_entity_merge
from agentic_graphrag.stores.memory_graph import InMemoryGraphStore
from agentic_graphrag.stores.neo4j_codec import (
    aliases_for_neo4j,
    aliases_from_neo4j,
    aliases_lower_for_neo4j,
    node_to_entity,
)
from agentic_graphrag.stores.neo4j_queries import (
    entity_by_name_query,
    neighbors_query,
    one_hop_query,
    paths_query,
)
from agentic_graphrag.stores.neo4j_store import Neo4jGraphStore


class _FakeNode(dict):
    def __init__(self, label: str, **props: object) -> None:
        super().__init__(props)
        self.labels = {label}


def _mock_neo4j_store() -> tuple[Neo4jGraphStore, MagicMock]:
    store = Neo4jGraphStore.__new__(Neo4jGraphStore)
    session = MagicMock()
    driver = MagicMock()
    driver.session.return_value.__enter__.return_value = session
    store._driver = driver
    return store, session


def test_memory_graph_post_merge_alias_lookup_neighbors_and_paths() -> None:
    store = InMemoryGraphStore()
    keep = EntityRecord(
        id="e-novatech", name="NovaTech", type="Company", aliases=["NVT"], tenant_id="t1"
    )
    drop = EntityRecord(id="e-novatech-corp", name="NovaTech Corp", type="Company", tenant_id="t1")
    parent = EntityRecord(id="e-apex", name="Apex Holdings", type="Company", tenant_id="t1")
    ceo = EntityRecord(id="e-elena", name="Elena Varga", type="Person", tenant_id="t1")
    store.upsert_entities([keep, drop, parent, ceo])
    store.upsert_relations(
        [
            RelationRecord(
                id="r-parent",
                type="PARENT_OF",
                head_id=parent.id,
                tail_id=drop.id,
                head_name=parent.name,
                tail_name=drop.name,
                tenant_id="t1",
            ),
            RelationRecord(
                id="r-ceo",
                type="CEO_OF",
                head_id=ceo.id,
                tail_id=parent.id,
                head_name=ceo.name,
                tail_name=parent.name,
                tenant_id="t1",
            ),
        ]
    )

    apply_entity_merge(MergeApply(store=store, keep=keep, drop=drop, canonical="NovaTech"))

    for alias in ("NovaTech Corp", "NVT", "nvt", "  novatech   corp "):
        found = store.get_entity_by_name(alias, tenant_id="t1")
        assert found is not None
        assert found.id == keep.id
        assert found.name == "NovaTech"

        nbrs = store.neighbors(alias, max_hops=1, tenant_id="t1")
        assert [ent.name for _, ent in nbrs] == ["Apex Holdings"]

        found_paths = store.paths(alias, "Elena Varga", max_hops=3, tenant_id="t1")
        assert len(found_paths) == 1
        assert [node.name for node in found_paths[0].nodes] == [
            "NovaTech",
            "Apex Holdings",
            "Elena Varga",
        ]

    # Querying a path between canonical name and its own alias returns no self-path.
    assert store.paths("NovaTech", "NVT", tenant_id="t1") == []


def test_memory_graph_canonical_precedence_and_tenant_isolation() -> None:
    store = InMemoryGraphStore()
    alpha_alias = EntityRecord(
        id="e-1", name="Alphabet", type="Company", aliases=["Shared"], tenant_id="t1"
    )
    alpha_canonical = EntityRecord(id="e-2", name="Shared", type="Company", tenant_id="t1")
    beta_only = EntityRecord(
        id="e-3", name="Beta Corp", type="Company", aliases=["Shared"], tenant_id="t2"
    )
    beta_partner = EntityRecord(id="e-4", name="Beta Partner", type="Company", tenant_id="t2")
    store.upsert_entities([alpha_alias, alpha_canonical, beta_only, beta_partner])
    store.upsert_relations(
        [
            RelationRecord(
                id="r-beta",
                type="PARTNER_OF",
                head_id=beta_only.id,
                tail_id=beta_partner.id,
                head_name=beta_only.name,
                tail_name=beta_partner.name,
                tenant_id="t2",
            )
        ]
    )

    # Canonical match wins over alias match within the same tenant.
    hit_t1 = store.get_entity_by_name("Shared", tenant_id="t1")
    assert hit_t1 is not None and hit_t1.id == alpha_canonical.id

    # Tenant isolation: identical alias in t2 resolves only to t2's entity and edges.
    hit_t2 = store.get_entity_by_name("Shared", tenant_id="t2")
    assert hit_t2 is not None and hit_t2.id == beta_only.id
    assert [ent.name for _, ent in store.neighbors("Shared", tenant_id="t2")] == ["Beta Partner"]
    assert store.neighbors("Shared", tenant_id="t1") == []


def test_memory_graph_index_invalidation_on_mutations() -> None:
    store = InMemoryGraphStore()
    e1 = EntityRecord(id="e1", name="Alpha", type="Company", aliases=["ALP"], tenant_id="t1")
    store.upsert_entities([e1])
    assert store.get_entity_by_name("ALP", tenant_id="t1") == e1

    # Upsert updates aliases and invalidates index.
    e1_updated = EntityRecord(
        id="e1", name="Alpha", type="Company", aliases=["ALP2"], tenant_id="t1"
    )
    store.upsert_entities([e1_updated])
    assert store.get_entity_by_name("ALP", tenant_id="t1") is None
    assert store.get_entity_by_name("ALP2", tenant_id="t1") == e1_updated

    # Delete removes entity from index.
    store.delete_entity("e1", tenant_id="t1")
    assert store.get_entity_by_name("ALP2", tenant_id="t1") is None

    # Clear invalidates index.
    store.upsert_entities([e1_updated])
    assert store.get_entity_by_name("ALP2", tenant_id="t1") == e1_updated
    store.clear()
    assert store.get_entity_by_name("ALP2", tenant_id="t1") is None


def test_neo4j_codec_and_upsert_preserve_aliases_and_lowercase() -> None:
    node = _FakeNode(
        "Company",
        id="e-nvt",
        name="NovaTech",
        aliases=["NVT", "NovaTech Corp"],
        tenant_id="t1",
    )
    ent = node_to_entity(node)
    assert ent.aliases == ["NVT", "NovaTech Corp"]
    assert aliases_for_neo4j([" NVT ", "NVT", "", "NovaTech Corp"]) == ["NVT", "NovaTech Corp"]
    assert aliases_lower_for_neo4j([" NVT ", "NovaTech  Corp"]) == ["nvt", "novatech corp"]
    assert aliases_from_neo4j(None) == []

    store, session = _mock_neo4j_store()
    session.run.return_value.single.return_value = {"id": "e-nvt"}
    assert store.upsert_entities([ent]) == 1
    query = session.run.call_args.args[0]
    kwargs = session.run.call_args.kwargs
    assert "e.aliases = $aliases" in query
    assert "e.aliases_lower = $aliases_lower" in query
    assert kwargs["aliases"] == ["NVT", "NovaTech Corp"]
    assert kwargs["aliases_lower"] == ["nvt", "novatech corp"]


def test_neo4j_queries_are_alias_aware_parameterized_and_canonical_first() -> None:
    store, session = _mock_neo4j_store()
    node = _FakeNode(
        "Company",
        id="e-nvt",
        name="NovaTech",
        aliases=["NVT", "NovaTech Corp"],
        tenant_id="t1",
    )
    session.run.return_value.single.return_value = {"e": node}

    found = store.get_entity_by_name("NVT", entity_type="Company", tenant_id="t1")
    assert found is not None
    assert found.aliases == ["NVT", "NovaTech Corp"]
    get_query = session.run.call_args.args[0]
    assert "NVT" not in get_query
    assert "aliases_lower" in get_query
    assert "ORDER BY CASE WHEN toLower(e.name) = toLower($name) THEN 0 ELSE 1 END ASC" in get_query
    assert "$tenant_id" in get_query

    for cypher in (
        entity_by_name_query(),
        one_hop_query(None),
        neighbors_query(2, ["PARENT_OF"]),
        paths_query(3),
    ):
        assert "aliases_lower" in cypher
        assert "coalesce(" in cypher
        assert "ORDER BY CASE WHEN" in cypher
        assert "$tenant_id" in cypher


def test_graph_ingestor_canonicalizes_aliases_without_duplicate_nodes() -> None:
    store = InMemoryGraphStore()
    alphabet = EntityRecord(
        id="e-alphabet",
        name="Alphabet",
        type="Company",
        aliases=["Google", "Google LLC"],
        tenant_id="t1",
    )
    store.upsert_entities([alphabet])

    ingestor = GraphIngestor(GraphIngestDeps(graph=store))
    chunk = ChunkRecord(
        chunk_id="c1",
        doc_id="d1",
        text="The CEO of Google is Sundar Pichai.",
        index=0,
        tenant_id="t1",
    )
    res = ingestor.ingest_chunks([chunk], tenant_id="t1")
    assert res.accepted == 1

    entities = store.list_entities(limit=50, tenant_id="t1")
    names = {e.name for e in entities}
    assert "Alphabet" in names
    assert "Google" not in names
    nbrs = store.neighbors("Alphabet", tenant_id="t1")
    assert any(ent.name == "Sundar Pichai" for _, ent in nbrs)


def test_graph_ingestor_known_names_prefers_canonical_over_alias() -> None:
    store = InMemoryGraphStore()
    store.upsert_entities(
        [
            EntityRecord(
                id="e1", name="Alphabet", type="Company", aliases=["Shared"], tenant_id="t1"
            ),
            EntityRecord(id="e2", name="Shared", type="Company", tenant_id="t1"),
        ]
    )
    ingestor = GraphIngestor(GraphIngestDeps(graph=store))
    known = ingestor._known_names("t1")
    assert known["shared"] == "Shared"
    assert known["alphabet"] == "Alphabet"


def test_entity_resolver_loads_from_store_and_matches_persisted_aliases() -> None:
    store = InMemoryGraphStore()
    alphabet = EntityRecord(
        id="e-alphabet",
        name="Alphabet",
        type="Company",
        aliases=["Google", "Google LLC"],
        tenant_id="t1",
    )
    google = EntityRecord(id="e-google", name="Google", type="Company", tenant_id="t1")
    other_tenant = EntityRecord(id="e-other", name="Google", type="Company", tenant_id="t2")
    store.upsert_entities([alphabet, google, other_tenant])

    resolver = EntityResolver(similarity_threshold=0.72, auto_merge_threshold=0.92)

    cands = resolver.find_candidates([alphabet, google, other_tenant])
    assert len(cands) == 1
    assert cands[0].method == ResolutionMethod.ALIAS
    assert cands[0].score >= 0.95

    # Default entities=None loads via EntityLister and merges only within tenant_id="t1".
    res = resolver.resolve(store, entities=None, tenant_id="t1", allow_llm=False, dry_run=False)
    assert len(res.merges) == 1
    assert {e.name for e in store.list_entities(tenant_id="t1")} == {"Alphabet"}
    assert store.get_entity_by_name("Google", tenant_id="t1") is not None
    assert store.get_entity_by_name("Google", tenant_id="t1").name == "Alphabet"  # type: ignore[union-attr]
    # Tenant t2 is untouched.
    assert {e.id for e in store.list_entities(tenant_id="t2")} == {"e-other"}
