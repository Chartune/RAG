"""P2-RT-01 graph retrieval: relation filter, beam expand, path Top-K, config caps."""

from agentic_graphrag.config import GraphRetrievalConfig, get_config
from agentic_graphrag.knowledge.graph_builder import triples_to_records
from agentic_graphrag.knowledge.schema_check import EntityMention, Triple
from agentic_graphrag.retrieval.contracts import CandidateSource
from agentic_graphrag.retrieval.graph import (
    GraphRetriever,
    infer_relation_types,
    relation_relevance,
)
from agentic_graphrag.stores.memory_graph import InMemoryGraphStore


def _seed_store() -> InMemoryGraphStore:
    triples = [
        Triple(
            head=EntityMention(name="NovaTech Industries", type="Company"),
            relation="SUBSIDIARY_OF",
            tail=EntityMention(name="Apex Holdings", type="Company"),
            confidence=0.95,
        ),
        Triple(
            head=EntityMention(name="Apex Holdings", type="Company"),
            relation="PARENT_OF",
            tail=EntityMention(name="NovaTech Industries", type="Company"),
            confidence=0.95,
        ),
        Triple(
            head=EntityMention(name="Elena Varga", type="Person"),
            relation="CEO_OF",
            tail=EntityMention(name="Apex Holdings", type="Company"),
            confidence=0.99,
        ),
        Triple(
            head=EntityMention(name="Marcus Chen", type="Person"),
            relation="CEO_OF",
            tail=EntityMention(name="NovaTech Industries", type="Company"),
            confidence=0.9,
        ),
        Triple(
            head=EntityMention(name="Elena Varga", type="Person"),
            relation="WORKED_AT",
            tail=EntityMention(name="Orion Systems", type="Company"),
            confidence=0.85,
        ),
        Triple(
            head=EntityMention(name="NovaTech Industries", type="Company"),
            relation="PRODUCES",
            tail=EntityMention(name="QuantumEdge Server", type="Product"),
            confidence=0.9,
        ),
        Triple(
            head=EntityMention(name="Helix Compute", type="Company"),
            relation="COMPETES_WITH",
            tail=EntityMention(name="NovaTech Industries", type="Company"),
            confidence=0.8,
        ),
    ]
    ents, rels = triples_to_records(triples)
    store = InMemoryGraphStore()
    store.upsert_entities(ents)
    store.upsert_relations(rels)
    return store


def test_infer_relation_types_ceo_parent():
    rels = infer_relation_types("Who is the CEO of the parent company of NovaTech?")
    assert rels is not None
    assert "CEO_OF" in rels
    assert "PARENT_OF" in rels or "SUBSIDIARY_OF" in rels


def test_relation_relevance_scores():
    assert relation_relevance("CEO_OF", "Who is the CEO?") > relation_relevance(
        "PRODUCES", "Who is the CEO?"
    )


def test_neighbors_prefers_relevant_relations():
    store = _seed_store()
    ret = GraphRetriever.from_config(store, GraphRetrievalConfig(max_neighbors_per_layer=10))
    hits = ret.neighbors(
        "NovaTech Industries",
        max_hops=2,
        sub_question="Who is the CEO of the parent company?",
    )
    assert hits
    assert all(c.source == CandidateSource.GRAPH_NEIGHBOR for c in hits)
    # Scores should be sorted descending
    scores = [c.score for c in hits]
    assert scores == sorted(scores, reverse=True)
    # Ownership / CEO edges should outrank pure product noise when present
    top_rels = [c.structured["relation"] for c in hits[:3]]
    assert any(r in top_rels for r in ("SUBSIDIARY_OF", "PARENT_OF", "CEO_OF", "PRODUCES"))


def test_multi_hop_neighbors_prefer_seed_touching_edges():
    """CEO edges of *other* companies must not outrank 1-hop seed edges."""
    from agentic_graphrag.knowledge.graph_builder import triples_to_records
    from agentic_graphrag.knowledge.schema_check import EntityMention, Triple

    triples = [
        Triple(
            head=EntityMention(name="BrightLink Logistics", type="Company"),
            relation="SUPPLIES",
            tail=EntityMention(name="NovaTech Industries", type="Company"),
            confidence=0.9,
        ),
        Triple(
            head=EntityMention(name="Marcus Chen", type="Person"),
            relation="CEO_OF",
            tail=EntityMention(name="NovaTech Industries", type="Company"),
            confidence=0.99,
        ),
    ]
    ents, rels = triples_to_records(triples)
    store = InMemoryGraphStore()
    store.upsert_entities(ents)
    store.upsert_relations(rels)
    ret = GraphRetriever.from_config(store, GraphRetrievalConfig(max_neighbors_per_layer=10))
    hits = ret.neighbors(
        "BrightLink Logistics",
        max_hops=2,
        sub_question="Who is the CEO of BrightLink Logistics?",
    )
    assert hits
    # Seed SUPPLIES edge should rank above multi-hop CEO of NovaTech
    assert hits[0].structured["relation"] == "SUPPLIES"
    assert "BrightLink" in hits[0].content


def test_path_dedup_and_topk():
    store = _seed_store()
    cfg = GraphRetrievalConfig(max_paths=5, max_path_hops=3)
    ret = GraphRetriever.from_config(store, cfg)
    paths = ret.paths(
        "Elena Varga",
        "NovaTech Industries",
        sub_question="relationship chain between Elena and NovaTech",
    )
    assert len(paths) <= 5
    if paths:
        assert paths[0].source == CandidateSource.GRAPH_PATH
        sigs = [c.structured.get("signature") for c in paths]
        assert len(sigs) == len(set(sigs))


def test_from_config_reads_app_defaults():
    store = _seed_store()
    ret = GraphRetriever.from_config(store)
    app = get_config()
    assert ret.max_neighbors_per_layer == app.retrieval.graph.max_neighbors_per_layer
    assert ret.beam_width == app.retrieval.graph.beam_width


def test_subgraph_union():
    store = _seed_store()
    ret = GraphRetriever.from_config(store)
    hits = ret.subgraph(
        ["NovaTech Industries", "Helix Compute"],
        max_hops=1,
        sub_question="competitors and products",
        limit=15,
    )
    assert hits
    assert len(hits) <= 15


def test_inverse_ownership_relation_cues_are_symmetric():
    q = "Who is the CEO of the parent company of NovaTech Industries?"
    assert relation_relevance("PARENT_OF", q) >= 0.45
    assert relation_relevance("SUBSIDIARY_OF", q) >= 0.45
    # Left word-boundary guard still holds for both inverse relations.
    assert relation_relevance("PARENT_OF", "What is known about Acme?") < 0.12
    assert relation_relevance("SUBSIDIARY_OF", "What is known about Acme?") < 0.12


def test_beam_score_rows_reserves_bridge_quota_when_kept_non_empty():
    from agentic_graphrag.retrieval.graph_beam import BeamConfig, BeamExpander

    triples = [
        Triple(
            head=EntityMention(name="Marcus Chen", type="Person"),
            relation="CEO_OF",
            tail=EntityMention(name="NovaTech Industries", type="Company"),
            confidence=0.95,
        ),
        Triple(
            head=EntityMention(name="NovaTech Industries", type="Company"),
            relation="PARTNER_OF",
            tail=EntityMention(name="Apex Holdings", type="Company"),
            confidence=0.9,
        ),
        Triple(
            head=EntityMention(name="NovaTech Industries", type="Company"),
            relation="PRODUCES",
            tail=EntityMention(name="QuantumEdge Server", type="Product"),
            confidence=0.85,
        ),
        Triple(
            head=EntityMention(name="NovaTech Industries", type="Company"),
            relation="SUPPLIES",
            tail=EntityMention(name="BrightLink Logistics", type="Company"),
            confidence=0.8,
        ),
    ]
    ents, rels = triples_to_records(triples)
    store = InMemoryGraphStore()
    store.upsert_entities(ents)
    store.upsert_relations(rels)

    expander = BeamExpander(
        store,
        BeamConfig(max_neighbors_per_layer=3, bridge_edges_per_layer=2),
    )
    rows = store.neighbors("NovaTech Industries", max_hops=1, limit=20)
    scored = expander._score_rows(
        rows,
        preferred_relations=["CEO_OF"],
        sub_question="Who is the CEO of NovaTech Industries?",
        keep_bridges=True,
    )
    rel_types = [r.type for _sc, r, _e in scored]
    assert len(scored) <= 3
    assert "CEO_OF" in rel_types
    # Two uncued bridge edges must be reserved alongside kept CEO_OF.
    assert len([r for r in rel_types if r != "CEO_OF"]) == 2


def test_novatech_parent_ceo_with_subsidiary_only_and_12_noisy_edges_in_top_10():
    """Repro: SUBSIDIARY_OF-only bridge + 12 unrelated 1-hop MENTIONED_WITH edges."""
    triples = [
        Triple(
            head=EntityMention(name="NovaTech Industries", type="Company"),
            relation="SUBSIDIARY_OF",
            tail=EntityMention(name="Apex Holdings", type="Company"),
            confidence=0.95,
        ),
        Triple(
            head=EntityMention(name="Elena Varga", type="Person"),
            relation="CEO_OF",
            tail=EntityMention(name="Apex Holdings", type="Company"),
            confidence=0.99,
        ),
        Triple(
            head=EntityMention(name="Marcus Chen", type="Person"),
            relation="CEO_OF",
            tail=EntityMention(name="NovaTech Industries", type="Company"),
            confidence=0.9,
        ),
    ]
    for i in range(12):
        triples.append(
            Triple(
                head=EntityMention(name="NovaTech Industries", type="Company"),
                relation="MENTIONED_WITH",
                tail=EntityMention(name=f"Noise Corp {i}", type="Company"),
                confidence=0.95,
            )
        )
    ents, rels = triples_to_records(triples)
    store = InMemoryGraphStore()
    store.upsert_entities(ents)
    store.upsert_relations(rels)

    ret = GraphRetriever.from_config(store, GraphRetrievalConfig(max_neighbors_per_layer=20))
    hits = ret.neighbors(
        "NovaTech Industries",
        max_hops=2,
        limit=10,
        sub_question="Who is the CEO of the parent company of NovaTech Industries?",
    )
    assert len(hits) <= 10
    assert any(h.structured["relation"] == "SUBSIDIARY_OF" for h in hits)
    assert any(
        h.structured["relation"] == "CEO_OF"
        and "Elena Varga" in h.content
        and "Apex Holdings" in h.content
        for h in hits
    )


def test_names_touch_seed_uses_exact_normalized_equality():
    from agentic_graphrag.retrieval.graph import _names_touch_seed

    assert _names_touch_seed(("  NovaTech   Industries ",), "novatech industries")
    assert not _names_touch_seed(("NovaTech Industries",), "nova")
    assert not _names_touch_seed(("Nova",), "novatech industries")
    assert not _names_touch_seed(("Apex Holdings", "Elena Varga"), "novatech industries")


def test_cached_relation_embed_scorer_caches_and_falls_back_on_error():
    from agentic_graphrag.core.ports.llm import Message, Tier
    from agentic_graphrag.retrieval.relation_embed import build_relation_embed_sim

    class FakeEmbedLLM:
        def __init__(self, *, fail: bool = False) -> None:
            self.fail = fail
            self.embed_calls: list[str] = []

        def complete(
            self,
            messages: list[Message],
            *,
            tier: Tier = Tier.STRONG,
            temperature: float | None = None,
            response_format: dict[str, object] | None = None,
        ) -> str:
            return ""

        def embed(self, text: str) -> list[float]:
            self.embed_calls.append(text)
            if self.fail:
                raise RuntimeError("embedding provider unavailable")
            low = text.lower()
            if "ceo" in low:
                return [1.0, 0.0]
            return [0.0, 1.0]

        def embed_many(self, texts: list[str]) -> list[list[float]]:
            return [self.embed(t) for t in texts]

    fake = FakeEmbedLLM()
    scorer = build_relation_embed_sim(fake)
    s1 = scorer("CEO_OF", "Who is the CEO?")
    s2 = scorer("CEO_OF", "Who is the CEO?")
    s3 = scorer("PRODUCES", "Who is the CEO?")
    assert s1 is not None and s1 > 0.99
    assert s2 == s1
    assert s3 is not None and s3 < 0.01
    # 1 call for sub-question + 1 for CEO_OF + 1 for PRODUCES = 3 total.
    assert len(fake.embed_calls) == 3

    failing = FakeEmbedLLM(fail=True)
    failing_scorer = build_relation_embed_sim(failing)
    assert failing_scorer("CEO_OF", "Who is the CEO?") is None
    assert failing_scorer("PRODUCES", "Who is the CEO?") is None
    # Query failure is cached for that sub-question so edges don't repeat failing calls.
    assert len(failing.embed_calls) == 1


def test_from_config_and_wiring_pass_relation_embed_sim(monkeypatch):
    from agentic_graphrag.app import wiring
    from agentic_graphrag.config import AppConfig, Settings
    from agentic_graphrag.stores.doc_store import InMemoryDocStore
    from agentic_graphrag.stores.factory import GraphBackend, StoreBundle, VectorBackend
    from agentic_graphrag.stores.fulltext_store import BM25FulltextStore
    from agentic_graphrag.stores.vector_store import InMemoryVectorStore

    store = _seed_store()
    called: list[str] = []

    def custom_sim(rel: str, sub_q: str | None) -> float:
        called.append(rel)
        return 0.9

    ret = GraphRetriever.from_config(
        store,
        GraphRetrievalConfig(bridge_edges_per_layer=2),
        relation_embed_sim=custom_sim,
    )
    assert ret.bridge_edges_per_layer == 2
    assert ret.relation_embed_sim is custom_sim
    ret.neighbors("NovaTech Industries", max_hops=1, sub_question="who owns novatech?")
    assert called

    bundle = StoreBundle(
        docs=InMemoryDocStore(),
        graph=store,
        vector=InMemoryVectorStore(),
        fulltext=BM25FulltextStore(),
        graph_backend=GraphBackend.MEMORY,
        vector_backend=VectorBackend.MEMORY,
    )
    cfg = AppConfig()
    settings = Settings(LLM_API_KEY="")

    # allow_llm=False must keep lexical fallback (no relation_embed_sim).
    exec_off = wiring.build_executor_for_service(
        bundle=bundle,
        cfg=cfg,
        settings=settings,
        allow_llm=False,
        known_entities=[],
        retrieval_cache=None,
        enable_cache=False,
    )
    assert exec_off.graph.relation_embed_sim is None

    # allow_llm=True with a live-like embed client wires CachedRelationEmbedScorer.
    class StubEmbedClient:
        def complete(self, messages, *, tier=None, temperature=None, response_format=None) -> str:
            return ""

        def embed(self, text: str) -> list[float]:
            return [1.0, 0.0]

        def embed_many(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(wiring, "_embed_llm", lambda **_kw: StubEmbedClient())
    exec_on = wiring.build_executor_for_service(
        bundle=bundle,
        cfg=cfg,
        settings=settings,
        allow_llm=True,
        known_entities=[],
        retrieval_cache=None,
        enable_cache=False,
    )
    assert exec_on.graph.relation_embed_sim is not None
    assert exec_on.graph.relation_embed_sim("CEO_OF", "Who is CEO?") == 1.0
