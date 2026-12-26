"""Graph multi-hop retrieval: candidate / citation assembly (FR-RT-02 / P2-RT-01).

Beam traversal and relation scoring live in
:mod:`agentic_graphrag.retrieval.graph_beam`. Path helpers in
:mod:`agentic_graphrag.retrieval.graph_paths`.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

from agentic_graphrag.core.evidence import Candidate, CandidateSource, Citation
from agentic_graphrag.core.ports.stores import EntityRecord, GraphStore, RelationRecord
from agentic_graphrag.knowledge.temporal import validity_label
from agentic_graphrag.retrieval.graph_beam import (
    _BRIDGE_EDGES,
    BeamConfig,
    BeamExpander,
    BeamItem,
    RelationEmbedSim,
    blend_relation_score,
    infer_relation_types,
    normalize_name,
    relation_relevance,
)
from agentic_graphrag.retrieval.graph_paths import path_candidates, score_paths
from agentic_graphrag.retrieval.graph_relation import is_head_entity
from agentic_graphrag.retrieval.provenance import source_chunk_ids, source_citations

if TYPE_CHECKING:
    from agentic_graphrag.config import AppConfig, GraphRetrievalConfig

__all__ = [
    "GraphRetriever",
    "blend_relation_score",
    "infer_relation_types",
    "relation_relevance",
]


class GraphRetriever:
    def __init__(
        self,
        store: GraphStore,
        *,
        max_neighbors_per_layer: int = 50,
        max_paths: int = 20,
        default_neighbor_hops: int = 1,
        default_path_hops: int = 4,
        beam_width: int = 20,
        high_degree_threshold: int = 30,
        relation_relevance_threshold: float = 0.12,
        bridge_edges_per_layer: int = _BRIDGE_EDGES,
        relation_embed_sim: RelationEmbedSim | None = None,
    ) -> None:
        self.store = store
        self.max_neighbors_per_layer = max_neighbors_per_layer
        self.max_paths = max_paths
        self.default_neighbor_hops = default_neighbor_hops
        self.default_path_hops = default_path_hops
        self.beam_width = beam_width
        self.high_degree_threshold = high_degree_threshold
        self.relation_relevance_threshold = relation_relevance_threshold
        self.bridge_edges_per_layer = bridge_edges_per_layer
        self.relation_embed_sim = relation_embed_sim
        self._beam = BeamExpander(
            store,
            BeamConfig(
                max_neighbors_per_layer=max_neighbors_per_layer,
                max_paths=max_paths,
                beam_width=beam_width,
                high_degree_threshold=high_degree_threshold,
                relation_relevance_threshold=relation_relevance_threshold,
                bridge_edges_per_layer=bridge_edges_per_layer,
                relation_embed_sim=relation_embed_sim,
            ),
        )

    @classmethod
    def from_config(
        cls,
        store: GraphStore,
        cfg: GraphRetrievalConfig | AppConfig | None = None,
        *,
        relation_embed_sim: RelationEmbedSim | None = None,
    ) -> GraphRetriever:
        """Build from application / graph retrieval config (P2-RT-01 caps)."""
        from agentic_graphrag.config import AppConfig, get_config

        if cfg is None:
            g = get_config().retrieval.graph
        elif isinstance(cfg, AppConfig):
            g = cfg.retrieval.graph
        else:
            g = cfg
        return cls(
            store,
            max_neighbors_per_layer=g.max_neighbors_per_layer,
            max_paths=g.max_paths,
            default_neighbor_hops=g.max_hop_neighbors,
            default_path_hops=g.max_path_hops,
            beam_width=g.beam_width,
            high_degree_threshold=g.high_degree_threshold,
            relation_relevance_threshold=g.relation_relevance_threshold,
            bridge_edges_per_layer=g.bridge_edges_per_layer,
            relation_embed_sim=relation_embed_sim,
        )

    def neighbors(
        self,
        entity_name: str,
        *,
        max_hops: int | None = None,
        relation_types: list[str] | None = None,
        limit: int | None = None,
        sub_question: str | None = None,
        tenant_id: str | None = None,
    ) -> list[Candidate]:
        hops = max_hops if max_hops is not None else self.default_neighbor_hops
        lim = min(limit or self.max_neighbors_per_layer, self.max_neighbors_per_layer)
        preferred = relation_types or infer_relation_types(
            sub_question, min_score=self.relation_relevance_threshold
        )
        beams = self._beam.beam_expand(
            entity_name,
            max_hops=max(1, hops),
            preferred_relations=preferred,
            sub_question=sub_question,
            tenant_id=tenant_id,
        )
        ranked = self._rank_neighbor_edges(beams, entity_name)
        return self._neighbor_candidates(ranked[:lim], entity_name, preferred)

    def _rank_neighbor_edges(
        self,
        beams: list[BeamItem],
        entity_name: str,
    ) -> list[tuple[float, RelationRecord, EntityRecord, str]]:
        best: dict[str, tuple[float, int, RelationRecord, EntityRecord, str, int]] = {}
        qn = normalize_name(entity_name)
        seen = 0
        for sc, rel, ent in _iter_beam_edges(beams):
            head, tail, content = _edge_labels(rel, ent, entity_name)
            key = f"{rel.type}:{normalize_name(head)}:{normalize_name(tail)}"
            names = (head, tail, rel.head_name or "", rel.tail_name or "")
            seed_rank = 0 if _names_touch_seed(names, qn) else 1
            prev = best.get(key)
            if prev is None:
                best[key] = (sc, seed_rank, rel, ent, content, seen)
                seen += 1
            elif sc > prev[0]:
                best[key] = (sc, min(seed_rank, prev[1]), rel, ent, content, prev[5])
        ranked = sorted(best.values(), key=lambda t: (-t[0], t[1], t[5]))
        return [(sc, rel, ent, content) for sc, _sr, rel, ent, content, _ord in ranked]

    def _neighbor_candidates(
        self,
        ranked: list[tuple[float, RelationRecord, EntityRecord, str]],
        entity_name: str,
        preferred: list[str] | None,
    ) -> list[Candidate]:
        out: list[Candidate] = []
        for i, (sc, rel, ent, content) in enumerate(ranked):
            head = rel.head_name or entity_name
            tail = rel.tail_name or ent.name
            sources = source_citations([rel])
            out.append(
                Candidate(
                    id=f"nbr:{normalize_name(head)}:{rel.type}:{normalize_name(tail)}",
                    source=CandidateSource.GRAPH_NEIGHBOR,
                    content=content,
                    score=sc,
                    structured={
                        "kind": "neighbor",
                        "query_entity": entity_name,
                        "relation": rel.type,
                        "head": head,
                        "tail": tail,
                        "neighbor": ent.name,
                        "neighbor_type": ent.type,
                        "attributes": ent.attributes,
                        "relation_attributes": rel.attributes,
                        "preferred_relations": preferred,
                        "source_chunk_ids": source_chunk_ids(sources),
                    },
                    citations=[
                        Citation(entity_id=ent.id, relation_id=rel.id, span=content),
                        *sources,
                    ],
                    metadata={"beam_rank": i},
                )
            )
        return out

    def paths(
        self,
        source_name: str,
        target_name: str,
        *,
        max_hops: int | None = None,
        limit: int | None = None,
        sub_question: str | None = None,
        tenant_id: str | None = None,
    ) -> list[Candidate]:
        hops = max_hops if max_hops is not None else self.default_path_hops
        lim = min(limit or self.max_paths, self.max_paths)
        preferred = infer_relation_types(sub_question, min_score=self.relation_relevance_threshold)
        path_rows = self.store.paths(
            source_name, target_name, max_hops=hops, limit=lim * 3, tenant_id=tenant_id
        )
        if not path_rows:
            path_rows = self._beam.beam_paths(
                source_name,
                target_name,
                max_hops=hops,
                preferred_relations=preferred,
                sub_question=sub_question,
                tenant_id=tenant_id,
            )
        scored = score_paths(path_rows, sub_question)
        return path_candidates(scored[:lim], source_name, target_name)

    def subgraph(
        self,
        seed_entities: list[str],
        *,
        max_hops: int | None = None,
        relation_types: list[str] | None = None,
        limit: int | None = None,
        sub_question: str | None = None,
        tenant_id: str | None = None,
    ) -> list[Candidate]:
        """Seed set + relation constraints → union of pruned neighbor expansions."""
        hops = max_hops if max_hops is not None else self.default_neighbor_hops
        per_seed = max(1, (limit or self.max_neighbors_per_layer) // max(len(seed_entities), 1))
        seen: set[str] = set()
        out: list[Candidate] = []
        for seed in seed_entities:
            if not seed.strip():
                continue
            group = self.neighbors(
                seed,
                max_hops=hops,
                relation_types=relation_types,
                limit=per_seed,
                sub_question=sub_question,
                tenant_id=tenant_id,
            )
            for c in group:
                if c.id in seen:
                    continue
                seen.add(c.id)
                out.append(c)
        out.sort(key=lambda c: (-c.score, c.id))
        lim = limit or self.max_neighbors_per_layer
        return out[:lim]


def _iter_beam_edges(
    beams: list[BeamItem],
) -> Iterator[tuple[float, RelationRecord, EntityRecord]]:
    for item in beams:
        if item.edges:
            rel, ent = item.edges[-1]
            yield item.score, rel, ent


def _edge_labels(rel: RelationRecord, ent: EntityRecord, entity_name: str) -> tuple[str, str, str]:
    head, tail = rel.head_name or entity_name, rel.tail_name or ent.name
    ent_type = ent.type.strip()
    is_head = bool(ent_type) and is_head_entity(rel, ent, (head, tail))
    h_lbl = f"{head} ({ent_type})" if is_head else head
    t_lbl = f"{tail} ({ent_type})" if ent_type and not is_head else tail
    return head, tail, f"{h_lbl} -[{rel.type}]-> {t_lbl}{validity_label(rel.attributes)}"


def _names_touch_seed(names: tuple[str, ...], seed_norm: str) -> bool:
    """True when any endpoint name exactly matches the normalized seed entity."""
    if not seed_norm:
        return True
    return any(normalize_name(name) == seed_norm for name in names if name)
