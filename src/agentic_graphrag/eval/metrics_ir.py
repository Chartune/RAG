"""Ranked IR metrics (Recall@K, Precision@K, MRR, NDCG@K) over retrieval traces."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any

from agentic_graphrag.core.json_types import JsonObject
from agentic_graphrag.eval.metrics_evidence import (
    _item_in_blob,
    _skip_for_hops,
    gold_evidence_items,
)

DEFAULT_IR_KS: tuple[int, ...] = (1, 3, 5, 10)


@dataclass
class RowIRMetrics:
    """Ranked IR scores for a single evaluation row."""

    recall_at_k: dict[str, float] = field(default_factory=dict)
    precision_at_k: dict[str, float] = field(default_factory=dict)
    mrr: float = 0.0
    ndcg_at_k: dict[str, float] = field(default_factory=dict)


@dataclass
class AggregateIRMetrics:
    """Macro-averaged ranked IR scores across eligible evaluation rows."""

    recall_at_k: dict[str, float] = field(default_factory=dict)
    precision_at_k: dict[str, float] = field(default_factory=dict)
    mrr: float | None = None
    ndcg_at_k: dict[str, float] = field(default_factory=dict)


def ranked_retrieved_texts(row: dict[str, Any]) -> list[str]:
    """Extract ordered, deduplicated retrieved item texts from hits and evidence_ids."""
    chain = row.get("chain")
    if not isinstance(chain, dict):
        return []
    catalog = _catalog_text_by_id(chain)
    ordered_ids = _ordered_hit_ids(chain)
    return [f"{hit_id} {catalog.get(hit_id, '')}".strip().lower() for hit_id in ordered_ids]


def _catalog_text_by_id(chain: dict[str, Any]) -> dict[str, str]:
    meta = chain.get("metadata") if isinstance(chain.get("metadata"), dict) else {}
    catalog = chain.get("evidence") or (meta.get("evidence") if meta else None) or []
    out: dict[str, str] = {}
    for ev in catalog:
        if isinstance(ev, dict) and ev.get("id"):
            out[str(ev["id"])] = str(ev.get("content") or "")
    return out


def _ordered_hit_ids(chain: dict[str, Any]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for step in chain.get("steps") or []:
        if not isinstance(step, dict):
            continue
        for hit_id in _step_hit_ids(step):
            if hit_id and hit_id not in seen:
                seen.add(hit_id)
                ordered.append(hit_id)
    return ordered


def _step_hit_ids(step: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for tc in step.get("tool_calls") or []:
        if isinstance(tc, dict):
            ids.extend(str(h) for h in (tc.get("hits") or []) if h)
    ids.extend(str(e) for e in (step.get("evidence_ids") or []) if e)
    return ids


def ir_metrics_for_row(
    row: dict[str, Any],
    cases_by_id: dict[str, JsonObject],
    *,
    ks: tuple[int, ...] = DEFAULT_IR_KS,
    min_hops: int = 2,
) -> RowIRMetrics | None:
    """Compute Recall@K, Precision@K, MRR, and NDCG@K for one row."""
    if _skip_for_hops(row, cases_by_id, min_hops=min_hops):
        return None
    gold_items = gold_evidence_items(row, cases_by_id)
    if not gold_items:
        return None
    docs = ranked_retrieved_texts(row)
    rels = [1 if _doc_relevant(doc, gold_items) else 0 for doc in docs]
    return RowIRMetrics(
        recall_at_k={str(k): _recall_at_k(docs, gold_items, k) for k in ks},
        precision_at_k={str(k): _precision_at_k(rels, k) for k in ks},
        mrr=_mrr(rels),
        ndcg_at_k={str(k): _ndcg_at_k(rels, len(gold_items), k) for k in ks},
    )


def _doc_relevant(doc: str, gold_items: list[str]) -> bool:
    return any(_item_in_blob(item, doc) for item in gold_items)


def _recall_at_k(docs: list[str], gold_items: list[str], k: int) -> float:
    if not docs or not gold_items or k <= 0:
        return 0.0
    top = docs[:k]
    hits = sum(1 for item in gold_items if any(_item_in_blob(item, doc) for doc in top))
    return hits / len(gold_items)


def _precision_at_k(rels: list[int], k: int) -> float:
    if not rels or k <= 0:
        return 0.0
    return sum(rels[:k]) / k


def _mrr(rels: list[int]) -> float:
    for idx, rel in enumerate(rels):
        if rel:
            return 1.0 / (idx + 1)
    return 0.0


def _ndcg_at_k(rels: list[int], n_gold: int, k: int) -> float:
    if not rels or n_gold <= 0 or k <= 0:
        return 0.0
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(rels[:k]) if rel)
    if dcg <= 0.0:
        return 0.0
    ideal = min(k, n_gold)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal))
    return min(1.0, dcg / idcg) if idcg > 0.0 else 0.0


def aggregate_ir_metrics(
    per_row: list[RowIRMetrics],
    *,
    ks: tuple[int, ...] = DEFAULT_IR_KS,
) -> AggregateIRMetrics:
    """Average per-row ranked IR metrics across all scored rows."""
    if not per_row:
        return AggregateIRMetrics()
    keys = [str(k) for k in ks]
    return AggregateIRMetrics(
        recall_at_k={k: statistics.fmean(r.recall_at_k[k] for r in per_row) for k in keys},
        precision_at_k={k: statistics.fmean(r.precision_at_k[k] for r in per_row) for k in keys},
        mrr=statistics.fmean(r.mrr for r in per_row),
        ndcg_at_k={k: statistics.fmean(r.ndcg_at_k[k] for r in per_row) for k in keys},
    )
