"""Claim ↔ graph-edge relation consistency (docs/design/BUSINESS_LOGIC.md BL-13).

Lexical overlap plus object anchoring still lets a claim cite a real edge that
asserts a *different* relation: "Apex Holdings' CEO is Elena Varga" citing
``Elena Varga -[WORKED_AT]-> Apex Holdings`` names both endpoints. This module
reads the relation a claim asserts (bilingual cue words) and the relation(s) a
graph edge or path asserts (``-[REL]->`` in its content) and requires them to be
compatible. It works on evidence *content*, so the offline evaluator can apply
the identical check to persisted catalogs.

Claims with no relation cue, and evidence without an edge marker (text chunks),
are not judged here — that is the entailment judge's job.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_EDGE = re.compile(r"\[([A-Z][A-Z_]+)(?:#[^\]]*)?\]")
_EDGE_ENDPOINTS = re.compile(r"([^\[\]\n]+?)\s*-\[[A-Z][A-Z_]+(?:#[^\]]*)?\]->\s*([^\(\n]+)")
_TITLE_SPAN = re.compile(r"\b[A-Z][A-Za-z0-9-]*(?:\s+[A-Z][A-Za-z0-9-]*)+\b")
_STEM_CUES = frozenset(
    {
        "found",
        "co-found",
        "acquir",
        "produce",
        "manufactur",
        "compet",
        "employ",
        "headquarter",
        "particip",
        "supplier",
    }
)

RELATION_CUES: dict[str, tuple[str, ...]] = {
    "CEO_OF": ("ceo", "chief executive", "首席执行官", "总裁", "执行长"),
    "FOUNDED": ("found", "co-found", "创立", "创办", "创始"),
    "PARENT_OF": ("parent", "owns", "owned by", "母公司", "控股", "旗下"),
    "SUBSIDIARY_OF": ("subsidiary", "子公司", "附属"),
    "ACQUIRED": ("acquir", "bought", "收购", "并购"),
    "PRODUCES": ("produce", "product", "manufactur", "makes", "生产", "产品", "制造"),
    "SUPPLIES_FOR": ("supplier", "supplies", "component", "供应", "供货", "零部件"),
    "SUPPLIES": ("supplier", "supplies", "logistics", "shipping", "供应", "物流"),
    "COMPETES_WITH": ("compet", "rival", "竞争", "竞品", "对手"),
    "WORKED_AT": ("worked", "previously", "former", "employ", "曾在", "任职", "就职"),
    "WORKS_AT": ("works at", "employ", "任职", "就职"),
    "LOCATED_IN": ("headquarter", "based in", "located", "总部", "位于"),
    "PARTICIPATED_IN": ("particip", "took part", "involved in", "参与", "参加"),
    "PARTNER_OF": ("partner", "合作", "伙伴"),
}

# Relations that state the same fact from another side or at another grain.
_COMPATIBLE: tuple[frozenset[str], ...] = (
    frozenset({"PARENT_OF", "SUBSIDIARY_OF", "ACQUIRED"}),
    frozenset({"WORKED_AT", "WORKS_AT"}),
    frozenset({"SUPPLIES", "SUPPLIES_FOR"}),
    frozenset({"PARTICIPATED_IN", "ACQUIRED"}),
)


# One-way entailment: an edge of the value type proves a claim of the key type
# (a CEO works at the company), never the other way round.
_IMPLIED_BY: dict[str, frozenset[str]] = {
    "WORKS_AT": frozenset({"CEO_OF"}),
    "WORKED_AT": frozenset({"CEO_OF", "FOUNDED"}),
}


def _strip_entity_spans(text: str, entity_spans: Iterable[str] | None = None) -> str:
    masked = text or ""
    if entity_spans:
        ordered = sorted(
            {e.strip() for e in entity_spans if e and e.strip()}, key=len, reverse=True
        )
        for span in ordered:
            masked = re.sub(rf"(?<!\w){re.escape(span)}(?!\w)", " ", masked, flags=re.IGNORECASE)
    return _TITLE_SPAN.sub(" ", masked)


def _cue_matches(lowered: str, cue: str) -> bool:
    if not cue.isascii():
        return cue in lowered
    if cue in _STEM_CUES:
        return bool(re.search(rf"(?<!\w){re.escape(cue)}[a-z]*(?!\w)", lowered))
    return bool(re.search(rf"(?<!\w){re.escape(cue)}(?!\w)", lowered))


def _edge_entities(content: str) -> list[str]:
    names: list[str] = []
    for head, tail in _EDGE_ENDPOINTS.findall(content or ""):
        if head.strip():
            names.append(head.strip())
        if tail.strip():
            names.append(tail.strip())
    return names


def claim_relations(text: str, *, entity_spans: Iterable[str] | None = None) -> set[str]:
    """Relation types a claim asserts, matching cues on word boundaries outside entity spans."""
    lowered = _strip_entity_spans(text, entity_spans).lower()
    return {
        rel for rel, cues in RELATION_CUES.items() if any(_cue_matches(lowered, c) for c in cues)
    }


def edge_relations(content: str) -> set[str]:
    """Relation types a graph edge/path content asserts (empty for text chunks)."""
    return set(_EDGE.findall(content or ""))


def expand_compatible(relations: set[str]) -> set[str]:
    out = set(relations)
    for group in _COMPATIBLE:
        if out & group:
            out |= group
    for rel in list(out):
        out |= _IMPLIED_BY.get(rel, frozenset())
    return out


def relation_consistent(claim_text: str, evidence_content: str) -> bool:
    """False only when both sides assert relations and none of them are compatible."""
    stated = edge_relations(evidence_content)
    if not stated:
        return True
    asserted = claim_relations(claim_text, entity_spans=_edge_entities(evidence_content))
    if not asserted:
        return True
    return bool(expand_compatible(asserted) & stated)
