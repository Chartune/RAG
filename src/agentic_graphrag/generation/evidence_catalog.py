"""Evidence catalog persisted on the chain so API/UI can resolve citation clicks."""

from __future__ import annotations

from agentic_graphrag.core.evidence import Candidate
from agentic_graphrag.core.reasoning import ReasoningChain

# Persisted-evidence caps: bound audit-row size without dropping citable rows.
EVIDENCE_CATALOG_LIMIT = 50
EVIDENCE_CONTENT_CHARS = 800
# Shared snippet cap for both answer generation and entailment verification.
EVIDENCE_SNIPPET_CHARS = 500


def _attach_evidence_catalog(chain: ReasoningChain, evidence: list[Candidate]) -> None:
    """Persist cited evidence first, then fill remaining slots up to the cap."""
    selected = _select_catalog_candidates(chain, evidence)
    catalog = [_catalog_entry(c) for c in selected]
    chain.metadata = {**(chain.metadata or {}), "evidence": catalog}


def _select_catalog_candidates(chain: ReasoningChain, evidence: list[Candidate]) -> list[Candidate]:
    by_id: dict[str, Candidate] = {}
    for candidate in evidence:
        by_id.setdefault(candidate.id, candidate)

    cited_ids = _cited_evidence_ids(chain, by_id)
    selected = [by_id[eid] for eid in cited_ids[:EVIDENCE_CATALOG_LIMIT]]
    remaining = EVIDENCE_CATALOG_LIMIT - len(selected)
    if remaining <= 0:
        return selected

    cited_set = set(cited_ids)
    uncited = [
        (candidate.score, idx, candidate)
        for idx, candidate in enumerate(by_id.values())
        if candidate.id not in cited_set
    ]
    uncited.sort(key=lambda item: (item[0], item[1]), reverse=True)
    selected.extend(candidate for _, _, candidate in uncited[:remaining])
    return selected


def _cited_evidence_ids(chain: ReasoningChain, by_id: dict[str, Candidate]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for claim in chain.claims:
        for eid in claim.evidence_ids:
            if eid in by_id and eid not in seen:
                seen.add(eid)
                ordered.append(eid)
    return ordered


def _catalog_entry(candidate: Candidate) -> dict[str, object]:
    """One catalog row, flagged when its content was cut.

    ``truncated`` is load-bearing downstream: ``eval/metrics_evidence.py``
    re-checks claim↔evidence overlap against *this* persisted text, so a
    supporting token living past the cut would make the eval gate stricter than
    the runtime gate it exists to mirror (BL-13). The flag lets it abstain
    instead of accusing the row of fabricating.
    """
    content = candidate.content or ""
    source = candidate.source
    return {
        "id": candidate.id,
        "content": content[:EVIDENCE_CONTENT_CHARS],
        "truncated": len(content) > EVIDENCE_CONTENT_CHARS,
        "source": source.value,
        "score": candidate.score,
    }
