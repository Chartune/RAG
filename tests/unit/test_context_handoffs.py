"""Tests for context handoffs, snippet alignment, critic ordering, and fast-path escalation."""

from __future__ import annotations

import json
from typing import Any

from agentic_graphrag.agent.critic import CriticAction, CriticResult
from agentic_graphrag.agent.guardrails import GuardrailConfig
from agentic_graphrag.agent.loop_handlers import load_evidence_for_critic
from agentic_graphrag.agent.loop_runtime import AgentRuntime
from agentic_graphrag.agent.options import CritiqueContext
from agentic_graphrag.agent.pipeline_graph import _initial_state
from agentic_graphrag.agent.state import STATE_SCHEMA_VERSION, AgentState
from agentic_graphrag.agent.triage import should_escalate_fast_path
from agentic_graphrag.core.evidence import Candidate, CandidateSource
from agentic_graphrag.core.reasoning import Claim, QueryStatus, ReasoningChain
from agentic_graphrag.eval.metrics_evidence import _catalog_by_id, _claim_grounded
from agentic_graphrag.generation.answer import _format_evidence, generate_answer
from agentic_graphrag.generation.entailment import _claim_block, judge_claims
from agentic_graphrag.generation.evidence_catalog import (
    EVIDENCE_CATALOG_LIMIT,
    EVIDENCE_SNIPPET_CHARS,
)


class _AnswerAndEntailmentLLM:
    supports_entailment = True

    def __init__(self, answer_payload: dict[str, Any], verdict_payload: dict[str, Any]) -> None:
        self.answer_payload = answer_payload
        self.verdict_payload = verdict_payload
        self.calls: list[list[Any]] = []

    def complete(self, messages, *, tier=None, temperature=None, response_format=None) -> str:
        self.calls.append(messages)
        if len(self.calls) == 1:
            return json.dumps(self.answer_payload)
        return json.dumps(self.verdict_payload)


class _FactCheckingLLM:
    """Marks a claim entailed iff the supporting phrase is visible in the prompt."""

    supports_entailment = True

    def __init__(self, required_phrase: str) -> None:
        self.required_phrase = required_phrase
        self.seen_prompts: list[str] = []

    def complete(self, messages, *, tier=None, temperature=None, response_format=None) -> str:
        user_prompt = "\n".join(m.content for m in messages)
        self.seen_prompts.append(user_prompt)
        label = "entailed" if self.required_phrase in user_prompt else "not_enough_info"
        return json.dumps({"verdicts": [{"index": 0, "label": label}]})


class _StubExecutor:
    known_entities: list[str] = []

    def __init__(self, candidates: list[Candidate]) -> None:
        self._candidates = candidates

    def run(self, text, *, entities_hint=None, allow_llm=True, tenant_id=None):
        return list(self._candidates), []


def test_evidence_catalog_persists_late_hop_cited_target_past_index_50() -> None:
    evidence = [
        Candidate(
            id=f"cand:{i}",
            source=CandidateSource.FULLTEXT_CHUNK,
            content=f"Background note {i} about unrelated operations.",
            score=0.9 - i * 0.01,
        )
        for i in range(55)
    ]
    target = Candidate(
        id="cand:55",
        source=CandidateSource.GRAPH_NEIGHBOR,
        content="Elena Varga -[CEO_OF]-> Apex Holdings (Company)",
        score=0.2,
    )
    evidence.append(target)
    assert len(evidence) == 56

    llm = _AnswerAndEntailmentLLM(
        answer_payload={
            "answer": "Elena Varga is the CEO of Apex Holdings.",
            "status": "answered",
            "claims": [
                {
                    "text": "Elena Varga is the CEO of Apex Holdings",
                    "evidence_ids": ["cand:55"],
                }
            ],
            "missing_info": [],
        },
        verdict_payload={"verdicts": [{"index": 0, "label": "entailed"}]},
    )

    chain = ReasoningChain(question="Who is the CEO of the parent company of NovaTech?")
    out = generate_answer(chain, evidence, llm, allow_llm=True)

    assert out.status == QueryStatus.ANSWERED
    catalog_rows = out.metadata["evidence"]
    assert len(catalog_rows) == EVIDENCE_CATALOG_LIMIT
    assert catalog_rows[0]["id"] == "cand:55"

    catalog = _catalog_by_id(out.model_dump())
    assert "cand:55" in catalog
    assert _claim_grounded(out.claims[0].model_dump(), catalog) is True


def test_entailment_sees_supporting_fact_between_chars_410_and_480() -> None:
    prefix = "A" * 410
    supporting_fact = "Elena Varga is the CEO of Apex Holdings and leads global strategy."
    content = prefix + supporting_fact + ("Z" * 100)
    assert 410 <= content.index(supporting_fact)
    assert content.index(supporting_fact) + len(supporting_fact) <= EVIDENCE_SNIPPET_CHARS

    cand = Candidate(
        id="doc:long",
        source=CandidateSource.FULLTEXT_CHUNK,
        content=content,
        score=0.95,
    )
    claim = Claim(text="Elena Varga is the CEO of Apex Holdings", evidence_ids=["doc:long"])

    formatted = _format_evidence([cand])
    block = _claim_block(0, claim, {cand.id: cand})
    assert supporting_fact in formatted
    assert supporting_fact in block

    judge = _FactCheckingLLM(supporting_fact)
    reason, report = judge_claims([claim], [cand], judge)
    assert reason == ""
    assert report["entailment"] == {"0": "entailed"}


def test_critic_receives_top_20_current_hop_candidates_in_fusion_rank_order(monkeypatch) -> None:
    older = [
        Candidate(
            id=f"old:{i}",
            source=CandidateSource.FULLTEXT_CHUNK,
            content=f"Older hop evidence {i}",
            score=0.5,
        )
        for i in range(20)
    ]
    current = [
        Candidate(
            id=f"cur:{i}",
            source=CandidateSource.GRAPH_NEIGHBOR,
            content=f"Current hop evidence {i}",
            score=1.0 - i * 0.01,
        )
        for i in range(25)
    ]
    # Fusion rank intentionally differs from MemoryState insertion order (reversed + interleaved).
    fusion_rank_ids = [f"cur:{i}" for i in reversed(range(25))]
    all_ev = older + current
    chain = ReasoningChain(
        question="q",
        steps=[{"hop": 2, "sub_question": "sq2", "evidence_ids": fusion_rank_ids}],
    )
    state: AgentState = {
        "question": "q",
        "chain": chain.model_dump(),
        "sub_questions": [{"id": "sq2", "text": "sq2"}],
        "current_index": 0,
        "hop": 2,
        "evidence": [c.model_dump() for c in all_ev],
        "allow_llm": False,
    }

    ordered = load_evidence_for_critic(state)
    assert [c.id for c in ordered] == fusion_rank_ids

    captured: list[CritiqueContext] = []

    def fake_critique(ctx: CritiqueContext, _llm=None, *, allow_llm: bool = True) -> CriticResult:
        captured.append(ctx)
        return CriticResult(action=CriticAction.SUFFICIENT, sub_answered=True, global_answered=True)

    monkeypatch.setattr("agentic_graphrag.agent.loop_runtime.critique", fake_critique)
    rt = AgentRuntime(_StubExecutor([]), None, GuardrailConfig(max_hops=3))
    rt.node_critic(state)

    assert len(captured) == 1
    assert [c.id for c in captured[0].evidence[:20]] == fusion_rank_ids[:20]


def test_should_escalate_fast_path_for_all_weak_statuses() -> None:
    assert should_escalate_fast_path(2, has_graph=True, answer_status="no_answer") is True
    assert should_escalate_fast_path(2, has_graph=True, answer_status="partial") is True
    assert should_escalate_fast_path(10, has_graph=True, answer_status="no_answer") is True
    assert should_escalate_fast_path(10, has_graph=True, answer_status="partial") is True
    # Existing rules for answered chains remain intact.
    assert should_escalate_fast_path(0, has_graph=True, answer_status="answered") is True
    assert should_escalate_fast_path(1, has_graph=False, answer_status="answered") is True
    assert should_escalate_fast_path(2, has_graph=False, answer_status="answered") is False
    assert should_escalate_fast_path(2, has_graph=True, answer_status="answered") is False


def test_escalated_run_retains_seed_evidence_through_planner_and_hop_1() -> None:
    seed_evidence = [
        Candidate(
            id="seed:1",
            source=CandidateSource.GRAPH_NEIGHBOR,
            content="Apex Holdings -[PARENT_OF]-> NovaTech Industries",
            score=0.9,
        ),
        Candidate(
            id="seed:2",
            source=CandidateSource.FULLTEXT_CHUNK,
            content="NovaTech Industries is a subsidiary of Apex Holdings.",
            score=0.8,
        ),
    ]
    hop1_evidence = [
        Candidate(
            id="hop1:1",
            source=CandidateSource.GRAPH_NEIGHBOR,
            content="Elena Varga -[CEO_OF]-> Apex Holdings",
            score=0.95,
        )
    ]

    chain = ReasoningChain(question="Who is the CEO of the parent company of NovaTech?")
    state = _initial_state(
        chain.question,
        chain,
        allow_llm=False,
        tenant_id="t1",
        seed_evidence=seed_evidence,
    )
    assert state["state_version"] == STATE_SCHEMA_VERSION == 2

    rt = AgentRuntime(_StubExecutor(hop1_evidence), None, GuardrailConfig(max_hops=3))
    after_planner = rt.node_planner(state)
    assert {"seed:1", "seed:2"}.issubset(rt.memory.evidence.keys())
    assert {e["id"] for e in after_planner["memory_snapshot"]["evidence"]} == {"seed:1", "seed:2"}

    after_hop1 = rt.node_executor(after_planner)
    assert {"seed:1", "seed:2", "hop1:1"}.issubset(rt.memory.evidence.keys())
    assert {"seed:1", "seed:2", "hop1:1"}.issubset({e["id"] for e in after_hop1["evidence"]})


def test_hydrate_from_state_recovers_seed_evidence_without_memory_snapshot() -> None:
    seed = Candidate(
        id="seed:only",
        source=CandidateSource.FULLTEXT_CHUNK,
        content="Inherited fast-path evidence.",
        score=0.7,
    )
    state: AgentState = {
        "question": "q",
        "chain": ReasoningChain(question="q").model_dump(),
        "evidence": [seed.model_dump()],
        "allow_llm": False,
    }
    rt = AgentRuntime(_StubExecutor([]), None, GuardrailConfig(max_hops=2))
    rt._hydrate_from_state(state)
    assert "seed:only" in rt.memory.evidence
