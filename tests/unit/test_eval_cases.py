"""P2-EV-01: case schema, stratification, deterministic gold generator."""

from pathlib import Path

from agentic_graphrag.config import resolve_path
from agentic_graphrag.eval.cases import (
    CaseCategory,
    EvalCase,
    StratificationSpec,
    dump_cases,
    load_cases,
    validate_stratification,
)
from agentic_graphrag.eval.gold_gen import generate_gold_cases
from agentic_graphrag.knowledge.schema_check import Triple


def test_eval_case_resolved_category():
    c = EvalCase(id="x", question="q?", gold_answer="Elena", hops=2)
    assert c.resolved_category() == CaseCategory.HOP2
    na = EvalCase(id="y", question="q?", gold_answer="no answer", hops=0)
    assert na.resolved_category() == CaseCategory.NO_ANSWER


def test_load_poc_cases_soft_stratification():
    cases = load_cases(resolve_path("evals/datasets/poc_cases.jsonl"))
    assert len(cases) >= 10
    report = validate_stratification(cases, strict_total=False)
    assert report.total == len(cases)
    # POC set is small — must not error on total when soft
    assert report.ok or not any("min_total" in e for e in report.errors)


def test_strict_stratification_fails_small_set():
    cases = [EvalCase(id="a", question="q", gold_answer="x", hops=2, category=CaseCategory.HOP2)]
    report = validate_stratification(cases, StratificationSpec(min_total=200), strict_total=True)
    assert not report.ok
    assert any("min_total" in e for e in report.errors)


def test_gold_gen_from_seed_triples():
    path = resolve_path("data/processed/seed_triples.jsonl")
    triples = [
        Triple.model_validate(__import__("json").loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cases = generate_gold_cases(triples, max_2hop=20, max_3hop=10, max_open=5, max_no_answer=20)
    cats = {}
    for c in cases:
        cats[c.resolved_category().value] = cats.get(c.resolved_category().value, 0) + 1
    assert cats.get("2hop", 0) >= 1
    assert cats.get("no_answer", 0) >= 20
    # all questions unique
    assert len({c.question for c in cases}) == len(cases)


def test_g2_dataset_meets_stratification_if_present():
    path = resolve_path("evals/datasets/g2_all.jsonl")
    if not path.exists():
        return
    cases = load_cases(path)
    report = validate_stratification(cases, strict_total=True)
    assert report.ok, report.errors
    assert report.total >= 200
    # evidence on answered cases
    for c in cases:
        if c.resolved_category().value == "no_answer":
            continue
        assert c.gold_path or c.gold_evidence, c.id


def test_split_sets_deterministic():
    from agentic_graphrag.eval.split_sets import split_gold_cases

    cases = [
        EvalCase(id=f"c{i}", question=f"Q{i}?", gold_answer="a", hops=2, category=CaseCategory.HOP2)
        for i in range(40)
    ]
    s1 = split_gold_cases(cases, heldout_ratio=0.25)
    s2 = split_gold_cases(cases, heldout_ratio=0.25)
    assert [c.id for c in s1["dev"]] == [c.id for c in s2["dev"]]
    assert len(s1["dev"]) + len(s1["heldout"]) == 40


def test_badcase_attribution_correct_row():
    from agentic_graphrag.eval.badcase import attribute_row

    row = {
        "case_id": "x",
        "gold": "Elena Varga",
        "prediction": "Elena Varga",
        "status": "answered",
        "chain": {"steps": [{"tool_calls": [{"tool": "graph_neighbors", "hits": ["Elena"]}]}]},
    }
    out = attribute_row(row, {"x": {"gold_path": ["A", "CEO_OF", "Elena Varga"], "hops": 2}})
    assert out["attribution"] == "correct"


def test_badcase_zero_hit_graph_and_no_answer_attribution():
    from agentic_graphrag.eval.badcase import attribute_row

    cases = {"m1": {"gold_path": ["NovaTech", "CEO_OF", "Marcus Chen"], "hops": 0}}
    zero_graph_row = {
        "case_id": "m1",
        "gold": "Marcus Chen",
        "prediction": "无法基于现有知识回答",
        "status": "no_answer",
        "chain": {
            "steps": [
                {
                    "sub_question": "Who is CEO_OF NovaTech Marcus Chen?",
                    "tool_calls": [{"tool": "graph_neighbors", "hits": []}],
                }
            ]
        },
    }
    res = attribute_row(zero_graph_row, cases)
    assert res["attribution"] == "graph_missing"
    assert res["hops"] == 0

    retrieval_miss = {
        "case_id": "m1",
        "gold": "Marcus Chen",
        "prediction": "无法基于现有知识回答",
        "status": "no_answer",
        "chain": {
            "steps": [
                {
                    "tool_calls": [{"tool": "graph_neighbors", "hits": ["NovaTech", "CEO_OF"]}],
                }
            ]
        },
    }
    res2 = attribute_row(retrieval_miss, cases)
    assert res2["attribution"] == "retrieval"


def test_cli_write_accuracy_dir_and_file_out(tmp_path: Path):
    import argparse
    import json

    from agentic_graphrag.cli.cases import _known_entities, _write_accuracy

    report_path = tmp_path / "check.jsonl"
    report_path.write_text(
        json.dumps(
            {
                "case_id": "c1",
                "question": "Who is CEO of Apex Holdings?",
                "gold": "Elena Varga",
                "prediction": "Elena Varga",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    args_dir = argparse.Namespace(
        out=str(tmp_path),
        memory_graph=False,
        seed_triples="data/processed/seed_triples.jsonl",
    )
    assert _known_entities(args_dir) is not None
    _write_accuracy(report_path, tmp_path, args_dir)
    assert (tmp_path / "poc_accuracy.json").exists()
    assert (tmp_path / "check_accuracy.json").exists()
    acc_data = json.loads((tmp_path / "check_accuracy.json").read_text(encoding="utf-8"))
    assert "strict" in acc_data

    file_target = tmp_path / "custom_acc.json"
    args_file = argparse.Namespace(
        out=str(file_target),
        memory_graph=False,
        seed_triples="data/processed/seed_triples.jsonl",
    )
    _write_accuracy(report_path, tmp_path, args_file)
    assert file_target.exists()


def test_dump_and_reload(tmp_path: Path):
    cases = [
        EvalCase(
            id="t1",
            question="Who?",
            gold_answer="Elena",
            hops=2,
            category=CaseCategory.HOP2,
            gold_path=["A", "CEO_OF", "B"],
        )
    ]
    out = dump_cases(cases, tmp_path / "c.jsonl")
    loaded = load_cases(out)
    assert loaded[0].id == "t1"
    assert loaded[0].gold_path[1] == "CEO_OF"
