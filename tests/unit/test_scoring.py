from agentic_graphrag.eval.scoring import score_pair


def test_score_containment():
    s = score_pair("Elena Varga is the CEO", "Elena Varga")
    assert s["correct"] is True


def test_score_aliases():
    s = score_pair(
        "Orion Systems and Meridian Capital appear in WORKED_AT edges",
        "Orion Systems and Meridian Capital",
    )
    assert s["correct"] is True


def test_score_mismatch():
    s = score_pair("unrelated text about apples", "Elena Varga")
    assert s["correct"] is False


def test_score_yes_no_word_boundary():
    assert score_pair("I know nothing", "no")["correct"] is False
    assert score_pair("unknown", "no")["correct"] is False
    assert score_pair("not found", "no")["correct"] is False
    assert score_pair("the answer is no", "no")["correct"] is True
    assert score_pair("yesterday", "yes")["correct"] is False
    assert score_pair("yes we can", "yes")["correct"] is True


def test_score_no_answer_honest_chinese_fallback():
    pred = "无法基于现有知识回答。原因: no evidence retrieved。已探索路径摘要: (none)。"
    s = score_pair(pred, "no answer")
    assert s["correct"] is True
    assert s["method"] == "no_answer_abstain"


def test_score_no_answer_english_abstain():
    assert score_pair("Unable to answer from the knowledge base.", "no answer")["correct"]
    assert score_pair("no answer", "no answer")["correct"]


def test_score_rejects_missed_hop_partial_answers():
    assert score_pair("Marcus Chen", "Marcus Chen worked at Orion Systems")["correct"] is False
    assert (
        score_pair("Meridian Capital", "Priya Nair worked at Meridian Capital")["correct"] is False
    )
    assert score_pair("Amara Osei", "Amara Osei worked at Harbor Components")["correct"] is False
    assert (
        score_pair(
            "SiliconForge",
            "SiliconForge (and BrightLink Logistics as logistics supplier)",
        )["correct"]
        is False
    )


def test_score_rejects_negated_predictions():
    for pred in (
        "not Elena Varga",
        "It is not Elena Varga",
        "Elena Varga is not the CEO",
        "不是 Elena Varga",
    ):
        s = score_pair(pred, "Elena Varga")
        assert s["correct"] is False
        assert s["method"] == "negated"


def test_write_accuracy_summary_computes_strict_from_gold_set(tmp_path):
    import json

    from agentic_graphrag.eval.scoring import write_accuracy_summary

    report = tmp_path / "run.jsonl"
    report.write_text(
        json.dumps(
            {
                "case_id": "c1",
                "question": "Who is CEO of Apex Holdings?",
                "gold": "Elena Varga",
                "gold_set": ["Elena Varga"],
                "prediction": "Elena Varga",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "acc.json"
    write_accuracy_summary(report, out)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert "strict" in data
    assert data["strict"]["exact_set"] == 1
