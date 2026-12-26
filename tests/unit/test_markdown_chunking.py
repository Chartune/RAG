"""Unit tests for structure-aware Markdown chunking and heading breadcrumbs."""

from __future__ import annotations

import pytest

from agentic_graphrag.core.ports.stores import DocumentRecord
from agentic_graphrag.knowledge.ingest import chunk_document, chunk_text


def _build_30_row_revenue_table() -> str:
    lines = [
        "# Q4 Financial Report",
        "",
        "## Revenue Breakdown",
        "",
        "| Product | Region | Revenue | YoY Growth |",
        "| --- | --- | --- | --- |",
    ]
    for i in range(1, 31):
        lines.append(f"| Enterprise_Cloud_{i:02d} | APAC_{i:02d} | ${i}.39M | +{10 + i}% |")
    return "\n".join(lines)


def test_30_row_markdown_table_has_no_mid_row_or_token_splits() -> None:
    doc = DocumentRecord(
        doc_id="report.md",
        title="Q4 Report",
        content=_build_30_row_revenue_table(),
        tenant_id="acme",
    )
    chunks = chunk_document(doc, chunk_size=400, overlap=60)
    assert len(chunks) >= 3

    seen_rows: list[str] = []
    for i, ch in enumerate(chunks):
        assert ch.chunk_id == f"report.md:{i}"
        assert ch.tenant_id == "acme"
        assert ch.metadata["section_path"] == "Q4 Financial Report > Revenue Breakdown"
        assert ch.metadata["section_heading"] == "Revenue Breakdown"

        lines = [ln for ln in ch.text.splitlines() if ln.strip()]
        assert lines[0] == "## Q4 Financial Report > Revenue Breakdown"
        assert lines[1] == "| Product | Region | Revenue | YoY Growth |"
        assert lines[2] == "| --- | --- | --- | --- |"
        data_rows = lines[3:]
        assert data_rows, "Every table chunk should contain at least one data row"
        for row in data_rows:
            assert row.startswith("| Enterprise_Cloud_")
            assert row.endswith("% |")
            assert row.count("|") == 5
            seen_rows.append(row)

    assert len(seen_rows) == 30
    assert seen_rows[0] == "| Enterprise_Cloud_01 | APAC_01 | $1.39M | +11% |"
    assert seen_rows[-1] == "| Enterprise_Cloud_30 | APAC_30 | $30.39M | +40% |"


def test_chunk_text_plain_table_repeats_header_at_top() -> None:
    rows = [
        "| Key | Value |",
        "| --- | --- |",
        *[f"| item_{i:02d} | value_{i:02d}_payload |" for i in range(1, 16)],
    ]
    chunks = chunk_text("\n".join(rows), chunk_size=160, overlap=40)
    assert len(chunks) >= 2
    for ch in chunks:
        lines = ch.splitlines()
        assert lines[0] == "| Key | Value |"
        assert lines[1] == "| --- | --- |"
        for row in lines[2:]:
            assert row.startswith("| item_") and row.endswith(" |")


def test_mixed_english_and_cjk_sentences_and_clean_overlap() -> None:
    sentences = [
        "Revenue reached $1.39M in Q4.",
        "增长率达到18.5%！",
        "Did Enterprise_Cloud outperform expectations?",
        "核心客户留存率保持在98%。",
        "Guidance for policy.md remains unchanged!",
        "下一季度是否继续扩张？",
        "Final audited numbers arrive in March.",
    ]
    text = " ".join(sentences)
    chunks = chunk_text(text, chunk_size=120, overlap=50)
    assert len(chunks) >= 2

    # Every chunk starts and ends cleanly on a sentence boundary (never mid-word or mid-number).
    for ch in chunks:
        assert "$1" not in ch or "$1.39M" in ch
        assert "18." not in ch or "18.5%" in ch
        assert "policy." not in ch or "policy.md" in ch
        assert ch[-1] in ".!?。！？"

    # Consecutive chunks overlap on complete sentence(s), not raw character offsets.
    overlap_found = False
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        if any(s in prev and nxt.startswith(s) for s in sentences):
            overlap_found = True
    assert overlap_found


def test_multiline_prose_overlap_aligns_to_complete_lines() -> None:
    lines = [f"- Policy rule number {i:02d} applies to all regions." for i in range(1, 12)]
    chunks = chunk_text("\n".join(lines), chunk_size=180, overlap=70)
    assert len(chunks) >= 2
    for ch in chunks:
        for ln in ch.splitlines():
            assert ln in lines
    assert chunks[1].splitlines()[0] in chunks[0].splitlines()


def test_nested_heading_stack_tracks_section_path_and_resets_on_sibling() -> None:
    md = (
        "# Handbook\n\n"
        "## Security\n\n"
        "### Access Control\n\n"
        "Use hardware keys for production access.\n\n"
        "## Billing\n\n"
        "Invoices are issued monthly.\n"
    )
    doc = DocumentRecord(doc_id="hb.md", title="Handbook", content=md)
    chunks = chunk_document(doc, chunk_size=500, overlap=50)
    assert len(chunks) == 2

    assert chunks[0].metadata["section_path"] == "Handbook > Security > Access Control"
    assert chunks[0].metadata["section_heading"] == "Access Control"
    assert chunks[0].text.startswith("### Handbook > Security > Access Control\n\n")
    assert "hardware keys" in chunks[0].text

    assert chunks[1].metadata["section_path"] == "Handbook > Billing"
    assert chunks[1].metadata["section_heading"] == "Billing"
    assert chunks[1].text.startswith("## Handbook > Billing\n\n")
    assert "Invoices" in chunks[1].text


def test_fenced_code_block_kept_intact_and_split_cleanly_when_oversized() -> None:
    small = "# Setup\n\n```python\ndef hello():\n    return 'world'\n```\n"
    small_chunks = chunk_text(small, chunk_size=300, overlap=30)
    assert len(small_chunks) == 1
    assert "```python\ndef hello():\n    return 'world'\n```" in small_chunks[0]

    body = "\n".join(f"x_{i} = {i} * 2" for i in range(1, 20))
    big = f"```python\n{body}\n```"
    big_chunks = chunk_text(big, chunk_size=100, overlap=20)
    assert len(big_chunks) >= 2
    for ch in big_chunks:
        lines = ch.splitlines()
        assert lines[0] == "```python"
        assert lines[-1] == "```"
        for ln in lines[1:-1]:
            assert ln.startswith("x_") and ln.endswith(" * 2")


def test_edge_cases_empty_heading_only_and_invalid_size() -> None:
    assert chunk_text("   \n\t  ") == []
    assert chunk_text("# Standalone Heading") == ["# Standalone Heading"]
    with pytest.raises(ValueError, match="positive"):
        chunk_text("hello", chunk_size=0)
