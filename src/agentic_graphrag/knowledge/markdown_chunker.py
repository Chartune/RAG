"""Structure-aware Markdown chunking with heading breadcrumbs and table header repetition."""

from __future__ import annotations

import re
from dataclasses import dataclass

from agentic_graphrag.knowledge.markdown_parser import (
    MarkdownBlock,
    MarkdownSection,
    parse_markdown_sections,
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？])(?:\s*)|(?<=[.!?])\s+")


@dataclass(frozen=True)
class StructuredChunk:
    """A chunk of text with its active Markdown heading metadata."""

    text: str
    section_path: str = ""
    section_heading: str = ""
    heading_level: int = 0


def chunk_markdown(
    text: str,
    *,
    chunk_size: int = 1200,
    overlap: int = 150,
) -> list[StructuredChunk]:
    """Split Markdown or plain text on structural boundaries with heading breadcrumbs."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    clamped_overlap = max(0, min(overlap, chunk_size - 1))
    sections = parse_markdown_sections(normalized)
    out: list[StructuredChunk] = []
    for sec in sections:
        out.extend(_chunk_section(sec, chunk_size=chunk_size, overlap=clamped_overlap))
    return out


def _chunk_section(sec: MarkdownSection, *, chunk_size: int, overlap: int) -> list[StructuredChunk]:
    breadcrumb = f"{'#' * sec.heading_level} {sec.section_path}" if sec.section_path else ""
    prefix = f"{breadcrumb}\n\n" if breadcrumb else ""
    budget = max(chunk_size - len(prefix), max(chunk_size // 2, 1)) if prefix else chunk_size
    if not sec.blocks:
        if not breadcrumb:
            return []
        return [
            StructuredChunk(
                text=breadcrumb,
                section_path=sec.section_path,
                section_heading=sec.section_heading,
                heading_level=sec.heading_level,
            )
        ]
    bodies = _pack_blocks(sec.blocks, budget=budget, overlap=overlap)
    return [
        StructuredChunk(
            text=f"{prefix}{body}" if prefix else body,
            section_path=sec.section_path,
            section_heading=sec.section_heading,
            heading_level=sec.heading_level,
        )
        for body in bodies
        if body.strip()
    ]


def _pack_blocks(blocks: list[MarkdownBlock], *, budget: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    cur = ""
    cur_kind = ""
    for blk in blocks:
        if blk.kind == "table":
            cur, cur_kind = _append_atomic_or_split(
                chunks, cur, blk=blk, pieces=_split_table(blk, budget=budget), budget=budget
            )
        elif blk.kind == "code":
            cur, cur_kind = _append_atomic_or_split(
                chunks, cur, blk=blk, pieces=_split_code(blk, budget=budget), budget=budget
            )
        else:
            cur, cur_kind = _append_prose(
                chunks, cur, blk.text, cur_kind=cur_kind, budget=budget, overlap=overlap
            )
    if cur:
        chunks.append(cur)
    return chunks


def _append_atomic_or_split(
    chunks: list[str],
    cur: str,
    *,
    blk: MarkdownBlock,
    pieces: list[str],
    budget: int,
) -> tuple[str, str]:
    if len(pieces) == 1 and cur and len(cur) + 2 + len(pieces[0]) <= budget:
        return f"{cur}\n\n{pieces[0]}", blk.kind
    if cur:
        chunks.append(cur)
    if len(pieces) == 1:
        return pieces[0], blk.kind
    chunks.extend(pieces[:-1])
    return pieces[-1], blk.kind


def _append_prose(
    chunks: list[str],
    cur: str,
    text: str,
    *,
    cur_kind: str,
    budget: int,
    overlap: int,
) -> tuple[str, str]:
    if cur and len(cur) + 2 + len(text) <= budget:
        return f"{cur}\n\n{text}", "prose"
    if cur:
        chunks.append(cur)
        seed = (
            _structural_overlap(cur, overlap=overlap, budget=budget) if cur_kind == "prose" else ""
        )
    else:
        seed = ""
    if len(text) <= budget:
        if seed and len(seed) + 2 + len(text) <= budget:
            return f"{seed}\n\n{text}", "prose"
        return text, "prose"
    pieces = _split_prose_block(text, budget=budget, overlap=overlap, initial_seed=seed)
    chunks.extend(pieces[:-1])
    return pieces[-1], "prose"


def _split_table(blk: MarkdownBlock, *, budget: int) -> list[str]:
    if not blk.rows or len(blk.text) <= budget:
        return [blk.text]
    chunks: list[str] = []
    cur = blk.header
    has_row = False
    for row in blk.rows:
        candidate = f"{cur}\n{row}"
        if has_row and len(candidate) > budget:
            chunks.append(cur)
            cur = f"{blk.header}\n{row}"
        else:
            cur = candidate
            has_row = True
    chunks.append(cur)
    return chunks


def _split_code(blk: MarkdownBlock, *, budget: int) -> list[str]:
    if not blk.rows or len(blk.text) <= budget:
        return [blk.text]
    wrapper_len = len(blk.fence_open) + len(blk.fence_close) + 2
    inner_budget = max(budget - wrapper_len, 1)
    chunks: list[str] = []
    cur_lines: list[str] = []
    cur_len = 0
    for ln in blk.rows:
        add_len = len(ln) + (1 if cur_lines else 0)
        if cur_lines and cur_len + add_len > inner_budget:
            chunks.append("\n".join([blk.fence_open, *cur_lines, blk.fence_close]))
            cur_lines = [ln]
            cur_len = len(ln)
        else:
            cur_lines.append(ln)
            cur_len += add_len
    if cur_lines:
        chunks.append("\n".join([blk.fence_open, *cur_lines, blk.fence_close]))
    return chunks


def _split_prose_block(
    text: str, *, budget: int, overlap: int, initial_seed: str = ""
) -> list[str]:
    units = _split_to_units(text, budget=budget)
    chunks: list[str] = []
    cur = initial_seed
    for unit, sep in units:
        if not cur:
            cur = unit
            continue
        if len(cur) + len(sep) + len(unit) <= budget:
            cur = f"{cur}{sep}{unit}"
            continue
        chunks.append(cur)
        seed = _structural_overlap(cur, overlap=overlap, budget=budget)
        cur = f"{seed}{sep}{unit}" if seed and len(seed) + len(sep) + len(unit) <= budget else unit
    if cur:
        chunks.append(cur)
    return chunks


def _split_to_units(text: str, *, budget: int) -> list[tuple[str, str]]:
    """Hierarchically break prose into (unit, join_separator) pairs fitting within budget."""
    units: list[tuple[str, str]] = []
    for line in text.split("\n"):
        if len(line) <= budget:
            units.append((line, "\n"))
            continue
        units.extend(_split_line_to_units(line, budget=budget))
    return units


def _split_line_to_units(line: str, *, budget: int) -> list[tuple[str, str]]:
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(line) if s.strip()]
    units: list[tuple[str, str]] = []
    for sent in sentences:
        if len(sent) <= budget:
            units.append((sent, " "))
            continue
        units.extend(_split_words(sent, budget=budget))
    return units


def _split_words(sentence: str, *, budget: int) -> list[tuple[str, str]]:
    words = sentence.split()
    units: list[tuple[str, str]] = []
    for word in words:
        if len(word) <= budget:
            units.append((word, " "))
            continue
        for start in range(0, len(word), budget):
            units.append((word[start : start + budget], ""))
    return units


def _structural_overlap(prev: str, *, overlap: int, budget: int) -> str:
    """Return trailing complete lines or sentences from ``prev`` within ``overlap``."""
    max_ov = min(overlap, max(budget // 2, 0))
    if max_ov <= 0 or not prev:
        return ""
    lines = [ln for ln in prev.split("\n") if ln.strip()]
    if len(lines) > 1:
        picked = _take_trailing(lines, sep="\n", limit=max_ov)
        if picked:
            return picked
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(lines[-1]) if s.strip()]
    if len(sentences) > 1:
        return _take_trailing(sentences, sep=" ", limit=max_ov)
    return ""


def _take_trailing(items: list[str], *, sep: str, limit: int) -> str:
    chosen: list[str] = []
    total = 0
    for item in reversed(items):
        add = len(item) + (len(sep) if chosen else 0)
        if total + add > limit:
            break
        chosen.append(item)
        total += add
    return sep.join(reversed(chosen))
