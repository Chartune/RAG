"""Markdown block parser: headings, fenced code blocks, tables, and prose paragraphs."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_TABLE_SEP_RE = re.compile(
    r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$|^\s*\|\s*:?-{3,}:?\s*\|\s*$"
)


@dataclass(frozen=True)
class MarkdownBlock:
    """A single structural block inside a Markdown section."""

    kind: str  # "prose" | "table" | "code"
    text: str
    header: str = ""
    rows: tuple[str, ...] = ()
    fence_open: str = ""
    fence_close: str = ""


@dataclass
class MarkdownSection:
    """A Markdown heading scope and its ordered body blocks."""

    section_path: str = ""
    section_heading: str = ""
    heading_level: int = 0
    blocks: list[MarkdownBlock] = field(default_factory=list)
    has_child: bool = False


def parse_markdown_sections(text: str) -> list[MarkdownSection]:
    """Parse normalized Markdown text into heading-scoped sections and blocks."""
    lines = text.split("\n")
    stack: list[tuple[int, str]] = []
    sections: list[MarkdownSection] = []
    current = MarkdownSection()
    idx = 0
    while idx < len(lines):
        ln = lines[idx]
        if not ln.strip():
            idx += 1
            continue
        heading = _HEADING_RE.match(ln)
        if heading:
            current = _start_heading_section(sections, current, stack=stack, heading=heading)
            idx += 1
            continue
        block, idx = _consume_block(lines, idx)
        current.blocks.append(block)
    if current.blocks or (current.section_path and not current.has_child):
        sections.append(current)
    return sections


def _is_table_start(lines: list[str], idx: int) -> bool:
    if idx + 1 >= len(lines):
        return False
    header, sep = lines[idx], lines[idx + 1]
    return "|" in header and "|" in sep and bool(_TABLE_SEP_RE.match(sep))


def _consume_block(lines: list[str], idx: int) -> tuple[MarkdownBlock, int]:
    fence = _FENCE_OPEN_RE.match(lines[idx])
    if fence:
        return _consume_fence(lines, idx, fence.group(1))
    if _is_table_start(lines, idx):
        return _consume_table(lines, idx)
    return _consume_prose(lines, idx)


def _consume_fence(lines: list[str], idx: int, fence: str) -> tuple[MarkdownBlock, int]:
    char, min_len = fence[0], len(fence)
    close_re = re.compile(rf"^ {{0,3}}{re.escape(char)}{{{min_len},}}\s*$")
    open_line = lines[idx]
    body: list[str] = []
    idx += 1
    close_line = fence
    while idx < len(lines):
        if close_re.match(lines[idx]):
            close_line = lines[idx]
            idx += 1
            break
        body.append(lines[idx])
        idx += 1
    block = MarkdownBlock(
        kind="code",
        text="\n".join([open_line, *body, close_line]),
        rows=tuple(body),
        fence_open=open_line,
        fence_close=close_line,
    )
    return block, idx


def _consume_table(lines: list[str], idx: int) -> tuple[MarkdownBlock, int]:
    header_text = f"{lines[idx]}\n{lines[idx + 1]}"
    idx += 2
    rows: list[str] = []
    while idx < len(lines):
        ln = lines[idx]
        if not ln.strip() or "|" not in ln:
            break
        if _HEADING_RE.match(ln) or _FENCE_OPEN_RE.match(ln):
            break
        rows.append(ln)
        idx += 1
    full = "\n".join([header_text, *rows]) if rows else header_text
    return MarkdownBlock(kind="table", text=full, header=header_text, rows=tuple(rows)), idx


def _consume_prose(lines: list[str], idx: int) -> tuple[MarkdownBlock, int]:
    para: list[str] = []
    while idx < len(lines):
        ln = lines[idx]
        if not ln.strip():
            break
        if _HEADING_RE.match(ln) or _FENCE_OPEN_RE.match(ln) or _is_table_start(lines, idx):
            break
        para.append(ln)
        idx += 1
    return MarkdownBlock(kind="prose", text="\n".join(para)), idx


def _update_heading_stack(
    stack: list[tuple[int, str]], level: int, title: str
) -> tuple[str, str, int]:
    while stack and stack[-1][0] >= level:
        stack.pop()
    stack.append((level, title))
    return " > ".join(t for _, t in stack), title, level


def _start_heading_section(
    sections: list[MarkdownSection],
    current: MarkdownSection,
    *,
    stack: list[tuple[int, str]],
    heading: re.Match[str],
) -> MarkdownSection:
    level = len(heading.group(1))
    title = heading.group(2).strip()
    if current.section_path and level > current.heading_level:
        current.has_child = True
    if current.blocks or (current.section_path and not current.has_child):
        sections.append(current)
    path, name, lvl = _update_heading_stack(stack, level, title)
    return MarkdownSection(section_path=path, section_heading=name, heading_level=lvl)
