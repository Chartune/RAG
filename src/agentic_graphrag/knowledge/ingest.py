"""Document ingest and chunking (FR-KG-01)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from agentic_graphrag.core.ports.stores import ChunkRecord, DocumentRecord
from agentic_graphrag.knowledge.markdown_chunker import chunk_markdown

_SUPPORTED = {".md", ".txt", ".html", ".htm"}


def _doc_id_from_path(path: Path) -> str:
    return hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:16]


def load_document(path: Path) -> DocumentRecord:
    text = path.read_text(encoding="utf-8", errors="replace")
    # Strip simple HTML tags if needed
    if path.suffix.lower() in {".html", ".htm"}:
        text = re.sub(r"<script[\s\S]*?</script>", " ", text, flags=re.I)
        text = re.sub(r"<style[\s\S]*?</style>", " ", text, flags=re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
    return DocumentRecord(
        doc_id=_doc_id_from_path(path),
        title=path.stem,
        content=text,
        metadata={
            "source_path": str(path),
            "filename": path.name,
            "suffix": path.suffix.lower(),
        },
    )


def load_documents_from_dir(directory: str | Path) -> list[DocumentRecord]:
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Document directory not found: {root}")
    docs: list[DocumentRecord] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in _SUPPORTED:
            docs.append(load_document(path))
    return docs


def chunk_text(
    text: str,
    *,
    chunk_size: int = 1200,
    overlap: int = 150,
) -> list[str]:
    return [c.text for c in chunk_markdown(text, chunk_size=chunk_size, overlap=overlap)]


def chunk_document(
    doc: DocumentRecord,
    *,
    chunk_size: int = 1200,
    overlap: int = 150,
) -> list[ChunkRecord]:
    structured = chunk_markdown(doc.content, chunk_size=chunk_size, overlap=overlap)
    tenant = doc.tenant_id or str(doc.metadata.get("tenant_id") or "")
    records: list[ChunkRecord] = []
    for i, item in enumerate(structured):
        meta: dict[str, object] = {"title": doc.title, **doc.metadata}
        if item.section_path:
            meta["section_path"] = item.section_path
            meta["section_heading"] = item.section_heading
        records.append(
            ChunkRecord(
                chunk_id=f"{doc.doc_id}:{i}",
                doc_id=doc.doc_id,
                text=item.text,
                index=i,
                metadata=meta,
                tenant_id=tenant,
            )
        )
    return records
