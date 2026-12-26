"""Storage ownership rules, independent of Web identities and authentication."""

import json

DEFAULT_TENANT = "default"


def canonical_tenant(tenant_id: str | None) -> str:
    """Normalize blank or whitespace tenant identifiers to ``DEFAULT_TENANT``."""
    cleaned = (tenant_id or "").strip()
    return cleaned or DEFAULT_TENANT


def tenant_matches(owner: str | None, requested: str | None) -> bool:
    """Unscoped tools see all records; legacy blank owners belong to default."""
    return requested is None or canonical_tenant(owner) == canonical_tenant(requested)


def scoped_id(tenant_id: str, record_id: str) -> str:
    """Unambiguous identity even when either input contains delimiters."""
    return json.dumps([canonical_tenant(tenant_id), record_id], ensure_ascii=True)
