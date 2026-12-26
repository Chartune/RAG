"""Lazy per-tenant canonical name and alias index for InMemoryGraphStore."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field

from agentic_graphrag.core.ports.stores import EntityRecord
from agentic_graphrag.core.tenancy import canonical_tenant

TenantBuckets = dict[str, dict[str, list[EntityRecord]]]


def normalize_entity_name(value: str) -> str:
    """Normalize an entity name or alias for case- and whitespace-insensitive matching."""
    normalized = unicodedata.normalize("NFKC", value or "")
    return " ".join(normalized.split()).lower()


@dataclass
class EntityNameIndex:
    """Per-tenant index separating canonical names from aliases for precedence."""

    canonical: TenantBuckets = field(default_factory=dict)
    aliases: TenantBuckets = field(default_factory=dict)


def build_entity_index(entities: Iterable[EntityRecord]) -> EntityNameIndex:
    """Build a fresh per-tenant canonical + alias index from entity records."""
    index = EntityNameIndex()
    for entity in entities:
        tenant = canonical_tenant(entity.tenant_id)
        canonical_key = normalize_entity_name(entity.name)
        if canonical_key:
            index.canonical.setdefault(tenant, {}).setdefault(canonical_key, []).append(entity)
        _index_aliases(index.aliases, tenant, entity)
    return index


def _index_aliases(buckets: TenantBuckets, tenant: str, entity: EntityRecord) -> None:
    if not entity.aliases:
        return
    tenant_aliases = buckets.setdefault(tenant, {})
    for alias in entity.aliases:
        alias_key = normalize_entity_name(alias)
        if alias_key:
            tenant_aliases.setdefault(alias_key, []).append(entity)


def lookup_entity(
    index: EntityNameIndex,
    name: str,
    *,
    entity_type: str | None = None,
    tenant_id: str | None = None,
) -> EntityRecord | None:
    """Resolve an entity by canonical name first, then alias, within tenant scope."""
    target = normalize_entity_name(name)
    if not target:
        return None
    canonical_hit = _find_in_buckets(
        index.canonical, target, entity_type=entity_type, tenant_id=tenant_id
    )
    if canonical_hit is not None:
        return canonical_hit
    return _find_in_buckets(index.aliases, target, entity_type=entity_type, tenant_id=tenant_id)


def _find_in_buckets(
    buckets: TenantBuckets,
    target: str,
    *,
    entity_type: str | None,
    tenant_id: str | None,
) -> EntityRecord | None:
    if tenant_id is not None:
        tenant_map = buckets.get(canonical_tenant(tenant_id))
        return _first_matching(tenant_map.get(target, ()) if tenant_map else (), entity_type)
    for tenant_map in buckets.values():
        hit = _first_matching(tenant_map.get(target, ()), entity_type)
        if hit is not None:
            return hit
    return None


def _first_matching(
    candidates: Iterable[EntityRecord], entity_type: str | None
) -> EntityRecord | None:
    for entity in candidates:
        if entity_type is None or entity.type == entity_type:
            return entity
    return None
