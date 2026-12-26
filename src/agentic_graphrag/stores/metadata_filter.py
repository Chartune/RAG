"""Validated metadata filter matching and Qdrant filter translation."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from agentic_graphrag.core.tenancy import DEFAULT_TENANT, canonical_tenant

_VALID_FIELD = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)*$")
_RANGE_OPS = frozenset({"gt", "gte", "lt", "lte"})
_SCALAR_TYPES = (str, int, float, bool)
_COLLECTION_TYPES = (list, tuple, set, frozenset)


def validate_filter_field(field: str) -> str:
    """Reject empty or unsafe metadata field paths."""
    if not isinstance(field, str) or not _VALID_FIELD.fullmatch(field):
        raise ValueError(f"Invalid metadata filter field: {field!r}")
    return field


def validate_filters(filters: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate field names and supported value shapes (scalar, list, range)."""
    if not filters:
        return {}
    out: dict[str, Any] = {}
    for field, value in filters.items():
        name = validate_filter_field(field)
        _validate_filter_value(name, value)
        out[name] = value
    return out


def _validate_filter_value(field: str, value: Any) -> None:
    if isinstance(value, _SCALAR_TYPES):
        return
    if isinstance(value, _COLLECTION_TYPES):
        if all(isinstance(item, _SCALAR_TYPES) for item in value):
            return
        raise ValueError(f"Unsupported sequence element in filter {field!r}")
    if isinstance(value, Mapping):
        _validate_range_dict(field, value)
        return
    raise ValueError(f"Unsupported filter value for {field!r}: {type(value).__name__}")


def _validate_range_dict(field: str, spec: Mapping[str, Any]) -> None:
    if not spec or not set(spec).issubset(_RANGE_OPS):
        raise ValueError(f"Unsupported filter operator for {field!r}: {sorted(spec)}")
    for op, bound in spec.items():
        if isinstance(bound, bool) or not isinstance(bound, (int, float, str)):
            raise ValueError(f"Unsupported range bound for {field!r}.{op}")


def metadata_matches(metadata: Mapping[str, Any] | None, filters: Mapping[str, Any] | None) -> bool:
    """Return True when ``metadata`` satisfies every condition in ``filters``."""
    if not filters:
        return True
    meta = metadata or {}
    for field, expected in filters.items():
        found, actual = _lookup_field(meta, field)
        if not found or not _matches_condition(actual, expected):
            return False
    return True


def _lookup_field(metadata: Mapping[str, Any], field: str) -> tuple[bool, Any]:
    if field in metadata:
        return True, metadata[field]
    current: Any = metadata
    for part in field.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return False, None
        current = current[part]
    return True, current


def _matches_condition(actual: Any, expected: Any) -> bool:
    if isinstance(expected, Mapping):
        return _matches_range(actual, expected)
    if isinstance(expected, _COLLECTION_TYPES):
        return _matches_any(actual, expected)
    return _scalar_equals(actual, expected)


def _scalar_equals(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) != isinstance(expected, bool):
        return False
    return bool(actual == expected)


def _matches_any(actual: Any, candidates: Any) -> bool:
    if isinstance(actual, _COLLECTION_TYPES):
        return any(_scalar_equals(item, c) for item in actual for c in candidates)
    return any(_scalar_equals(actual, c) for c in candidates)


def _matches_range(actual: Any, bounds: Mapping[str, Any]) -> bool:
    if isinstance(actual, bool) or not isinstance(actual, (int, float, str)):
        return False
    checks = {
        "gt": lambda a, b: a > b,
        "gte": lambda a, b: a >= b,
        "lt": lambda a, b: a < b,
        "lte": lambda a, b: a <= b,
    }
    try:
        return all(checks[op](actual, bound) for op, bound in bounds.items())
    except TypeError:
        return False


def build_qdrant_filter(tenant_id: str | None, filters: Mapping[str, Any] | None) -> Any:
    """Build a Qdrant Filter combining tenant isolation with validated metadata filters."""
    validated = validate_filters(filters)
    if tenant_id is None and not validated:
        return None
    from qdrant_client.http import models as qm

    meta_conds = [_qdrant_condition(qm, k, v) for k, v in validated.items()]
    if tenant_id is None:
        return qm.Filter(must=meta_conds)
    canonical = canonical_tenant(tenant_id)
    if canonical == DEFAULT_TENANT:
        tenant_filter = qm.Filter(
            should=[
                qm.FieldCondition(key="tenant_id", match=qm.MatchAny(any=[DEFAULT_TENANT, ""])),
                qm.IsEmptyCondition(is_empty=qm.PayloadField(key="tenant_id")),
            ]
        )
        return qm.Filter(must=[tenant_filter, *meta_conds]) if meta_conds else tenant_filter
    tenant_cond = qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=canonical))
    return qm.Filter(must=[tenant_cond, *meta_conds])


def _qdrant_condition(qm: Any, field: str, value: Any) -> Any:
    key = f"metadata.{field}"
    if isinstance(value, Mapping):
        if all(isinstance(v, str) for v in value.values()):
            return qm.FieldCondition(key=key, range=qm.DatetimeRange(**value))
        return qm.FieldCondition(key=key, range=qm.Range(**value))
    if isinstance(value, _COLLECTION_TYPES):
        return qm.FieldCondition(key=key, match=qm.MatchAny(any=list(value)))
    if isinstance(value, float):
        return qm.FieldCondition(key=key, range=qm.Range(gte=value, lte=value))
    return qm.FieldCondition(key=key, match=qm.MatchValue(value=value))
