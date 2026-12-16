"""Privacy-safe diagnostics formatting with no default output sink."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any


_SENSITIVE_KEY_RE = re.compile(
    r"(?:secret|token|api[_-]?key|password|credential|authorization|"
    r"phone|caller[_-]?id|destination|auth[_-]?id|from|to|"
    r"customer[_-]?(?:name|place)|email|address)",
    re.IGNORECASE,
)
_KNOWN_FIELD_NAMES = {
    "api_key",
    "auth_token",
    "customer",
    "customer_name",
    "customer_place",
    "exception",
    "nested",
    "note",
    "phone_number",
    "status",
}
_SAFE_VALUES_BY_FIELD = {
    "status": {
        "unknown",
        "checking",
        "warming",
        "ready",
        "degraded",
        "failed",
        "queued",
        "in_progress",
        "completed",
        "no_answer",
        "busy",
        "rejected",
        "paused",
        "running",
    }
}


def redact_text(_value: str) -> str:
    """Redact free text completely; heuristic scrubbing cannot guarantee privacy."""
    return "[REDACTED_TEXT]"


def _redact_value(key: str, value: Any) -> Any:
    if _SENSITIVE_KEY_RE.search(key):
        return "[REDACTED]"
    if isinstance(value, str):
        if value in _SAFE_VALUES_BY_FIELD.get(key, set()):
            return value
        return redact_text(value)
    if isinstance(value, Mapping):
        return redact_fields(value)
    if isinstance(value, (list, tuple)):
        return [_redact_value("", item) for item in value]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return "[REDACTED_OBJECT]"


def redact_fields(fields: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for raw_key, value in fields.items():
        if not isinstance(raw_key, str) or raw_key not in _KNOWN_FIELD_NAMES:
            key = "[REDACTED_KEY]"
        else:
            key = raw_key
        result[key] = _redact_value(key, value)
    return result


class PrivacySafeDiagnostics:
    """Pass sanitized event data to an injected sink or retain it in memory."""

    def __init__(
        self, sink: Callable[[dict[str, Any]], None] | None = None
    ) -> None:
        self._sink = sink
        self.events: list[dict[str, Any]] = []

    def emit(self, event: str, **fields: Any) -> None:
        record = {"event": redact_text(event), "fields": redact_fields(fields)}
        if self._sink is None:
            self.events.append(record)
            return
        self._sink(record)
