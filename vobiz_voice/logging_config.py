"""Production log rotation, retention, and privacy-safe redaction filter."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re

from .backup_recovery import _restrict_windows_acl

DEFAULT_LOG_FILE = Path("logs") / "vobiz_voice.log"
DEFAULT_LOG_MAX_BYTES = 10 * 1024 * 1024  # 10 MiB
DEFAULT_LOG_BACKUP_COUNT = 10

_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE)
_DSN_RE = re.compile(r"(postgres(?:ql)?://)[^\s'\"]+", re.IGNORECASE)
_PHONE_RE = re.compile(r"(?<!\d)(\+[1-9]\d{6,14})(?!\d)")


def redact_sensitive_text(text: str) -> str:
    """Redact bearer tokens, database DSNs, and full E.164 phone numbers from log lines."""
    redacted = _BEARER_RE.sub(r"\1[REDACTED]", text)
    redacted = _DSN_RE.sub(r"\1[REDACTED]", redacted)
    redacted = _PHONE_RE.sub("[PHONE_REDACTED]", redacted)
    return redacted


class PrivacyRedactingFilter(logging.Filter):
    """Ensure credentials, DSNs, and full phone numbers are masked before writing logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        cleaned = redact_sensitive_text(rendered)
        if cleaned != rendered:
            record.msg = cleaned
            record.args = ()
        return True


def configure_production_logging(
    *,
    log_file: Path | None = None,
    max_bytes: int | None = None,
    backup_count: int | None = None,
    level: int = logging.INFO,
) -> RotatingFileHandler:
    """Configure a single idempotent RotatingFileHandler for vobiz_voice and uvicorn."""
    target_path = Path(
        log_file
        or os.environ.get("VOBIZ_LOG_FILE")
        or DEFAULT_LOG_FILE
    )
    resolved_max_bytes = (
        max_bytes
        if max_bytes is not None
        else int(os.environ.get("VOBIZ_LOG_MAX_BYTES", str(DEFAULT_LOG_MAX_BYTES)))
    )
    resolved_backup_count = (
        backup_count
        if backup_count is not None
        else int(os.environ.get("VOBIZ_LOG_BACKUP_COUNT", str(DEFAULT_LOG_BACKUP_COUNT)))
    )
    if resolved_max_bytes < 1024:
        raise ValueError("max_bytes must be at least 1024")
    if resolved_backup_count < 1:
        raise ValueError("backup_count must be at least 1")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    _restrict_windows_acl(target_path.parent)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    for existing in root_logger.handlers:
        if (
            isinstance(existing, RotatingFileHandler)
            and getattr(existing, "_vobiz_managed", False)
            and Path(existing.baseFilename).resolve() == target_path.resolve()
        ):
            return existing

    handler = RotatingFileHandler(
        filename=str(target_path),
        maxBytes=resolved_max_bytes,
        backupCount=resolved_backup_count,
        encoding="utf-8",
        delay=True,
    )
    handler._vobiz_managed = True  # type: ignore[attr-defined]
    handler.setLevel(level)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s %(levelname)s [%(name)s] %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S%z",
        )
    )
    handler.addFilter(PrivacyRedactingFilter())
    root_logger.addHandler(handler)
    return handler
