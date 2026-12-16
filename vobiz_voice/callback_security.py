"""Vobiz form-callback authentication using pinned URLs and durable replay records."""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
from datetime import datetime, timezone
from typing import Mapping
from urllib.parse import parse_qsl, urlparse, urlunparse

from .db import DatabaseError
from .interfaces import CallbackLedgerStore, StorageError
from .models import (
    CallbackEventFamily,
    CallbackEventIdentity,
    CallbackVerificationFailure,
    CallbackVerificationResult,
)


_MAX_FORM_BYTES = 65536
_MAX_FORM_FIELDS = 100
_INVALID_PERCENT_ESCAPE = re.compile(r"%(?![0-9A-Fa-f]{2})")
_V3_NONCE = re.compile(r"[0-9]{20}", re.ASCII)


def _canonicalize_pinned_url(value: str | None) -> str | None:
    if not value or value != value.strip():
        return None
    try:
        parsed = urlparse(value)
        if (
            parsed.scheme.lower() != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.fragment
        ):
            return None
        parsed.port
    except ValueError:
        return None
    return urlunparse(
        (parsed.scheme, parsed.netloc, parsed.path, "", "", "")
    )


def _parse_form(
    raw_body: bytes | str,
) -> tuple[dict[str, str] | None, CallbackVerificationFailure | None]:
    if isinstance(raw_body, bytes):
        if len(raw_body) > _MAX_FORM_BYTES:
            return None, CallbackVerificationFailure.INVALID_FORM
        try:
            text = raw_body.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return None, CallbackVerificationFailure.INVALID_FORM
    elif isinstance(raw_body, str):
        try:
            if len(raw_body.encode("utf-8")) > _MAX_FORM_BYTES:
                return None, CallbackVerificationFailure.INVALID_FORM
        except UnicodeError:
            return None, CallbackVerificationFailure.INVALID_FORM
        text = raw_body
    else:
        return None, CallbackVerificationFailure.INVALID_FORM
    if _INVALID_PERCENT_ESCAPE.search(text):
        return None, CallbackVerificationFailure.INVALID_FORM
    try:
        pairs = parse_qsl(
            text,
            keep_blank_values=True,
            strict_parsing=True,
            encoding="utf-8",
            errors="strict",
            max_num_fields=_MAX_FORM_FIELDS,
            separator="&",
        )
    except (UnicodeError, ValueError):
        return None, CallbackVerificationFailure.INVALID_FORM

    fields: dict[str, str] = {}
    seen: set[str] = set()
    for key, value in pairs:
        normalized_key = key.casefold()
        if not key or normalized_key in seen:
            return None, CallbackVerificationFailure.DUPLICATE_FORM_KEY
        if any(ord(char) < 32 for char in key + value):
            return None, CallbackVerificationFailure.INVALID_FORM
        if any(delimiter in key or delimiter in value for delimiter in "&="):
            return None, CallbackVerificationFailure.AMBIGUOUS_FORM_ENCODING
        seen.add(normalized_key)
        fields[key] = value
    return fields, None


def _normalize_headers(
    headers: Mapping[str, str],
) -> dict[str, str] | None:
    normalized: dict[str, str] = {}
    for name, value in headers.items():
        if not isinstance(name, str) or not isinstance(value, str):
            return None
        key = name.casefold()
        if key in normalized:
            return None
        normalized[key] = value.strip()
    return normalized


def _signature_matches(signature: str, key: bytes, message: bytes, digest: str) -> bool:
    expected = base64.b64encode(
        hmac.new(key, message, digestmod=digest).digest()
    ).decode("ascii")
    try:
        return hmac.compare_digest(signature, expected)
    except TypeError:
        return False


def _callback_identity(
    fields: Mapping[str, str],
    family: CallbackEventFamily | None,
) -> CallbackEventIdentity | None:
    call_uuid = fields.get("CallUUID", "")
    event = fields.get("Event", "")
    if not call_uuid or not event:
        return None
    account_id = fields.get("auth_id") or fields.get("ParentAuthID", "")
    stream_id = fields.get("StreamID", "")
    checkpoint_name = fields.get("Name", "")

    if family is None:
        if stream_id and checkpoint_name:
            family = CallbackEventFamily.STREAM_CHECKPOINT
        elif stream_id:
            family = CallbackEventFamily.STREAM
        else:
            family = CallbackEventFamily.CALL

    if family is CallbackEventFamily.STREAM and not stream_id:
        return None
    if family is CallbackEventFamily.STREAM_CHECKPOINT and (
        not stream_id or not checkpoint_name
    ):
        return None

    if family is CallbackEventFamily.CALL:
        provider_timestamp = next(
            (
                fields[name]
                for name in (
                    "timestamp",
                    "SessionStart",
                    "EndTime",
                    "StartTime",
                    "AnswerTime",
                )
                if fields.get(name)
            ),
            "",
        )
        return CallbackEventIdentity(
            family=family,
            account_id=account_id,
            call_uuid=call_uuid,
            event=event,
            provider_timestamp=provider_timestamp,
        )
    if family is CallbackEventFamily.STREAM:
        return CallbackEventIdentity(
            family=family,
            account_id=account_id,
            call_uuid=call_uuid,
            event=event,
            provider_timestamp=fields.get("Timestamp", ""),
            stream_id=stream_id,
        )
    if family is CallbackEventFamily.STREAM_CHECKPOINT:
        return CallbackEventIdentity(
            family=family,
            account_id=account_id,
            call_uuid=call_uuid,
            event=event,
            provider_timestamp=fields.get("Timestamp", ""),
            stream_id=stream_id,
            checkpoint_name=checkpoint_name,
        )
    return None


class VobizCallbackVerifier:
    """Verify V1 on every form callback; V3 is additional and replay-protected."""

    def __init__(
        self,
        *,
        auth_id: str | None,
        auth_token: str | None,
        pinned_callback_url: str | None,
        ledger: CallbackLedgerStore | None,
    ) -> None:
        self._auth_id = auth_id
        self._auth_token = auth_token
        self._pinned_base_url = _canonicalize_pinned_url(pinned_callback_url)
        self._ledger = ledger

    def __repr__(self) -> str:
        return "<VobizCallbackVerifier configuration redacted>"

    def verify_form(
        self,
        raw_body: bytes | str,
        headers: Mapping[str, str],
        *,
        content_type: str,
        event_family: CallbackEventFamily | None = None,
        received_at: str | None = None,
    ) -> CallbackVerificationResult:
        if not self._auth_id or not self._auth_token or not self._pinned_base_url:
            return self._failure(CallbackVerificationFailure.CONFIGURATION_MISSING)

        content_media_type = content_type.partition(";")[0].strip().casefold()
        if content_media_type != "application/x-www-form-urlencoded":
            return self._failure(CallbackVerificationFailure.INVALID_FORM)
        fields, form_failure = _parse_form(raw_body)
        if form_failure is not None:
            return self._failure(form_failure)
        if fields is None:
            return self._failure(CallbackVerificationFailure.INVALID_FORM)

        account_id = fields.get("auth_id") or fields.get("ParentAuthID")
        if account_id != self._auth_id:
            return self._failure(CallbackVerificationFailure.ACCOUNT_MISMATCH)

        normalized_headers = _normalize_headers(headers)
        if normalized_headers is None:
            return self._failure(CallbackVerificationFailure.INVALID_FORM)
        signature_v1 = normalized_headers.get("x-vobiz-signature")
        if not signature_v1:
            return self._failure(CallbackVerificationFailure.INVALID_V1_SIGNATURE)
        v1_message = self._pinned_base_url + "&".join(
            f"{key}={fields[key]}" for key in sorted(fields)
        )
        key = self._auth_token.encode("utf-8")
        if not _signature_matches(
            signature_v1, key, v1_message.encode("utf-8"), "sha1"
        ):
            return self._failure(CallbackVerificationFailure.INVALID_V1_SIGNATURE)

        has_signature_v3 = "x-vobiz-signature-v3" in normalized_headers
        has_nonce_v3 = "x-vobiz-signature-v3-nonce" in normalized_headers
        signature_v3 = normalized_headers.get("x-vobiz-signature-v3", "")
        nonce_v3 = normalized_headers.get("x-vobiz-signature-v3-nonce", "")
        if has_signature_v3 != has_nonce_v3 or (
            has_signature_v3 and (not signature_v3 or not nonce_v3)
        ):
            return self._failure(
                CallbackVerificationFailure.INCOMPLETE_V3_SIGNATURE,
                v1_verified=True,
                account_context_verified=True,
            )

        nonce_hash: str | None = None
        if has_signature_v3:
            if not _V3_NONCE.fullmatch(nonce_v3):
                return self._failure(
                    CallbackVerificationFailure.INVALID_V3_NONCE,
                    v1_verified=True,
                    account_context_verified=True,
                )
            v3_message = f"{self._pinned_base_url}.{nonce_v3}".encode("utf-8")
            if not _signature_matches(signature_v3, key, v3_message, "sha256"):
                return self._failure(
                    CallbackVerificationFailure.INVALID_V3_SIGNATURE,
                    v1_verified=True,
                    account_context_verified=True,
                )
            nonce_hash = hashlib.sha256(nonce_v3.encode("ascii")).hexdigest()

        identity = _callback_identity(fields, event_family)
        if identity is None and nonce_hash is None:
            return self._failure(
                CallbackVerificationFailure.INVALID_EVENT_IDENTITY,
                v1_verified=True,
                account_context_verified=True,
            )

        nonce_recorded = False
        event_recorded = False
        duplicate_event = False
        if nonce_hash is not None or identity is not None:
            if self._ledger is None:
                return self._failure(
                    CallbackVerificationFailure.LEDGER_UNAVAILABLE,
                    v1_verified=True,
                    v3_verified=nonce_hash is not None,
                    account_context_verified=True,
                )
            timestamp = received_at or datetime.now(timezone.utc).isoformat()
            try:
                if identity is not None:
                    claim = self._ledger.record_verified_callback(
                        identity,
                        signature_version="V1+V3" if nonce_hash else "V1",
                        received_at=timestamp,
                        nonce_hash=nonce_hash,
                    )
                    if claim.nonce_replayed:
                        return self._failure(
                            CallbackVerificationFailure.REPLAYED_NONCE,
                            v1_verified=True,
                            v3_verified=True,
                            account_context_verified=True,
                            duplicate_event=not claim.event_inserted,
                        )
                    nonce_recorded = claim.nonce_recorded
                    event_recorded = claim.event_inserted
                    duplicate_event = not claim.event_inserted
                    if duplicate_event:
                        return self._failure(
                            CallbackVerificationFailure.DUPLICATE_EVENT,
                            v1_verified=True,
                            v3_verified=nonce_hash is not None,
                            account_context_verified=True,
                            nonce_recorded=nonce_recorded,
                            duplicate_event=True,
                            event_entry_key=claim.entry_key,
                        )
                elif nonce_hash is not None:
                    nonce_recorded = self._ledger.claim_nonce_hash(
                        nonce_hash,
                        received_at=timestamp,
                        auth_id=self._auth_id,
                    )
                    if not nonce_recorded:
                        return self._failure(
                            CallbackVerificationFailure.REPLAYED_NONCE,
                            v1_verified=True,
                            v3_verified=True,
                            account_context_verified=True,
                        )
            except (StorageError, DatabaseError):
                return self._failure(
                    CallbackVerificationFailure.LEDGER_UNAVAILABLE,
                    v1_verified=True,
                    v3_verified=nonce_hash is not None,
                    account_context_verified=True,
                )

        if identity is None:
            return self._failure(
                CallbackVerificationFailure.INVALID_EVENT_IDENTITY,
                v1_verified=True,
                v3_verified=nonce_hash is not None,
                account_context_verified=True,
                nonce_recorded=nonce_recorded,
            )

        if not (nonce_recorded or event_recorded):
            return self._failure(
                CallbackVerificationFailure.INVALID_EVENT_IDENTITY,
                v1_verified=True,
                v3_verified=nonce_hash is not None,
                account_context_verified=True,
            )

        return CallbackVerificationResult(
            valid=True,
            v1_verified=True,
            v3_verified=nonce_hash is not None,
            account_context_verified=True,
            nonce_recorded=nonce_recorded,
            event_recorded=event_recorded,
            duplicate_event=duplicate_event,
            event_entry_key=claim.entry_key if identity is not None else "",
        )

    @staticmethod
    def _failure(
        reason: CallbackVerificationFailure,
        *,
        v1_verified: bool = False,
        v3_verified: bool = False,
        account_context_verified: bool = False,
        nonce_recorded: bool = False,
        event_recorded: bool = False,
        duplicate_event: bool = False,
        event_entry_key: str = "",
    ) -> CallbackVerificationResult:
        return CallbackVerificationResult(
            valid=False,
            failure=reason,
            v1_verified=v1_verified,
            v3_verified=v3_verified,
            account_context_verified=account_context_verified,
            nonce_recorded=nonce_recorded,
            event_recorded=event_recorded,
            duplicate_event=duplicate_event,
            event_entry_key=event_entry_key,
        )
