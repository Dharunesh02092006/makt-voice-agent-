"""Fail-closed inbound callback and media-session foundation.

The in-memory call registry intentionally supports one application process only.
Callbacks and their WebSocket must reach the same process; a multi-worker
deployment needs a shared, authenticated session broker before it is supported.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hmac
import inspect
import json
import logging
import re
import secrets
import threading
import time
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import numpy as np
from psycopg_pool import ConnectionPool
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from starlette.requests import ClientDisconnect
from starlette.websockets import WebSocketState

from .api_routes import create_stage_b_router
from .callback_security import VobizCallbackVerifier
from .mobile_triggered import (
    GlobalCallCapacityManager,
    InboundWaitingQueueManager,
    is_mobile_call_id,
)
from .config import VoiceSettings
from .customer_normalization import (
    CustomerNormalizationError,
    assert_english_customer_details,
)
from .db import DatabaseError
from .dependencies import PostgresApplicationDependencies
from .interfaces import CustomerDetailWriter, GeminiConversationEngine, StorageError
from .models import (
    CallStatus,
    CallbackVerificationFailure,
    ReadinessComponent,
    ReadinessStatus,
)
from .pg_repositories import PostgresInboundCallRepository, compute_inbound_call_key
from .track_a_outbound import map_vobiz_outbound_outcome
from .xml_responses import VobizXMLConfigurationError, VobizXMLResponses


INBOUND_CALLBACK_PATH = "/vobiz/inbound"
OUTBOUND_ANSWER_CALLBACK_PATH = "/vobiz/outbound/answer"
OUTBOUND_HANGUP_CALLBACK_PATH = "/vobiz/outbound/hangup"
STREAM_STATUS_CALLBACK_PATH = "/vobiz/stream-status"
MEDIA_WEBSOCKET_PATH = "/vobiz/media/{session_token}"
OUTBOUND_MEDIA_WEBSOCKET_PATH = "/vobiz/outbound/media/{session_token}"
_DOCUMENTED_STREAM_EVENTS = frozenset(
    {
        "StartStream",
        "PlayedStream",
        "ClearedAudio",
        "DegradedStream",
        "DroppedStream",
        "StopStream",
    }
)
_MAX_CALLBACK_BODY_BYTES = 65536
_MAX_WEBSOCKET_MESSAGE_BYTES = 16384
_MAX_MEDIA_FRAME_BYTES = 4096
_MAX_MEDIA_BASE64_BYTES = ((_MAX_MEDIA_FRAME_BYTES + 2) // 3) * 4
_MAX_SESSION_TOKEN_BYTES = 128
_MAX_PENDING_SESSIONS = 128
_PENDING_SESSION_TTL_SECONDS = 90
_MEDIA_IDLE_TIMEOUT_SECONDS = 60
_MEDIA_OPERATION_TIMEOUT_SECONDS = 10
_PLAYBACK_ACK_TIMEOUT_SECONDS = 5
_CLEAR_ACK_TIMEOUT_SECONDS = 3
_SESSION_CLOSE_TIMEOUT_SECONDS = 5
_SESSION_TOKEN = re.compile(r"[A-Za-z0-9_-]{32,128}", re.ASCII)
_END_AUDIO = object()
_CLEAR_AUDIO = object()

_log = logging.getLogger(__name__)


class MediaConfigurationError(ValueError):
    """Configured media formats cannot be bridged without reinterpretation."""


class MediaProtocolError(ValueError):
    def __init__(self, close_code: int = 1008) -> None:
        self.close_code = close_code
        super().__init__("Invalid media stream message")


class MediaBufferFull(RuntimeError):
    """The bounded media queue is full; the session must fail closed."""


@dataclass(frozen=True)
class _MediaFormat:
    inbound_content_type: str
    inbound_rate: int
    output_content_type: str
    output_rate: int
    l16_endian: str
    output_chunk_ms: int

    @classmethod
    def from_settings(cls, settings: VoiceSettings) -> "_MediaFormat":
        inbound_content_type = (settings.stream_content_type or "").casefold()
        inbound_match = re.fullmatch(
            r"audio/x-l16;rate=(8000|16000)", inbound_content_type
        )
        if inbound_match is None:
            raise MediaConfigurationError(
                "Only explicitly configured L16 inbound media is supported"
            )
        if (settings.output_content_type or "").casefold() != "audio/x-l16":
            raise MediaConfigurationError(
                "Only explicitly configured L16 playback is supported"
            )
        output_rate = settings.output_sample_rate
        if type(output_rate) is not int or output_rate not in {8000, 16000, 24000}:
            raise MediaConfigurationError(
                "A supported L16 playback sample rate is required"
            )
        if settings.l16_endian not in {"le", "be"}:
            raise MediaConfigurationError("A verified L16 byte order is required")
        chunk_ms = settings.play_chunk_ms or 20
        if not 1 <= chunk_ms <= 1000:
            raise MediaConfigurationError("Invalid configured playback chunk size")
        return cls(
            inbound_content_type=inbound_content_type,
            inbound_rate=int(inbound_match.group(1)),
            output_content_type="audio/x-l16",
            output_rate=output_rate,
            l16_endian=settings.l16_endian,
            output_chunk_ms=chunk_ms,
        )

    @property
    def inbound_frame_bytes(self) -> int:
        return self.inbound_rate * 20 // 1000 * 2

    @property
    def output_chunk_bytes(self) -> int:
        return self.output_rate * self.output_chunk_ms // 1000 * 2


@dataclass
class _CallSession:
    call_uuid: str = field(repr=False)
    call_result_id: str = field(repr=False)
    token: str = field(repr=False)
    event_entry_key: str = field(repr=False)
    expires_at: float
    stream_id: str | None = field(default=None, repr=False)
    last_sequence: int = -1
    last_chunk: int = -1


class InboundSessionRegistry:
    """Process-local one-use association between an authenticated call and WS."""

    def __init__(
        self,
        *,
        max_sessions: int = _MAX_PENDING_SESSIONS,
        pending_ttl_seconds: int = _PENDING_SESSION_TTL_SECONDS,
        on_pending_expired: Callable[[str, str], None] | None = None,
    ) -> None:
        if max_sessions < 1 or pending_ttl_seconds < 1:
            raise ValueError("Session capacity and expiry must be positive")
        self._max_sessions = max_sessions
        self._pending_ttl_seconds = pending_ttl_seconds
        self._sessions: dict[str, _CallSession] = {}
        self._call_tokens: dict[str, str] = {}
        self._stream_ids: set[str] = set()
        self._lock = threading.Lock()
        self._on_pending_expired = on_pending_expired

    def __repr__(self) -> str:
        return "<InboundSessionRegistry state redacted>"

    def __len__(self) -> int:
        with self._lock:
            self._expire_pending_locked(time.monotonic())
            return len(self._sessions)

    def create(
        self,
        call_uuid: str,
        call_result_id: str,
        event_entry_key: str,
    ) -> str | None:
        if (
            not isinstance(call_uuid, str)
            or not 1 <= len(call_uuid) <= 128
            or not isinstance(call_result_id, str)
            or not 1 <= len(call_result_id) <= 128
            or not isinstance(event_entry_key, str)
            or not re.fullmatch(r"[0-9a-f]{64}", event_entry_key)
        ):
            return None
        with self._lock:
            now = time.monotonic()
            self._expire_pending_locked(now)
            if len(self._sessions) >= self._max_sessions:
                return None
            if call_uuid in self._call_tokens:
                return None
            token = secrets.token_urlsafe(32)
            while token in self._sessions:
                token = secrets.token_urlsafe(32)
            session = _CallSession(
                call_uuid=call_uuid,
                call_result_id=call_result_id,
                token=token,
                event_entry_key=event_entry_key,
                expires_at=now + self._pending_ttl_seconds,
            )
            self._sessions[token] = session
            self._call_tokens[call_uuid] = token
            return token

    def bind_stream(
        self,
        token: str,
        *,
        call_uuid: str,
        stream_id: str,
    ) -> bool:
        with self._lock:
            now = time.monotonic()
            self._expire_pending_locked(now)
            session = self._sessions.get(token)
            if (
                session is None
                or session.stream_id is not None
                or not hmac.compare_digest(session.call_uuid, call_uuid)
                or stream_id in self._stream_ids
            ):
                return False
            session.stream_id = stream_id
            session.last_sequence = 0
            self._stream_ids.add(stream_id)
            return True

    def accept_media_sequence(
        self,
        token: str,
        *,
        stream_id: str,
        sequence_number: int,
        chunk_number: int,
    ) -> bool:
        with self._lock:
            session = self._sessions.get(token)
            if (
                session is None
                or session.stream_id != stream_id
                or sequence_number != session.last_sequence + 1
                or chunk_number <= session.last_chunk
            ):
                return False
            session.last_sequence = sequence_number
            session.last_chunk = chunk_number
            return True

    def accept_control_sequence(
        self,
        token: str,
        *,
        stream_id: str,
        sequence_number: int,
    ) -> bool:
        with self._lock:
            session = self._sessions.get(token)
            if (
                session is None
                or session.stream_id != stream_id
                or sequence_number <= session.last_sequence
            ):
                return False
            session.last_sequence = sequence_number
            return True

    def remove(self, token: str) -> None:
        with self._lock:
            session = self._sessions.pop(token, None)
            if session is None:
                return
            self._call_tokens.pop(session.call_uuid, None)
            if session.stream_id is not None:
                self._stream_ids.discard(session.stream_id)

    def get_call_result_id_by_call_uuid(self, call_uuid: str) -> str | None:
        """Look up the correlated call_result_id for an active or pending call_uuid."""
        if not isinstance(call_uuid, str) or not call_uuid:
            return None
        with self._lock:
            token = self._call_tokens.get(call_uuid)
            if token is None:
                return None
            session = self._sessions.get(token)
            return session.call_result_id if session is not None else None

    def remove_pending_by_call_uuid(self, call_uuid: str) -> bool:
        """Invalidate an unconsumed pending token for ``call_uuid`` without touching active WS sessions."""
        if not isinstance(call_uuid, str) or not call_uuid:
            return False
        with self._lock:
            self._expire_pending_locked(time.monotonic())
            token = self._call_tokens.get(call_uuid)
            if token is None:
                return False
            session = self._sessions.get(token)
            if session is None or session.stream_id is not None:
                return False
            self._sessions.pop(token, None)
            self._call_tokens.pop(call_uuid, None)
            return True

    def pending_call(self, token: str) -> tuple[str, str] | None:
        with self._lock:
            self._expire_pending_locked(time.monotonic())
            session = self._sessions.get(token)
            if session is None or session.stream_id is not None:
                return None
            return session.call_uuid, session.call_result_id

    def pending_token(
        self,
        call_uuid: str,
        event_entry_key: str,
    ) -> str | None:
        with self._lock:
            self._expire_pending_locked(time.monotonic())
            token = self._call_tokens.get(call_uuid)
            session = self._sessions.get(token) if token is not None else None
            if (
                session is None
                or session.stream_id is not None
                or session.event_entry_key != event_entry_key
            ):
                return None
            return token

    def has_call_session(self, call_uuid: str) -> bool:
        with self._lock:
            self._expire_pending_locked(time.monotonic())
            return call_uuid in self._call_tokens

    def event_entry_key(self, token: str) -> str | None:
        with self._lock:
            session = self._sessions.get(token)
            return session.event_entry_key if session is not None else None

    def _expire_pending_locked(self, now: float) -> None:
        expired = [
            token
            for token, session in self._sessions.items()
            if session.stream_id is None and session.expires_at <= now
        ]
        for token in expired:
            session = self._sessions[token]
            if self._on_pending_expired is not None:
                self._on_pending_expired(
                    session.call_result_id,
                    session.event_entry_key,
                )
            self._sessions.pop(token)
            self._call_tokens.pop(session.call_uuid, None)


class _ExistingGeminiLiveEngine:
    async def run(
        self,
        recv_frame: Callable[[], Awaitable[bytes | None]],
        audio_queue: asyncio.Queue[Any],
        clear_queue: Callable[[asyncio.Queue[Any]], int],
        history: list[dict[str, str]],
        *,
        customer_detail_writer: CustomerDetailWriter,
        customer_result_id: str,
        call_direction: str = "inbound",
    ) -> dict[str, bool]:
        from gemini_live import run_gemini_live

        return await run_gemini_live(
            recv_frame,
            audio_queue,
            clear_queue,
            history,
            transcript_console_logging=False,
            customer_detail_writer=customer_detail_writer,
            customer_result_id=customer_result_id,
            call_direction=call_direction,
        )


class _BoundCallResultWriter:
    """Restrict one Gemini session's writes to its server-selected result row."""

    def __init__(
        self,
        repository: PostgresInboundCallRepository,
        unique_id: str,
    ) -> None:
        self._repository = repository
        self._unique_id = unique_id

    def __repr__(self) -> str:
        return "<BoundCallResultWriter redacted>"

    def update_customer_details(
        self,
        unique_id: str,
        *,
        customer_name: str | None = None,
        customer_place: str | None = None,
        property: str | None = None,
    ) -> tuple[str, ...]:
        if (
            not isinstance(unique_id, str)
            or not hmac.compare_digest(unique_id, self._unique_id)
        ):
            raise PermissionError("Call-result row is not authorized for this session")
        try:
            assert_english_customer_details(
                customer_name=customer_name,
                customer_place=customer_place,
                property=property,
            )
        except CustomerNormalizationError as exc:
            raise StorageError(str(exc)) from None
        return self._repository.update_customer_details(
            self._unique_id,
            customer_name=customer_name,
            customer_place=customer_place,
            property=property,
        )


class _BoundOutboundCallResultWriter:
    """Restrict one outbound Gemini session's customer-detail writes to its call row."""

    def __init__(self, lifecycle: Any, unique_id: str) -> None:
        self._lifecycle = lifecycle
        self._unique_id = unique_id

    def __repr__(self) -> str:
        return "<BoundOutboundCallResultWriter redacted>"

    def update_customer_details(
        self,
        unique_id: str,
        *,
        customer_name: str | None = None,
        customer_place: str | None = None,
        property: str | None = None,
    ) -> tuple[str, ...]:
        if (
            not isinstance(unique_id, str)
            or not hmac.compare_digest(unique_id, self._unique_id)
        ):
            raise PermissionError("Call-result row is not authorized for this session")
        try:
            assert_english_customer_details(
                customer_name=customer_name,
                customer_place=customer_place,
                property=property,
            )
        except CustomerNormalizationError as exc:
            raise StorageError(str(exc)) from None
        # C32: Outbound customer_name is strictly authoritative from outbound_contacts.name.
        return self._lifecycle.update_outbound_customer_details(
            self._unique_id,
            customer_name=None,
            customer_place=customer_place,
            property=property,
        )


class _BoundMobileCallResultWriter:
    """Restrict one mobile-triggered outbound Gemini session's writes to its MBT row."""

    def __init__(self, dispatcher: Any, unique_id: str) -> None:
        self._dispatcher = dispatcher
        self._unique_id = unique_id

    def __repr__(self) -> str:
        return "<BoundMobileCallResultWriter redacted>"

    def update_customer_details(
        self,
        unique_id: str,
        *,
        customer_name: str | None = None,
        customer_place: str | None = None,
        property: str | None = None,
    ) -> tuple[str, ...]:
        if (
            not isinstance(unique_id, str)
            or not hmac.compare_digest(unique_id, self._unique_id)
        ):
            raise PermissionError("Call-result row is not authorized for this session")
        try:
            assert_english_customer_details(
                customer_name=customer_name,
                customer_place=customer_place,
                property=property,
            )
        except CustomerNormalizationError as exc:
            raise StorageError(str(exc)) from None
        # C38: Mobile customer_name is strictly authoritative from mobile_triggered_contacts.name.
        self._dispatcher.update_mobile_customer_details(
            unique_id=self._unique_id,
            customer_place=customer_place,
            property_type=property,
        )
        updated: list[str] = []
        if customer_place is not None:
            updated.append("customer_place")
        if property is not None:
            updated.append("property")
        return tuple(updated)


def _is_e164(phone_number: str) -> bool:
    return bool(re.fullmatch(r"\+[1-9]\d{1,14}", phone_number, re.ASCII))


def _stream_xml_for_path(
    xml: VobizXMLResponses,
    media_format: _MediaFormat,
    public_origin: str | None,
    path_prefix: str,
    token: str,
) -> Response:
    if public_origin is None:
        raise VobizXMLConfigurationError("A public HTTPS origin is required")
    stream_url = f"wss://{urlsplit(public_origin).netloc}{path_prefix}/{token}"
    status_callback_url = f"{public_origin}{STREAM_STATUS_CALLBACK_PATH}"
    response_body = xml.build_bidirectional_stream(
        stream_url=stream_url,
        content_type=media_format.inbound_content_type,
        status_callback_url=status_callback_url,
    )
    return Response(
        response_body,
        status_code=200,
        media_type="application/xml",
    )


def _inbound_stream_xml(
    xml: VobizXMLResponses,
    media_format: _MediaFormat,
    public_origin: str | None,
    token: str,
) -> Response:
    return _stream_xml_for_path(
        xml, media_format, public_origin, "/vobiz/media", token
    )


def _outbound_stream_xml(
    xml: VobizXMLResponses,
    media_format: _MediaFormat,
    public_origin: str | None,
    token: str,
) -> Response:
    return _stream_xml_for_path(
        xml, media_format, public_origin, "/vobiz/outbound/media", token
    )


def _mark_callback_processed(
    dependencies: PostgresApplicationDependencies,
    event_entry_key: str,
) -> None:
    if not event_entry_key:
        raise StorageError("Callback event identity is unavailable")
    dependencies.callback_ledger.mark_event_processed(
        event_entry_key,
        processed_at=datetime.now(timezone.utc).isoformat(),
    )


def _persist_finalized_inbound_result(
    dependencies: PostgresApplicationDependencies,
    unique_id: str,
    status: CallStatus,
) -> None:
    if status == CallStatus.IN_PROGRESS:
        return
    get_snapshot = getattr(
        dependencies.inbound_calls, "get_inbound_call_result_snapshot", None
    )
    finalize_result = getattr(
        dependencies.call_results, "finalize_inbound_result", None
    )
    if not callable(get_snapshot) or not callable(finalize_result):
        return
    try:
        snapshot = get_snapshot(unique_id)
        if snapshot is None:
            return
        finalize_result(
            unique_id=snapshot["unique_id"],
            phone_number=snapshot["phone_number"],
            call_status=status.value,
            called_at=snapshot["called_at"],
            customer_name=snapshot.get("customer_name"),
            customer_place=snapshot.get("customer_place"),
            property=snapshot.get("property"),
        )
        global_cap = getattr(dependencies, "global_call_capacity", None)
        if global_cap is not None:
            global_cap.release_after_commit(call_result_unique_id=snapshot["unique_id"])
    except (StorageError, DatabaseError, KeyError, ValueError) as exc:
        _log.error(
            "Inbound call_results persistence failed (%s)",
            type(exc).__name__,
        )
        dependencies.diagnostics.emit(
            "inbound_call_result_failed",
            status=status.value,
            exception=type(exc).__name__,
        )


def _update_inbound_status(
    dependencies: PostgresApplicationDependencies,
    unique_id: str,
    status: CallStatus,
) -> None:
    try:
        dependencies.inbound_calls.update_call_status(unique_id, status.value)
    except (StorageError, DatabaseError, KeyError) as exc:
        _log.error(
            "Inbound call-result status update failed (%s)",
            type(exc).__name__,
        )
        dependencies.diagnostics.emit(
            "inbound_call_status_failed",
            status=status.value,
            exception=type(exc).__name__,
        )
        return
    _persist_finalized_inbound_result(dependencies, unique_id, status)


class _L16Bridge:
    def __init__(
        self,
        media_format: _MediaFormat,
        resampler_factory: Callable[[int, int], Any] | None = None,
    ) -> None:
        self._format = media_format
        self._input_resampler = None
        self._output_resampler = None
        if media_format.inbound_rate != 8000 or media_format.output_rate != 8000:
            if resampler_factory is None:
                from gemini_live import StreamResampler

                resampler_factory = StreamResampler
            if media_format.inbound_rate != 8000:
                self._input_resampler = resampler_factory(
                    media_format.inbound_rate, 8000
                )
            if media_format.output_rate != 8000:
                self._output_resampler = resampler_factory(
                    8000, media_format.output_rate
                )

    def inbound_to_gemini(self, payload: bytes) -> bytes:
        if (
            len(payload) != self._format.inbound_frame_bytes
            or len(payload) % 2
        ):
            raise MediaProtocolError(1003)
        dtype = ">i2" if self._format.l16_endian == "be" else "<i2"
        samples = np.frombuffer(payload, dtype=dtype)
        if self._input_resampler is not None:
            samples = self._input_resampler.process(samples)
        else:
            samples = samples.astype("<i2", copy=False)
        return samples.tobytes()

    def gemini_to_outbound(self, payload: bytes) -> bytes:
        if len(payload) % 2 or len(payload) > 8192:
            raise MediaProtocolError(1011)
        samples = np.frombuffer(payload, dtype="<i2")
        if self._output_resampler is not None:
            samples = self._output_resampler.process(samples)
        if self._format.l16_endian == "be":
            samples = samples.astype(">i2", copy=False)
        return samples.tobytes()


@dataclass
class _PlaybackControl:
    stream_id: str
    clear_ack: asyncio.Event
    checkpoint_ack: asyncio.Event
    pending_clear: bool = False
    expected_checkpoint: str | None = None
    input_finished: bool = False


def _reconcile_interrupted_calls(
    dependencies: PostgresApplicationDependencies,
    *,
    reason: str,
    skip_unique_ids: frozenset[str] = frozenset(),
) -> None:
    reconcile_with_ids = getattr(
        dependencies.inbound_calls, "reconcile_interrupted_calls_returning_ids", None
    )
    if callable(reconcile_with_ids):
        reconciled_ids = reconcile_with_ids(
            reason=reason,
            skip_call_keys=skip_unique_ids,
        )
        for inbound_call_id in reconciled_ids:
            _persist_finalized_inbound_result(
                dependencies,
                inbound_call_id,
                CallStatus.FAILED,
            )
        return
    dependencies.inbound_calls.reconcile_interrupted_calls(
        reason=reason,
        skip_call_keys=skip_unique_ids,
    )


def _reconcile_one_interrupted_call(
    dependencies: PostgresApplicationDependencies,
    unique_id: str,
    *,
    reason: str,
    event_entry_key: str | None = None,
) -> None:
    reconciled = dependencies.inbound_calls.reconcile_one_interrupted_call(
        unique_id,
        reason=reason,
    )
    if reconciled:
        _persist_finalized_inbound_result(
            dependencies,
            unique_id,
            CallStatus.FAILED,
        )
    if event_entry_key:
        _mark_callback_processed(dependencies, event_entry_key)


def _recent_recoverable_inbound_ids(
    dependencies: PostgresApplicationDependencies,
) -> frozenset[str]:
    now = datetime.now(timezone.utc)
    recoverable_ids: set[str] = set()
    for event in dependencies.callback_ledger.recoverable_events():
        if (
            event["event_family"] != "call"
            or event["event"].casefold() != "startapp"
        ):
            continue
        received_at = datetime.fromisoformat(
            event["received_at"].replace("Z", "+00:00")
        )
        if (now - received_at).total_seconds() <= _PENDING_SESSION_TTL_SECONDS:
            recoverable_ids.add(
                compute_inbound_call_key(event["auth_id"], event["call_uuid"])
            )
    return frozenset(recoverable_ids)


def _reconcile_expired_recoverable_callbacks(
    dependencies: PostgresApplicationDependencies,
) -> None:
    now = datetime.now(timezone.utc)
    for event in dependencies.callback_ledger.recoverable_events():
        received_at = datetime.fromisoformat(
            event["received_at"].replace("Z", "+00:00")
        )
        if (now - received_at).total_seconds() <= _PENDING_SESSION_TTL_SECONDS:
            continue
        if (
            event["event_family"] == "call"
            and event["event"].casefold() == "startapp"
        ):
            call_row = dependencies.inbound_calls.get_inbound_call_by_call_key(
                compute_inbound_call_key(event["auth_id"], event["call_uuid"])
            )
            if call_row is not None:
                _reconcile_one_interrupted_call(
                    dependencies,
                    call_row["inbound_call_id"],
                    reason="pending_session_expired",
                    event_entry_key=event["entry_key"],
                )
            else:
                _mark_callback_processed(dependencies, event["entry_key"])
        else:
            dependencies.callback_ledger.mark_event_processed(
                event["entry_key"],
                processed_at=now.isoformat(),
            )


def _configured_https_origin(value: str | None) -> str | None:
    if not value or value != value.strip():
        return None
    try:
        parsed = urlsplit(value)
        if (
            parsed.scheme.casefold() != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            return None
        parsed.port
    except ValueError:
        return None
    return f"https://{parsed.netloc}"


def _request_headers(request: Request) -> dict[str, str] | None:
    headers: dict[str, str] = {}
    for raw_name, raw_value in request.scope.get("headers", ()):
        try:
            name = raw_name.decode("ascii").casefold()
            value = raw_value.decode("latin-1")
        except UnicodeError:
            return None
        if name in headers:
            return None
        headers[name] = value
    return headers


async def _read_limited_body(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _MAX_CALLBACK_BODY_BYTES:
            raise MediaProtocolError(1009)
        body.extend(chunk)
    return bytes(body)


def _verified_form_fields(body: bytes) -> dict[str, str] | None:
    try:
        pairs = parse_qsl(
            body.decode("utf-8", errors="strict"),
            keep_blank_values=True,
            strict_parsing=True,
            encoding="utf-8",
            errors="strict",
            max_num_fields=100,
            separator="&",
        )
    except (UnicodeError, ValueError):
        return None
    return dict(pairs)


def _safe_xml_response(
    xml: VobizXMLResponses | None,
    *,
    fallback: bool,
    status_code: int = 200,
) -> Response | PlainTextResponse:
    if xml is None:
        return PlainTextResponse("Voice service unavailable", status_code=503)
    try:
        content = (
            xml.build_busy_hangup()
            if fallback
            else xml.build_safe_answer()
        )
    except VobizXMLConfigurationError:
        return PlainTextResponse("Voice service unavailable", status_code=503)
    return Response(content, status_code=status_code, media_type="application/xml")


def _json_object(text: str) -> dict[str, Any]:
    try:
        encoded_size = len(text.encode("utf-8"))
    except UnicodeError:
        raise MediaProtocolError(1003) from None
    if encoded_size > _MAX_WEBSOCKET_MESSAGE_BYTES:
        raise MediaProtocolError(1009)

    def no_duplicate_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def reject_constant(_value):
        raise ValueError("Invalid JSON constant")

    try:
        result = json.loads(
            text,
            object_pairs_hook=no_duplicate_keys,
            parse_constant=reject_constant,
        )
    except (UnicodeError, ValueError, json.JSONDecodeError):
        raise MediaProtocolError(1003) from None
    if not isinstance(result, dict):
        raise MediaProtocolError(1003)
    return result


def _strict_int(value: Any) -> bool:
    return type(value) is int


def _validate_start(
    message: dict[str, Any],
    *,
    call_uuid: str,
    media_format: _MediaFormat,
) -> tuple[str, str]:
    start = message.get("start")
    if (
        message.get("event") != "start"
        or not _strict_int(message.get("sequenceNumber"))
        or message.get("sequenceNumber") != 0
        or not isinstance(start, dict)
    ):
        raise MediaProtocolError()
    provider_call_id = start.get("callId")
    stream_id = start.get("streamId")
    account_id = start.get("accountId")
    tracks = start.get("tracks")
    provider_format = start.get("mediaFormat")
    if (
        not isinstance(provider_call_id, str)
        or not isinstance(stream_id, str)
        or not stream_id.isascii()
        or any(ord(char) < 33 or ord(char) > 126 for char in stream_id)
        or not 1 <= len(stream_id) <= 128
        or not isinstance(account_id, (str, int))
        or isinstance(account_id, bool)
        or not str(account_id).isascii()
        or not str(account_id).isdigit()
        or tracks != ["inbound"]
        or not isinstance(provider_format, dict)
        or provider_format.get("encoding") != "audio/x-l16"
        or not _strict_int(provider_format.get("sampleRate"))
        or provider_format.get("sampleRate") != media_format.inbound_rate
        or not hmac.compare_digest(provider_call_id, call_uuid)
    ):
        raise MediaProtocolError()
    return provider_call_id, stream_id


def _media_payload(message: dict[str, Any], stream_id: str) -> tuple[bytes, int, int]:
    media = message.get("media")
    sequence_number = message.get("sequenceNumber")
    if (
        message.get("event") != "media"
        or message.get("streamId") != stream_id
        or not _strict_int(sequence_number)
        or not isinstance(media, dict)
        or media.get("track") != "inbound"
    ):
        raise MediaProtocolError()
    timestamp = media.get("timestamp")
    chunk_number = media.get("chunk")
    encoded = media.get("payload")
    if (
        not isinstance(timestamp, str)
        or not timestamp.isascii()
        or not timestamp.isdigit()
        or not _strict_int(chunk_number)
        or chunk_number < 0
        or not isinstance(encoded, str)
        or not 1 <= len(encoded) <= _MAX_MEDIA_BASE64_BYTES
    ):
        raise MediaProtocolError()
    try:
        payload = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise MediaProtocolError() from None
    if not 1 <= len(payload) <= _MAX_MEDIA_FRAME_BYTES:
        raise MediaProtocolError()
    return payload, sequence_number, chunk_number


async def _receive_text(websocket: WebSocket, timeout: float) -> str:
    try:
        message = await asyncio.wait_for(websocket.receive(), timeout=timeout)
    except asyncio.TimeoutError:
        raise MediaProtocolError(1001) from None
    if message.get("type") == "websocket.disconnect":
        raise WebSocketDisconnect(message.get("code", 1000))
    text = message.get("text")
    if not isinstance(text, str):
        raise MediaProtocolError(1003)
    try:
        encoded_size = len(text.encode("utf-8"))
    except UnicodeError:
        raise MediaProtocolError(1003) from None
    if encoded_size > _MAX_WEBSOCKET_MESSAGE_BYTES:
        raise MediaProtocolError(1009)
    return text


async def _send_json(websocket: WebSocket, message: dict[str, Any]) -> None:
    try:
        await asyncio.wait_for(
            websocket.send_json(message), timeout=_MEDIA_OPERATION_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        raise MediaProtocolError(1011) from None


async def _read_media_messages(
    websocket: WebSocket,
    *,
    token: str,
    stream_id: str,
    media_format: _MediaFormat,
    bridge: _L16Bridge,
    registry: InboundSessionRegistry,
    input_queue: asyncio.Queue[bytes],
    control: _PlaybackControl,
    idle_timeout_seconds: float,
    session_id: str = "",
) -> None:
    high_water_logged = False
    max_frames = input_queue.maxsize
    while True:
        text = await _receive_text(websocket, idle_timeout_seconds)
        message = _json_object(text)
        event = message.get("event")
        if event == "stop":
            seq = message.get("sequenceNumber")
            if (
                message.get("streamId") != stream_id
                or (seq is not None and (not _strict_int(seq) or seq < 0))
            ):
                raise MediaProtocolError()
            _log.info(
                "Media stream stop received (session=%s)",
                session_id or "unknown",
            )
            return
        if event == "clearedAudio":
            if (
                message.get("streamId") != stream_id
                or not control.pending_clear
            ):
                _log.warning(
                    "Media control rejected (session=%s event=clearedAudio keys=%s stream_match=%s pending_clear=%s)",
                    session_id or "unknown",
                    sorted(message.keys()),
                    message.get("streamId") == stream_id,
                    control.pending_clear,
                )
                raise MediaProtocolError()
            ctrl_seq = message.get("sequenceNumber")
            if ctrl_seq is not None and (
                not _strict_int(ctrl_seq)
                or not registry.accept_control_sequence(
                    token, stream_id=stream_id, sequence_number=ctrl_seq
                )
            ):
                _log.warning(
                    "Media control sequence rejected (session=%s event=clearedAudio seq_type=%s)",
                    session_id or "unknown",
                    type(ctrl_seq).__name__,
                )
                raise MediaProtocolError()
            control.pending_clear = False
            control.clear_ack.set()
            continue
        if event == "playedStream":
            if (
                control.expected_checkpoint is None
                or message.get("name") != control.expected_checkpoint
            ):
                _log.warning(
                    "Media control rejected (session=%s event=playedStream keys=%s has_checkpoint=%s)",
                    session_id or "unknown",
                    sorted(message.keys()),
                    control.expected_checkpoint is not None,
                )
                raise MediaProtocolError()
            ctrl_seq = message.get("sequenceNumber")
            if ctrl_seq is not None and (
                not _strict_int(ctrl_seq)
                or not registry.accept_control_sequence(
                    token, stream_id=stream_id, sequence_number=ctrl_seq
                )
            ):
                _log.warning(
                    "Media control sequence rejected (session=%s event=playedStream seq_type=%s)",
                    session_id or "unknown",
                    type(ctrl_seq).__name__,
                )
                raise MediaProtocolError()
            control.expected_checkpoint = None
            control.checkpoint_ack.set()
            continue
        if control.input_finished:
            if event == "media":
                continue
            _log.warning(
                "Media frame rejected after input finished (session=%s event=%s)",
                session_id or "unknown",
                event if isinstance(event, str) else type(event).__name__,
            )
            raise MediaProtocolError()
        try:
            payload, sequence_number, chunk_number = _media_payload(message, stream_id)
        except MediaProtocolError:
            _log.warning(
                "Media payload rejected (session=%s event=%s keys=%s stream_match=%s seq_type=%s)",
                session_id or "unknown",
                event if isinstance(event, str) else type(event).__name__,
                sorted(message.keys()),
                message.get("streamId") == stream_id,
                type(message.get("sequenceNumber")).__name__,
            )
            raise
        if not registry.accept_media_sequence(
            token,
            stream_id=stream_id,
            sequence_number=sequence_number,
            chunk_number=chunk_number,
        ):
            _log.warning(
                "Media sequence rejected (session=%s event=media stream_match=%s seq=%s chunk=%s)",
                session_id or "unknown",
                message.get("streamId") == stream_id,
                sequence_number,
                chunk_number,
            )
            raise MediaProtocolError()
        if len(payload) != media_format.inbound_frame_bytes:
            _log.warning(
                "Media frame length mismatch (session=%s payload_bytes=%d expected=%d)",
                session_id or "unknown",
                len(payload),
                media_format.inbound_frame_bytes,
            )
            raise MediaProtocolError(1003)
        frame = bridge.inbound_to_gemini(payload)
        try:
            input_queue.put_nowait(frame)
        except asyncio.QueueFull:
            _log.warning(
                "Media input buffer full (session=%s depth=%d/%d frame_bytes=%d ts=%.3f)",
                session_id or "unknown",
                input_queue.qsize(),
                max_frames,
                len(payload),
                time.monotonic(),
            )
            raise MediaBufferFull("Inbound media buffer is full") from None
        if max_frames > 0 and not high_water_logged and input_queue.qsize() >= max(1, (max_frames * 4) // 5):
            high_water_logged = True
            _log.warning(
                "Media input buffer high-water (session=%s depth=%d/%d frame_bytes=%d ts=%.3f)",
                session_id or "unknown",
                input_queue.qsize(),
                max_frames,
                len(payload),
                time.monotonic(),
            )


async def _send_audio_events(
    websocket: WebSocket,
    *,
    output_queue: asyncio.Queue[Any],
    bridge: _L16Bridge,
    media_format: _MediaFormat,
    control: _PlaybackControl,
) -> None:
    audio_buffer = bytearray()
    chunk_bytes = media_format.output_chunk_bytes
    sent_audio = False
    while True:
        item = await output_queue.get()
        try:
            if item is _END_AUDIO:
                if audio_buffer:
                    sent_audio = bool(
                        await _send_playback_chunks(
                            websocket,
                            audio_buffer,
                            chunk_bytes,
                            media_format,
                            control.stream_id,
                            control,
                            flush=True,
                        )
                    ) or sent_audio
                if not sent_audio:
                    return
                checkpoint = secrets.token_urlsafe(18)
                control.expected_checkpoint = checkpoint
                control.checkpoint_ack.clear()
                await _send_json(
                    websocket,
                    {
                        "event": "checkpoint",
                        "streamId": control.stream_id,
                        "name": checkpoint,
                    },
                )
                try:
                    await asyncio.wait_for(
                        control.checkpoint_ack.wait(),
                        timeout=_PLAYBACK_ACK_TIMEOUT_SECONDS,
                    )
                except asyncio.TimeoutError:
                    raise MediaProtocolError(1011) from None
                return
            if item is _CLEAR_AUDIO:
                audio_buffer.clear()
                control.pending_clear = True
                control.clear_ack.clear()
                await _send_json(
                    websocket,
                    {"event": "clearAudio", "streamId": control.stream_id},
                )
                try:
                    await asyncio.wait_for(
                        control.clear_ack.wait(),
                        timeout=_CLEAR_ACK_TIMEOUT_SECONDS,
                    )
                except asyncio.TimeoutError:
                    raise MediaProtocolError(1011) from None
                continue
            if not isinstance(item, bytes):
                raise MediaProtocolError(1011)
            converted = bridge.gemini_to_outbound(item)
            audio_buffer.extend(converted)
            while len(audio_buffer) >= chunk_bytes:
                sent_audio = bool(await _send_playback_chunks(
                    websocket,
                    audio_buffer,
                    chunk_bytes,
                    media_format,
                    control.stream_id,
                    control,
                )) or sent_audio
        finally:
            output_queue.task_done()


async def _send_playback_chunks(
    websocket: WebSocket,
    audio_buffer: bytearray,
    chunk_bytes: int,
    media_format: _MediaFormat,
    stream_id: str,
    control: _PlaybackControl,
    *,
    flush: bool = False,
) -> int:
    sent = 0
    while len(audio_buffer) >= chunk_bytes:
        payload = bytes(audio_buffer[:chunk_bytes])
        del audio_buffer[:chunk_bytes]
        await _await_clear_ack(control)
        await _send_json(
            websocket,
            {
                "event": "playAudio",
                "streamId": stream_id,
                "media": {
                    "contentType": media_format.output_content_type,
                    "sampleRate": media_format.output_rate,
                    "payload": base64.b64encode(payload).decode("ascii"),
                },
            },
        )
        sent += 1
    if flush and audio_buffer:
        payload = bytes(audio_buffer)
        audio_buffer.clear()
        await _await_clear_ack(control)
        await _send_json(
            websocket,
            {
                "event": "playAudio",
                "streamId": stream_id,
                "media": {
                    "contentType": media_format.output_content_type,
                    "sampleRate": media_format.output_rate,
                    "payload": base64.b64encode(payload).decode("ascii"),
                },
            },
        )
        sent += 1
    return sent


async def _await_clear_ack(control: _PlaybackControl) -> None:
    if not control.pending_clear:
        return
    try:
        await asyncio.wait_for(
            control.clear_ack.wait(), timeout=_CLEAR_ACK_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        raise MediaProtocolError(1011) from None


def _clear_gemini_audio(
    audio_queue: asyncio.Queue[Any],
    output_queue: asyncio.Queue[Any],
) -> int:
    dropped = 0
    while True:
        try:
            audio_queue.get_nowait()
        except asyncio.QueueEmpty:
            break
        else:
            audio_queue.task_done()
            dropped += 1
    try:
        output_queue.put_nowait(_CLEAR_AUDIO)
    except asyncio.QueueFull:
        raise MediaBufferFull("Outbound control buffer is full") from None
    return dropped


async def _gemini_frame_reader(input_queue: asyncio.Queue[bytes]) -> bytes | None:
    item = await input_queue.get()
    try:
        return item
    finally:
        input_queue.task_done()


async def _run_gemini_session(
    runner: GeminiConversationEngine,
    input_queue: asyncio.Queue[bytes],
    output_queue: asyncio.Queue[Any],
    *,
    customer_detail_writer: CustomerDetailWriter,
    customer_result_id: str,
    call_direction: str = "inbound",
) -> Any:
    kwargs: dict[str, Any] = {
        "customer_detail_writer": customer_detail_writer,
        "customer_result_id": customer_result_id,
    }
    try:
        params = inspect.signature(runner.run).parameters
        has_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if "call_direction" in params or has_varkw:
            kwargs["call_direction"] = call_direction
    except (TypeError, ValueError):
        pass
    return await runner.run(
        lambda: _gemini_frame_reader(input_queue),
        output_queue,
        lambda queue: _clear_gemini_audio(queue, output_queue),
        [],
        **kwargs,
    )


async def _hangup_vobiz_call(
    dependencies: PostgresApplicationDependencies,
    call_uuid: str,
) -> None:
    """Best-effort Vobiz REST hangup so the telephony leg ends immediately on agent_hangup."""
    auth_id = (dependencies.settings.vobiz_auth_id or "").strip()
    auth_token = (dependencies.settings.vobiz_auth_token or "").strip()
    clean_call = (call_uuid or "").strip()
    if not auth_id or not auth_token or not clean_call:
        return
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            await client.delete(
                f"https://api.vobiz.ai/api/v1/Account/{auth_id}/Call/{clean_call}/",
                headers={"X-Auth-ID": auth_id, "X-Auth-Token": auth_token},
            )
    except Exception:
        return


async def _close_websocket(websocket: WebSocket, code: int) -> None:
    if websocket.application_state is WebSocketState.CONNECTED:
        try:
            await websocket.close(code=code)
        except RuntimeError:
            return


def create_inbound_app(
    dependencies: PostgresApplicationDependencies,
    *,
    gemini_runner: GeminiConversationEngine | None = None,
    max_buffered_frames: int = 500,
    websocket_idle_timeout_seconds: float = _MEDIA_IDLE_TIMEOUT_SECONDS,
) -> FastAPI:
    """Create routes without starting a service or claiming readiness."""
    if not isinstance(dependencies, PostgresApplicationDependencies):
        raise TypeError("PostgresApplicationDependencies is required")
    if max_buffered_frames < 1:
        raise ValueError("Media buffer capacity must be positive")
    if websocket_idle_timeout_seconds <= 0:
        raise ValueError("WebSocket idle timeout must be positive")

    settings = dependencies.settings
    public_origin = _configured_https_origin(settings.public_base_url)
    callback_url = (
        public_origin + INBOUND_CALLBACK_PATH if public_origin is not None else None
    )
    outbound_answer_url = (
        public_origin + OUTBOUND_ANSWER_CALLBACK_PATH
        if public_origin is not None
        else None
    )
    outbound_hangup_url = (
        public_origin + OUTBOUND_HANGUP_CALLBACK_PATH
        if public_origin is not None
        else None
    )
    stream_status_url = (
        public_origin + STREAM_STATUS_CALLBACK_PATH
        if public_origin is not None
        else None
    )
    verifier = VobizCallbackVerifier(
        auth_id=settings.vobiz_auth_id,
        auth_token=settings.vobiz_auth_token,
        pinned_callback_url=callback_url,
        ledger=dependencies.callback_ledger,
    )
    outbound_answer_verifier = VobizCallbackVerifier(
        auth_id=settings.vobiz_auth_id,
        auth_token=settings.vobiz_auth_token,
        pinned_callback_url=outbound_answer_url,
        ledger=dependencies.callback_ledger,
    )
    outbound_hangup_verifier = VobizCallbackVerifier(
        auth_id=settings.vobiz_auth_id,
        auth_token=settings.vobiz_auth_token,
        pinned_callback_url=outbound_hangup_url,
        ledger=dependencies.callback_ledger,
    )
    stream_status_verifier = VobizCallbackVerifier(
        auth_id=settings.vobiz_auth_id,
        auth_token=settings.vobiz_auth_token,
        pinned_callback_url=stream_status_url,
        ledger=dependencies.callback_ledger,
    )
    try:
        xml = VobizXMLResponses(public_origin)
    except VobizXMLConfigurationError:
        xml = None
    try:
        media_format = _MediaFormat.from_settings(settings)
    except MediaConfigurationError:
        media_format = None

    def reconcile_expired_pending(
        call_result_id: str,
        event_entry_key: str,
    ) -> None:
        _reconcile_one_interrupted_call(
            dependencies,
            call_result_id,
            reason="pending_session_expired",
            event_entry_key=event_entry_key,
        )

    registry = InboundSessionRegistry(
        pending_ttl_seconds=_PENDING_SESSION_TTL_SECONDS,
        on_pending_expired=reconcile_expired_pending
    )
    outbound_registry = InboundSessionRegistry(
        pending_ttl_seconds=_PENDING_SESSION_TTL_SECONDS,
    )
    runner = gemini_runner if gemini_runner is not None else _ExistingGeminiLiveEngine()
    callback_thread_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        process_lock = dependencies.worker_lock
        lock_acquired = False
        try:
            process_lock.__enter__()
            lock_acquired = True
            dependencies.inbound_calls.verify_and_recover_sequence()
            dependencies.callback_ledger.recover_received_events()
            _reconcile_interrupted_calls(
                dependencies,
                reason="process_restart",
                skip_unique_ids=_recent_recoverable_inbound_ids(dependencies),
            )
            _reconcile_expired_recoverable_callbacks(dependencies)

            async def sweep_expired_sessions() -> None:
                sweep_interval = max(
                    0.1,
                    min(5.0, _PENDING_SESSION_TTL_SECONDS / 4),
                )
                while True:
                    await asyncio.sleep(sweep_interval)
                    try:
                        len(registry)
                        len(outbound_registry)
                        _reconcile_expired_recoverable_callbacks(dependencies)
                    except (StorageError, DatabaseError) as exc:
                        _log.error(
                            "Inbound stale-call reconciliation failed (%s)",
                            type(exc).__name__,
                        )

            sweeper = asyncio.create_task(sweep_expired_sessions())
            try:
                yield
            finally:
                sweeper.cancel()
                try:
                    await sweeper
                except asyncio.CancelledError:
                    pass
        finally:
            try:
                if lock_acquired:
                    process_lock.__exit__(None, None, None)
            finally:
                try:
                    dependencies.db_pool.close()
                except Exception:
                    _log.warning("PostgreSQL pool close failed during shutdown")

    app = FastAPI(title="Vobiz inbound voice foundation", lifespan=lifespan)

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        _log.error(
            "Unhandled application exception on %s (%s)",
            request.url.path,
            type(exc).__name__,
        )
        return JSONResponse(
            {"detail": "Internal server error"},
            status_code=500,
        )

    app.include_router(create_stage_b_router(dependencies))
    app.state.inbound_session_registry = registry
    app.state.outbound_session_registry = outbound_registry
    app.state.callback_verifier = verifier
    app.state.inbound_call_repository = dependencies.inbound_calls

    inbound_wait_queue = InboundWaitingQueueManager(
        dependencies.db_pool,
        stale_seconds=dependencies.settings.inbound_wait_stale_seconds,
    )

    def process_inbound_callback(
        body: bytes,
        headers: dict[str, str],
    ):
        result = verifier.verify_form(
            body,
            headers,
            content_type=headers.get("content-type", ""),
        )
        is_new_event = (
            result.valid
            and result.actionable
            and result.event_recorded
            and not result.duplicate_event
        )
        duplicate_event_state = None
        is_recovery_candidate = (
            not result.valid
            and result.duplicate_event
            and result.failure is CallbackVerificationFailure.DUPLICATE_EVENT
            and bool(result.event_entry_key)
        )
        if is_recovery_candidate:
            duplicate_event_state = dependencies.callback_ledger.event_state(
                result.event_entry_key
            )
            is_recovery_candidate = duplicate_event_state in {
                "received",
                "recoverable",
            }
        if not is_new_event and not is_recovery_candidate:
            return PlainTextResponse("Callback rejected", status_code=403)

        fields = _verified_form_fields(body)
        if fields is None:
            if result.event_entry_key:
                _mark_callback_processed(dependencies, result.event_entry_key)
            return PlainTextResponse("Callback rejected", status_code=400)
        event = fields.get("Event", "")
        direction = fields.get("Direction", "")
        call_uuid = fields.get("CallUUID", "")
        if event.casefold() not in {"startapp", "redirect"} or direction.casefold() != "inbound":
            _mark_callback_processed(dependencies, result.event_entry_key)
            return _safe_xml_response(xml, fallback=True)
        if (
            media_format is None
            or xml is None
            or dependencies.readiness.status(ReadinessComponent.INBOUND_CALLING)
            is not ReadinessStatus.READY
        ):
            _mark_callback_processed(dependencies, result.event_entry_key)
            return _safe_xml_response(xml, fallback=True)

        raw_from = fields.get("From", "").strip()
        if raw_from.isdigit() and len(raw_from) == 12 and raw_from.startswith("91"):
            raw_from = f"+{raw_from}"
        caller_number = raw_from
        raw_auth_id = fields.get("auth_id", "").strip()
        raw_parent_auth_id = fields.get("ParentAuthID", "").strip()
        if raw_auth_id and raw_parent_auth_id and raw_auth_id != raw_parent_auth_id:
            _mark_callback_processed(dependencies, result.event_entry_key)
            return PlainTextResponse("Callback rejected", status_code=403)
        auth_id_value = raw_auth_id or raw_parent_auth_id
        result_id = ""
        try:
            call_key = compute_inbound_call_key(auth_id_value, call_uuid)
            existing_row = dependencies.inbound_calls.get_inbound_call_by_call_key(
                call_key
            )
            existing_phone = (
                existing_row["caller_phone_e164"]
                if existing_row is not None
                else ""
            )
            if existing_row is not None:
                result_id = existing_row["inbound_call_id"]
            is_recovery = is_recovery_candidate and (
                duplicate_event_state == "recoverable" or existing_row is None
            )
            if not is_new_event and not is_recovery:
                return PlainTextResponse("Callback rejected", status_code=403)
            pending_token = registry.pending_token(
                call_uuid,
                result.event_entry_key,
            )
            if existing_row is not None:
                if (
                    existing_phone != caller_number
                    or existing_row["call_status"] != CallStatus.IN_PROGRESS.value
                ):
                    _mark_callback_processed(
                        dependencies, result.event_entry_key
                    )
                    return PlainTextResponse("Callback rejected", status_code=403)
                if pending_token is not None:
                    if is_new_event:
                        _mark_callback_processed(
                            dependencies, result.event_entry_key
                        )
                    return _inbound_stream_xml(
                        xml,
                        media_format,
                        public_origin,
                        pending_token,
                    )
                if registry.has_call_session(call_uuid):
                    if is_new_event:
                        _mark_callback_processed(
                            dependencies, result.event_entry_key
                        )
                    return PlainTextResponse(
                        "Callback rejected",
                        status_code=403,
                    )
                if not is_recovery:
                    _mark_callback_processed(
                        dependencies, result.event_entry_key
                    )
                    return PlainTextResponse("Callback rejected", status_code=403)
            else:
                if not _is_e164(caller_number):
                    _mark_callback_processed(
                        dependencies, result.event_entry_key
                    )
                    return _safe_xml_response(xml, fallback=True)
                global_cap = getattr(dependencies, "global_call_capacity", None)
                reserved_global = False
                if global_cap is not None:
                    wait_res = inbound_wait_queue.enqueue_or_try_acquire(
                        call_key=call_key,
                        auth_id=auth_id_value,
                        call_uuid=call_uuid,
                        caller_phone_e164=caller_number,
                    )
                    if not wait_res.acquired:
                        _mark_callback_processed(dependencies, result.event_entry_key)
                        if public_origin:
                            hold_prompt = (
                                "Thank you for calling. All our lines are currently busy. "
                                "Please stay on the line and we will connect you shortly."
                                if wait_res.is_first_wait
                                else None
                            )
                            try:
                                wait_xml = xml.build_wait_redirect(
                                    redirect_url=f"{public_origin}{INBOUND_CALLBACK_PATH}",
                                    wait_seconds=5,
                                    speak_prompt=hold_prompt,
                                )
                                return Response(content=wait_xml, media_type="application/xml")
                            except VobizXMLConfigurationError:
                                pass
                        return _safe_xml_response(xml, fallback=True)
                    reserved_global = True
                try:
                    result_id = dependencies.inbound_calls.allocate_or_get_inbound_id(
                        auth_id=auth_id_value,
                        call_uuid=call_uuid,
                        caller_phone_e164=caller_number,
                    )
                except Exception:
                    if (
                    reserved_global
                    and global_cap is not None
                    and isinstance(dependencies.db_pool, ConnectionPool)
                ):
                        global_cap.release_after_commit(call_result_unique_id=call_key)
                    raise
                if (
                    reserved_global
                    and global_cap is not None
                    and isinstance(dependencies.db_pool, ConnectionPool)
                ):
                    with dependencies.db_pool.connection() as cap_conn:
                        if GlobalCallCapacityManager.table_exists_on_conn(cap_conn):
                            cap_conn.execute(
                                """
                                UPDATE global_call_capacity
                                SET call_result_unique_id = %s,
                                    lifecycle_status = 'in_progress',
                                    updated_at = NOW()
                                WHERE slot_id = 1 AND call_result_unique_id = %s
                                """,
                                (result_id, call_key),
                            )
        except (StorageError, DatabaseError) as exc:
            _log.error(
                "Inbound call-result creation failed (%s)",
                type(exc).__name__,
            )
            return _safe_xml_response(xml, fallback=True)

        token = registry.create(
            call_uuid,
            result_id,
            result.event_entry_key,
        )
        if token is None:
            _update_inbound_status(
                dependencies,
                result_id,
                CallStatus.FAILED,
            )
            _mark_callback_processed(dependencies, result.event_entry_key)
            return _safe_xml_response(xml, fallback=True)
        try:
            return _inbound_stream_xml(xml, media_format, public_origin, token)
        except VobizXMLConfigurationError:
            registry.remove(token)
            _update_inbound_status(
                dependencies,
                result_id,
                CallStatus.FAILED,
            )
            _mark_callback_processed(dependencies, result.event_entry_key)
            return _safe_xml_response(xml, fallback=True)

    @app.post(INBOUND_CALLBACK_PATH)
    async def inbound_callback(request: Request):
        headers = _request_headers(request)
        if headers is None:
            return PlainTextResponse("Callback rejected", status_code=403)
        try:
            body = await _read_limited_body(request)
        except MediaProtocolError as exc:
            return PlainTextResponse(
                "Callback rejected",
                status_code=413 if exc.close_code == 1009 else 400,
            )
        except ClientDisconnect:
            return PlainTextResponse("Callback rejected", status_code=400)

        try:
            with callback_thread_lock:
                return process_inbound_callback(body, headers)
        except (StorageError, DatabaseError) as exc:
            _log.error(
                "Inbound callback persistence unavailable (%s)",
                type(exc).__name__,
            )
            return _safe_xml_response(xml, fallback=True)
        except VobizXMLConfigurationError:
            return _safe_xml_response(xml, fallback=True)

    def _verify_outbound_callback(
        route_verifier: VobizCallbackVerifier,
        body: bytes,
        headers: dict[str, str],
    ) -> tuple[dict[str, str] | None, str, int]:
        result = route_verifier.verify_form(
            body,
            headers,
            content_type=headers.get("content-type", ""),
        )
        is_new_event = (
            result.valid
            and result.actionable
            and result.event_recorded
            and not result.duplicate_event
        )
        is_recovery_candidate = (
            not result.valid
            and result.duplicate_event
            and result.failure is CallbackVerificationFailure.DUPLICATE_EVENT
            and bool(result.event_entry_key)
            and dependencies.callback_ledger.event_state(result.event_entry_key)
            in {"received", "recoverable"}
        )
        if not is_new_event and not is_recovery_candidate:
            return None, "", 403
        fields = _verified_form_fields(body)
        if fields is None:
            if result.event_entry_key:
                _mark_callback_processed(dependencies, result.event_entry_key)
            return None, "", 400
        return fields, result.event_entry_key, 200

    @app.post(OUTBOUND_ANSWER_CALLBACK_PATH)
    async def outbound_answer_callback(request: Request):
        headers = _request_headers(request)
        if headers is None:
            return PlainTextResponse("Callback rejected", status_code=403)
        try:
            body = await _read_limited_body(request)
        except MediaProtocolError as exc:
            return PlainTextResponse(
                "Callback rejected",
                status_code=413 if exc.close_code == 1009 else 400,
            )
        except ClientDisconnect:
            return PlainTextResponse("Callback rejected", status_code=400)

        try:
            with callback_thread_lock:
                fields, entry_key, status_code = _verify_outbound_callback(
                    outbound_answer_verifier, body, headers
                )
                if fields is None:
                    return PlainTextResponse("Callback rejected", status_code=status_code)
                if fields.get("Direction", "").casefold() != "outbound":
                    return PlainTextResponse("Callback rejected", status_code=403)
                if fields.get("Event", "").casefold() != "startapp":
                    return PlainTextResponse("Callback rejected", status_code=400)

                raw_auth_id = fields.get("auth_id", "").strip()
                raw_parent_auth_id = fields.get("ParentAuthID", "").strip()
                if raw_auth_id and raw_parent_auth_id and raw_auth_id != raw_parent_auth_id:
                    return PlainTextResponse("Callback rejected", status_code=403)
                callback_auth_id = raw_auth_id or raw_parent_auth_id

                lifecycle_res = dependencies.track_a_outbound_lifecycle.handle_outbound_answer(
                    auth_id=callback_auth_id,
                    call_uuid=fields.get("CallUUID", ""),
                    request_uuid=fields.get("RequestUUID", ""),
                    to_number=fields.get("To", ""),
                )
                resolved_result_id = (
                    lifecycle_res.call_result_unique_id
                    if lifecycle_res.accepted and lifecycle_res.call_result_unique_id
                    else None
                )
                if resolved_result_id is None:
                    mobile_disp = getattr(dependencies, "mobile_dispatcher", None)
                    if mobile_disp is not None:
                        mobile_ans = mobile_disp.handle_answer(
                            auth_id=callback_auth_id,
                            call_uuid=fields.get("CallUUID", ""),
                            request_uuid=fields.get("RequestUUID", ""),
                        )
                        if mobile_ans is not None:
                            resolved_result_id = mobile_ans["unique_id"]
                if resolved_result_id is None:
                    return PlainTextResponse("Callback rejected", status_code=403)
                if (
                    media_format is None
                    or xml is None
                    or dependencies.readiness.status(ReadinessComponent.OUTBOUND_CALLING)
                    is not ReadinessStatus.READY
                ):
                    _mark_callback_processed(dependencies, entry_key)
                    return _safe_xml_response(xml, fallback=True)

                call_uuid = fields.get("CallUUID", "")
                pending_token = outbound_registry.pending_token(call_uuid, entry_key)
                if pending_token is not None:
                    _mark_callback_processed(dependencies, entry_key)
                    return _outbound_stream_xml(
                        xml, media_format, public_origin, pending_token
                    )
                if outbound_registry.has_call_session(call_uuid):
                    _mark_callback_processed(dependencies, entry_key)
                    return PlainTextResponse("Callback rejected", status_code=403)

                token = outbound_registry.create(
                    call_uuid,
                    resolved_result_id,
                    entry_key,
                )
                if token is None:
                    _mark_callback_processed(dependencies, entry_key)
                    return _safe_xml_response(xml, fallback=True)
                try:
                    return _outbound_stream_xml(
                        xml, media_format, public_origin, token
                    )
                except VobizXMLConfigurationError:
                    outbound_registry.remove(token)
                    _mark_callback_processed(dependencies, entry_key)
                    return _safe_xml_response(xml, fallback=True)
        except (StorageError, DatabaseError) as exc:
            _log.error(
                "Outbound answer callback persistence unavailable (%s)",
                type(exc).__name__,
            )
            return PlainTextResponse("Callback unavailable", status_code=503)

    @app.post(OUTBOUND_HANGUP_CALLBACK_PATH)
    async def outbound_hangup_callback(request: Request):
        headers = _request_headers(request)
        if headers is None:
            return PlainTextResponse("Callback rejected", status_code=403)
        try:
            body = await _read_limited_body(request)
        except MediaProtocolError as exc:
            return PlainTextResponse(
                "Callback rejected",
                status_code=413 if exc.close_code == 1009 else 400,
            )
        except ClientDisconnect:
            return PlainTextResponse("Callback rejected", status_code=400)

        try:
            with callback_thread_lock:
                fields, entry_key, status_code = _verify_outbound_callback(
                    outbound_hangup_verifier, body, headers
                )
                if fields is None:
                    return PlainTextResponse("Callback rejected", status_code=status_code)
                if fields.get("Direction", "").casefold() != "outbound":
                    return PlainTextResponse("Callback rejected", status_code=403)

                duration_seconds: float | None = None
                raw_start = (fields.get("StartTime") or "").strip().removesuffix(" UTC").strip()
                raw_end = (fields.get("EndTime") or "").strip().removesuffix(" UTC").strip()
                if raw_start and raw_end:
                    try:
                        start_dt = datetime.fromisoformat(raw_start.replace("Z", "+00:00"))
                        end_dt = datetime.fromisoformat(raw_end.replace("Z", "+00:00"))
                        duration_seconds = max(0.0, (end_dt - start_dt).total_seconds())
                    except ValueError:
                        duration_seconds = None
                if duration_seconds is None:
                    raw_duration = (fields.get("Duration") or "").strip()
                    if raw_duration:
                        try:
                            duration_seconds = float(raw_duration)
                        except ValueError:
                            duration_seconds = None

                mapped_status = map_vobiz_outbound_outcome(
                    event=fields.get("Event", ""),
                    call_status=fields.get("CallStatus", ""),
                    hangup_cause=fields.get("HangupCause", ""),
                    hangup_cause_code=fields.get("HangupCauseCode", ""),
                    duration_seconds=duration_seconds,
                )
                if mapped_status is None:
                    # Unknown, incomplete, or contradictory event: preserve in callback_events
                    # without fabricating call_results or releasing phone reservation.
                    dependencies.diagnostics.emit(
                        "outbound_callback_unmapped",
                        status="failed",
                        note="unmapped_provider_event",
                    )
                    return _safe_xml_response(xml, fallback=True)

                raw_auth_id = fields.get("auth_id", "").strip()
                raw_parent_auth_id = fields.get("ParentAuthID", "").strip()
                if raw_auth_id and raw_parent_auth_id and raw_auth_id != raw_parent_auth_id:
                    return PlainTextResponse("Callback rejected", status_code=403)
                callback_auth_id = raw_auth_id or raw_parent_auth_id

                lifecycle_res = dependencies.track_a_outbound_lifecycle.finalize_outbound_terminal(
                    auth_id=callback_auth_id,
                    call_uuid=fields.get("CallUUID", ""),
                    request_uuid=fields.get("RequestUUID", ""),
                    terminal_status=mapped_status,
                    finished_at=datetime.now(timezone.utc),
                    reason=f"vobiz_{fields.get('Event', 'hangup').strip().lower()}",
                )
                accepted = lifecycle_res.accepted
                if not accepted:
                    mobile_disp = getattr(dependencies, "mobile_dispatcher", None)
                    if mobile_disp is not None:
                        mobile_fin = mobile_disp.finalize_terminal(
                            auth_id=callback_auth_id,
                            call_uuid=fields.get("CallUUID", ""),
                            request_uuid=fields.get("RequestUUID", ""),
                            terminal_status=mapped_status,
                            finished_at=datetime.now(timezone.utc),
                            reason=f"vobiz_{fields.get('Event', 'hangup').strip().lower()}",
                        )
                        accepted = bool(mobile_fin and mobile_fin.get("accepted"))
                if not accepted:
                    return PlainTextResponse("Callback rejected", status_code=403)
                outbound_registry.remove_pending_by_call_uuid(
                    fields.get("CallUUID", "")
                )
                _mark_callback_processed(dependencies, entry_key)
                return _safe_xml_response(xml, fallback=True)
        except StorageError:
            return PlainTextResponse("Callback conflict", status_code=409)
        except DatabaseError as exc:
            _log.error(
                "Outbound hangup callback persistence unavailable (%s)",
                type(exc).__name__,
            )
            return PlainTextResponse("Callback unavailable", status_code=503)

    @app.post(STREAM_STATUS_CALLBACK_PATH)
    async def stream_status_callback(request: Request):
        headers = _request_headers(request)
        if headers is None:
            return PlainTextResponse("Callback rejected", status_code=403)
        try:
            body = await _read_limited_body(request)
        except MediaProtocolError as exc:
            return PlainTextResponse(
                "Callback rejected",
                status_code=413 if exc.close_code == 1009 else 400,
            )
        except ClientDisconnect:
            return PlainTextResponse("Callback rejected", status_code=400)

        try:
            with callback_thread_lock:
                result = stream_status_verifier.verify_form(
                    body,
                    headers,
                    content_type=headers.get("content-type", ""),
                )
                if (
                    result.failure is CallbackVerificationFailure.DUPLICATE_EVENT
                    and result.v1_verified
                ):
                    return PlainTextResponse("OK", status_code=200)
                if not result.valid:
                    status_code = 403
                    if result.failure in {
                        CallbackVerificationFailure.INVALID_FORM,
                        CallbackVerificationFailure.INVALID_EVENT_IDENTITY,
                    }:
                        status_code = 400
                    elif result.failure is CallbackVerificationFailure.LEDGER_UNAVAILABLE:
                        status_code = 503
                    return PlainTextResponse("Callback rejected", status_code=status_code)

                fields = _verified_form_fields(body)
                if fields is None:
                    if result.event_entry_key:
                        _mark_callback_processed(dependencies, result.event_entry_key)
                    return PlainTextResponse("Callback rejected", status_code=400)
                event_name = fields.get("Event", "").strip()
                stream_id = fields.get("StreamID", "").strip()
                call_uuid = fields.get("CallUUID", "").strip()
                if event_name not in _DOCUMENTED_STREAM_EVENTS or not stream_id or not call_uuid:
                    return PlainTextResponse("Unsupported stream event", status_code=400)

                raw_auth_id = fields.get("auth_id", "").strip()
                raw_parent_auth_id = fields.get("ParentAuthID", "").strip()
                if raw_auth_id and raw_parent_auth_id and raw_auth_id != raw_parent_auth_id:
                    return PlainTextResponse("Callback rejected", status_code=403)
                callback_auth_id = raw_auth_id or raw_parent_auth_id

                checkpoint_name = fields.get("Name", "").strip() or None
                provider_timestamp = fields.get("Timestamp", "").strip() or None
                raw_error = fields.get("Error", "").strip()
                safe_error = (
                    re.sub(r"[\x00-\x1f\x7f]", " ", raw_error)[:256]
                    if raw_error
                    else None
                )

                correlated_id: str | None = (
                    outbound_registry.get_call_result_id_by_call_uuid(call_uuid)
                    or registry.get_call_result_id_by_call_uuid(call_uuid)
                )
                if correlated_id is None and callback_auth_id:
                    try:
                        call_key = compute_inbound_call_key(callback_auth_id, call_uuid)
                        existing = dependencies.inbound_calls.get_inbound_call_by_call_key(
                            call_key
                        )
                        if existing is not None:
                            correlated_id = existing.get("inbound_call_id")
                    except Exception as exc:
                        _log.warning(
                            "Stream status correlation lookup failed (%s)",
                            type(exc).__name__,
                        )

                try:
                    log_fn = (
                        _log.warning
                        if event_name in {"DegradedStream", "DroppedStream"}
                        else _log.info
                    )
                    log_fn(
                        "Vobiz stream lifecycle event=%s call_uuid=%s stream_id=%s call_id=%s checkpoint=%s ts=%s error=%s",
                        event_name,
                        call_uuid,
                        stream_id,
                        correlated_id or "-",
                        checkpoint_name or "-",
                        provider_timestamp or "-",
                        safe_error or "-",
                    )
                    dependencies.diagnostics.emit(
                        "vobiz_stream_lifecycle_event",
                        call_id=correlated_id,
                        status="degraded" if event_name in {"DegradedStream", "DroppedStream"} else "ok",
                        note=f"event={event_name}",
                    )
                except Exception:
                    pass

                if result.event_entry_key:
                    _mark_callback_processed(dependencies, result.event_entry_key)
                return PlainTextResponse("OK", status_code=200)
        except StorageError:
            return PlainTextResponse("Callback conflict", status_code=409)
        except DatabaseError as exc:
            _log.error(
                "Stream status callback persistence unavailable (%s)",
                type(exc).__name__,
            )
            return PlainTextResponse("Callback unavailable", status_code=503)

    @app.websocket(MEDIA_WEBSOCKET_PATH)
    async def media_websocket(websocket: WebSocket, session_token: str):
        if (
            not session_token.isascii()
            or not _SESSION_TOKEN.fullmatch(session_token)
            or len(session_token) > _MAX_SESSION_TOKEN_BYTES
        ):
            await websocket.close(code=1008)
            return
        pending_call = registry.pending_call(session_token)
        if pending_call is None:
            await websocket.close(code=1008)
            return
        expected_call_uuid, call_result_id = pending_call
        event_entry_key = registry.event_entry_key(session_token)
        if (
            media_format is None
            or dependencies.readiness.status(ReadinessComponent.INBOUND_CALLING)
            is not ReadinessStatus.READY
        ):
            await websocket.close(code=1013)
            registry.remove(session_token)
            _update_inbound_status(
                dependencies,
                call_result_id,
                CallStatus.FAILED,
            )
            _mark_callback_processed(
                dependencies,
                event_entry_key or "",
            )
            return
        try:
            await websocket.accept()
            start_text = await _receive_text(websocket, websocket_idle_timeout_seconds)
            start_message = _json_object(start_text)
            call_uuid, stream_id = _validate_start(
                start_message,
                call_uuid=expected_call_uuid,
                media_format=media_format,
            )
            if not registry.bind_stream(
                session_token,
                call_uuid=call_uuid,
                stream_id=stream_id,
            ):
                await _close_websocket(websocket, 1008)
                return
        except asyncio.CancelledError:
            registry.remove(session_token)
            _update_inbound_status(
                dependencies,
                call_result_id,
                CallStatus.FAILED,
            )
            raise
        except WebSocketDisconnect:
            registry.remove(session_token)
            _update_inbound_status(
                dependencies,
                call_result_id,
                CallStatus.FAILED,
            )
            _mark_callback_processed(
                dependencies,
                event_entry_key or "",
            )
            return
        except MediaProtocolError as exc:
            registry.remove(session_token)
            await _close_websocket(websocket, exc.close_code)
            _update_inbound_status(
                dependencies,
                call_result_id,
                CallStatus.FAILED,
            )
            _mark_callback_processed(
                dependencies,
                event_entry_key or "",
            )
            return
        except Exception as exc:
            registry.remove(session_token)
            _log.warning(
                "Inbound media session failed during handshake (%s)",
                type(exc).__name__,
            )
            await _close_websocket(websocket, 1011)
            _update_inbound_status(
                dependencies,
                call_result_id,
                CallStatus.FAILED,
            )
            _mark_callback_processed(
                dependencies,
                event_entry_key or "",
            )
            return

        try:
            bridge = _L16Bridge(media_format)
        except Exception as exc:
            _log.warning(
                "Inbound media session unavailable: adapter failure (%s)",
                type(exc).__name__,
            )
            registry.remove(session_token)
            await _close_websocket(websocket, 1011)
            _update_inbound_status(
                dependencies,
                call_result_id,
                CallStatus.FAILED,
            )
            _mark_callback_processed(
                dependencies,
                event_entry_key or "",
            )
            return
        input_queue: asyncio.Queue = asyncio.Queue(maxsize=max_buffered_frames)
        output_queue: asyncio.Queue = asyncio.Queue(maxsize=max(max_buffered_frames, 2500))
        control = _PlaybackControl(
            stream_id=stream_id,
            clear_ack=asyncio.Event(),
            checkpoint_ack=asyncio.Event(),
        )
        reader_task = asyncio.create_task(
            _read_media_messages(
                websocket,
                token=session_token,
                stream_id=stream_id,
                media_format=media_format,
                bridge=bridge,
                registry=registry,
                input_queue=input_queue,
                control=control,
                idle_timeout_seconds=websocket_idle_timeout_seconds,
                session_id=call_result_id,
            )
        )
        runner_task = asyncio.create_task(
            _run_gemini_session(
                runner,
                input_queue,
                output_queue,
                customer_detail_writer=_BoundCallResultWriter(
                    dependencies.inbound_calls,
                    call_result_id,
                ),
                customer_result_id=call_result_id,
            )
        )
        sender_task = asyncio.create_task(
            _send_audio_events(
                websocket,
                output_queue=output_queue,
                bridge=bridge,
                media_format=media_format,
                control=control,
            )
        )
        tasks = {reader_task, runner_task, sender_task}
        call_status = CallStatus.FAILED
        try:
            if event_entry_key is None:
                raise StorageError("Callback event identity is unavailable")
            _mark_callback_processed(dependencies, event_entry_key)
            done, _ = await asyncio.wait(
                tasks,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if reader_task in done:
                try:
                    reader_task.result()
                except WebSocketDisconnect:
                    _log.info(
                        "Inbound media session closed: remote disconnect (session=%s)",
                        call_result_id,
                    )
                    call_status = CallStatus.COMPLETED
                except MediaBufferFull:
                    _log.warning("Inbound media session closed: bounded buffer full")
                    await _close_websocket(websocket, 1013)
                except MediaProtocolError as exc:
                    _log.warning(
                        "Inbound media session closed: invalid frame (session=%s close_code=%d)",
                        call_result_id,
                        exc.close_code,
                    )
                    await _close_websocket(websocket, exc.close_code)
                except asyncio.TimeoutError:
                    _log.warning("Inbound media session closed: idle timeout")
                    await _close_websocket(websocket, 1001)
                else:
                    await _close_websocket(websocket, 1000)
                    call_status = CallStatus.COMPLETED
                return
            if sender_task in done:
                sender_task.result()
                raise MediaProtocolError(1011)
            runner_result = runner_task.result()
            agent_hangup = isinstance(runner_result, dict) and runner_result.get("agent_hangup") is True
            control.input_finished = True
            await asyncio.wait_for(
                output_queue.put(_END_AUDIO),
                timeout=_MEDIA_OPERATION_TIMEOUT_SECONDS,
            )
            playback_done, _ = await asyncio.wait(
                {reader_task, sender_task},
                timeout=(
                    _PLAYBACK_ACK_TIMEOUT_SECONDS
                    + _CLEAR_ACK_TIMEOUT_SECONDS
                    + _MEDIA_OPERATION_TIMEOUT_SECONDS
                ),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if agent_hangup:
                call_status = CallStatus.COMPLETED
                if reader_task in playback_done:
                    try:
                        reader_task.result()
                    except WebSocketDisconnect:
                        pass
                await asyncio.gather(
                    _send_json(
                        websocket,
                        {"event": "stop", "streamId": stream_id},
                    ),
                    _hangup_vobiz_call(dependencies, call_uuid),
                    return_exceptions=True,
                )
                try:
                    if not reader_task.done():
                        await asyncio.wait_for(
                            reader_task, timeout=min(0.5, _SESSION_CLOSE_TIMEOUT_SECONDS)
                        )
                except (WebSocketDisconnect, asyncio.TimeoutError):
                    pass
                await _close_websocket(websocket, 1000)
            else:
                if not playback_done:
                    raise asyncio.TimeoutError()
                if reader_task in playback_done:
                    reader_task.result()
                    raise MediaProtocolError(1011)
                sender_task.result()
                if (
                    not isinstance(runner_result, dict)
                    or not isinstance(runner_result.get("agent_hangup"), bool)
                ):
                    raise MediaProtocolError(1011)
                await _close_websocket(websocket, 1000)
                call_status = CallStatus.COMPLETED
        except asyncio.CancelledError:
            raise
        except WebSocketDisconnect:
            _log.info(
                "Inbound media session closed: remote disconnect (session=%s)",
                call_result_id,
            )
        except (MediaBufferFull, MediaProtocolError, asyncio.TimeoutError):
            _log.warning("Inbound media session closed: media operation failed")
            await _close_websocket(websocket, 1011)
        except Exception as exc:
            _log.warning(
                "Inbound media session closed: engine failure (%s)",
                type(exc).__name__,
            )
            await _close_websocket(websocket, 1011)
        finally:
            _update_inbound_status(
                dependencies,
                call_result_id,
                call_status,
            )
            registry.remove(session_token)
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    @app.websocket(OUTBOUND_MEDIA_WEBSOCKET_PATH)
    async def outbound_media_websocket(websocket: WebSocket, session_token: str):
        if (
            not session_token.isascii()
            or not _SESSION_TOKEN.fullmatch(session_token)
            or len(session_token) > _MAX_SESSION_TOKEN_BYTES
        ):
            await websocket.close(code=1008)
            return
        pending_call = outbound_registry.pending_call(session_token)
        if pending_call is None:
            await websocket.close(code=1008)
            return
        expected_call_uuid, call_result_id = pending_call
        event_entry_key = outbound_registry.event_entry_key(session_token)
        if (
            media_format is None
            or dependencies.readiness.status(ReadinessComponent.OUTBOUND_CALLING)
            is not ReadinessStatus.READY
        ):
            await websocket.close(code=1013)
            outbound_registry.remove(session_token)
            _mark_callback_processed(dependencies, event_entry_key or "")
            return
        try:
            await websocket.accept()
            start_text = await _receive_text(websocket, websocket_idle_timeout_seconds)
            start_message = _json_object(start_text)
            call_uuid, stream_id = _validate_start(
                start_message,
                call_uuid=expected_call_uuid,
                media_format=media_format,
            )
            if not outbound_registry.bind_stream(
                session_token,
                call_uuid=call_uuid,
                stream_id=stream_id,
            ):
                await _close_websocket(websocket, 1008)
                return
        except asyncio.CancelledError:
            outbound_registry.remove(session_token)
            raise
        except WebSocketDisconnect:
            outbound_registry.remove(session_token)
            _mark_callback_processed(dependencies, event_entry_key or "")
            return
        except MediaProtocolError as exc:
            outbound_registry.remove(session_token)
            await _close_websocket(websocket, exc.close_code)
            _mark_callback_processed(dependencies, event_entry_key or "")
            return
        except Exception as exc:
            outbound_registry.remove(session_token)
            _log.warning(
                "Outbound media session failed during handshake (%s)",
                type(exc).__name__,
            )
            await _close_websocket(websocket, 1011)
            _mark_callback_processed(dependencies, event_entry_key or "")
            return

        try:
            bridge = _L16Bridge(media_format)
        except Exception as exc:
            _log.warning(
                "Outbound media session unavailable: adapter failure (%s)",
                type(exc).__name__,
            )
            outbound_registry.remove(session_token)
            await _close_websocket(websocket, 1011)
            _mark_callback_processed(dependencies, event_entry_key or "")
            return

        input_queue: asyncio.Queue = asyncio.Queue(maxsize=max_buffered_frames)
        output_queue: asyncio.Queue = asyncio.Queue(maxsize=max(max_buffered_frames, 2500))
        control = _PlaybackControl(
            stream_id=stream_id,
            clear_ack=asyncio.Event(),
            checkpoint_ack=asyncio.Event(),
        )
        reader_task = asyncio.create_task(
            _read_media_messages(
                websocket,
                token=session_token,
                stream_id=stream_id,
                media_format=media_format,
                bridge=bridge,
                registry=outbound_registry,
                input_queue=input_queue,
                control=control,
                idle_timeout_seconds=websocket_idle_timeout_seconds,
                session_id=call_result_id,
            )
        )
        outbound_writer = (
            _BoundMobileCallResultWriter(
                dependencies.mobile_dispatcher,
                call_result_id,
            )
            if is_mobile_call_id(call_result_id)
            and getattr(dependencies, "mobile_dispatcher", None) is not None
            else _BoundOutboundCallResultWriter(
                dependencies.track_a_outbound_lifecycle,
                call_result_id,
            )
        )
        runner_task = asyncio.create_task(
            _run_gemini_session(
                runner,
                input_queue,
                output_queue,
                customer_detail_writer=outbound_writer,
                customer_result_id=call_result_id,
                call_direction="outbound",
            )
        )
        sender_task = asyncio.create_task(
            _send_audio_events(
                websocket,
                output_queue=output_queue,
                bridge=bridge,
                media_format=media_format,
                control=control,
            )
        )
        tasks = {reader_task, runner_task, sender_task}
        try:
            if event_entry_key is None:
                raise StorageError("Callback event identity is unavailable")
            _mark_callback_processed(dependencies, event_entry_key)
            done, _ = await asyncio.wait(
                tasks,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if reader_task in done:
                try:
                    reader_task.result()
                except WebSocketDisconnect:
                    _log.info(
                        "Outbound media session closed: remote disconnect (session=%s)",
                        call_result_id,
                    )
                except MediaBufferFull:
                    _log.warning("Outbound media session closed: bounded buffer full")
                    await _close_websocket(websocket, 1013)
                except MediaProtocolError as exc:
                    _log.warning(
                        "Outbound media session closed: invalid frame (session=%s close_code=%d)",
                        call_result_id,
                        exc.close_code,
                    )
                    await _close_websocket(websocket, exc.close_code)
                except asyncio.TimeoutError:
                    _log.warning("Outbound media session closed: idle timeout")
                    await _close_websocket(websocket, 1001)
                else:
                    await _close_websocket(websocket, 1000)
                return
            if sender_task in done:
                sender_task.result()
                raise MediaProtocolError(1011)
            runner_result = runner_task.result()
            control.input_finished = True
            await asyncio.wait_for(
                output_queue.put(_END_AUDIO),
                timeout=_MEDIA_OPERATION_TIMEOUT_SECONDS,
            )
            playback_done, _ = await asyncio.wait(
                {reader_task, sender_task},
                timeout=(
                    _PLAYBACK_ACK_TIMEOUT_SECONDS
                    + _CLEAR_ACK_TIMEOUT_SECONDS
                    + _MEDIA_OPERATION_TIMEOUT_SECONDS
                ),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not playback_done:
                raise asyncio.TimeoutError()
            if reader_task in playback_done:
                reader_task.result()
                raise MediaProtocolError(1011)
            sender_task.result()
            if (
                not isinstance(runner_result, dict)
                or not isinstance(runner_result.get("agent_hangup"), bool)
            ):
                raise MediaProtocolError(1011)
            if runner_result.get("agent_hangup"):
                await asyncio.gather(
                    _send_json(
                        websocket,
                        {"event": "stop", "streamId": stream_id},
                    ),
                    _hangup_vobiz_call(dependencies, call_uuid),
                    return_exceptions=True,
                )
                try:
                    if not reader_task.done():
                        await asyncio.wait_for(
                            reader_task, timeout=min(0.5, _SESSION_CLOSE_TIMEOUT_SECONDS)
                        )
                except (WebSocketDisconnect, asyncio.TimeoutError):
                    pass
                await _close_websocket(websocket, 1000)
            else:
                await _close_websocket(websocket, 1000)
        except asyncio.CancelledError:
            raise
        except WebSocketDisconnect:
            _log.info(
                "Outbound media session closed: remote disconnect (session=%s)",
                call_result_id,
            )
        except (MediaBufferFull, MediaProtocolError, asyncio.TimeoutError):
            _log.warning("Outbound media session closed: media operation failed")
            await _close_websocket(websocket, 1011)
        except Exception as exc:
            _log.warning(
                "Outbound media session closed: engine failure (%s)",
                type(exc).__name__,
            )
            await _close_websocket(websocket, 1011)
        finally:
            # Do NOT fabricate call_results here: C4 hangup callback is authoritative.
            outbound_registry.remove(session_token)
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    return app


