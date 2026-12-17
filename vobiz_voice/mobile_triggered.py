"""C38 Mobile-Triggered Outbound Calling Module and Global Single-Call Capacity Manager."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
import re
from typing import Any, Callable
from urllib.parse import urlsplit
from uuid import uuid4
from zoneinfo import ZoneInfo

from psycopg_pool import ConnectionPool

from .config import VoiceSettings
from .db import DatabaseError, db_transaction
from .interfaces import StorageError
from .models import (
    CallDirection,
    CallResultStatus,
    CallStatus,
    ReadinessComponent,
    ReadinessStatus,
)
from .pg_repositories import (
    OUTBOUND_CONTACTS_NOTIFY_CHANNEL,
    PostgresCallResultsRepository,
    _validate_clean_text,
    allocate_mobile_call_id_on_conn,
    format_inbound_call_id,
    normalize_phone_e164,
)
from .readiness import ReadinessManager
from .sdk_gateway import CallSubmissionRequest, VobizApiFailure, VobizGatewayError

_log = logging.getLogger("vobiz_voice.mobile_triggered")

IST = ZoneInfo("Asia/Kolkata")
MOBILE_ID_RE = re.compile(r"^MBT-(\d{2})(\d{2})-(\d{4,})$", re.ASCII)
_CAPACITY_LOCK_KEY = "global_call_capacity"
_DISPATCH_LOCK_KEY = "mobile_outbound_dispatcher"
_CALL_RESULT_STATUSES = frozenset(item.value for item in CallResultStatus)


_MOBILE_RETRY_WAIT_BY_STATUS: dict[str, timedelta] = {
    CallResultStatus.NO_ANSWER.value: timedelta(minutes=30),
    CallResultStatus.BUSY.value: timedelta(minutes=15),
    CallResultStatus.REJECTED.value: timedelta(minutes=10),
}


def _has_inbound_call_since_on_conn(
    conn: Any,
    *,
    phone_number: str,
    since_utc: datetime,
) -> bool:
    since_val = (
        since_utc.astimezone(timezone.utc)
        if since_utc.tzinfo is not None
        else since_utc.replace(tzinfo=timezone.utc)
    )
    row = conn.execute(
        """
        SELECT 1
        FROM call_results
        WHERE phone_number = %s
          AND LOWER(call_direction) = 'inbound'
          AND called_at >= %s
        LIMIT 1
        """,
        (phone_number, since_val),
    ).fetchone()
    return row is not None


def is_mobile_call_id(value: str | None) -> bool:
    return bool(value and MOBILE_ID_RE.fullmatch(value.strip()))


def _upsert_mobile_call_result_on_conn(
    conn: Any,
    *,
    unique_id: str,
    phone_number: str,
    call_status: str,
    customer_name: str,
    called_at: datetime,
    customer_place: str | None = None,
    property_type: str | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO call_results (
            unique_id, phone_number, call_direction, call_status,
            customer_name, customer_place, property, called_at
        ) VALUES (%s, %s, 'outbound', %s, %s, %s, %s, %s)
        ON CONFLICT (unique_id) DO UPDATE SET
            call_status = EXCLUDED.call_status,
            customer_name = EXCLUDED.customer_name,
            customer_place = COALESCE(EXCLUDED.customer_place, call_results.customer_place),
            property = COALESCE(EXCLUDED.property, call_results.property),
            called_at = EXCLUDED.called_at
        """,
        (
            unique_id,
            phone_number,
            call_status,
            customer_name,
            customer_place,
            property_type,
            called_at,
        ),
    )


def compute_mobile_request_fingerprint(
    *,
    name: str,
    phone_e164: str,
    triggered_at: datetime,
) -> str:
    """Deterministic SHA-256 fingerprint of canonical mobile-triggered request fields."""
    canonical_ts = triggered_at.astimezone(timezone.utc).isoformat(timespec="microseconds")
    material = f"mbt-v1|{name}|{phone_e164}|{canonical_ts}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _parse_triggered_at(value: Any) -> datetime:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str) and value.strip():
        raw = value.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(raw)
        except ValueError as exc:
            raise StorageError("triggered_at must be a valid ISO-8601 timestamp") from exc
    else:
        raise StorageError("triggered_at is required")
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise StorageError("triggered_at must include a timezone offset")
    return dt


def notify_dispatcher_event(
    pool: ConnectionPool,
    *,
    event: str,
    unique_id: str | None = None,
    channel: str = OUTBOUND_CONTACTS_NOTIFY_CHANNEL,
) -> None:
    """Publish a minimal, privacy-safe PostgreSQL NOTIFY wake-up after commit."""
    payload = json.dumps(
        {
            "event": event,
            "unique_id": unique_id or "",
        },
        separators=(",", ":"),
    )
    with db_transaction(pool) as conn:
        conn.execute("SELECT pg_notify(%s, %s)", (channel, payload))


@dataclass(frozen=True)
class CapacityReservationResult:
    acquired: bool
    state: str
    call_source: str | None = None
    call_result_unique_id: str | None = None


class InboundWaitingQueueResult:
    def __init__(
        self,
        *,
        acquired: bool,
        is_first_wait: bool,
        capacity_state: str,
    ) -> None:
        self.acquired = acquired
        self.is_first_wait = is_first_wait
        self.capacity_state = capacity_state


class InboundWaitingQueueManager:
    """Durable FIFO waiting queue for inbound calls sharing global_call_capacity."""

    def __init__(
        self,
        pool: ConnectionPool,
        *,
        stale_seconds: float = 90.0,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._pool = pool
        self._stale_delta = timedelta(seconds=stale_seconds)
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    @staticmethod
    def table_exists_on_conn(conn: Any) -> bool:
        row = conn.execute("SELECT to_regclass('inbound_waiting_queue')").fetchone()
        return bool(row and row[0] is not None)

    @staticmethod
    def has_eligible_mobile_on_conn(
        conn: Any,
        *,
        now_utc: datetime,
    ) -> bool:
        reg = conn.execute(
            "SELECT to_regclass('mobile_triggered_dispatch_outbox')"
        ).fetchone()
        if not reg or reg[0] is None:
            return False
        row = conn.execute(
            """
            SELECT 1
            FROM mobile_triggered_dispatch_outbox
            WHERE status = 'pending' AND next_retry_at <= %s
            LIMIT 1
            """,
            (now_utc,),
        ).fetchone()
        return row is not None

    @staticmethod
    def has_waiting_caller_on_conn(
        conn: Any,
        *,
        now_utc: datetime,
        stale_seconds: float = 90.0,
    ) -> bool:
        if not InboundWaitingQueueManager.table_exists_on_conn(conn):
            return False
        cutoff = now_utc - timedelta(seconds=stale_seconds)
        row = conn.execute(
            """
            SELECT 1
            FROM inbound_waiting_queue
            WHERE status = 'waiting' AND last_seen_at >= %s
            LIMIT 1
            """,
            (cutoff,),
        ).fetchone()
        return row is not None

    def enqueue_or_try_acquire(
        self,
        *,
        call_key: str,
        auth_id: str,
        call_uuid: str,
        caller_phone_e164: str,
    ) -> InboundWaitingQueueResult:
        if not isinstance(self._pool, ConnectionPool):
            return InboundWaitingQueueResult(
                acquired=True,
                is_first_wait=False,
                capacity_state="occupied",
            )
        now_utc = self._clock()
        if now_utc.tzinfo is None:
            now_utc = now_utc.replace(tzinfo=timezone.utc)
        else:
            now_utc = now_utc.astimezone(timezone.utc)

        with db_transaction(self._pool) as conn:
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (_CAPACITY_LOCK_KEY,),
            )
            has_queue = self.table_exists_on_conn(conn)
            is_first_wait = False
            if has_queue:
                cutoff = now_utc - self._stale_delta
                conn.execute(
                    """
                    UPDATE inbound_waiting_queue
                    SET status = 'abandoned',
                        updated_at = %s
                    WHERE status = 'waiting' AND last_seen_at < %s
                    """,
                    (now_utc, cutoff),
                )
                existing = conn.execute(
                    """
                    SELECT status, enqueued_at
                    FROM inbound_waiting_queue
                    WHERE call_key = %s
                    FOR UPDATE
                    """,
                    (call_key,),
                ).fetchone()
                if existing is None:
                    is_first_wait = True
                    conn.execute(
                        """
                        INSERT INTO inbound_waiting_queue (
                            call_key, auth_id, call_uuid, caller_phone_e164,
                            status, enqueued_at, last_seen_at, connected_at, updated_at
                        ) VALUES (%s, %s, %s, %s, 'waiting', %s, %s, NULL, %s)
                        """,
                        (
                            call_key,
                            auth_id,
                            call_uuid,
                            caller_phone_e164,
                            now_utc,
                            now_utc,
                            now_utc,
                        ),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE inbound_waiting_queue
                        SET status = CASE WHEN status = 'abandoned' THEN 'waiting' ELSE status END,
                            last_seen_at = %s,
                            updated_at = %s
                        WHERE call_key = %s
                        """,
                        (now_utc, now_utc, call_key),
                    )
                head = conn.execute(
                    """
                    SELECT call_key
                    FROM inbound_waiting_queue
                    WHERE status = 'waiting'
                    ORDER BY enqueued_at ASC, call_key ASC
                    LIMIT 1
                    """
                ).fetchone()
                if head is not None and head[0] != call_key:
                    return InboundWaitingQueueResult(
                        acquired=False,
                        is_first_wait=is_first_wait,
                        capacity_state="queued_behind_earlier_inbound",
                    )

            # Enforce global priority: Mobile-triggered queue has priority over waiting inbound.
            if self.has_eligible_mobile_on_conn(conn, now_utc=now_utc):
                return InboundWaitingQueueResult(
                    acquired=False,
                    is_first_wait=is_first_wait,
                    capacity_state="mobile_priority_pending",
                )

            cap = GlobalCallCapacityManager.try_reserve_on_conn(
                conn,
                call_source="inbound",
                call_direction="inbound",
                contact_unique_id=None,
                call_result_unique_id=call_key,
                call_uuid=call_uuid,
                lifecycle_status="in_progress",
                now_utc=now_utc,
            )
            if not cap.acquired:
                return InboundWaitingQueueResult(
                    acquired=False,
                    is_first_wait=is_first_wait,
                    capacity_state=cap.state,
                )

            if has_queue:
                conn.execute(
                    """
                    UPDATE inbound_waiting_queue
                    SET status = 'connected',
                        connected_at = %s,
                        updated_at = %s
                    WHERE call_key = %s
                    """,
                    (now_utc, now_utc, call_key),
                )
            return InboundWaitingQueueResult(
                acquired=True,
                is_first_wait=False,
                capacity_state="occupied",
            )


    def mark_abandoned(self, *, call_key: str) -> None:
        if not isinstance(self._pool, ConnectionPool):
            return
        now_utc = self._clock()
        if now_utc.tzinfo is None:
            now_utc = now_utc.replace(tzinfo=timezone.utc)
        else:
            now_utc = now_utc.astimezone(timezone.utc)
        with db_transaction(self._pool) as conn:
            if not self.table_exists_on_conn(conn):
                return
            conn.execute(
                """
                UPDATE inbound_waiting_queue
                SET status = 'abandoned',
                    updated_at = %s
                WHERE call_key = %s AND status = 'waiting'
                """,
                (now_utc, call_key),
            )


class GlobalCallCapacityManager:
    """PostgreSQL-backed global single-active-call coordinator across inbound, Track A, and mobile."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    @staticmethod
    def table_exists_on_conn(conn: Any) -> bool:
        row = conn.execute("SELECT to_regclass('global_call_capacity')").fetchone()
        return bool(row and row[0] is not None)

    def is_enabled(self) -> bool:
        with db_transaction(self._pool) as conn:
            return self.table_exists_on_conn(conn)

    def get_snapshot(self) -> dict[str, Any]:
        if not isinstance(self._pool, ConnectionPool):
            return {
                "state": "free",
                "call_source": None,
                "call_direction": None,
                "contact_unique_id": None,
                "call_result_unique_id": None,
                "call_uuid": None,
                "lifecycle_status": None,
                "reserved_at": None,
                "updated_at": None,
            }
        with db_transaction(self._pool) as conn:
            if not self.table_exists_on_conn(conn):
                return {
                    "state": "free",
                    "call_source": None,
                    "call_direction": None,
                    "contact_unique_id": None,
                    "call_result_unique_id": None,
                    "call_uuid": None,
                    "lifecycle_status": None,
                    "reserved_at": None,
                    "updated_at": None,
                }
            row = conn.execute(
                """
                SELECT state, call_source, call_direction, contact_unique_id,
                       call_result_unique_id, call_uuid, lifecycle_status,
                       reserved_at, updated_at
                FROM global_call_capacity
                WHERE slot_id = 1
                """
            ).fetchone()
            if row is None:
                return {
                    "state": "free",
                    "call_source": None,
                    "call_direction": None,
                    "contact_unique_id": None,
                    "call_result_unique_id": None,
                    "call_uuid": None,
                    "lifecycle_status": None,
                    "reserved_at": None,
                    "updated_at": None,
                }
            return {
                "state": row[0],
                "call_source": row[1],
                "call_direction": row[2],
                "contact_unique_id": row[3],
                "call_result_unique_id": row[4],
                "call_uuid": row[5],
                "lifecycle_status": row[6],
                "reserved_at": row[7].isoformat() if row[7] is not None else None,
                "updated_at": row[8].isoformat() if row[8] is not None else None,
            }

    @staticmethod
    def try_reserve_on_conn(
        conn: Any,
        *,
        call_source: str,
        call_direction: str,
        contact_unique_id: str | None,
        call_result_unique_id: str,
        call_uuid: str | None = None,
        lifecycle_status: str = "reserved",
        now_utc: datetime | None = None,
    ) -> CapacityReservationResult:
        if not GlobalCallCapacityManager.table_exists_on_conn(conn):
            return CapacityReservationResult(
                acquired=True,
                state="occupied",
                call_source=call_source,
                call_result_unique_id=call_result_unique_id,
            )
        ts = now_utc or datetime.now(timezone.utc)
        conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
            (_CAPACITY_LOCK_KEY,),
        )
        row = conn.execute(
            """
            SELECT state, call_source, call_result_unique_id
            FROM global_call_capacity
            WHERE slot_id = 1
            FOR UPDATE
            """
        ).fetchone()
        if row is None:
            conn.execute(
                """
                INSERT INTO global_call_capacity (
                    slot_id, state, call_source, call_direction,
                    contact_unique_id, call_result_unique_id, call_uuid,
                    lifecycle_status, reserved_at, updated_at
                ) VALUES (1, 'free', NULL, NULL, NULL, NULL, NULL, NULL, NULL, %s)
                """,
                (ts,),
            )
            current_state = "free"
            current_source = None
            current_cr_id = None
        else:
            current_state, current_source, current_cr_id = row[0], row[1], row[2]

        if current_state != "free":
            return CapacityReservationResult(
                acquired=False,
                state=current_state,
                call_source=current_source,
                call_result_unique_id=current_cr_id,
            )

        conn.execute(
            """
            UPDATE global_call_capacity
            SET state = 'occupied',
                call_source = %s,
                call_direction = %s,
                contact_unique_id = %s,
                call_result_unique_id = %s,
                call_uuid = %s,
                lifecycle_status = %s,
                reserved_at = %s,
                updated_at = %s
            WHERE slot_id = 1
            """,
            (
                call_source,
                call_direction,
                contact_unique_id,
                call_result_unique_id,
                call_uuid,
                lifecycle_status,
                ts,
                ts,
            ),
        )
        return CapacityReservationResult(
            acquired=True,
            state="occupied",
            call_source=call_source,
            call_result_unique_id=call_result_unique_id,
        )

    def try_reserve(
        self,
        *,
        call_source: str,
        call_direction: str,
        contact_unique_id: str | None,
        call_result_unique_id: str,
        call_uuid: str | None = None,
        lifecycle_status: str = "reserved",
        now_utc: datetime | None = None,
    ) -> CapacityReservationResult:
        if not isinstance(self._pool, ConnectionPool):
            return CapacityReservationResult(
                acquired=True,
                state="occupied",
                call_source=call_source,
                call_result_unique_id=call_result_unique_id,
            )
        with db_transaction(self._pool) as conn:
            return self.try_reserve_on_conn(
                conn,
                call_source=call_source,
                call_direction=call_direction,
                contact_unique_id=contact_unique_id,
                call_result_unique_id=call_result_unique_id,
                call_uuid=call_uuid,
                lifecycle_status=lifecycle_status,
                now_utc=now_utc,
            )

    @staticmethod
    def update_on_conn(
        conn: Any,
        *,
        call_result_unique_id: str,
        state: str | None = None,
        call_uuid: str | None = None,
        lifecycle_status: str | None = None,
        now_utc: datetime | None = None,
    ) -> None:
        if not GlobalCallCapacityManager.table_exists_on_conn(conn):
            return
        ts = now_utc or datetime.now(timezone.utc)
        conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
            (_CAPACITY_LOCK_KEY,),
        )
        conn.execute(
            """
            UPDATE global_call_capacity
            SET state = COALESCE(%s, state),
                call_uuid = COALESCE(%s, call_uuid),
                lifecycle_status = COALESCE(%s, lifecycle_status),
                updated_at = %s
            WHERE slot_id = 1 AND call_result_unique_id = %s
            """,
            (state, call_uuid, lifecycle_status, ts, call_result_unique_id),
        )

    @staticmethod
    def release_on_conn(
        conn: Any,
        *,
        call_result_unique_id: str | None = None,
        now_utc: datetime | None = None,
    ) -> bool:
        if not GlobalCallCapacityManager.table_exists_on_conn(conn):
            return True
        ts = now_utc or datetime.now(timezone.utc)
        conn.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
            (_CAPACITY_LOCK_KEY,),
        )
        if call_result_unique_id is not None:
            cur = conn.execute(
                """
                UPDATE global_call_capacity
                SET state = 'free',
                    call_source = NULL,
                    call_direction = NULL,
                    contact_unique_id = NULL,
                    call_result_unique_id = NULL,
                    call_uuid = NULL,
                    lifecycle_status = NULL,
                    reserved_at = NULL,
                    updated_at = %s
                WHERE slot_id = 1 AND call_result_unique_id = %s
                """,
                (ts, call_result_unique_id),
            )
            return cur.rowcount > 0
        cur = conn.execute(
            """
            UPDATE global_call_capacity
            SET state = 'free',
                call_source = NULL,
                call_direction = NULL,
                contact_unique_id = NULL,
                call_result_unique_id = NULL,
                call_uuid = NULL,
                lifecycle_status = NULL,
                reserved_at = NULL,
                updated_at = %s
            WHERE slot_id = 1
            """,
            (ts,),
        )
        return cur.rowcount > 0

    def release_after_commit(self, *, call_result_unique_id: str | None = None) -> bool:
        if not isinstance(self._pool, ConnectionPool):
            return True
        with db_transaction(self._pool) as conn:
            released = self.release_on_conn(
                conn, call_result_unique_id=call_result_unique_id
            )
        if released:
            try:
                notify_dispatcher_event(
                    self._pool,
                    event="global_capacity_released",
                    unique_id=call_result_unique_id,
                )
            except Exception as exc:
                _log.warning(
                    "Global capacity release notify failed (%s)", type(exc).__name__
                )
        return released


class PostgresMobileTriggeredRepository:
    """Repository for mobile_triggered_contacts, atomic MBT IDs, and transactional outbox."""

    def __init__(
        self,
        pool: ConnectionPool,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._pool = pool
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def _now_utc(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None:
            return now.replace(tzinfo=timezone.utc)
        return now.astimezone(timezone.utc)

    def create_or_get_contact_and_outbox(
        self,
        *,
        name: Any,
        mobile_number: Any,
        triggered_at: Any,
    ) -> dict[str, Any]:
        clean_name = _validate_clean_text(
            name, field_name="name", max_length=120, required=True
        )
        clean_phone = normalize_phone_e164(mobile_number)
        parsed_triggered_at = _parse_triggered_at(triggered_at)
        assert clean_name is not None

        fingerprint = compute_mobile_request_fingerprint(
            name=clean_name,
            phone_e164=clean_phone,
            triggered_at=parsed_triggered_at,
        )
        now_utc = self._now_utc()

        with db_transaction(self._pool) as conn:
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (f"mbt_fp:{fingerprint}",),
            )
            existing = conn.execute(
                """
                SELECT unique_id, name, mobile_number, triggered_at,
                       dispatch_status, call_status, failure_reason
                FROM mobile_triggered_contacts
                WHERE request_fingerprint = %s
                """,
                (fingerprint,),
            ).fetchone()
            if existing is not None:
                return {
                    "idempotent_replay": True,
                    "unique_id": existing[0],
                    "name": existing[1],
                    "mobile_number": existing[2],
                    "triggered_at": existing[3].isoformat(),
                    "contact_status": "saved",
                    "dispatch_status": existing[4],
                    "call_status": existing[5] or "pending",
                    "failure_reason": existing[6] or "",
                }

            unique_id = allocate_mobile_call_id_on_conn(
                conn,
                occurred_at=parsed_triggered_at,
            )
            job_id = str(uuid4())

            conn.execute(
                """
                INSERT INTO mobile_triggered_contacts (
                    unique_id, name, mobile_number, triggered_at, request_fingerprint,
                    dispatch_status, submission_attempts, provider_request_uuid,
                    call_uuid, call_status, last_error_code, failure_reason,
                    created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, 'queued', 0, '', '', NULL, '', '', %s, %s)
                """,
                (
                    unique_id,
                    clean_name,
                    clean_phone,
                    parsed_triggered_at,
                    fingerprint,
                    now_utc,
                    now_utc,
                ),
            )
            conn.execute(
                """
                INSERT INTO mobile_triggered_dispatch_outbox (
                    job_id, mobile_contact_unique_id, status,
                    attempt_count, max_attempts, next_retry_at,
                    last_error_code, created_at, updated_at
                ) VALUES (%s, %s, 'pending', 0, 3, %s, '', %s, %s)
                """,
                (job_id, unique_id, now_utc, now_utc, now_utc),
            )

        return {
            "idempotent_replay": False,
            "unique_id": unique_id,
            "name": clean_name,
            "mobile_number": clean_phone,
            "triggered_at": parsed_triggered_at.isoformat(),
            "contact_status": "saved",
            "dispatch_status": "queued",
            "call_status": "pending",
        }

    def notify_contact_inserted(self, *, unique_id: str) -> None:
        notify_dispatcher_event(
            self._pool,
            event="mobile_contact_inserted",
            unique_id=unique_id,
        )

    def get_contact_status(self, unique_id: str) -> dict[str, Any] | None:
        clean_id = _validate_clean_text(
            unique_id, field_name="unique_id", max_length=64, required=True
        )
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT c.unique_id, c.name, c.mobile_number, c.triggered_at,
                       c.dispatch_status, c.submission_attempts,
                       c.provider_request_uuid, c.call_uuid, c.call_status,
                       c.last_error_code, c.failure_reason, c.created_at, c.updated_at,
                       o.status, o.attempt_count, o.max_attempts,
                       cr.call_status, cr.customer_place, cr.property, cr.called_at
                FROM mobile_triggered_contacts AS c
                LEFT JOIN mobile_triggered_dispatch_outbox AS o
                    ON o.mobile_contact_unique_id = c.unique_id
                LEFT JOIN call_results AS cr
                    ON cr.unique_id = c.unique_id
                WHERE c.unique_id = %s
                """,
                (clean_id,),
            ).fetchone()
            if row is None:
                return None
            return self._row_to_status_dict(row)

    def list_contacts(
        self,
        *,
        unique_id: str | None = None,
        dispatch_status: str | None = None,
        triggered_from: datetime | None = None,
        triggered_to: datetime | None = None,
        sort_order: str = "desc",
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        if limit < 1 or limit > 100 or offset < 0:
            raise StorageError("Invalid pagination bounds")
        order_sql = "ASC" if sort_order.casefold() == "asc" else "DESC"
        clauses: list[str] = []
        params: list[Any] = []
        if unique_id:
            clauses.append("c.unique_id = %s")
            params.append(unique_id.strip())
        if dispatch_status:
            clauses.append("c.dispatch_status = %s")
            params.append(dispatch_status.strip())
        if triggered_from is not None:
            clauses.append("c.triggered_at >= %s")
            params.append(triggered_from)
        if triggered_to is not None:
            clauses.append("c.triggered_at <= %s")
            params.append(triggered_to)
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.extend((limit, offset))
        with db_transaction(self._pool) as conn:
            rows = conn.execute(
                f"""
                SELECT c.unique_id, c.name, c.mobile_number, c.triggered_at,
                       c.dispatch_status, c.submission_attempts,
                       c.provider_request_uuid, c.call_uuid, c.call_status,
                       c.last_error_code, c.failure_reason, c.created_at, c.updated_at,
                       o.status, o.attempt_count, o.max_attempts,
                       cr.call_status, cr.customer_place, cr.property, cr.called_at
                FROM mobile_triggered_contacts AS c
                LEFT JOIN mobile_triggered_dispatch_outbox AS o
                    ON o.mobile_contact_unique_id = c.unique_id
                LEFT JOIN call_results AS cr
                    ON cr.unique_id = c.unique_id
                {where_sql}
                ORDER BY c.triggered_at {order_sql}, c.unique_id {order_sql}
                LIMIT %s OFFSET %s
                """,
                tuple(params),
            ).fetchall()
            return [self._row_to_status_dict(r) for r in rows]

    def count_pending_jobs(self) -> int:
        if not isinstance(self._pool, ConnectionPool):
            return 0
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                "SELECT to_regclass('mobile_triggered_dispatch_outbox')"
            ).fetchone()
            if not row or row[0] is None:
                return 0
            count_row = conn.execute(
                """
                SELECT count(*)
                FROM mobile_triggered_dispatch_outbox
                WHERE status IN ('pending', 'reserved', 'submitting', 'submitted', 'in_progress', 'ambiguous')
                """
            ).fetchone()
            return int(count_row[0]) if count_row else 0

    @staticmethod
    def _row_to_status_dict(row: tuple[Any, ...]) -> dict[str, Any]:
        return {
            "unique_id": row[0],
            "name": row[1],
            "mobile_number": row[2],
            "triggered_at": row[3].isoformat(),
            "contact_status": "saved",
            "queue_status": row[13] or row[4],
            "dispatch_status": row[4],
            "submission_attempts": int(row[5]),
            "max_attempts": int(row[15]) if row[15] is not None else 3,
            "provider_request_uuid": row[6] or None,
            "call_uuid": row[7] or None,
            "call_status": row[16] or row[8] or "pending",
            "final_outcome": row[16],
            "customer_place": row[17],
            "property": row[18],
            "called_at": row[19].isoformat() if row[19] is not None else None,
            "last_error_code": row[9] or None,
            "failure_reason": row[10] or None,
            "created_at": row[11].isoformat(),
            "updated_at": row[12].isoformat(),
        }


@dataclass(frozen=True)
class MobileDispatchResult:
    outcome: str  # "dispatched" | "no_pending_jobs" | "capacity_occupied" | "skipped_not_ready" | "retrying" | "failed_terminal" | "ambiguous" | "database_unavailable"
    unique_id: str | None = None
    provider_request_uuid: str | None = None
    capacity_state: str | None = None


class MobileOutboundDispatcher:
    """FIFO dispatcher and lifecycle coordinator for mobile_triggered_dispatch_outbox."""

    def __init__(
        self,
        pool: ConnectionPool,
        *,
        settings: VoiceSettings,
        readiness: ReadinessManager,
        gateway: Any | None = None,
        call_results_repo: PostgresCallResultsRepository | None = None,
        clock: Callable[[], datetime] | None = None,
        retry_backoff_seconds: float = 15.0,
    ) -> None:
        self._pool = pool
        self._settings = settings
        self._readiness = readiness
        self._gateway = gateway
        self._call_results = call_results_repo or PostgresCallResultsRepository(pool)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._retry_backoff = timedelta(seconds=retry_backoff_seconds)

    def _now_utc(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None:
            return now.replace(tzinfo=timezone.utc)
        return now.astimezone(timezone.utc)

    def discover_pending_candidates(self, *, limit: int = 100) -> list[dict[str, Any]]:
        if not isinstance(self._pool, ConnectionPool):
            return []
        now_utc = self._now_utc()
        with db_transaction(self._pool) as conn:
            reg = conn.execute(
                "SELECT to_regclass('mobile_triggered_dispatch_outbox')"
            ).fetchone()
            if not reg or reg[0] is None:
                return []
            rows = conn.execute(
                """
                SELECT c.unique_id, c.name, c.mobile_number, c.triggered_at,
                       o.attempt_count, o.max_attempts, o.next_retry_at
                FROM mobile_triggered_dispatch_outbox AS o
                JOIN mobile_triggered_contacts AS c
                    ON c.unique_id = o.mobile_contact_unique_id
                WHERE o.status = 'pending' AND o.next_retry_at <= %s
                ORDER BY c.triggered_at ASC, c.unique_id ASC
                LIMIT %s
                """,
                (now_utc, limit),
            ).fetchall()
            return [
                {
                    "unique_id": r[0],
                    "name": r[1],
                    "mobile_number": r[2],
                    "triggered_at": r[3],
                    "attempt_count": int(r[4]),
                    "max_attempts": int(r[5]),
                    "next_retry_at": r[6],
                }
                for r in rows
            ]

    def run_once(
        self,
        *,
        caller_id: str,
        answer_url: str,
    ) -> MobileDispatchResult:
        if (
            self._readiness.status(ReadinessComponent.OUTBOUND_CALLING)
            is not ReadinessStatus.READY
        ):
            return MobileDispatchResult(outcome="skipped_not_ready")
        if self._gateway is None:
            return MobileDispatchResult(outcome="skipped_not_ready")
        if not isinstance(self._pool, ConnectionPool):
            return MobileDispatchResult(outcome="no_pending_jobs")

        clean_caller_id = normalize_phone_e164(caller_id)
        now_utc = self._now_utc()
        reserved_job: dict[str, Any] | None = None

        try:
            with db_transaction(self._pool) as conn:
                reg = conn.execute(
                    "SELECT to_regclass('mobile_triggered_dispatch_outbox')"
                ).fetchone()
                if not reg or reg[0] is None:
                    return MobileDispatchResult(outcome="no_pending_jobs")

                conn.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    (_DISPATCH_LOCK_KEY,),
                )
                if GlobalCallCapacityManager.table_exists_on_conn(conn):
                    cap_row = conn.execute(
                        "SELECT state FROM global_call_capacity WHERE slot_id = 1"
                    ).fetchone()
                    if cap_row is not None and cap_row[0] != "free":
                        return MobileDispatchResult(
                            outcome="capacity_occupied",
                            capacity_state=cap_row[0],
                        )
                row = conn.execute(
                    """
                    SELECT o.job_id, c.unique_id, c.name, c.mobile_number, c.triggered_at,
                           o.attempt_count, o.max_attempts
                    FROM mobile_triggered_dispatch_outbox AS o
                    JOIN mobile_triggered_contacts AS c
                        ON c.unique_id = o.mobile_contact_unique_id
                    WHERE o.status = 'pending' AND o.next_retry_at <= %s
                    ORDER BY c.triggered_at ASC, c.unique_id ASC
                    LIMIT 1
                    FOR UPDATE OF o SKIP LOCKED
                    """,
                    (now_utc,),
                ).fetchone()
                if row is None:
                    return MobileDispatchResult(outcome="no_pending_jobs")

                job_id, unique_id, name, mobile_number, triggered_at, attempts, max_attempts = row
                if int(attempts) > 0 and _has_inbound_call_since_on_conn(
                    conn,
                    phone_number=mobile_number,
                    since_utc=triggered_at,
                ):
                    conn.execute(
                        """
                        UPDATE mobile_triggered_dispatch_outbox
                        SET status = 'failed',
                            last_error_code = 'inbound_call_occurred',
                            updated_at = %s
                        WHERE job_id = %s
                        """,
                        (now_utc, job_id),
                    )
                    conn.execute(
                        """
                        UPDATE mobile_triggered_contacts
                        SET dispatch_status = 'failed',
                            failure_reason = 'inbound_call_occurred',
                            updated_at = %s
                        WHERE unique_id = %s
                        """,
                        (now_utc, unique_id),
                    )
                    return MobileDispatchResult(
                        outcome="failed_terminal",
                        unique_id=unique_id,
                    )
                cap = GlobalCallCapacityManager.try_reserve_on_conn(
                    conn,
                    call_source="mobile",
                    call_direction="outbound",
                    contact_unique_id=unique_id,
                    call_result_unique_id=unique_id,
                    lifecycle_status="reserved",
                    now_utc=now_utc,
                )
                if not cap.acquired:
                    return MobileDispatchResult(
                        outcome="capacity_occupied",
                        capacity_state=cap.state,
                    )

                new_attempts = int(attempts) + 1
                conn.execute(
                    """
                    UPDATE mobile_triggered_dispatch_outbox
                    SET status = 'submitting',
                        attempt_count = %s,
                        updated_at = %s
                    WHERE job_id = %s
                    """,
                    (new_attempts, now_utc, job_id),
                )
                conn.execute(
                    """
                    UPDATE mobile_triggered_contacts
                    SET dispatch_status = 'submitting',
                        submission_attempts = %s,
                        updated_at = %s
                    WHERE unique_id = %s
                    """,
                    (new_attempts, now_utc, unique_id),
                )
                GlobalCallCapacityManager.update_on_conn(
                    conn,
                    call_result_unique_id=unique_id,
                    lifecycle_status="submitting",
                    now_utc=now_utc,
                )
                reserved_job = {
                    "job_id": job_id,
                    "unique_id": unique_id,
                    "name": name,
                    "mobile_number": mobile_number,
                    "triggered_at": triggered_at,
                    "attempt_count": new_attempts,
                    "max_attempts": int(max_attempts),
                }
        except DatabaseError:
            return MobileDispatchResult(outcome="database_unavailable")

        assert reserved_job is not None
        unique_id = reserved_job["unique_id"]
        parsed_answer = urlsplit(answer_url)
        hangup_url = (
            f"https://{parsed_answer.netloc}/vobiz/outbound/hangup"
            if parsed_answer.netloc
            else None
        )
        try:
            receipt = self._gateway.submit_call(
                CallSubmissionRequest(
                    local_attempt_id=unique_id,
                    to_number=reserved_job["mobile_number"],
                    from_number=clean_caller_id,
                    answer_url=answer_url,
                    hangup_url=hangup_url,
                )
            )
        except VobizApiFailure as exc:
            error_code = f"vobiz_http_{exc.status_code}"
            attempt_count = reserved_job["attempt_count"]
            max_attempts = reserved_job["max_attempts"]
            retryable = attempt_count < max_attempts
            with db_transaction(self._pool) as conn:
                if retryable:
                    next_retry = now_utc + (self._retry_backoff * attempt_count)
                    conn.execute(
                        """
                        UPDATE mobile_triggered_dispatch_outbox
                        SET status = 'pending',
                            last_error_code = %s,
                            next_retry_at = %s,
                            updated_at = %s
                        WHERE job_id = %s
                        """,
                        (error_code, next_retry, now_utc, reserved_job["job_id"]),
                    )
                    conn.execute(
                        """
                        UPDATE mobile_triggered_contacts
                        SET dispatch_status = 'queued',
                            last_error_code = %s,
                            failure_reason = %s,
                            updated_at = %s
                        WHERE unique_id = %s
                        """,
                        (error_code, error_code, now_utc, unique_id),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE mobile_triggered_dispatch_outbox
                        SET status = 'failed',
                            last_error_code = %s,
                            updated_at = %s
                        WHERE job_id = %s
                        """,
                        (error_code, now_utc, reserved_job["job_id"]),
                    )
                    conn.execute(
                        """
                        UPDATE mobile_triggered_contacts
                        SET dispatch_status = 'failed',
                            call_status = 'failed',
                            last_error_code = %s,
                            failure_reason = %s,
                            updated_at = %s
                        WHERE unique_id = %s
                        """,
                        (error_code, error_code, now_utc, unique_id),
                    )
                    _upsert_mobile_call_result_on_conn(
                        conn,
                        unique_id=unique_id,
                        phone_number=reserved_job["mobile_number"],
                        call_status=CallStatus.FAILED.value,
                        customer_name=reserved_job["name"],
                        called_at=now_utc,
                    )
                GlobalCallCapacityManager.release_on_conn(
                    conn, call_result_unique_id=unique_id, now_utc=now_utc
                )
            self._safe_notify("global_capacity_released", unique_id)
            return MobileDispatchResult(
                outcome="retrying" if retryable else "failed_terminal",
                unique_id=unique_id,
            )
        except (VobizGatewayError, TimeoutError, Exception) as exc:
            err_name = type(exc).__name__[:64]
            with db_transaction(self._pool) as conn:
                conn.execute(
                    """
                    UPDATE mobile_triggered_dispatch_outbox
                    SET status = 'ambiguous',
                        last_error_code = %s,
                        updated_at = %s
                    WHERE job_id = %s
                    """,
                    (err_name, now_utc, reserved_job["job_id"]),
                )
                conn.execute(
                    """
                    UPDATE mobile_triggered_contacts
                    SET dispatch_status = 'ambiguous',
                        last_error_code = %s,
                        failure_reason = %s,
                        updated_at = %s
                    WHERE unique_id = %s
                    """,
                    (err_name, err_name, now_utc, unique_id),
                )
                GlobalCallCapacityManager.update_on_conn(
                    conn,
                    call_result_unique_id=unique_id,
                    state="ambiguous_hold",
                    lifecycle_status="ambiguous",
                    now_utc=now_utc,
                )
            return MobileDispatchResult(outcome="ambiguous", unique_id=unique_id)

        with db_transaction(self._pool) as conn:
            conn.execute(
                """
                UPDATE mobile_triggered_dispatch_outbox
                SET status = 'submitted',
                    updated_at = %s
                WHERE job_id = %s
                """,
                (now_utc, reserved_job["job_id"]),
            )
            conn.execute(
                """
                UPDATE mobile_triggered_contacts
                SET dispatch_status = 'submitted',
                    provider_request_uuid = %s,
                    updated_at = %s
                WHERE unique_id = %s
                """,
                (receipt.provider_request_uuid, now_utc, unique_id),
            )
            GlobalCallCapacityManager.update_on_conn(
                conn,
                call_result_unique_id=unique_id,
                lifecycle_status="submitted",
                now_utc=now_utc,
            )

        return MobileDispatchResult(
            outcome="dispatched",
            unique_id=unique_id,
            provider_request_uuid=receipt.provider_request_uuid,
        )

    def dispatch_abandoned_inbound_once(
        self,
        *,
        caller_id: str,
        answer_url: str,
    ) -> MobileDispatchResult:
        """Call back the oldest abandoned waiting inbound caller before mobile/Track A work."""
        if (
            self._readiness.status(ReadinessComponent.OUTBOUND_CALLING)
            is not ReadinessStatus.READY
        ):
            return MobileDispatchResult(outcome="skipped_not_ready")
        if self._gateway is None:
            return MobileDispatchResult(outcome="skipped_not_ready")
        if not isinstance(self._pool, ConnectionPool):
            return MobileDispatchResult(outcome="no_pending_jobs")

        clean_caller_id = normalize_phone_e164(caller_id)
        now_utc = self._now_utc()
        stale_delta = timedelta(
            seconds=float(getattr(self._settings, "inbound_wait_stale_seconds", 90.0))
        )
        reserved_cb: dict[str, Any] | None = None

        try:
            with db_transaction(self._pool) as conn:
                if not InboundWaitingQueueManager.table_exists_on_conn(conn):
                    return MobileDispatchResult(outcome="no_pending_jobs")

                conn.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    (_CAPACITY_LOCK_KEY,),
                )
                cutoff = now_utc - stale_delta
                conn.execute(
                    """
                    UPDATE inbound_waiting_queue
                    SET status = 'abandoned',
                        updated_at = %s
                    WHERE status = 'waiting' AND last_seen_at < %s
                    """,
                    (now_utc, cutoff),
                )
                if GlobalCallCapacityManager.table_exists_on_conn(conn):
                    cap_row = conn.execute(
                        "SELECT state FROM global_call_capacity WHERE slot_id = 1"
                    ).fetchone()
                    if cap_row is not None and cap_row[0] != "free":
                        return MobileDispatchResult(
                            outcome="capacity_occupied",
                            capacity_state=cap_row[0],
                        )

                row = conn.execute(
                    """
                    SELECT call_key, auth_id, caller_phone_e164, enqueued_at
                    FROM inbound_waiting_queue
                    WHERE status = 'abandoned'
                    ORDER BY enqueued_at ASC, call_key ASC
                    LIMIT 1
                    FOR UPDATE SKIP LOCKED
                    """
                ).fetchone()
                if row is None:
                    return MobileDispatchResult(outcome="no_pending_jobs")

                call_key, auth_id, caller_phone, enqueued_at = row
                if _has_inbound_call_since_on_conn(
                    conn,
                    phone_number=str(caller_phone),
                    since_utc=enqueued_at,
                ):
                    conn.execute(
                        """
                        UPDATE inbound_waiting_queue
                        SET status = 'connected',
                            connected_at = COALESCE(connected_at, %s),
                            updated_at = %s
                        WHERE call_key = %s
                        """,
                        (now_utc, now_utc, call_key),
                    )
                    return MobileDispatchResult(
                        outcome="failed_terminal",
                        unique_id=str(call_key),
                    )

                seq_row = conn.execute(
                    """
                    UPDATE inbound_sequence_state
                    SET last_seq = last_seq + 1,
                        updated_at = %s
                    WHERE sequence_name = 'inbound_call_seq'
                    RETURNING last_seq
                    """,
                    (now_utc,),
                ).fetchone()
                if seq_row is None:
                    return MobileDispatchResult(
                        outcome="database_unavailable",
                    )
                inc_id = format_inbound_call_id(int(seq_row[0]), now_utc)

                cap = GlobalCallCapacityManager.try_reserve_on_conn(
                    conn,
                    call_source="inbound",
                    call_direction="outbound",
                    contact_unique_id=str(call_key),
                    call_result_unique_id=inc_id,
                    lifecycle_status="submitting",
                    now_utc=now_utc,
                )
                if not cap.acquired:
                    return MobileDispatchResult(
                        outcome="capacity_occupied",
                        capacity_state=cap.state,
                    )

                conn.execute(
                    """
                    UPDATE inbound_waiting_queue
                    SET status = 'connected',
                        connected_at = %s,
                        updated_at = %s
                    WHERE call_key = %s
                    """,
                    (now_utc, now_utc, call_key),
                )
                reserved_cb = {
                    "call_key": str(call_key),
                    "auth_id": str(auth_id),
                    "phone_number": str(caller_phone),
                    "inc_id": inc_id,
                }
        except DatabaseError as exc:
            _log.error(
                "Abandoned inbound callback DB error (%s)",
                type(exc).__name__,
            )
            return MobileDispatchResult(outcome="database_unavailable")

        assert reserved_cb is not None
        inc_id = reserved_cb["inc_id"]
        call_key = reserved_cb["call_key"]
        phone_number = reserved_cb["phone_number"]
        parsed_answer = urlsplit(answer_url)
        hangup_url = f"https://{parsed_answer.netloc}/vobiz/outbound/hangup"

        try:
            receipt = self._gateway.submit_call(
                CallSubmissionRequest(
                    local_attempt_id=inc_id,
                    from_number=clean_caller_id,
                    to_number=phone_number,
                    answer_url=answer_url,
                    hangup_url=hangup_url,
                )
            )
        except (VobizApiFailure, VobizGatewayError) as exc:
            is_permanent = isinstance(exc, VobizApiFailure) and not exc.retryable
            with db_transaction(self._pool) as conn:
                conn.execute(
                    """
                    UPDATE inbound_waiting_queue
                    SET status = %s,
                        connected_at = CASE WHEN %s = 'abandoned' THEN NULL ELSE connected_at END,
                        updated_at = %s
                    WHERE call_key = %s
                    """,
                    (
                        "failed" if is_permanent else "abandoned",
                        "failed" if is_permanent else "abandoned",
                        now_utc,
                        call_key,
                    ),
                )
                if is_permanent:
                    conn.execute(
                        """
                        INSERT INTO call_results (
                            unique_id, phone_number, call_direction, call_status,
                            customer_name, customer_place, property, called_at
                        ) VALUES (%s, %s, 'outbound', %s, NULL, NULL, NULL, %s)
                        ON CONFLICT (unique_id) DO NOTHING
                        """,
                        (
                            inc_id,
                            phone_number,
                            CallStatus.FAILED.value,
                            now_utc,
                        ),
                    )
                GlobalCallCapacityManager.release_on_conn(
                    conn,
                    call_result_unique_id=inc_id,
                    now_utc=now_utc,
                )
            self._safe_notify("global_capacity_released", inc_id)
            return MobileDispatchResult(
                outcome="failed_terminal" if is_permanent else "retrying",
                unique_id=inc_id,
            )
        except Exception as exc:
            err_name = type(exc).__name__
            with db_transaction(self._pool) as conn:
                GlobalCallCapacityManager.update_on_conn(
                    conn,
                    call_result_unique_id=inc_id,
                    state="ambiguous_hold",
                    lifecycle_status="ambiguous",
                    now_utc=now_utc,
                )
            return MobileDispatchResult(
                outcome="ambiguous",
                unique_id=inc_id,
            )

        with db_transaction(self._pool) as conn:
            GlobalCallCapacityManager.update_on_conn(
                conn,
                call_result_unique_id=inc_id,
                call_uuid=receipt.provider_request_uuid,
                lifecycle_status="submitted",
                now_utc=now_utc,
            )

        return MobileDispatchResult(
            outcome="dispatched",
            unique_id=inc_id,
            provider_request_uuid=receipt.provider_request_uuid,
        )

    def handle_answer(
        self,
        *,
        auth_id: str,
        call_uuid: str,
        request_uuid: str,
    ) -> dict[str, Any] | None:
        clean_req = (request_uuid or "").strip()
        clean_call = (call_uuid or "").strip()
        if not clean_call or not isinstance(self._pool, ConnectionPool):
            return None
        now_utc = self._now_utc()
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT unique_id, name, mobile_number, triggered_at, dispatch_status
                FROM mobile_triggered_contacts
                WHERE (call_uuid = %s AND call_uuid <> '')
                   OR (provider_request_uuid = %s AND provider_request_uuid <> '')
                LIMIT 1
                FOR UPDATE
                """,
                (clean_call, clean_req),
            ).fetchone()
            if row is None:
                cap_cb = conn.execute(
                    """
                    SELECT g.call_result_unique_id, g.contact_unique_id, q.caller_phone_e164
                    FROM global_call_capacity g
                    JOIN inbound_waiting_queue q ON q.call_key = g.contact_unique_id
                    WHERE g.slot_id = 1
                      AND g.state IN ('occupied', 'ambiguous_hold')
                      AND g.call_source = 'inbound'
                      AND g.call_direction = 'outbound'
                      AND (
                          (g.call_uuid = %s AND %s <> '')
                          OR (g.call_uuid = %s AND %s <> '')
                      )
                    LIMIT 1
                    FOR UPDATE OF g
                    """,
                    (clean_req, clean_req, clean_call, clean_call),
                ).fetchone()
                if cap_cb is None:
                    return None
                inc_id, cb_call_key, cb_phone = cap_cb
                call_key = hashlib.sha256(
                    f"vobiz:outbound:{auth_id}:{clean_call}".encode("utf-8")
                ).hexdigest()
                conn.execute(
                    """
                    INSERT INTO active_calls (
                        call_key, call_result_unique_id, call_direction, auth_id,
                        call_uuid, phone_number, lifecycle_state, called_at, updated_at
                    ) VALUES (%s, %s, 'outbound', %s, %s, %s, 'in_progress', %s, %s)
                    ON CONFLICT (call_result_unique_id) DO NOTHING
                    """,
                    (
                        call_key,
                        inc_id,
                        auth_id,
                        clean_call,
                        cb_phone,
                        now_utc,
                        now_utc,
                    ),
                )
                GlobalCallCapacityManager.update_on_conn(
                    conn,
                    call_result_unique_id=str(inc_id),
                    state="occupied",
                    call_uuid=clean_call,
                    lifecycle_status="in_progress",
                    now_utc=now_utc,
                )
                return {
                    "unique_id": str(inc_id),
                    "name": None,
                    "mobile_number": str(cb_phone),
                    "triggered_at": now_utc,
                }
            unique_id, name, mobile_number, triggered_at, dispatch_status = row
            if dispatch_status in {"completed", "failed"}:
                return None
            conn.execute(
                """
                UPDATE mobile_triggered_contacts
                SET dispatch_status = 'in_progress',
                    call_uuid = %s,
                    updated_at = %s
                WHERE unique_id = %s
                """,
                (clean_call, now_utc, unique_id),
            )
            conn.execute(
                """
                UPDATE mobile_triggered_dispatch_outbox
                SET status = 'in_progress',
                    updated_at = %s
                WHERE mobile_contact_unique_id = %s
                """,
                (now_utc, unique_id),
            )
            GlobalCallCapacityManager.update_on_conn(
                conn,
                call_result_unique_id=unique_id,
                state="occupied",
                call_uuid=clean_call,
                lifecycle_status="in_progress",
                now_utc=now_utc,
            )
            return {
                "unique_id": unique_id,
                "name": name,
                "mobile_number": mobile_number,
                "triggered_at": triggered_at,
                "auth_id": auth_id,
                "call_uuid": clean_call,
            }

    def finalize_terminal(
        self,
        *,
        auth_id: str,
        call_uuid: str,
        request_uuid: str,
        terminal_status: str,
        finished_at: datetime | None = None,
        reason: str = "",
        customer_place: str | None = None,
        property_type: str | None = None,
    ) -> dict[str, Any] | None:
        del auth_id
        if terminal_status not in _CALL_RESULT_STATUSES:
            raise StorageError("Invalid terminal_status")
        if not isinstance(self._pool, ConnectionPool):
            return None
        clean_req = (request_uuid or "").strip()
        clean_call = (call_uuid or "").strip()
        now_utc = finished_at or self._now_utc()

        # Step 1: Lock capacity into persistence_pending BEFORE attempting call_results write.
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT unique_id, name, mobile_number, triggered_at, dispatch_status
                FROM mobile_triggered_contacts
                WHERE (call_uuid = %s AND call_uuid <> '')
                   OR (provider_request_uuid = %s AND provider_request_uuid <> '')
                LIMIT 1
                FOR UPDATE
                """,
                (clean_call, clean_req),
            ).fetchone()
            if row is None:
                cap_cb = conn.execute(
                    """
                    SELECT g.call_result_unique_id, g.contact_unique_id, q.caller_phone_e164
                    FROM global_call_capacity g
                    JOIN inbound_waiting_queue q ON q.call_key = g.contact_unique_id
                    WHERE g.slot_id = 1
                      AND g.call_source = 'inbound'
                      AND g.call_direction = 'outbound'
                      AND (
                          (g.call_uuid = %s AND %s <> '')
                          OR (g.call_uuid = %s AND %s <> '')
                      )
                    LIMIT 1
                    FOR UPDATE OF g
                    """,
                    (clean_call, clean_call, clean_req, clean_req),
                ).fetchone()
                if cap_cb is None:
                    return None
                inc_id, cb_call_key, cb_phone = cap_cb
                GlobalCallCapacityManager.update_on_conn(
                    conn,
                    call_result_unique_id=str(inc_id),
                    state="persistence_pending",
                    call_uuid=clean_call or None,
                    lifecycle_status=terminal_status,
                    now_utc=now_utc,
                )
                active_row = conn.execute(
                    """
                    SELECT a.call_key, d.customer_name, d.customer_place, d.property, a.called_at
                    FROM active_calls a
                    LEFT JOIN active_call_customer_details d ON d.call_key = a.call_key
                    WHERE a.call_result_unique_id = %s
                    FOR UPDATE OF a
                    """,
                    (inc_id,),
                ).fetchone()
                cb_name = str(active_row[1]) if active_row and active_row[1] is not None else None
                cb_place = str(active_row[2]) if active_row and active_row[2] is not None else None
                cb_prop = str(active_row[3]) if active_row and active_row[3] is not None else None
                cb_called_at = active_row[4] if active_row and active_row[4] is not None else now_utc
                if active_row is not None:
                    conn.execute(
                        """
                        UPDATE active_calls
                        SET lifecycle_state = 'finalized',
                            finished_at = COALESCE(finished_at, %s),
                            updated_at = %s
                        WHERE call_key = %s
                        """,
                        (now_utc, now_utc, active_row[0]),
                    )
                conn.execute(
                    """
                    INSERT INTO call_results (
                        unique_id, phone_number, call_direction, call_status,
                        customer_name, customer_place, property, called_at
                    ) VALUES (%s, %s, 'outbound', %s, %s, %s, %s, %s)
                    ON CONFLICT (unique_id) DO UPDATE
                    SET call_status = EXCLUDED.call_status,
                        customer_name = COALESCE(EXCLUDED.customer_name, call_results.customer_name),
                        customer_place = COALESCE(EXCLUDED.customer_place, call_results.customer_place),
                        property = COALESCE(EXCLUDED.property, call_results.property)
                    """,
                    (
                        inc_id,
                        cb_phone,
                        terminal_status,
                        cb_name,
                        cb_place,
                        cb_prop,
                        cb_called_at,
                    ),
                )
                GlobalCallCapacityManager.release_on_conn(
                    conn,
                    call_result_unique_id=str(inc_id),
                    now_utc=now_utc,
                )
                self._safe_notify("global_capacity_released", str(inc_id))
                return {
                    "accepted": True,
                    "duplicate": False,
                    "unique_id": str(inc_id),
                    "call_status": terminal_status,
                }
            unique_id, name, mobile_number, triggered_at, dispatch_status = row
            if dispatch_status in {"completed", "failed", "queued"}:
                return {
                    "accepted": True,
                    "duplicate": True,
                    "unique_id": unique_id,
                }
            GlobalCallCapacityManager.update_on_conn(
                conn,
                call_result_unique_id=unique_id,
                state="persistence_pending",
                call_uuid=clean_call or None,
                lifecycle_status=terminal_status,
                now_utc=now_utc,
            )

        # Step 2: Persist call_results atomically with outbox completion/retry & capacity release.
        # If persistence raises, capacity remains in 'persistence_pending' and is NOT released!
        with db_transaction(self._pool) as conn:
            outbox_row = conn.execute(
                """
                SELECT attempt_count, max_attempts
                FROM mobile_triggered_dispatch_outbox
                WHERE mobile_contact_unique_id = %s
                FOR UPDATE
                """,
                (unique_id,),
            ).fetchone()
            attempt_count = int(outbox_row[0]) if outbox_row is not None else 1
            max_attempts = int(outbox_row[1]) if outbox_row is not None else 3

            existing_cr = conn.execute(
                """
                SELECT customer_place, property, called_at
                FROM call_results
                WHERE unique_id = %s
                """,
                (unique_id,),
            ).fetchone()
            resolved_place = customer_place or (existing_cr[0] if existing_cr else None)
            resolved_prop = property_type or (existing_cr[1] if existing_cr else None)
            prev_called_at = (existing_cr[2] if existing_cr else None) or triggered_at
            resolved_called_at = now_utc

            retry_wait = _MOBILE_RETRY_WAIT_BY_STATUS.get(terminal_status)
            should_retry = False
            effective_reason = reason
            if retry_wait is not None and attempt_count < max_attempts:
                if _has_inbound_call_since_on_conn(
                    conn,
                    phone_number=mobile_number,
                    since_utc=prev_called_at,
                ):
                    effective_reason = "inbound_call_occurred"
                else:
                    should_retry = True

            if should_retry:
                assert retry_wait is not None
                contact_dispatch_status = "queued"
                outbox_status = "pending"
                next_retry_at = now_utc + retry_wait
            elif terminal_status == CallStatus.COMPLETED.value:
                contact_dispatch_status = "completed"
                outbox_status = "completed"
                next_retry_at = None
            else:
                contact_dispatch_status = "failed"
                outbox_status = "failed"
                next_retry_at = None

            if existing_cr is None:
                _upsert_mobile_call_result_on_conn(
                    conn,
                    unique_id=unique_id,
                    phone_number=mobile_number,
                    call_status=terminal_status,
                    customer_name=name,
                    customer_place=resolved_place,
                    property_type=resolved_prop,
                    called_at=resolved_called_at,
                )
            else:
                conn.execute(
                    """
                    UPDATE call_results
                    SET call_status = %s,
                        customer_name = %s,
                        customer_place = COALESCE(%s, customer_place),
                        property = COALESCE(%s, property),
                        called_at = %s
                    WHERE unique_id = %s
                    """,
                    (
                        terminal_status,
                        name,
                        resolved_place,
                        resolved_prop,
                        resolved_called_at,
                        unique_id,
                    ),
                )

            conn.execute(
                """
                UPDATE mobile_triggered_contacts
                SET dispatch_status = %s,
                    call_uuid = COALESCE(NULLIF(%s, ''), call_uuid),
                    call_status = %s,
                    failure_reason = CASE WHEN %s IN ('failed', 'queued') THEN %s ELSE failure_reason END,
                    updated_at = %s
                WHERE unique_id = %s
                """,
                (
                    contact_dispatch_status,
                    clean_call,
                    terminal_status,
                    contact_dispatch_status,
                    effective_reason[:256],
                    now_utc,
                    unique_id,
                ),
            )
            conn.execute(
                """
                UPDATE mobile_triggered_dispatch_outbox
                SET status = %s,
                    next_retry_at = COALESCE(%s, next_retry_at),
                    updated_at = %s
                WHERE mobile_contact_unique_id = %s
                """,
                (outbox_status, next_retry_at, now_utc, unique_id),
            )
            GlobalCallCapacityManager.release_on_conn(
                conn,
                call_result_unique_id=unique_id,
                now_utc=now_utc,
            )

        self._safe_notify("global_capacity_released", unique_id)
        return {
            "accepted": True,
            "duplicate": False,
            "unique_id": unique_id,
            "call_status": terminal_status,
        }

    def update_mobile_customer_details(
        self,
        *,
        unique_id: str,
        customer_place: str | None = None,
        property_type: str | None = None,
    ) -> dict[str, Any]:
        """Persist Gemini-collected place/property for MBT call without altering authoritative name."""
        clean_id = _validate_clean_text(
            unique_id, field_name="unique_id", max_length=64, required=True
        )
        clean_place = _validate_clean_text(
            customer_place, field_name="customer_place", max_length=160, required=False
        )
        clean_prop = _validate_clean_text(
            property_type, field_name="property", max_length=16, required=False
        )
        if clean_prop is not None:
            clean_prop = clean_prop.casefold()
            if clean_prop not in {"rental", "own"}:
                raise StorageError("Invalid property")
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT name, mobile_number, triggered_at, call_status
                FROM mobile_triggered_contacts
                WHERE unique_id = %s
                """,
                (clean_id,),
            ).fetchone()
            if row is None:
                raise StorageError("Unknown mobile-triggered contact")
            auth_name, phone, triggered_at, current_call_status = row
            existing = conn.execute(
                "SELECT customer_place, property FROM call_results WHERE unique_id = %s",
                (clean_id,),
            ).fetchone()
            if existing is None:
                _upsert_mobile_call_result_on_conn(
                    conn,
                    unique_id=clean_id,
                    phone_number=phone,
                    call_status=current_call_status or CallStatus.COMPLETED.value,
                    customer_name=auth_name,
                    customer_place=clean_place,
                    property_type=clean_prop,
                    called_at=triggered_at,
                )
            else:
                conn.execute(
                    """
                    UPDATE call_results
                    SET customer_name = %s,
                        customer_place = COALESCE(%s, customer_place),
                        property = COALESCE(%s, property)
                    WHERE unique_id = %s
                    """,
                    (auth_name, clean_place, clean_prop, clean_id),
                )
            return {
                "unique_id": clean_id,
                "customer_name": auth_name,
                "customer_place": clean_place or (existing[0] if existing else None),
                "property": clean_prop or (existing[1] if existing else None),
            }

    def _safe_notify(self, event: str, unique_id: str | None) -> None:
        try:
            notify_dispatcher_event(self._pool, event=event, unique_id=unique_id)
        except Exception as exc:
            _log.warning("Mobile dispatcher notify failed (%s)", type(exc).__name__)
