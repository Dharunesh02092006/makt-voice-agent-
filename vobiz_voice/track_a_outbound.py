"""Track A outbound eligibility evaluation and atomic attempt reservation.

Operates strictly against Track A tables (`outbound_contacts`, `call_results`,
`outbound_dispatch_state`, `outbound_sequence_state`).
Does NOT query Track B tables (`contacts`, `campaigns`, `outbound_jobs`,
`call_attempts`) and does NOT place calls to Vobiz.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
import hashlib
import logging
from typing import Any, Protocol
from urllib.parse import urlsplit

from psycopg_pool import ConnectionPool

from .config import VoiceSettings
from .db import DatabaseError, db_transaction
from .diagnostics import PrivacySafeDiagnostics
from .interfaces import Diagnostics, StorageError
from .mobile_triggered import (
    GlobalCallCapacityManager,
    InboundWaitingQueueManager,
    notify_dispatcher_event,
)
from .models import (
    CallResultStatus,
    ProviderCallReceipt,
    ReadinessComponent,
    ReadinessStatus,
)
from .pg_repositories import (
    _allocate_outbound_result_id_on_conn,
    _validate_clean_text,
    _validate_customer_details_changes,
    normalize_phone_e164,
)
from .readiness import ReadinessManager
from .sdk_gateway import (
    CallSubmissionRequest,
    VobizApiFailure,
    VobizGatewayConfigurationError,
    VobizResponseParsingFailure,
    VobizTransportFailure,
    _is_https_url,
)

_log = logging.getLogger("vobiz_voice.track_a_outbound")


_ACTIVE_OR_AMBIGUOUS_SUBMISSION_STATES = (
    "prepared",
    "submitting",
    "queued",
    "ambiguous",
)
_TERMINAL_CALL_STATUSES = frozenset(
    {
        CallResultStatus.COMPLETED.value,
        CallResultStatus.FAILED.value,
    }
)
_RETRY_WAIT_BY_STATUS: dict[str, timedelta] = {
    CallResultStatus.NO_ANSWER.value: timedelta(minutes=30),
    CallResultStatus.BUSY.value: timedelta(minutes=15),
    CallResultStatus.REJECTED.value: timedelta(minutes=10),
}
MAX_OUTBOUND_ATTEMPTS = 3


class TrackBCampaignApprovalBoundary(Protocol):
    """Proposed adapter boundary between Track B O3 campaign approval and Track A.

    Track B (`campaigns`, `campaign_authorization_audit`) and Track A
    (`outbound_contacts`, `call_results`, `outbound_dispatch_state`) are
    separate schema tracks. Do NOT join Track B tables from Track A code or
    copy Track B authorization rows into Track A without a separately
    reviewed integration design.
    """

    def is_execution_authorized(
        self,
        *,
        contact_unique_id: str,
        now: datetime,
    ) -> bool:
        """Verify whether an approved campaign authorization covers this contact."""


class OutboundEligibilityReason(str, Enum):
    ELIGIBLE = "eligible"
    INVALID_CONTACT = "invalid_contact"
    ACTIVE_DISPATCH_EXISTS = "active_dispatch_exists"
    ATTEMPT_LIMIT_REACHED = "attempt_limit_reached"
    TERMINAL_OUTCOME = "terminal_outcome"
    RETRY_NOT_YET_DUE = "retry_not_yet_due"
    COMPLETION_TIME_UNAVAILABLE = "completion_time_unavailable"
    UNRECONCILED_ATTEMPT = "unreconciled_attempt"
    PHONE_ALREADY_RESERVED = "phone_already_reserved"
    INBOUND_CALL_OCCURRED = "inbound_call_occurred"


@dataclass(frozen=True)
class OutboundEligibilityDecision:
    """Zero-PII structured eligibility evaluation result for one contact."""

    contact_unique_id: str
    eligible: bool
    reason: OutboundEligibilityReason
    next_attempt_number: int | None = None
    latest_call_status: str | None = None
    retry_after: datetime | None = None


@dataclass(frozen=True)
class OutboundAttemptReservation:
    """Result of an atomic Track A attempt reservation."""

    reserved: bool
    decision: OutboundEligibilityDecision
    call_result_unique_id: str | None = None
    attempt_number: int | None = None
    called_at: datetime | None = None


class PostgresOutboundDispatchRepository:
    """Track A repository for `outbound_dispatch_state` concurrency & reservations."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def list_dispatches_for_contact(
        self, contact_unique_id: str
    ) -> list[dict[str, Any]]:
        clean_id = _validate_clean_text(
            contact_unique_id, field_name="unique_id", max_length=128, required=True
        )
        with db_transaction(self._pool) as conn:
            rows = conn.execute(
                """
                SELECT call_result_unique_id, outbound_contact_unique_id,
                       attempt_number, phone_number, submission_state,
                       provider_request_uuid, ambiguity_reason,
                       called_at, finished_at, updated_at
                FROM outbound_dispatch_state
                WHERE outbound_contact_unique_id = %s
                ORDER BY attempt_number ASC
                """,
                (clean_id,),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_active_or_ambiguous_for_phone(
        self, phone_e164: str
    ) -> dict[str, Any] | None:
        clean_phone = normalize_phone_e164(phone_e164)
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT call_result_unique_id, outbound_contact_unique_id,
                       attempt_number, phone_number, submission_state,
                       provider_request_uuid, ambiguity_reason,
                       called_at, finished_at, updated_at
                FROM outbound_dispatch_state
                WHERE phone_number = %s
                  AND submission_state IN ('prepared', 'submitting', 'queued', 'ambiguous')
                LIMIT 1
                """,
                (clean_phone,),
            ).fetchone()
            return self._row_to_dict(row) if row is not None else None

    def get_dispatch(self, call_result_unique_id: str) -> dict[str, Any] | None:
        clean_id = _validate_clean_text(
            call_result_unique_id, field_name="unique_id", max_length=64, required=True
        )
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT call_result_unique_id, outbound_contact_unique_id,
                       attempt_number, phone_number, submission_state,
                       provider_request_uuid, ambiguity_reason,
                       called_at, finished_at, updated_at
                FROM outbound_dispatch_state
                WHERE call_result_unique_id = %s
                """,
                (clean_id,),
            ).fetchone()
            return self._row_to_dict(row) if row is not None else None

    def begin_submission(
        self,
        call_result_unique_id: str,
        *,
        now: datetime,
    ) -> dict[str, Any]:
        """Atomically transition a 'prepared' attempt to 'submitting' and commit."""
        clean_id = _validate_clean_text(
            call_result_unique_id, field_name="unique_id", max_length=64, required=True
        )
        if not isinstance(now, datetime) or now.tzinfo is None:
            raise StorageError("now must be a timezone-aware datetime")
        now_utc = now.astimezone(timezone.utc)

        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT call_result_unique_id, outbound_contact_unique_id,
                       attempt_number, phone_number, submission_state,
                       provider_request_uuid, ambiguity_reason,
                       called_at, finished_at, updated_at
                FROM outbound_dispatch_state
                WHERE call_result_unique_id = %s
                FOR UPDATE
                """,
                (clean_id,),
            ).fetchone()
            if row is None:
                raise KeyError("call_result_unique_id")
            current = self._row_to_dict(row)
            if current["submission_state"] != "prepared":
                raise StorageError(
                    f"Attempt cannot begin submission from state {current['submission_state']}"
                )

            contact_id = current["outbound_contact_unique_id"]
            phone = current["phone_number"]
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (f"track_a_phone:{phone}",),
            )
            contact_row = conn.execute(
                "SELECT mobile_number FROM outbound_contacts WHERE unique_id = %s FOR SHARE",
                (contact_id,),
            ).fetchone()
            if contact_row is None or normalize_phone_e164(str(contact_row[0])) != phone:
                raise StorageError("Outbound contact missing or phone changed")
            other_active = conn.execute(
                """
                SELECT 1
                FROM outbound_dispatch_state
                WHERE phone_number = %s
                  AND submission_state IN ('prepared', 'submitting', 'queued', 'ambiguous')
                  AND call_result_unique_id <> %s
                LIMIT 1
                """,
                (phone, clean_id),
            ).fetchone()
            if other_active is not None:
                raise StorageError("Another active dispatch owns this phone number")

            updated = conn.execute(
                """
                UPDATE outbound_dispatch_state
                SET submission_state = 'submitting', updated_at = %s
                WHERE call_result_unique_id = %s AND submission_state = 'prepared'
                RETURNING call_result_unique_id, outbound_contact_unique_id,
                          attempt_number, phone_number, submission_state,
                          provider_request_uuid, ambiguity_reason,
                          called_at, finished_at, updated_at
                """,
                (now_utc, clean_id),
            ).fetchone()
            if updated is None:
                raise StorageError("Concurrent submission state change detected")
            return self._row_to_dict(updated)

    def mark_queued(
        self,
        *,
        call_result_unique_id: str,
        provider_request_uuid: str,
        now: datetime,
    ) -> dict[str, Any]:
        clean_id = _validate_clean_text(
            call_result_unique_id, field_name="unique_id", max_length=64, required=True
        )
        clean_uuid = _validate_clean_text(
            provider_request_uuid,
            field_name="provider_request_uuid",
            max_length=128,
            required=True,
        )
        assert clean_uuid is not None
        now_utc = now.astimezone(timezone.utc)

        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT call_result_unique_id, outbound_contact_unique_id,
                       attempt_number, phone_number, submission_state,
                       provider_request_uuid, ambiguity_reason,
                       called_at, finished_at, updated_at
                FROM outbound_dispatch_state
                WHERE call_result_unique_id = %s
                FOR UPDATE
                """,
                (clean_id,),
            ).fetchone()
            if row is None:
                raise KeyError("call_result_unique_id")
            current = self._row_to_dict(row)
            if (
                current["submission_state"] == "queued"
                and current["provider_request_uuid"] == clean_uuid
            ):
                return current
            if current["submission_state"] != "submitting":
                raise StorageError("Attempt must be in submitting state to mark queued")

            updated = conn.execute(
                """
                UPDATE outbound_dispatch_state
                SET submission_state = 'queued',
                    provider_request_uuid = %s,
                    updated_at = %s
                WHERE call_result_unique_id = %s
                RETURNING call_result_unique_id, outbound_contact_unique_id,
                          attempt_number, phone_number, submission_state,
                          provider_request_uuid, ambiguity_reason,
                          called_at, finished_at, updated_at
                """,
                (clean_uuid, now_utc, clean_id),
            ).fetchone()
            assert updated is not None
            return self._row_to_dict(updated)

    def mark_ambiguous(
        self,
        *,
        call_result_unique_id: str,
        ambiguity_reason: str,
        provider_request_uuid: str | None = None,
        now: datetime,
    ) -> dict[str, Any]:
        clean_id = _validate_clean_text(
            call_result_unique_id, field_name="unique_id", max_length=64, required=True
        )
        clean_reason = _validate_clean_text(
            ambiguity_reason, field_name="ambiguity_reason", max_length=128, required=True
        )
        clean_uuid = _validate_clean_text(
            provider_request_uuid,
            field_name="provider_request_uuid",
            max_length=128,
            required=False,
        )
        assert clean_reason is not None
        now_utc = now.astimezone(timezone.utc)

        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT call_result_unique_id, outbound_contact_unique_id,
                       attempt_number, phone_number, submission_state,
                       provider_request_uuid, ambiguity_reason,
                       called_at, finished_at, updated_at
                FROM outbound_dispatch_state
                WHERE call_result_unique_id = %s
                FOR UPDATE
                """,
                (clean_id,),
            ).fetchone()
            if row is None:
                raise KeyError("call_result_unique_id")
            current = self._row_to_dict(row)
            if current["submission_state"] in {"reconciled", "failed"}:
                raise StorageError("Terminal dispatch state cannot become ambiguous")
            if (
                current["submission_state"] == "ambiguous"
                and current["ambiguity_reason"] == clean_reason
            ):
                return current
            if current["submission_state"] not in {"submitting", "queued", "ambiguous"}:
                raise StorageError("Invalid state transition to ambiguous")

            updated = conn.execute(
                """
                UPDATE outbound_dispatch_state
                SET submission_state = 'ambiguous',
                    ambiguity_reason = %s,
                    provider_request_uuid = COALESCE(%s, provider_request_uuid),
                    updated_at = %s
                WHERE call_result_unique_id = %s
                RETURNING call_result_unique_id, outbound_contact_unique_id,
                          attempt_number, phone_number, submission_state,
                          provider_request_uuid, ambiguity_reason,
                          called_at, finished_at, updated_at
                """,
                (clean_reason, clean_uuid, now_utc, clean_id),
            ).fetchone()
            assert updated is not None
            return self._row_to_dict(updated)

    def mark_definitive_rejection(
        self,
        *,
        call_result_unique_id: str,
        failure_reason: str,
        now: datetime,
    ) -> dict[str, Any]:
        clean_id = _validate_clean_text(
            call_result_unique_id, field_name="unique_id", max_length=64, required=True
        )
        clean_reason = _validate_clean_text(
            failure_reason, field_name="ambiguity_reason", max_length=128, required=True
        )
        assert clean_reason is not None
        now_utc = now.astimezone(timezone.utc)

        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT call_result_unique_id, outbound_contact_unique_id,
                       attempt_number, phone_number, submission_state,
                       provider_request_uuid, ambiguity_reason,
                       called_at, finished_at, updated_at
                FROM outbound_dispatch_state
                WHERE call_result_unique_id = %s
                FOR UPDATE
                """,
                (clean_id,),
            ).fetchone()
            if row is None:
                raise KeyError("call_result_unique_id")
            current = self._row_to_dict(row)
            if current["submission_state"] != "submitting":
                raise StorageError("Attempt must be in submitting state for rejection")

            updated = conn.execute(
                """
                UPDATE outbound_dispatch_state
                SET submission_state = 'failed',
                    ambiguity_reason = %s,
                    finished_at = COALESCE(finished_at, %s),
                    updated_at = %s
                WHERE call_result_unique_id = %s
                RETURNING call_result_unique_id, outbound_contact_unique_id,
                          attempt_number, phone_number, submission_state,
                          provider_request_uuid, ambiguity_reason,
                          called_at, finished_at, updated_at
                """,
                (clean_reason, now_utc, now_utc, clean_id),
            ).fetchone()
            assert updated is not None
            return self._row_to_dict(updated)

    @staticmethod
    def _row_to_dict(row: tuple[Any, ...]) -> dict[str, Any]:
        return {
            "call_result_unique_id": str(row[0]),
            "outbound_contact_unique_id": str(row[1]),
            "attempt_number": int(row[2]),
            "phone_number": str(row[3]),
            "submission_state": str(row[4]),
            "provider_request_uuid": str(row[5]),
            "ambiguity_reason": str(row[6]),
            "called_at": row[7],
            "finished_at": row[8],
            "updated_at": row[9],
        }


class TrackAOutboundEligibilityService:
    """Deterministic Track A eligibility evaluation and atomic attempt reservation."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    @staticmethod
    def _utc_now(now: datetime | None) -> datetime:
        if now is None:
            return datetime.now(timezone.utc)
        if not isinstance(now, datetime) or now.tzinfo is None:
            raise StorageError("now must be a timezone-aware datetime")
        return now.astimezone(timezone.utc)

    def _evaluate_on_conn(
        self,
        conn: Any,
        *,
        contact_unique_id: str,
        now_utc: datetime,
        lock_for_reservation: bool,
        round_id: str | None = None,
    ) -> tuple[OutboundEligibilityDecision, str | None]:
        try:
            clean_id = _validate_clean_text(
                contact_unique_id, field_name="unique_id", max_length=128, required=True
            )
            assert clean_id is not None
        except StorageError:
            return (
                OutboundEligibilityDecision(
                    contact_unique_id="",
                    eligible=False,
                    reason=OutboundEligibilityReason.INVALID_CONTACT,
                ),
                None,
            )

        contact_row = conn.execute(
            """
            SELECT unique_id, name, mobile_number
            FROM outbound_contacts
            WHERE unique_id = %s
            """
            + (" FOR SHARE" if lock_for_reservation else ""),
            (clean_id,),
        ).fetchone()
        if contact_row is None:
            return (
                OutboundEligibilityDecision(
                    contact_unique_id=clean_id,
                    eligible=False,
                    reason=OutboundEligibilityReason.INVALID_CONTACT,
                ),
                None,
            )

        try:
            clean_name = _validate_clean_text(
                str(contact_row[1]), field_name="name", max_length=120, required=True
            )
            assert clean_name is not None
            clean_phone = normalize_phone_e164(str(contact_row[2]))
        except StorageError:
            return (
                OutboundEligibilityDecision(
                    contact_unique_id=clean_id,
                    eligible=False,
                    reason=OutboundEligibilityReason.INVALID_CONTACT,
                ),
                None,
            )

        if lock_for_reservation:
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (f"track_a_phone:{clean_phone}",),
            )
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (f"track_a_contact:{clean_id}",),
            )

        if round_id is not None:
            dispatch_rows = conn.execute(
                """
                SELECT d.attempt_number, d.submission_state, d.called_at, d.finished_at,
                       r.call_status
                FROM outbound_dispatch_state d
                LEFT JOIN call_results r ON r.unique_id = d.call_result_unique_id
                WHERE d.outbound_contact_unique_id = %s
                  AND d.round_id = %s
                ORDER BY d.attempt_number DESC
                """,
                (clean_id, round_id),
            ).fetchall()
        else:
            dispatch_rows = conn.execute(
                """
                SELECT d.attempt_number, d.submission_state, d.called_at, d.finished_at,
                       r.call_status
                FROM outbound_dispatch_state d
                LEFT JOIN call_results r ON r.unique_id = d.call_result_unique_id
                WHERE d.outbound_contact_unique_id = %s
                ORDER BY d.attempt_number DESC
                """,
                (clean_id,),
            ).fetchall()

        for row in dispatch_rows:
            if str(row[1]) in _ACTIVE_OR_AMBIGUOUS_SUBMISSION_STATES:
                return (
                    OutboundEligibilityDecision(
                        contact_unique_id=clean_id,
                        eligible=False,
                        reason=OutboundEligibilityReason.ACTIVE_DISPATCH_EXISTS,
                    ),
                    clean_phone,
                )

        if bool(dispatch_rows) and max(int(r[0]) for r in dispatch_rows) >= MAX_OUTBOUND_ATTEMPTS:
            return (
                OutboundEligibilityDecision(
                    contact_unique_id=clean_id,
                    eligible=False,
                    reason=OutboundEligibilityReason.ATTEMPT_LIMIT_REACHED,
                    latest_call_status=str(dispatch_rows[0][4])
                    if dispatch_rows and dispatch_rows[0][4] is not None
                    else None,
                ),
                clean_phone,
            )

        if dispatch_rows:
            latest = dispatch_rows[0]
            latest_status = str(latest[4]) if latest[4] is not None else None
            if latest_status is None:
                return (
                    OutboundEligibilityDecision(
                        contact_unique_id=clean_id,
                        eligible=False,
                        reason=OutboundEligibilityReason.UNRECONCILED_ATTEMPT,
                    ),
                    clean_phone,
                )
            if latest_status in _TERMINAL_CALL_STATUSES:
                return (
                    OutboundEligibilityDecision(
                        contact_unique_id=clean_id,
                        eligible=False,
                        reason=OutboundEligibilityReason.TERMINAL_OUTCOME,
                        latest_call_status=latest_status,
                    ),
                    clean_phone,
                )
            wait_delta = _RETRY_WAIT_BY_STATUS.get(latest_status or "")
            if wait_delta is not None:
                latest_called_ts = latest[2]
                if isinstance(latest_called_ts, datetime):
                    latest_called_utc = (
                        latest_called_ts.astimezone(timezone.utc)
                        if latest_called_ts.tzinfo is not None
                        else latest_called_ts.replace(tzinfo=timezone.utc)
                    )
                    inbound_row = conn.execute(
                        """
                        SELECT 1
                        FROM call_results
                        WHERE phone_number = %s
                          AND LOWER(call_direction) = 'inbound'
                          AND called_at >= %s
                        LIMIT 1
                        """,
                        (clean_phone, latest_called_utc),
                    ).fetchone()
                else:
                    inbound_row = conn.execute(
                        """
                        SELECT 1
                        FROM call_results
                        WHERE phone_number = %s
                          AND LOWER(call_direction) = 'inbound'
                        LIMIT 1
                        """,
                        (clean_phone,),
                    ).fetchone()
                if inbound_row is not None:
                    return (
                        OutboundEligibilityDecision(
                            contact_unique_id=clean_id,
                            eligible=False,
                            reason=OutboundEligibilityReason.INBOUND_CALL_OCCURRED,
                            latest_call_status=latest_status,
                        ),
                        clean_phone,
                    )
                finished_ts = latest[3]
                if not isinstance(finished_ts, datetime):
                    return (
                        OutboundEligibilityDecision(
                            contact_unique_id=clean_id,
                            eligible=False,
                            reason=OutboundEligibilityReason.COMPLETION_TIME_UNAVAILABLE,
                            latest_call_status=latest_status,
                        ),
                        clean_phone,
                    )
                finished_utc = (
                    finished_ts.astimezone(timezone.utc)
                    if finished_ts.tzinfo is not None
                    else finished_ts.replace(tzinfo=timezone.utc)
                )
                retry_after = finished_utc + wait_delta
                if now_utc < retry_after:
                    return (
                        OutboundEligibilityDecision(
                            contact_unique_id=clean_id,
                            eligible=False,
                            reason=OutboundEligibilityReason.RETRY_NOT_YET_DUE,
                            latest_call_status=latest_status,
                            retry_after=retry_after,
                        ),
                        clean_phone,
                    )

        phone_reserved = conn.execute(
            """
            SELECT outbound_contact_unique_id
            FROM outbound_dispatch_state
            WHERE phone_number = %s
              AND submission_state IN ('prepared', 'submitting', 'queued', 'ambiguous')
              AND outbound_contact_unique_id <> %s
            LIMIT 1
            """,
            (clean_phone, clean_id),
        ).fetchone()
        if phone_reserved is not None:
            return (
                OutboundEligibilityDecision(
                    contact_unique_id=clean_id,
                    eligible=False,
                    reason=OutboundEligibilityReason.PHONE_ALREADY_RESERVED,
                ),
                clean_phone,
            )

        next_attempt = (
            max(int(r[0]) for r in dispatch_rows) + 1 if dispatch_rows else 1
        )
        if next_attempt > MAX_OUTBOUND_ATTEMPTS:
            return (
                OutboundEligibilityDecision(
                    contact_unique_id=clean_id,
                    eligible=False,
                    reason=OutboundEligibilityReason.ATTEMPT_LIMIT_REACHED,
                ),
                clean_phone,
            )

        latest_status = (
            str(dispatch_rows[0][4])
            if dispatch_rows and dispatch_rows[0][4] is not None
            else None
        )
        return (
            OutboundEligibilityDecision(
                contact_unique_id=clean_id,
                eligible=True,
                reason=OutboundEligibilityReason.ELIGIBLE,
                next_attempt_number=next_attempt,
                latest_call_status=latest_status,
            ),
            clean_phone,
        )

    def evaluate_contact(
        self,
        contact_unique_id: str,
        *,
        now: datetime | None = None,
    ) -> OutboundEligibilityDecision:
        now_utc = self._utc_now(now)
        with db_transaction(self._pool) as conn:
            decision, _ = self._evaluate_on_conn(
                conn,
                contact_unique_id=contact_unique_id,
                now_utc=now_utc,
                lock_for_reservation=False,
            )
            return decision

    def list_eligible_candidates(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        now: datetime | None = None,
    ) -> list[OutboundEligibilityDecision]:
        if limit < 1 or limit > 1000 or offset < 0:
            raise StorageError("Invalid pagination bounds")
        now_utc = self._utc_now(now)
        with db_transaction(self._pool) as conn:
            rows = conn.execute(
                """
                SELECT unique_id
                FROM outbound_contacts
                ORDER BY unique_id ASC
                LIMIT %s OFFSET %s
                """,
                (limit, offset),
            ).fetchall()
            decisions: list[OutboundEligibilityDecision] = []
            for (uid,) in rows:
                decision, _ = self._evaluate_on_conn(
                    conn,
                    contact_unique_id=str(uid),
                    now_utc=now_utc,
                    lock_for_reservation=False,
                )
                if decision.eligible:
                    decisions.append(decision)
            return decisions

    def reserve_next_attempt(
        self,
        contact_unique_id: str,
        *,
        now: datetime | None = None,
    ) -> OutboundAttemptReservation:
        now_utc = self._utc_now(now)
        with db_transaction(self._pool) as conn:
            decision, clean_phone = self._evaluate_on_conn(
                conn,
                contact_unique_id=contact_unique_id,
                now_utc=now_utc,
                lock_for_reservation=True,
            )
            if not decision.eligible or decision.next_attempt_number is None or clean_phone is None:
                return OutboundAttemptReservation(
                    reserved=False,
                    decision=decision,
                )

            reused_out_id: str | None = None
            if decision.next_attempt_number > 1:
                reconciled_row = conn.execute(
                    """
                    SELECT call_result_unique_id
                    FROM outbound_dispatch_state
                    WHERE outbound_contact_unique_id = %s
                      AND submission_state = 'reconciled'
                    ORDER BY attempt_number DESC
                    LIMIT 1
                    """,
                    (decision.contact_unique_id,),
                ).fetchone()
                if reconciled_row is not None:
                    reused_out_id = str(reconciled_row[0])

            if reused_out_id is not None:
                out_id = reused_out_id
                conn.execute(
                    """
                    UPDATE outbound_dispatch_state
                    SET attempt_number = %s,
                        phone_number = %s,
                        submission_state = 'prepared',
                        provider_request_uuid = '',
                        ambiguity_reason = '',
                        called_at = %s,
                        finished_at = NULL,
                        updated_at = %s
                    WHERE call_result_unique_id = %s
                    """,
                    (
                        decision.next_attempt_number,
                        clean_phone,
                        now_utc,
                        now_utc,
                        out_id,
                    ),
                )
            else:
                out_id = _allocate_outbound_result_id_on_conn(
                    conn, occurred_at=now_utc
                )
                if out_id == decision.contact_unique_id:
                    raise StorageError(
                        "call_result_unique_id must never reuse outbound_contacts.unique_id"
                    )
                conn.execute(
                    """
                    INSERT INTO outbound_dispatch_state (
                        call_result_unique_id, outbound_contact_unique_id,
                        attempt_number, phone_number, submission_state,
                        called_at, updated_at
                    ) VALUES (%s, %s, %s, %s, 'prepared', %s, %s)
                    """,
                    (
                        out_id,
                        decision.contact_unique_id,
                        decision.next_attempt_number,
                        clean_phone,
                        now_utc,
                        now_utc,
                    ),
                )
            return OutboundAttemptReservation(
                reserved=True,
                decision=decision,
                call_result_unique_id=out_id,
                attempt_number=decision.next_attempt_number,
                called_at=now_utc,
            )


class OutboundCallGateway(Protocol):
    """Gateway contract matching VobizGateway.submit_call()."""

    def submit_call(self, request: CallSubmissionRequest) -> ProviderCallReceipt: ...


class DispatchOutcome(str, Enum):
    QUEUED = "queued"
    REJECTED = "rejected"
    AMBIGUOUS = "ambiguous"
    BLOCKED_NOT_READY = "blocked_not_ready"
    BLOCKED_GATEWAY_UNCONFIGURED = "blocked_gateway_unconfigured"
    BLOCKED_INVALID_CALLER_ID = "blocked_invalid_caller_id"
    BLOCKED_INVALID_CONFIG = "blocked_invalid_config"
    BLOCKED_NOT_FOUND = "blocked_not_found"
    BLOCKED_AMBIGUOUS = "blocked_ambiguous"
    BLOCKED_ALREADY_SUBMITTING = "blocked_already_submitting"
    BLOCKED_ALREADY_FINALIZED_OR_QUEUED = "blocked_already_finalized_or_queued"
    BLOCKED_CONCURRENT_OR_DUPLICATE = "blocked_concurrent_or_duplicate"
    BLOCKED_DATABASE_UNAVAILABLE = "blocked_database_unavailable"


@dataclass(frozen=True)
class OutboundDispatchResult:
    """Zero-PII outcome of a C2 dispatch coordinator invocation."""

    call_result_unique_id: str
    outcome: DispatchOutcome
    submission_state: str | None = None
    provider_request_uuid: str = ""
    reason: str = ""


class TrackAOutboundDispatchCoordinator:
    """Submits a reserved C1 attempt through VobizGateway with no open DB tx."""

    def __init__(
        self,
        pool: ConnectionPool,
        *,
        settings: VoiceSettings,
        readiness: ReadinessManager,
        gateway: OutboundCallGateway | None = None,
        diagnostics: Diagnostics | None = None,
    ) -> None:
        self._pool = pool
        self._settings = settings
        self._readiness = readiness
        self._gateway = gateway
        self._diagnostics = (
            diagnostics if diagnostics is not None else PrivacySafeDiagnostics()
        )
        self._dispatch_repo = PostgresOutboundDispatchRepository(pool)

    @staticmethod
    def _utc_now(now: datetime | None) -> datetime:
        if now is None:
            return datetime.now(timezone.utc)
        if not isinstance(now, datetime) or now.tzinfo is None:
            raise StorageError("now must be a timezone-aware datetime")
        return now.astimezone(timezone.utc)

    def _emit_safe(self, event: str, *, status: str, note: str) -> None:
        self._diagnostics.emit(event, status=status, note=note)

    def dispatch_reserved_attempt(
        self,
        call_result_unique_id: str,
        *,
        caller_id: str,
        answer_url: str,
        now: datetime | None = None,
    ) -> OutboundDispatchResult:
        now_utc = self._utc_now(now)

        # 1. Outbound readiness must be explicitly READY.
        if (
            self._readiness.status(ReadinessComponent.OUTBOUND_CALLING)
            is not ReadinessStatus.READY
        ):
            self._emit_safe(
                "outbound_dispatch_blocked",
                status="unknown",
                note="outbound_not_ready",
            )
            return OutboundDispatchResult(
                call_result_unique_id=call_result_unique_id,
                outcome=DispatchOutcome.BLOCKED_NOT_READY,
                reason="outbound_not_ready",
            )

        # 2. Gateway must be explicitly configured.
        if self._gateway is None:
            self._emit_safe(
                "outbound_dispatch_blocked",
                status="unknown",
                note="gateway_unconfigured",
            )
            return OutboundDispatchResult(
                call_result_unique_id=call_result_unique_id,
                outcome=DispatchOutcome.BLOCKED_GATEWAY_UNCONFIGURED,
                reason="gateway_unconfigured",
            )

        # 3. Caller ID must be valid E.164 and explicitly authorized.
        try:
            clean_caller_id = normalize_phone_e164(caller_id)
        except StorageError:
            return OutboundDispatchResult(
                call_result_unique_id=call_result_unique_id,
                outcome=DispatchOutcome.BLOCKED_INVALID_CALLER_ID,
                reason="invalid_caller_id",
            )
        if clean_caller_id not in self._settings.authorized_caller_ids:
            return OutboundDispatchResult(
                call_result_unique_id=call_result_unique_id,
                outcome=DispatchOutcome.BLOCKED_INVALID_CALLER_ID,
                reason="caller_id_not_authorized",
            )

        # 4. Answer URL must be valid HTTPS.
        if not _is_https_url(answer_url):
            return OutboundDispatchResult(
                call_result_unique_id=call_result_unique_id,
                outcome=DispatchOutcome.BLOCKED_INVALID_CONFIG,
                reason="invalid_answer_url",
            )

        # 5. Load and validate reserved attempt state (never resubmit non-prepared).
        try:
            current = self._dispatch_repo.get_dispatch(call_result_unique_id)
        except (StorageError, DatabaseError) as exc:
            _log.error("Dispatch lookup failed (%s)", type(exc).__name__)
            return OutboundDispatchResult(
                call_result_unique_id=call_result_unique_id,
                outcome=DispatchOutcome.BLOCKED_DATABASE_UNAVAILABLE,
                reason="dispatch_lookup_failed",
            )
        if current is None:
            return OutboundDispatchResult(
                call_result_unique_id=call_result_unique_id,
                outcome=DispatchOutcome.BLOCKED_NOT_FOUND,
                reason="attempt_not_found",
            )

        state = current["submission_state"]
        if state == "ambiguous":
            return OutboundDispatchResult(
                call_result_unique_id=call_result_unique_id,
                outcome=DispatchOutcome.BLOCKED_AMBIGUOUS,
                submission_state=state,
                provider_request_uuid=current["provider_request_uuid"],
                reason="ambiguous_hold",
            )
        if state == "submitting":
            return OutboundDispatchResult(
                call_result_unique_id=call_result_unique_id,
                outcome=DispatchOutcome.BLOCKED_ALREADY_SUBMITTING,
                submission_state=state,
                reason="already_submitting",
            )
        if state != "prepared":
            return OutboundDispatchResult(
                call_result_unique_id=call_result_unique_id,
                outcome=DispatchOutcome.BLOCKED_ALREADY_FINALIZED_OR_QUEUED,
                submission_state=state,
                provider_request_uuid=current["provider_request_uuid"],
                reason=f"already_{state}",
            )

        # 6. Short Transaction 1: transition prepared -> submitting & commit.
        try:
            submitting_row = self._dispatch_repo.begin_submission(
                call_result_unique_id, now=now_utc
            )
        except KeyError:
            return OutboundDispatchResult(
                call_result_unique_id=call_result_unique_id,
                outcome=DispatchOutcome.BLOCKED_NOT_FOUND,
                reason="attempt_not_found",
            )
        except StorageError:
            return OutboundDispatchResult(
                call_result_unique_id=call_result_unique_id,
                outcome=DispatchOutcome.BLOCKED_CONCURRENT_OR_DUPLICATE,
                reason="pre_submission_gate_blocked",
            )
        except DatabaseError as exc:
            _log.error("Begin submission failed (%s)", type(exc).__name__)
            return OutboundDispatchResult(
                call_result_unique_id=call_result_unique_id,
                outcome=DispatchOutcome.BLOCKED_DATABASE_UNAVAILABLE,
                reason="begin_submission_db_error",
            )

        # 8. Outside any DB transaction: submit to VobizGateway.
        parsed_answer = urlsplit(answer_url)
        request = CallSubmissionRequest(
            local_attempt_id=call_result_unique_id,
            from_number=clean_caller_id,
            to_number=submitting_row["phone_number"],
            answer_url=answer_url,
            hangup_url=f"https://{parsed_answer.netloc}/vobiz/outbound/hangup",
        )
        try:
            receipt = self._gateway.submit_call(request)
        except VobizGatewayConfigurationError:
            return self._persist_rejection(
                call_result_unique_id,
                reason="gateway_configuration_error",
                now_utc=now_utc,
            )
        except VobizApiFailure as exc:
            if not exc.ambiguous:
                return self._persist_rejection(
                    call_result_unique_id,
                    reason=f"vobiz_http_{exc.status_code}",
                    now_utc=now_utc,
                )
            return self._persist_ambiguity(
                call_result_unique_id,
                reason=f"vobiz_http_{exc.status_code or 'unknown'}",
                now_utc=now_utc,
            )
        except (VobizResponseParsingFailure, VobizTransportFailure) as exc:
            return self._persist_ambiguity(
                call_result_unique_id,
                reason=type(exc).__name__,
                now_utc=now_utc,
            )
        except Exception as exc:
            _log.warning(
                "Unexpected outbound submission failure (%s); marking ambiguous",
                type(exc).__name__,
            )
            return self._persist_ambiguity(
                call_result_unique_id,
                reason=type(exc).__name__,
                now_utc=now_utc,
            )

        if not isinstance(receipt, ProviderCallReceipt) or not receipt.provider_request_uuid.strip():
            return self._persist_ambiguity(
                call_result_unique_id,
                reason="invalid_provider_receipt",
                now_utc=now_utc,
            )

        # 9. Short Transaction 2: persist queued + provider_request_uuid.
        try:
            queued_row = self._dispatch_repo.mark_queued(
                call_result_unique_id=call_result_unique_id,
                provider_request_uuid=receipt.provider_request_uuid,
                now=now_utc,
            )
            self._emit_safe(
                "outbound_dispatch_queued",
                status="queued",
                note="provider_accepted",
            )
            return OutboundDispatchResult(
                call_result_unique_id=call_result_unique_id,
                outcome=DispatchOutcome.QUEUED,
                submission_state=queued_row["submission_state"],
                provider_request_uuid=queued_row["provider_request_uuid"],
                reason="provider_accepted",
            )
        except (StorageError, DatabaseError) as exc:
            _log.error(
                "Failed to persist queued state after provider acceptance (%s)",
                type(exc).__name__,
            )
            self._emit_safe(
                "outbound_dispatch_queued_persistence_failed",
                status="failed",
                note=type(exc).__name__,
            )
            return OutboundDispatchResult(
                call_result_unique_id=call_result_unique_id,
                outcome=DispatchOutcome.AMBIGUOUS,
                submission_state="submitting",
                provider_request_uuid=receipt.provider_request_uuid,
                reason="queued_persistence_failed",
            )

    def _persist_rejection(
        self,
        call_result_unique_id: str,
        *,
        reason: str,
        now_utc: datetime,
    ) -> OutboundDispatchResult:
        try:
            rejected = self._dispatch_repo.mark_definitive_rejection(
                call_result_unique_id=call_result_unique_id,
                failure_reason=reason,
                now=now_utc,
            )
            self._emit_safe(
                "outbound_dispatch_rejected",
                status="failed",
                note=reason,
            )
            return OutboundDispatchResult(
                call_result_unique_id=call_result_unique_id,
                outcome=DispatchOutcome.REJECTED,
                submission_state=rejected["submission_state"],
                reason=reason,
            )
        except (StorageError, DatabaseError) as exc:
            _log.error(
                "Failed to persist definitive rejection (%s)",
                type(exc).__name__,
            )
            return OutboundDispatchResult(
                call_result_unique_id=call_result_unique_id,
                outcome=DispatchOutcome.AMBIGUOUS,
                submission_state="submitting",
                reason="rejection_persistence_failed",
            )

    def _persist_ambiguity(
        self,
        call_result_unique_id: str,
        *,
        reason: str,
        now_utc: datetime,
    ) -> OutboundDispatchResult:
        try:
            ambiguous = self._dispatch_repo.mark_ambiguous(
                call_result_unique_id=call_result_unique_id,
                ambiguity_reason=reason,
                now=now_utc,
            )
            self._emit_safe(
                "outbound_dispatch_ambiguous",
                status="failed",
                note=reason,
            )
            return OutboundDispatchResult(
                call_result_unique_id=call_result_unique_id,
                outcome=DispatchOutcome.AMBIGUOUS,
                submission_state=ambiguous["submission_state"],
                provider_request_uuid=ambiguous["provider_request_uuid"],
                reason=reason,
            )
        except (StorageError, DatabaseError) as exc:
            _log.error(
                "Failed to persist ambiguous state (%s)",
                type(exc).__name__,
            )
            self._emit_safe(
                "outbound_dispatch_ambiguous_persistence_failed",
                status="failed",
                note=type(exc).__name__,
            )
            return OutboundDispatchResult(
                call_result_unique_id=call_result_unique_id,
                outcome=DispatchOutcome.AMBIGUOUS,
                submission_state="submitting",
                reason="ambiguity_persistence_failed",
            )


POST_CALL_PACING_INTERVAL = timedelta(seconds=40)


class SchedulerTickOutcome(str, Enum):
    DISPATCHED = "dispatched"
    SKIPPED_NOT_READY = "skipped_not_ready"
    SKIPPED_INVALID_CONFIG = "skipped_invalid_config"
    PACING_ACTIVE_OR_UNFINISHED = "pacing_active_or_unfinished"
    PACING_COMPLETION_UNAVAILABLE = "pacing_completion_unavailable"
    PACING_WAIT_REQUIRED = "pacing_wait_required"
    NO_ELIGIBLE_CANDIDATES = "no_eligible_candidates"
    DATABASE_UNAVAILABLE = "database_unavailable"


@dataclass(frozen=True)
class SchedulerTickResult:
    """Zero-PII outcome of one Track A scheduler tick."""

    outcome: SchedulerTickOutcome
    contact_unique_id: str | None = None
    call_result_unique_id: str | None = None
    next_allowed_at: datetime | None = None
    dispatch_result: OutboundDispatchResult | None = None


class TrackAOutboundScheduler:
    """Durable PostgreSQL-backed Track A retry, 40s pacing, and dispatch scheduler."""

    def __init__(
        self,
        pool: ConnectionPool,
        *,
        settings: VoiceSettings,
        readiness: ReadinessManager,
        eligibility: TrackAOutboundEligibilityService,
        coordinator: TrackAOutboundDispatchCoordinator,
        clock: Callable[[], datetime] | None = None,
        diagnostics: Diagnostics | None = None,
    ) -> None:
        self._pool = pool
        self._settings = settings
        self._readiness = readiness
        self._eligibility = eligibility
        self._coordinator = coordinator
        self._clock = clock if clock is not None else (lambda: datetime.now(timezone.utc))
        self._diagnostics = (
            diagnostics if diagnostics is not None else PrivacySafeDiagnostics()
        )

    def _now_utc(self) -> datetime:
        ts = self._clock()
        if not isinstance(ts, datetime) or ts.tzinfo is None:
            raise StorageError("Scheduler clock must return a timezone-aware datetime")
        return ts.astimezone(timezone.utc)

    @staticmethod
    def _check_pacing_on_conn(
        conn: Any, *, now_utc: datetime
    ) -> tuple[SchedulerTickOutcome | None, datetime | None]:
        active_row = conn.execute(
            """
            SELECT 1
            FROM outbound_dispatch_state
            WHERE submission_state IN ('prepared', 'submitting', 'queued', 'ambiguous')
            LIMIT 1
            """
        ).fetchone()
        if active_row is not None:
            return SchedulerTickOutcome.PACING_ACTIVE_OR_UNFINISHED, None

        missing_fin_row = conn.execute(
            """
            SELECT 1
            FROM outbound_dispatch_state
            WHERE submission_state IN ('reconciled', 'failed')
              AND finished_at IS NULL
            LIMIT 1
            """
        ).fetchone()
        if missing_fin_row is not None:
            return SchedulerTickOutcome.PACING_COMPLETION_UNAVAILABLE, None

        max_fin_row = conn.execute(
            """
            SELECT MAX(finished_at)
            FROM outbound_dispatch_state
            WHERE submission_state IN ('reconciled', 'failed')
            """
        ).fetchone()
        max_fin = max_fin_row[0] if max_fin_row else None
        if max_fin is None:
            return None, None
        if not isinstance(max_fin, datetime):
            return SchedulerTickOutcome.PACING_COMPLETION_UNAVAILABLE, None

        max_fin_utc = (
            max_fin.astimezone(timezone.utc)
            if max_fin.tzinfo is not None
            else max_fin.replace(tzinfo=timezone.utc)
        )
        next_allowed = max_fin_utc + POST_CALL_PACING_INTERVAL
        if now_utc < next_allowed:
            return SchedulerTickOutcome.PACING_WAIT_REQUIRED, next_allowed
        return None, None

    def discover_eligible_candidates(
        self,
        *,
        candidate_limit: int = 100,
    ) -> list[OutboundEligibilityDecision]:
        """Read-only eligibility discovery for scheduler monitoring-only mode."""
        return self._eligibility.list_eligible_candidates(
            limit=candidate_limit,
            now=self._now_utc(),
        )

    @staticmethod
    def _fetch_candidate_uids(
        conn: Any,
        *,
        round_id: str | None,
        last_uid: str | None,
        max_uid: str | None,
        candidate_limit: int,
    ) -> list[tuple[Any, ...]]:
        if round_id is not None:
            conditions = ["rc.round_id = %s"]
            params: list[Any] = [round_id]
            if last_uid is not None:
                conditions.append("oc.unique_id > %s")
                params.append(last_uid)
            if max_uid is not None:
                conditions.append("oc.unique_id <= %s")
                params.append(max_uid)
            params.append(candidate_limit)
            where_clause = " AND ".join(conditions)
            return conn.execute(
                f"""
                SELECT oc.unique_id
                FROM outbound_round_contacts rc
                JOIN outbound_contacts oc
                  ON oc.unique_id = rc.outbound_contact_unique_id
                WHERE {where_clause}
                ORDER BY oc.unique_id ASC
                LIMIT %s
                """,
                tuple(params),
            ).fetchall()

        conditions = []
        params = []
        if last_uid is not None:
            conditions.append("unique_id > %s")
            params.append(last_uid)
        if max_uid is not None:
            conditions.append("unique_id <= %s")
            params.append(max_uid)
        params.append(candidate_limit)
        where_sql = f"WHERE {' AND '.join(conditions)} " if conditions else ""
        return conn.execute(
            f"""
            SELECT unique_id
            FROM outbound_contacts
            {where_sql}ORDER BY unique_id ASC
            LIMIT %s
            """,
            tuple(params),
        ).fetchall()

    def run_once(
        self,
        *,
        caller_id: str,
        answer_url: str,
        candidate_limit: int = 100,
        round_id: str | None = None,
    ) -> SchedulerTickResult:
        if candidate_limit < 1 or candidate_limit > 1000:
            raise StorageError("Invalid candidate_limit")
        now_utc = self._now_utc()

        if (
            self._readiness.status(ReadinessComponent.OUTBOUND_CALLING)
            is not ReadinessStatus.READY
        ):
            return SchedulerTickResult(outcome=SchedulerTickOutcome.SKIPPED_NOT_READY)

        try:
            clean_caller_id = normalize_phone_e164(caller_id)
        except StorageError:
            return SchedulerTickResult(outcome=SchedulerTickOutcome.SKIPPED_INVALID_CONFIG)
        if clean_caller_id not in self._settings.authorized_caller_ids or not _is_https_url(
            answer_url
        ):
            return SchedulerTickResult(outcome=SchedulerTickOutcome.SKIPPED_INVALID_CONFIG)

        reserved_contact_id: str | None = None
        reserved_out_id: str | None = None

        try:
            with db_transaction(self._pool) as conn:
                conn.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    ("track_a_outbound_scheduler",),
                )
                pacing_block, next_allowed = self._check_pacing_on_conn(
                    conn, now_utc=now_utc
                )
                if pacing_block is not None:
                    return SchedulerTickResult(
                        outcome=pacing_block,
                        next_allowed_at=next_allowed,
                    )

                if round_id is not None:
                    round_row = conn.execute(
                        """
                        SELECT status
                        FROM outbound_calling_rounds
                        WHERE round_id = %s
                        FOR SHARE
                        """,
                        (round_id,),
                    ).fetchone()
                    if round_row is None or str(round_row[0]) != "active":
                        return SchedulerTickResult(
                            outcome=SchedulerTickOutcome.NO_ELIGIBLE_CANDIDATES
                        )

                anchor_contact_id: str | None = None
                last_outbound_row = conn.execute(
                    """
                    SELECT phone_number
                    FROM call_results
                    WHERE LOWER(call_direction) = 'outbound'
                    ORDER BY called_at DESC NULLS LAST, unique_id DESC
                    LIMIT 1
                    """
                ).fetchone()
                if last_outbound_row is not None and last_outbound_row[0] is not None:
                    anchor_row = conn.execute(
                        """
                        SELECT unique_id
                        FROM outbound_contacts
                        WHERE mobile_number = %s
                        ORDER BY unique_id ASC
                        LIMIT 1
                        """,
                        (str(last_outbound_row[0]),),
                    ).fetchone()
                    if anchor_row is not None and anchor_row[0] is not None:
                        anchor_contact_id = str(anchor_row[0])

                scan_phases: list[tuple[str | None, str | None]] = (
                    [(anchor_contact_id, None), (None, anchor_contact_id)]
                    if anchor_contact_id is not None
                    else [(None, None)]
                )

                for last_uid, max_uid in scan_phases:
                    if reserved_out_id is not None:
                        break
                    while reserved_out_id is None:
                        candidate_rows = self._fetch_candidate_uids(
                            conn,
                            round_id=round_id,
                            last_uid=last_uid,
                            max_uid=max_uid,
                            candidate_limit=candidate_limit,
                        )

                        if not candidate_rows:
                            break

                        for (raw_uid,) in candidate_rows:
                            decision, clean_phone = self._eligibility._evaluate_on_conn(
                                conn,
                                contact_unique_id=str(raw_uid),
                                now_utc=now_utc,
                                lock_for_reservation=True,
                                round_id=round_id,
                            )
                            if not decision.eligible or decision.next_attempt_number is None or clean_phone is None:
                                continue

                            reused_out_id: str | None = None
                            if decision.next_attempt_number > 1:
                                if round_id is not None:
                                    reconciled_row = conn.execute(
                                        """
                                        SELECT call_result_unique_id
                                        FROM outbound_dispatch_state
                                        WHERE outbound_contact_unique_id = %s
                                          AND round_id = %s
                                          AND submission_state = 'reconciled'
                                        ORDER BY attempt_number DESC
                                        LIMIT 1
                                        """,
                                        (decision.contact_unique_id, round_id),
                                    ).fetchone()
                                else:
                                    reconciled_row = conn.execute(
                                        """
                                        SELECT call_result_unique_id
                                        FROM outbound_dispatch_state
                                        WHERE outbound_contact_unique_id = %s
                                          AND submission_state = 'reconciled'
                                        ORDER BY attempt_number DESC
                                        LIMIT 1
                                        """,
                                        (decision.contact_unique_id,),
                                    ).fetchone()
                                if reconciled_row is not None:
                                    reused_out_id = str(reconciled_row[0])

                            if reused_out_id is not None:
                                out_id = reused_out_id
                            else:
                                out_id = _allocate_outbound_result_id_on_conn(
                                    conn, occurred_at=now_utc
                                )
                                if out_id == decision.contact_unique_id:
                                    raise StorageError(
                                        "call_result_unique_id must never reuse outbound_contacts.unique_id"
                                    )
                            if isinstance(self._pool, ConnectionPool):
                                # Acquire global_call_capacity lock atomically before priority checks
                                # so no race can occur with mobile or waiting inbound reservations.
                                conn.execute(
                                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                                    ("global_call_capacity",),
                                )
                                if InboundWaitingQueueManager.has_eligible_mobile_on_conn(
                                    conn, now_utc=now_utc
                                ):
                                    return SchedulerTickResult(
                                        outcome=SchedulerTickOutcome.PACING_ACTIVE_OR_UNFINISHED,
                                    )
                                if InboundWaitingQueueManager.has_waiting_caller_on_conn(
                                    conn,
                                    now_utc=now_utc,
                                    stale_seconds=self._settings.inbound_wait_stale_seconds,
                                ):
                                    return SchedulerTickResult(
                                        outcome=SchedulerTickOutcome.PACING_ACTIVE_OR_UNFINISHED,
                                    )
                                cap = GlobalCallCapacityManager.try_reserve_on_conn(
                                    conn,
                                    call_source="track_a",
                                    call_direction="outbound",
                                    contact_unique_id=decision.contact_unique_id,
                                    call_result_unique_id=out_id,
                                    lifecycle_status="prepared",
                                    now_utc=now_utc,
                                )
                                if not cap.acquired:
                                    return SchedulerTickResult(
                                        outcome=SchedulerTickOutcome.PACING_ACTIVE_OR_UNFINISHED,
                                    )
                            if reused_out_id is not None:
                                conn.execute(
                                    """
                                    UPDATE outbound_dispatch_state
                                    SET attempt_number = %s,
                                        phone_number = %s,
                                        submission_state = 'prepared',
                                        provider_request_uuid = '',
                                        ambiguity_reason = '',
                                        called_at = %s,
                                        finished_at = NULL,
                                        updated_at = %s
                                    WHERE call_result_unique_id = %s
                                    """,
                                    (
                                        decision.next_attempt_number,
                                        clean_phone,
                                        now_utc,
                                        now_utc,
                                        out_id,
                                    ),
                                )
                            elif round_id is not None:
                                conn.execute(
                                    """
                                    INSERT INTO outbound_dispatch_state (
                                        call_result_unique_id, outbound_contact_unique_id,
                                        round_id, attempt_number, phone_number, submission_state,
                                        called_at, updated_at
                                    ) VALUES (%s, %s, %s, %s, %s, 'prepared', %s, %s)
                                    """,
                                    (
                                        out_id,
                                        decision.contact_unique_id,
                                        round_id,
                                        decision.next_attempt_number,
                                        clean_phone,
                                        now_utc,
                                        now_utc,
                                    ),
                                )
                            else:
                                # Ensure the default 'round-1' FK target exists when migration 003 is present.
                                if isinstance(self._pool, ConnectionPool) and conn.execute(
                                    "SELECT to_regclass('outbound_calling_rounds') IS NOT NULL"
                                ).fetchone()[0]:
                                    conn.execute(
                                        """
                                        INSERT INTO outbound_calling_rounds (
                                            round_id, authorized_by, reason, status, created_at, updated_at
                                        ) VALUES (
                                            'round-1',
                                            'system-baseline',
                                            'Default Track A outbound dispatch baseline round',
                                            'completed',
                                            %s,
                                            %s
                                        )
                                        ON CONFLICT (round_id) DO NOTHING
                                        """,
                                        (now_utc, now_utc),
                                    )
                                conn.execute(
                                    """
                                    INSERT INTO outbound_dispatch_state (
                                        call_result_unique_id, outbound_contact_unique_id,
                                        attempt_number, phone_number, submission_state,
                                        called_at, updated_at
                                    ) VALUES (%s, %s, %s, %s, 'prepared', %s, %s)
                                    """,
                                    (
                                        out_id,
                                        decision.contact_unique_id,
                                        decision.next_attempt_number,
                                        clean_phone,
                                        now_utc,
                                        now_utc,
                                    ),
                                )
                            reserved_contact_id = decision.contact_unique_id
                            reserved_out_id = out_id
                            break

                        if len(candidate_rows) < candidate_limit:
                            break
                        last_uid = str(candidate_rows[-1][0])
        except (StorageError, DatabaseError) as exc:
            _log.error("Track A scheduler tick failed (%s)", type(exc).__name__)
            self._diagnostics.emit(
                "outbound_scheduler_failed",
                status="failed",
                note=type(exc).__name__,
            )
            return SchedulerTickResult(outcome=SchedulerTickOutcome.DATABASE_UNAVAILABLE)

        if reserved_out_id is None or reserved_contact_id is None:
            return SchedulerTickResult(
                outcome=SchedulerTickOutcome.NO_ELIGIBLE_CANDIDATES
            )

        dispatch_result = self._coordinator.dispatch_reserved_attempt(
            reserved_out_id,
            caller_id=clean_caller_id,
            answer_url=answer_url,
            now=now_utc,
        )
        if dispatch_result.outcome is DispatchOutcome.REJECTED:
            GlobalCallCapacityManager(self._pool).release_after_commit(
                call_result_unique_id=reserved_out_id
            )
        elif dispatch_result.outcome is DispatchOutcome.AMBIGUOUS and isinstance(
            self._pool, ConnectionPool
        ):
            with db_transaction(self._pool) as cap_conn:
                GlobalCallCapacityManager.update_on_conn(
                    cap_conn,
                    call_result_unique_id=reserved_out_id,
                    state="ambiguous_hold",
                    lifecycle_status="ambiguous",
                    now_utc=now_utc,
                )
        elif dispatch_result.outcome is DispatchOutcome.QUEUED and isinstance(
            self._pool, ConnectionPool
        ):
            with db_transaction(self._pool) as cap_conn:
                GlobalCallCapacityManager.update_on_conn(
                    cap_conn,
                    call_result_unique_id=reserved_out_id,
                    lifecycle_status="queued",
                    now_utc=now_utc,
                )
        return SchedulerTickResult(
            outcome=SchedulerTickOutcome.DISPATCHED,
            contact_unique_id=reserved_contact_id,
            call_result_unique_id=reserved_out_id,
            dispatch_result=dispatch_result,
        )

    async def run_loop(
        self,
        stop_event: asyncio.Event,
        *,
        caller_id: str,
        answer_url: str,
        poll_interval_seconds: float = 5.0,
    ) -> None:
        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive")
        while not stop_event.is_set():
            try:
                self.run_once(caller_id=caller_id, answer_url=answer_url)
            except Exception as exc:
                _log.error(
                    "Outbound scheduler loop iteration failed (%s)",
                    type(exc).__name__,
                )
            try:
                await asyncio.wait_for(
                    stop_event.wait(), timeout=poll_interval_seconds
                )
            except asyncio.TimeoutError:
                continue


_VOBIZ_CALL_STATUS_MAP: dict[str, str] = {
    "completed": CallResultStatus.COMPLETED.value,
    "no-answer": CallResultStatus.NO_ANSWER.value,
    "no_answer": CallResultStatus.NO_ANSWER.value,
    "busy": CallResultStatus.BUSY.value,
    "failed": CallResultStatus.FAILED.value,
    "rejected": CallResultStatus.REJECTED.value,
    "cancel": CallResultStatus.REJECTED.value,
}

_VOBIZ_HANGUP_CAUSE_MAP: dict[str, str] = {
    "NORMAL_CLEARING": CallResultStatus.COMPLETED.value,
    "NO_ANSWER": CallResultStatus.NO_ANSWER.value,
    "USER_BUSY": CallResultStatus.BUSY.value,
    "CALL_REJECTED": CallResultStatus.REJECTED.value,
    "USER_REJECTED": CallResultStatus.REJECTED.value,
    "REJECTED": CallResultStatus.REJECTED.value,
    "ORIGINATOR_CANCEL": CallResultStatus.REJECTED.value,
}

_USER_BUSY_REJECT_THRESHOLD_SECONDS = 15.0
_NO_USER_RESPONSE_RING_TIMEOUT_SECONDS = 40.0


def map_vobiz_outbound_outcome(
    *,
    event: str,
    call_status: str = "",
    hangup_cause: str = "",
    hangup_cause_code: str = "",
    duration_seconds: float | None = None,
) -> str | None:
    """Map documented Vobiz outbound Hangup/status fields to CallResultStatus.

    Uses a ring-time heuristic for ``USER_BUSY`` (``<= 15s`` -> ``busy``,
    ``> 15s`` -> ``rejected``) and ``NO_USER_RESPONSE`` (``>= 40s`` ->
    ``no_answer``, ``< 40s`` -> ``rejected``). Returns None when the event is
    unknown, incomplete, or contradictory so the caller preserves the callback
    event without fabricating a terminal status.
    """
    clean_event = event.strip().casefold()
    if clean_event not in {"hangup", "dialhangup", "callstatus", ""}:
        return None
    status_norm = call_status.strip().casefold()
    cause_norm = hangup_cause.strip().upper()
    code_norm = str(hangup_cause_code or "").strip()

    mapped_status = _VOBIZ_CALL_STATUS_MAP.get(status_norm) if status_norm else None
    if status_norm and mapped_status is None:
        return None

    mapped_cause = _VOBIZ_HANGUP_CAUSE_MAP.get(cause_norm) if cause_norm else None
    if cause_norm == "USER_BUSY" or (not cause_norm and code_norm == "3010"):
        if duration_seconds is not None and duration_seconds > _USER_BUSY_REJECT_THRESHOLD_SECONDS:
            mapped_cause = CallResultStatus.REJECTED.value
        else:
            mapped_cause = CallResultStatus.BUSY.value
    elif cause_norm == "NO_USER_RESPONSE":
        if (
            duration_seconds is not None
            and duration_seconds >= _NO_USER_RESPONSE_RING_TIMEOUT_SECONDS
        ):
            mapped_cause = CallResultStatus.NO_ANSWER.value
        else:
            mapped_cause = CallResultStatus.REJECTED.value
    elif mapped_cause is None and code_norm in {"3020", "3110"}:
        mapped_cause = CallResultStatus.REJECTED.value

    if mapped_cause == CallResultStatus.REJECTED.value and mapped_status in {
        None,
        CallResultStatus.BUSY.value,
        CallResultStatus.FAILED.value,
        CallResultStatus.REJECTED.value,
    }:
        return CallResultStatus.REJECTED.value
    if mapped_cause == CallResultStatus.NO_ANSWER.value and mapped_status in {
        None,
        CallResultStatus.FAILED.value,
        CallResultStatus.NO_ANSWER.value,
    }:
        return CallResultStatus.NO_ANSWER.value
    if mapped_status is not None and mapped_cause is not None:
        if mapped_status != mapped_cause:
            return None
        return mapped_status
    if mapped_status is not None:
        return mapped_status
    if clean_event in {"hangup", "dialhangup"} and mapped_cause is not None:
        return mapped_cause
    return None


@dataclass(frozen=True)
class OutboundLifecycleResult:
    """Zero-PII outcome of an outbound answer or terminal callback transition."""

    accepted: bool
    call_result_unique_id: str | None = None
    call_status: str | None = None
    idempotent_replay: bool = False
    reason: str = ""


class ReconciliationOutcome(str, Enum):
    RECONCILED_TERMINAL = "reconciled_terminal"
    RECONCILED_ACCEPTED_QUEUED = "reconciled_accepted_queued"
    RECONCILED_NOT_ACCEPTED_FAILED = "reconciled_not_accepted_failed"
    HELD_EVIDENCE_UNAVAILABLE = "held_evidence_unavailable"
    REJECTED_CORRELATION_MISMATCH = "rejected_correlation_mismatch"
    ALREADY_TERMINAL = "already_terminal"


@dataclass(frozen=True)
class ProviderReconciliationEvidence:
    """Verified provider evidence for reconciling a submitting/ambiguous attempt."""

    provider_request_uuid: str
    accepted: bool | None
    evidence_source: str
    terminal_status: str | None = None
    finished_at: datetime | None = None


@dataclass(frozen=True)
class ReconciliationResult:
    call_result_unique_id: str
    outcome: ReconciliationOutcome
    submission_state: str | None = None
    reason: str = ""


class TrackAOutboundLifecycleService:
    """Correlates Vobiz outbound callbacks, manages active_calls, and finalizes results."""

    def __init__(
        self,
        pool: ConnectionPool,
        *,
        diagnostics: Diagnostics | None = None,
    ) -> None:
        self._pool = pool
        self._diagnostics = (
            diagnostics if diagnostics is not None else PrivacySafeDiagnostics()
        )

    @staticmethod
    def _correlate_dispatch_on_conn(
        conn: Any,
        *,
        auth_id: str,
        call_uuid: str,
        request_uuid: str,
    ) -> tuple[dict[str, Any] | None, str]:
        clean_req = request_uuid.strip()
        clean_call = call_uuid.strip()
        clean_auth = auth_id.strip()

        by_req: list[tuple[Any, ...]] = []
        if clean_req:
            by_req = conn.execute(
                """
                SELECT call_result_unique_id, outbound_contact_unique_id,
                       attempt_number, phone_number, submission_state,
                       provider_request_uuid, ambiguity_reason,
                       called_at, finished_at, updated_at
                FROM outbound_dispatch_state
                WHERE provider_request_uuid = %s
                FOR UPDATE
                """,
                (clean_req,),
            ).fetchall()
        if len(by_req) > 1:
            return None, "ambiguous_provider_request_uuid"

        by_active: tuple[Any, ...] | None = None
        if clean_auth and clean_call:
            by_active = conn.execute(
                """
                SELECT call_result_unique_id, call_direction
                FROM active_calls
                WHERE auth_id = %s AND call_uuid = %s
                FOR UPDATE
                """,
                (clean_auth, clean_call),
            ).fetchone()

        if by_active is not None:
            if str(by_active[1]) != "outbound":
                return None, "non_outbound_active_call"
            active_out_id = str(by_active[0])
            if by_req and str(by_req[0][0]) != active_out_id:
                return None, "conflicting_correlation"
            if not by_req:
                row = conn.execute(
                    """
                    SELECT call_result_unique_id, outbound_contact_unique_id,
                           attempt_number, phone_number, submission_state,
                           provider_request_uuid, ambiguity_reason,
                           called_at, finished_at, updated_at
                    FROM outbound_dispatch_state
                    WHERE call_result_unique_id = %s
                    FOR UPDATE
                    """,
                    (active_out_id,),
                ).fetchone()
                if row is None:
                    return None, "dispatch_not_found"
                return PostgresOutboundDispatchRepository._row_to_dict(row), ""

        if not by_req:
            return None, "unknown_provider_correlation"
        return PostgresOutboundDispatchRepository._row_to_dict(by_req[0]), ""

    def handle_outbound_answer(
        self,
        *,
        auth_id: str,
        call_uuid: str,
        request_uuid: str,
        to_number: str = "",
        occurred_at: datetime | None = None,
    ) -> OutboundLifecycleResult:
        clean_auth = _validate_clean_text(
            auth_id, field_name="auth_id", max_length=128, required=True
        )
        clean_call = _validate_clean_text(
            call_uuid, field_name="call_uuid", max_length=128, required=True
        )
        clean_req = _validate_clean_text(
            request_uuid, field_name="request_uuid", max_length=128, required=False
        ) or ""
        assert clean_auth is not None and clean_call is not None
        now_utc = (
            occurred_at.astimezone(timezone.utc)
            if occurred_at is not None
            else datetime.now(timezone.utc)
        )
        if occurred_at is not None and occurred_at.tzinfo is None:
            raise StorageError("occurred_at must be timezone-aware")

        with db_transaction(self._pool) as conn:
            dispatch, err = self._correlate_dispatch_on_conn(
                conn,
                auth_id=clean_auth,
                call_uuid=clean_call,
                request_uuid=clean_req,
            )
            if dispatch is None:
                return OutboundLifecycleResult(accepted=False, reason=err)

            if to_number.strip():
                raw_to = to_number.strip()
                if raw_to.isdigit() and not raw_to.startswith("0"):
                    raw_to = f"+{raw_to}"
                try:
                    if normalize_phone_e164(raw_to) != dispatch["phone_number"]:
                        return OutboundLifecycleResult(
                            accepted=False, reason="destination_mismatch"
                        )
                except StorageError:
                    return OutboundLifecycleResult(
                        accepted=False, reason="invalid_destination"
                    )

            out_id = dispatch["call_result_unique_id"]
            if dispatch["submission_state"] in {"reconciled", "failed"}:
                return OutboundLifecycleResult(
                    accepted=False,
                    call_result_unique_id=out_id,
                    reason="already_terminal",
                )

            if dispatch["submission_state"] == "submitting" and clean_req:
                conn.execute(
                    """
                    UPDATE outbound_dispatch_state
                    SET submission_state = 'queued',
                        provider_request_uuid = %s,
                        updated_at = %s
                    WHERE call_result_unique_id = %s
                    """,
                    (clean_req, now_utc, out_id),
                )

            call_key = hashlib.sha256(
                f"vobiz:outbound:{clean_auth}:{clean_call}".encode("utf-8")
            ).hexdigest()
            existing_active = conn.execute(
                """
                SELECT call_key, call_result_unique_id, lifecycle_state
                FROM active_calls
                WHERE call_result_unique_id = %s
                """,
                (out_id,),
            ).fetchone()
            reused_active = False
            if existing_active is not None:
                if str(existing_active[0]) != call_key:
                    if str(existing_active[2]) == "finalized":
                        conn.execute(
                            """
                            DELETE FROM active_call_customer_details
                            WHERE call_key = %s
                            """,
                            (str(existing_active[0]),),
                        )
                        conn.execute(
                            """
                            UPDATE active_calls
                            SET call_key = %s,
                                auth_id = %s,
                                call_uuid = %s,
                                phone_number = %s,
                                lifecycle_state = 'in_progress',
                                called_at = %s,
                                finished_at = NULL,
                                updated_at = %s
                            WHERE call_result_unique_id = %s
                            """,
                            (
                                call_key,
                                clean_auth,
                                clean_call,
                                dispatch["phone_number"],
                                dispatch["called_at"],
                                now_utc,
                                out_id,
                            ),
                        )
                        reused_active = True
                    else:
                        return OutboundLifecycleResult(
                            accepted=False,
                            call_result_unique_id=out_id,
                            reason="duplicate_provider_call_uuid",
                        )
                elif str(existing_active[2]) == "finalized":
                    conn.execute(
                        """
                        UPDATE active_calls
                        SET auth_id = %s,
                            call_uuid = %s,
                            phone_number = %s,
                            lifecycle_state = 'in_progress',
                            called_at = %s,
                            finished_at = NULL,
                            updated_at = %s
                        WHERE call_result_unique_id = %s
                        """,
                        (
                            clean_auth,
                            clean_call,
                            dispatch["phone_number"],
                            dispatch["called_at"],
                            now_utc,
                            out_id,
                        ),
                    )
                    reused_active = True
                else:
                    return OutboundLifecycleResult(
                        accepted=True,
                        call_result_unique_id=out_id,
                        idempotent_replay=True,
                        reason="already_active",
                    )

            if not reused_active:
                conn.execute(
                    """
                    INSERT INTO active_calls (
                        call_key, call_result_unique_id, call_direction, auth_id,
                        call_uuid, phone_number, lifecycle_state, called_at, updated_at
                    ) VALUES (%s, %s, 'outbound', %s, %s, %s, 'in_progress', %s, %s)
                    """,
                    (
                        call_key,
                        out_id,
                        clean_auth,
                        clean_call,
                        dispatch["phone_number"],
                        dispatch["called_at"],
                        now_utc,
                    ),
                )
            if isinstance(self._pool, ConnectionPool):
                GlobalCallCapacityManager.update_on_conn(
                    conn,
                    call_result_unique_id=out_id,
                    state="occupied",
                    call_uuid=clean_call,
                    lifecycle_status="in_progress",
                    now_utc=now_utc,
                )
            event_id = hashlib.sha256(
                f"outbound-start:{call_key}:{out_id}".encode("utf-8")
            ).hexdigest()
            conn.execute(
                """
                INSERT INTO call_lifecycle_events (
                    event_id, call_key, action, previous_status,
                    new_status, reason, occurred_at
                ) VALUES (%s, %s, 'outbound_start', 'queued', 'in_progress', 'vobiz_answer', %s)
                ON CONFLICT (event_id) DO NOTHING
                """,
                (event_id, call_key, now_utc),
            )
            return OutboundLifecycleResult(
                accepted=True,
                call_result_unique_id=out_id,
                reason="outbound_active",
            )

    def finalize_outbound_terminal(
        self,
        *,
        auth_id: str,
        call_uuid: str,
        request_uuid: str,
        terminal_status: str,
        finished_at: datetime,
        reason: str = "vobiz_hangup",
    ) -> OutboundLifecycleResult:
        if terminal_status not in {item.value for item in CallResultStatus}:
            raise StorageError("Invalid outbound terminal call_status")
        if not isinstance(finished_at, datetime) or finished_at.tzinfo is None:
            raise StorageError("finished_at must be a timezone-aware datetime")
        finished_utc = finished_at.astimezone(timezone.utc)
        now_utc = datetime.now(timezone.utc)
        clean_auth = _validate_clean_text(
            auth_id, field_name="auth_id", max_length=128, required=True
        )
        clean_call = _validate_clean_text(
            call_uuid, field_name="call_uuid", max_length=128, required=False
        ) or ""
        clean_req = _validate_clean_text(
            request_uuid, field_name="request_uuid", max_length=128, required=False
        ) or ""
        assert clean_auth is not None

        with db_transaction(self._pool) as conn:
            dispatch, err = self._correlate_dispatch_on_conn(
                conn,
                auth_id=clean_auth,
                call_uuid=clean_call,
                request_uuid=clean_req,
            )
            if dispatch is None:
                return OutboundLifecycleResult(accepted=False, reason=err)

            out_id = dispatch["call_result_unique_id"]
            sub_state = dispatch["submission_state"]
            if sub_state == "failed":
                raise StorageError(
                    "Attempt already definitively failed; cannot finalize as reconciled"
                )
            if sub_state not in {"queued", "submitting", "ambiguous", "reconciled"}:
                raise StorageError(
                    f"Attempt in state {sub_state} cannot be terminally finalized"
                )

            existing_result = conn.execute(
                """
                SELECT call_status
                FROM call_results
                WHERE unique_id = %s
                """,
                (out_id,),
            ).fetchone()
            if existing_result is not None and sub_state == "reconciled":
                if str(existing_result[0]) != terminal_status:
                    raise StorageError(
                        "Conflicting terminal call_results status; existing row preserved"
                    )
                return OutboundLifecycleResult(
                    accepted=True,
                    call_result_unique_id=out_id,
                    call_status=terminal_status,
                    idempotent_replay=True,
                    reason="idempotent_terminal_replay",
                )

            active_row = conn.execute(
                """
                SELECT a.call_key, d.customer_name, d.customer_place, d.property
                FROM active_calls a
                LEFT JOIN active_call_customer_details d ON d.call_key = a.call_key
                WHERE a.call_result_unique_id = %s
                FOR UPDATE OF a
                """,
                (out_id,),
            ).fetchone()
            call_key: str | None = str(active_row[0]) if active_row is not None else None
            contact_row = conn.execute(
                """
                SELECT unique_id, name, mobile_number
                FROM outbound_contacts
                WHERE unique_id = %s
                """,
                (dispatch["outbound_contact_unique_id"],),
            ).fetchone()
            authoritative_name = (
                str(contact_row[1]).strip()
                if contact_row is not None and contact_row[1] is not None and str(contact_row[1]).strip()
                else None
            )
            customer_name = authoritative_name
            customer_place = (
                str(active_row[2]) if active_row is not None and active_row[2] is not None else None
            )
            prop = str(active_row[3]) if active_row is not None and active_row[3] is not None else None

            if call_key is not None:
                conn.execute(
                    """
                    UPDATE active_calls
                    SET lifecycle_state = 'finalized',
                        finished_at = COALESCE(finished_at, %s),
                        updated_at = %s
                    WHERE call_key = %s
                    """,
                    (finished_utc, now_utc, call_key),
                )

            conn.execute(
                """
                UPDATE outbound_dispatch_state
                SET submission_state = 'reconciled',
                    provider_request_uuid = CASE
                        WHEN provider_request_uuid = '' AND %s <> '' THEN %s
                        ELSE provider_request_uuid
                    END,
                    finished_at = COALESCE(finished_at, %s),
                    updated_at = %s
                WHERE call_result_unique_id = %s
                """,
                (clean_req, clean_req, finished_utc, now_utc, out_id),
            )

            conn.execute(
                """
                INSERT INTO call_results (
                    unique_id, phone_number, call_direction, call_status,
                    customer_name, customer_place, property, called_at
                ) VALUES (%s, %s, 'outbound', %s, %s, %s, %s, %s)
                ON CONFLICT (unique_id) DO UPDATE SET
                    phone_number = EXCLUDED.phone_number,
                    call_status = EXCLUDED.call_status,
                    customer_name = EXCLUDED.customer_name,
                    customer_place = COALESCE(EXCLUDED.customer_place, call_results.customer_place),
                    property = COALESCE(EXCLUDED.property, call_results.property),
                    called_at = EXCLUDED.called_at
                """,
                (
                    out_id,
                    dispatch["phone_number"],
                    terminal_status,
                    customer_name,
                    customer_place,
                    prop,
                    dispatch["called_at"],
                ),
            )

            event_id = hashlib.sha256(
                f"outbound-finalize:{out_id}:{terminal_status}".encode("utf-8")
            ).hexdigest()
            conn.execute(
                """
                INSERT INTO call_lifecycle_events (
                    event_id, call_key, action, previous_status,
                    new_status, reason, occurred_at
                ) VALUES (%s, %s, 'outbound_finalize', %s, %s, %s, %s)
                ON CONFLICT (event_id) DO NOTHING
                """,
                (event_id, call_key, sub_state, terminal_status, reason[:64], now_utc),
            )
            if isinstance(self._pool, ConnectionPool):
                GlobalCallCapacityManager.release_on_conn(
                    conn,
                    call_result_unique_id=out_id,
                    now_utc=now_utc,
                )
            self._diagnostics.emit(
                "outbound_call_finalized",
                status=terminal_status,
                note=reason,
            )
        if isinstance(self._pool, ConnectionPool):
            try:
                notify_dispatcher_event(
                    self._pool,
                    event="global_capacity_released",
                    unique_id=out_id,
                )
            except Exception:
                pass
        return OutboundLifecycleResult(
            accepted=True,
            call_result_unique_id=out_id,
            call_status=terminal_status,
            idempotent_replay=False,
            reason="finalized",
        )

    def reconcile_with_provider_evidence(
        self,
        *,
        call_result_unique_id: str,
        evidence: ProviderReconciliationEvidence,
        now: datetime | None = None,
    ) -> ReconciliationResult:
        clean_id = _validate_clean_text(
            call_result_unique_id, field_name="unique_id", max_length=64, required=True
        )
        clean_req = _validate_clean_text(
            evidence.provider_request_uuid,
            field_name="provider_request_uuid",
            max_length=128,
            required=False,
        ) or ""
        clean_source = _validate_clean_text(
            evidence.evidence_source,
            field_name="evidence_source",
            max_length=64,
            required=True,
        )
        assert clean_id is not None and clean_source is not None
        now_utc = (
            now.astimezone(timezone.utc)
            if now is not None
            else datetime.now(timezone.utc)
        )

        if evidence.accepted is None:
            return ReconciliationResult(
                call_result_unique_id=clean_id,
                outcome=ReconciliationOutcome.HELD_EVIDENCE_UNAVAILABLE,
                reason="provider_evidence_unavailable",
            )

        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT call_result_unique_id, outbound_contact_unique_id,
                       attempt_number, phone_number, submission_state,
                       provider_request_uuid, ambiguity_reason,
                       called_at, finished_at, updated_at
                FROM outbound_dispatch_state
                WHERE call_result_unique_id = %s
                FOR UPDATE
                """,
                (clean_id,),
            ).fetchone()
            if row is None:
                raise KeyError("call_result_unique_id")
            current = PostgresOutboundDispatchRepository._row_to_dict(row)
            sub_state = current["submission_state"]
            if sub_state in {"reconciled", "failed"}:
                return ReconciliationResult(
                    call_result_unique_id=clean_id,
                    outcome=ReconciliationOutcome.ALREADY_TERMINAL,
                    submission_state=sub_state,
                    reason="already_terminal",
                )
            if current["provider_request_uuid"] and clean_req and current["provider_request_uuid"] != clean_req:
                return ReconciliationResult(
                    call_result_unique_id=clean_id,
                    outcome=ReconciliationOutcome.REJECTED_CORRELATION_MISMATCH,
                    submission_state=sub_state,
                    reason="provider_request_uuid_mismatch",
                )

            if evidence.accepted is False:
                conn.execute(
                    """
                    UPDATE outbound_dispatch_state
                    SET submission_state = 'failed',
                        ambiguity_reason = %s,
                        finished_at = COALESCE(finished_at, %s),
                        updated_at = %s
                    WHERE call_result_unique_id = %s
                    """,
                    (clean_source, now_utc, now_utc, clean_id),
                )
                event_id = hashlib.sha256(
                    f"reconcile-rejected:{clean_id}:{clean_source}".encode("utf-8")
                ).hexdigest()
                conn.execute(
                    """
                    INSERT INTO call_lifecycle_events (
                        event_id, call_key, action, previous_status,
                        new_status, reason, occurred_at
                    ) VALUES (%s, NULL, 'reconcile_rejected', %s, 'failed', %s, %s)
                    ON CONFLICT (event_id) DO NOTHING
                    """,
                    (event_id, sub_state, clean_source, now_utc),
                )
                if isinstance(self._pool, ConnectionPool):
                    GlobalCallCapacityManager.release_on_conn(
                        conn,
                        call_result_unique_id=clean_id,
                        now_utc=now_utc,
                    )
                return ReconciliationResult(
                    call_result_unique_id=clean_id,
                    outcome=ReconciliationOutcome.RECONCILED_NOT_ACCEPTED_FAILED,
                    submission_state="failed",
                    reason="provider_confirmed_not_accepted",
                )

            if not clean_req:
                return ReconciliationResult(
                    call_result_unique_id=clean_id,
                    outcome=ReconciliationOutcome.HELD_EVIDENCE_UNAVAILABLE,
                    submission_state=sub_state,
                    reason="provider_request_uuid_required",
                )

            if evidence.terminal_status is None:
                conn.execute(
                    """
                    UPDATE outbound_dispatch_state
                    SET submission_state = 'queued',
                        provider_request_uuid = %s,
                        updated_at = %s
                    WHERE call_result_unique_id = %s
                    """,
                    (clean_req, now_utc, clean_id),
                )
                return ReconciliationResult(
                    call_result_unique_id=clean_id,
                    outcome=ReconciliationOutcome.RECONCILED_ACCEPTED_QUEUED,
                    submission_state="queued",
                    reason="provider_accepted_awaiting_terminal",
                )

            conn.execute(
                """
                UPDATE outbound_dispatch_state
                SET submission_state = 'queued',
                    provider_request_uuid = %s,
                    updated_at = %s
                WHERE call_result_unique_id = %s
                """,
                (clean_req, now_utc, clean_id),
            )

        finished_ts = evidence.finished_at or now_utc
        self.finalize_outbound_terminal(
            auth_id="provider_reconciliation",
            call_uuid="",
            request_uuid=clean_req,
            terminal_status=evidence.terminal_status,
            finished_at=finished_ts,
            reason=clean_source,
        )
        return ReconciliationResult(
            call_result_unique_id=clean_id,
            outcome=ReconciliationOutcome.RECONCILED_TERMINAL,
            submission_state="reconciled",
            reason="reconciled_with_terminal_outcome",
        )

    def list_unresolved_submissions(self) -> list[dict[str, Any]]:
        with db_transaction(self._pool) as conn:
            rows = conn.execute(
                """
                SELECT call_result_unique_id, outbound_contact_unique_id,
                       attempt_number, phone_number, submission_state,
                       provider_request_uuid, ambiguity_reason,
                       called_at, finished_at, updated_at
                FROM outbound_dispatch_state
                WHERE submission_state IN ('submitting', 'ambiguous')
                ORDER BY called_at ASC
                """
            ).fetchall()
            return [PostgresOutboundDispatchRepository._row_to_dict(r) for r in rows]

    def update_outbound_customer_details(
        self,
        outbound_call_id: str,
        *,
        customer_name: str | None = None,
        customer_place: str | None = None,
        property: str | None = None,
    ) -> tuple[str, ...]:
        """Persist voluntarily provided customer details for an active outbound call."""
        changes = _validate_customer_details_changes(
            customer_name=None,
            customer_place=customer_place,
            property=property,
        )
        if not changes:
            return ()

        now = datetime.now(timezone.utc)
        with db_transaction(self._pool) as conn:
            call_row = conn.execute(
                """
                SELECT call_key
                FROM active_calls
                WHERE call_result_unique_id = %s
                  AND call_direction = 'outbound'
                  AND lifecycle_state != 'finalized'
                """,
                (outbound_call_id,),
            ).fetchone()
            if call_row is None:
                raise KeyError("outbound_call_id")
            call_key = str(call_row[0])
            conn.execute(
                """
                INSERT INTO active_call_customer_details (
                    call_key, customer_name, customer_place, property, updated_at
                ) VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (call_key) DO UPDATE SET
                    customer_name = COALESCE(EXCLUDED.customer_name, active_call_customer_details.customer_name),
                    customer_place = COALESCE(EXCLUDED.customer_place, active_call_customer_details.customer_place),
                    property = COALESCE(EXCLUDED.property, active_call_customer_details.property),
                    updated_at = EXCLUDED.updated_at
                """,
                (
                    call_key,
                    changes.get("customer_name"),
                    changes.get("customer_place"),
                    changes.get("property"),
                    now,
                ),
            )
        return tuple(changes)


def authorize_fresh_calling_round(
    pool: ConnectionPool,
    *,
    round_id: str,
    authorized_by: str,
    reason: str,
    contact_unique_ids: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Create an auditable active calling round and authorize valid stored contacts."""
    clean_round_id = _validate_clean_text(
        round_id, field_name="round_id", max_length=64, required=True
    )
    clean_actor = _validate_clean_text(
        authorized_by, field_name="authorized_by", max_length=128, required=True
    )
    clean_reason = _validate_clean_text(
        reason, field_name="reason", max_length=256, required=True
    )
    assert clean_round_id and clean_actor and clean_reason
    now_utc = datetime.now(timezone.utc)

    with db_transaction(pool) as conn:
        conn.execute(
            """
            INSERT INTO outbound_calling_rounds (
                round_id, authorized_by, reason, status, created_at, updated_at
            ) VALUES (%s, %s, %s, 'active', %s, %s)
            """,
            (clean_round_id, clean_actor, clean_reason, now_utc, now_utc),
        )
        if contact_unique_ids is not None:
            requested = [
                _validate_clean_text(u, field_name="unique_id", max_length=128, required=True)
                for u in contact_unique_ids
            ]
            rows = conn.execute(
                """
                SELECT unique_id, mobile_number
                FROM outbound_contacts
                WHERE unique_id = ANY(%s)
                ORDER BY unique_id ASC
                """,
                (requested,),
            ).fetchall()
            if len(rows) != len(set(requested)):
                raise StorageError("Requested contact_unique_ids not found in outbound_contacts")
        else:
            rows = conn.execute(
                """
                SELECT unique_id, mobile_number
                FROM outbound_contacts
                ORDER BY unique_id ASC
                """
            ).fetchall()
        authorized_ids: list[str] = []
        for raw_uid, raw_phone in rows:
            uid = _validate_clean_text(
                str(raw_uid), field_name="unique_id", max_length=128, required=True
            )
            assert uid is not None
            normalize_phone_e164(str(raw_phone))
            conn.execute(
                """
                INSERT INTO outbound_round_contacts (
                    round_id, outbound_contact_unique_id, authorized_at
                ) VALUES (%s, %s, %s)
                """,
                (clean_round_id, uid, now_utc),
            )
            authorized_ids.append(uid)
        return authorized_ids


def complete_calling_round(pool: ConnectionPool, *, round_id: str) -> None:
    """Mark an active calling round as completed without altering dispatch history."""
    clean_round_id = _validate_clean_text(
        round_id, field_name="round_id", max_length=64, required=True
    )
    assert clean_round_id
    now_utc = datetime.now(timezone.utc)
    with db_transaction(pool) as conn:
        conn.execute(
            """
            UPDATE outbound_calling_rounds
            SET status = 'completed', updated_at = %s
            WHERE round_id = %s AND status IN ('active', 'paused')
            """,
            (now_utc, clean_round_id),
        )
