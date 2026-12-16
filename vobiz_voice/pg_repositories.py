"""PostgreSQL repositories, monotonic sequence allocator, and independent checkpoint."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

from psycopg_pool import ConnectionPool

from .authorization import require_operator_actor
from .db import DatabaseUnavailableError, db_transaction
from .file_lock import FileLock, FileLockError
from .interfaces import (
    IndependentSequenceCheckpoint,
    SequenceAlreadyInitializedError,
    SequenceExhaustedError,
    SequenceNotInitializedError,
    SequenceRecoveryRequiredError,
    SequenceReferenceInvalidError,
    StorageError,
    SuppressionViolationError,
)
from .models import (
    CallbackEventFamily,
    CallbackEventIdentity,
    CallbackLedgerClaim,
    CallDirection,
    CallResultStatus,
    CallStatus,
    CampaignAuthorizationAudit,
    CampaignRecord,
    CampaignState,
    Contact,
    SubmissionState,
)


IST = timezone(timedelta(hours=5, minutes=30))
SEQUENCE_NAME = "inbound_call_seq"
OUTBOUND_SEQUENCE_NAME = "outbound_call_seq"
MAX_SEQUENCE_NUMBER = 10**38 - 1

_INBOUND_ID_RE = re.compile(r"^INC-(\d{2})(\d{2})-(\d{4,})$", re.ASCII)
_OUTBOUND_ID_RE = re.compile(r"^OUT-(\d{2})(\d{2})-(\d{4,})$", re.ASCII)
_MOBILE_OUTBOUND_ID_RE = re.compile(r"^MBT-(\d{2})(\d{2})-(\d{4,})$", re.ASCII)
_E164_RE = re.compile(r"^\+[1-9]\d{1,14}$", re.ASCII)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$", re.ASCII)
_CALL_RESULT_STATUSES = frozenset(item.value for item in CallResultStatus)


def normalize_phone_e164(value: str) -> str:
    """Safely normalize formatting separators while enforcing strict E.164."""
    if not isinstance(value, str):
        raise StorageError("Phone number must be a string")
    cleaned = re.sub(r"[\s\-()]+", "", value.strip())
    if not _E164_RE.fullmatch(cleaned):
        raise StorageError("Phone number must be a valid E.164 number")
    return cleaned


def compute_inbound_call_key(auth_id: str, call_uuid: str) -> str:
    if not auth_id.strip() or not call_uuid.strip():
        raise StorageError("auth_id and call_uuid are required for call_key")
    material = f"inbound:{auth_id.strip()}:{call_uuid.strip()}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


_SHARED_ID_PREFIXES = frozenset({"INC", "MBT"})


def format_call_id(
    sequence_number: int,
    occurred_at: datetime,
    *,
    prefix: str = "INC",
) -> str:
    """Shared call-ID formatter for both INC (inbound) and MBT (mobile-triggered) namespaces."""
    if prefix not in _SHARED_ID_PREFIXES:
        raise SequenceReferenceInvalidError(f"Unsupported call ID prefix: {prefix}")
    if type(sequence_number) is not int or not 1 <= sequence_number <= MAX_SEQUENCE_NUMBER:
        raise SequenceReferenceInvalidError("Sequence number is out of allowed bounds")
    if occurred_at.tzinfo is None:
        raise SequenceReferenceInvalidError("Timestamp must be timezone-aware")
    ist_dt = occurred_at.astimezone(IST)
    # Validate real calendar date in Asia/Kolkata.
    datetime(ist_dt.year, ist_dt.month, ist_dt.day, tzinfo=IST)
    return f"{prefix}-{ist_dt.day:02d}{ist_dt.month:02d}-{sequence_number:04d}"


def format_inbound_call_id(sequence_number: int, occurred_at: datetime) -> str:
    return format_call_id(sequence_number, occurred_at, prefix="INC")


def allocate_mobile_call_id_on_conn(
    conn: Any,
    *,
    occurred_at: datetime,
) -> str:
    """Allocate an independent MBT-DDMM-NNNN... ID using the shared inbound_sequence_state table."""
    if occurred_at.tzinfo is None:
        raise SequenceReferenceInvalidError("Timestamp must be timezone-aware")
    ist_dt = occurred_at.astimezone(IST)
    date_ddmm = f"{ist_dt.day:02d}{ist_dt.month:02d}"
    sequence_name = f"mobile_call_seq_{date_ddmm}"
    now_utc = datetime.now(timezone.utc)

    conn.execute(
        "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
        (sequence_name,),
    )
    max_row = conn.execute(
        """
        SELECT COALESCE(MAX(seq_num), 0)
        FROM (
            SELECT SUBSTRING(unique_id FROM '^MBT-[0-9]{4}-([0-9]+)$')::NUMERIC(38, 0) AS seq_num
            FROM mobile_triggered_contacts
            WHERE unique_id LIKE %s
            UNION ALL
            SELECT SUBSTRING(unique_id FROM '^MBT-[0-9]{4}-([0-9]+)$')::NUMERIC(38, 0) AS seq_num
            FROM call_results
            WHERE unique_id LIKE %s
            UNION ALL
            SELECT SUBSTRING(call_result_unique_id FROM '^MBT-[0-9]{4}-([0-9]+)$')::NUMERIC(38, 0) AS seq_num
            FROM active_calls
            WHERE call_result_unique_id LIKE %s
        ) AS existing_mbt
        """,
        (f"MBT-{date_ddmm}-%", f"MBT-{date_ddmm}-%", f"MBT-{date_ddmm}-%"),
    ).fetchone()
    max_existing = int(max_row[0]) if max_row and max_row[0] is not None else 0

    seq_row = conn.execute(
        "SELECT last_seq FROM inbound_sequence_state WHERE sequence_name = %s FOR UPDATE",
        (sequence_name,),
    ).fetchone()
    if seq_row is None:
        next_seq = max_existing + 1
        if next_seq > MAX_SEQUENCE_NUMBER:
            raise SequenceExhaustedError("Mobile sequence reached its operational limit")
        conn.execute(
            """
            INSERT INTO inbound_sequence_state (
                sequence_name, last_seq, last_reference_id,
                reference_source, initialized_at, updated_at
            ) VALUES (%s, %s, NULL, 'mobile_triggered', %s, %s)
            """,
            (sequence_name, next_seq, now_utc, now_utc),
        )
    else:
        current_seq = _to_int_seq(seq_row[0])
        assert current_seq is not None
        next_seq = max(current_seq, max_existing) + 1
        if next_seq > MAX_SEQUENCE_NUMBER:
            raise SequenceExhaustedError("Mobile sequence reached its operational limit")
        conn.execute(
            """
            UPDATE inbound_sequence_state
            SET last_seq = %s, updated_at = %s
            WHERE sequence_name = %s
            """,
            (next_seq, now_utc, sequence_name),
        )

    return format_call_id(next_seq, occurred_at, prefix="MBT")


def parse_inbound_call_id(
    value: str,
    *,
    reference_timestamp: datetime,
) -> tuple[str, int]:
    """Validate INC-DDMM-NNNN... against a real Asia/Kolkata calendar year."""
    if not isinstance(value, str):
        raise SequenceReferenceInvalidError("Inbound call ID must be a string")
    if reference_timestamp.tzinfo is None:
        raise SequenceReferenceInvalidError(
            "Authoritative timezone-aware timestamp is required for DDMM validation"
        )
    match = _INBOUND_ID_RE.fullmatch(value)
    if match is None:
        raise SequenceReferenceInvalidError("Inbound call ID format is invalid")
    day = int(match.group(1))
    month = int(match.group(2))
    seq = int(match.group(3))
    if seq < 1 or seq > MAX_SEQUENCE_NUMBER:
        raise SequenceReferenceInvalidError("Inbound sequence number is out of range")
    ist_ref = reference_timestamp.astimezone(IST)
    try:
        datetime(ist_ref.year, month, day, tzinfo=IST)
    except ValueError as exc:
        raise SequenceReferenceInvalidError(
            "Inbound call ID contains an impossible calendar date"
        ) from exc
    if day != ist_ref.day or month != ist_ref.month:
        raise SequenceReferenceInvalidError(
            "Inbound call ID DDMM does not match reference timestamp"
        )
    return f"{day:02d}{month:02d}", seq


def _to_int_seq(value: Decimal | int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, Decimal):
        if value != value.to_integral_value():
            raise SequenceRecoveryRequiredError("Non-integer sequence stored in database")
        return int(value)
    return int(value)


class FileSequenceCheckpoint:
    """Durable, fsynced independent high-water-mark file outside pg_dump.

    Deployment requirements:
    - Store this file on independently durable storage, not merely another path
      on the PostgreSQL data volume.
    - Pair with PostgreSQL WAL archiving / PITR (``archive_mode = on``) and
      pre-service recovery verification so committed allocations are never lost.
    - The unkeyed SHA-256 integrity digest detects accidental corruption or
      truncation, but does not prevent deliberate tampering by a local actor with
      filesystem write access.
    - Any missing, corrupt, or inconsistent checkpoint or allocation history
      fails closed (``SequenceRecoveryRequiredError``).
    """

    def __init__(self, path: Path, *, lock_timeout: float = 5.0) -> None:
        self.path = Path(path)
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self._lock_timeout = lock_timeout

    @staticmethod
    def _digest(seq: int, updated_at: str) -> str:
        return hashlib.sha256(f"seq-ckpt:{seq}:{updated_at}".encode("utf-8")).hexdigest()

    def _read_unlocked(self) -> int | None:
        if not self.path.exists():
            return None
        try:
            raw = self.path.read_text(encoding="utf-8")
            payload = json.loads(raw)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SequenceRecoveryRequiredError(
                "Independent sequence checkpoint is unreadable or corrupt"
            ) from exc
        if not isinstance(payload, dict):
            raise SequenceRecoveryRequiredError("Invalid sequence checkpoint structure")
        raw_seq = payload.get("last_seq")
        updated_at = payload.get("updated_at")
        digest = payload.get("sha256")
        if (
            not isinstance(raw_seq, str)
            or not raw_seq.isdigit()
            or not isinstance(updated_at, str)
            or not isinstance(digest, str)
        ):
            raise SequenceRecoveryRequiredError("Malformed sequence checkpoint fields")
        seq = int(raw_seq)
        if seq < 0 or seq > MAX_SEQUENCE_NUMBER:
            raise SequenceRecoveryRequiredError("Sequence checkpoint out of bounds")
        if digest != self._digest(seq, updated_at):
            raise SequenceRecoveryRequiredError("Sequence checkpoint integrity mismatch")
        return seq

    def read_high_water_mark(self) -> int | None:
        try:
            with FileLock(self.lock_path, timeout=self._lock_timeout):
                return self._read_unlocked()
        except FileLockError as exc:
            raise SequenceRecoveryRequiredError(
                "Unable to lock sequence checkpoint"
            ) from exc

    def advance_to(self, sequence_number: int, *, occurred_at: datetime) -> int:
        if type(sequence_number) is not int or not 0 <= sequence_number <= MAX_SEQUENCE_NUMBER:
            raise SequenceReferenceInvalidError("Checkpoint sequence out of bounds")
        if occurred_at.tzinfo is None:
            raise SequenceReferenceInvalidError("Checkpoint timestamp must be timezone-aware")
        ts = occurred_at.astimezone(timezone.utc).isoformat()
        try:
            with FileLock(self.lock_path, timeout=self._lock_timeout):
                current = self._read_unlocked()
                if current is not None and sequence_number < current:
                    raise SequenceRecoveryRequiredError(
                        "Cannot lower independent sequence checkpoint high-water mark"
                    )
                self.path.parent.mkdir(parents=True, exist_ok=True)
                temp_path = self.path.with_name(f".{self.path.name}.{uuid4().hex}.tmp")
                payload = {
                    "last_seq": str(sequence_number),
                    "updated_at": ts,
                    "sha256": self._digest(sequence_number, ts),
                }
                try:
                    with temp_path.open("x", encoding="utf-8") as stream:
                        stream.write(json.dumps(payload, separators=(",", ":")))
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temp_path, self.path)
                except OSError as exc:
                    if temp_path.exists():
                        temp_path.unlink(missing_ok=True)
                    raise SequenceRecoveryRequiredError(
                        "Failed to durably write independent sequence checkpoint"
                    ) from exc
                return sequence_number
        except FileLockError as exc:
            raise SequenceRecoveryRequiredError(
                "Unable to lock sequence checkpoint for update"
            ) from exc


class PostgresInboundCallRepository:
    """PostgreSQL inbound call store and atomic INC-DDMM-NNNN... allocator."""

    def __init__(
        self,
        pool: ConnectionPool,
        checkpoint: IndependentSequenceCheckpoint,
    ) -> None:
        self._pool = pool
        self._checkpoint = checkpoint

    def bootstrap_sequence(
        self,
        operator_id: str | None,
        *,
        approved_seed: int | None = None,
        planle_reference_id: str | None = None,
        planle_reference_timestamp: datetime | None = None,
        reason: str,
    ) -> int:
        admin = require_operator_actor(operator_id)
        if not isinstance(reason, str) or not reason.strip():
            raise SequenceReferenceInvalidError("Bootstrap reason is required")
        if approved_seed is None and planle_reference_id is None:
            raise SequenceReferenceInvalidError(
                "Explicit approved_seed or verified PlanLe reference is required"
            )

        candidates: list[int] = []
        action = "initial_seed"
        reference_source = "admin_seed"
        if approved_seed is not None:
            if type(approved_seed) is not int or not 0 <= approved_seed <= MAX_SEQUENCE_NUMBER:
                raise SequenceReferenceInvalidError("approved_seed is out of range")
            candidates.append(approved_seed)
        if planle_reference_id is not None:
            if planle_reference_timestamp is None:
                raise SequenceReferenceInvalidError(
                    "planle_reference_timestamp is required to establish year"
                )
            _, ref_seq = parse_inbound_call_id(
                planle_reference_id,
                reference_timestamp=planle_reference_timestamp,
            )
            candidates.append(ref_seq)
            action = "planle_bootstrap"
            reference_source = "planle_reference"

        initial_seq = max(candidates)
        approved_seed_record = approved_seed if approved_seed is not None else initial_seq
        now = datetime.now(timezone.utc)
        audit_id = hashlib.sha256(
            f"bootstrap:{SEQUENCE_NAME}:{initial_seq}:{now.isoformat()}".encode("utf-8")
        ).hexdigest()

        with db_transaction(self._pool) as conn:
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                ("inbound_sequence_bootstrap",),
            )
            existing = conn.execute(
                "SELECT last_seq FROM inbound_sequence_state WHERE sequence_name = %s",
                (SEQUENCE_NAME,),
            ).fetchone()
            if existing is not None:
                raise SequenceAlreadyInitializedError(
                    "Inbound sequence is already initialized"
                )

            max_calls_row = conn.execute(
                """
                SELECT MAX(
                    SUBSTRING(inbound_call_id FROM '^INC-[0-9]{4}-([0-9]+)$')::NUMERIC(38, 0)
                )
                FROM inbound_calls
                """
            ).fetchone()
            max_calls_seq = _to_int_seq(max_calls_row[0] if max_calls_row else None)
            if max_calls_seq is not None and initial_seq < max_calls_seq:
                raise SequenceRecoveryRequiredError(
                    "Bootstrap seed is lower than existing inbound_calls history"
                )

            ckpt_seq = self._checkpoint.read_high_water_mark()
            if ckpt_seq is not None and initial_seq < ckpt_seq:
                raise SequenceRecoveryRequiredError(
                    "Bootstrap seed is lower than independent sequence checkpoint"
                )

            conn.execute(
                """
                INSERT INTO inbound_sequence_state (
                    sequence_name, last_seq, last_reference_id,
                    reference_source, initialized_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    SEQUENCE_NAME,
                    Decimal(initial_seq),
                    planle_reference_id,
                    reference_source,
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO sequence_bootstrap_audit (
                    audit_id, sequence_name, action, approved_seed,
                    previous_seq, new_seq, approver_issuer, approver_subject,
                    reason, occurred_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    audit_id,
                    SEQUENCE_NAME,
                    action,
                    Decimal(approved_seed_record),
                    None,
                    Decimal(initial_seq),
                    "api_backend",
                    admin,
                    reason.strip(),
                    now,
                ),
            )
            self._checkpoint.advance_to(initial_seq, occurred_at=now)
        return initial_seq

    def verify_and_recover_sequence(
        self,
        operator_id: str | None = None,
        *,
        reason: str | None = None,
        planle_reference_id: str | None = None,
        planle_reference_timestamp: datetime | None = None,
    ) -> int:
        planle_seq: int | None = None
        if planle_reference_id is not None:
            if planle_reference_timestamp is None:
                raise SequenceReferenceInvalidError(
                    "planle_reference_timestamp is required"
                )
            _, planle_seq = parse_inbound_call_id(
                planle_reference_id,
                reference_timestamp=planle_reference_timestamp,
            )

        with db_transaction(self._pool) as conn:
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                ("inbound_sequence_bootstrap",),
            )
            row = conn.execute(
                "SELECT last_seq FROM inbound_sequence_state WHERE sequence_name = %s FOR UPDATE",
                (SEQUENCE_NAME,),
            ).fetchone()
            if row is None:
                raise SequenceNotInitializedError(
                    "Inbound sequence has not been explicitly initialized"
                )
            pg_seq = _to_int_seq(row[0])
            assert pg_seq is not None

            max_calls_row = conn.execute(
                """
                SELECT MAX(
                    SUBSTRING(inbound_call_id FROM '^INC-[0-9]{4}-([0-9]+)$')::NUMERIC(38, 0)
                )
                FROM inbound_calls
                """
            ).fetchone()
            max_calls_seq = _to_int_seq(max_calls_row[0] if max_calls_row else None) or 0
            ckpt_seq = self._checkpoint.read_high_water_mark()

            consistent = (
                ckpt_seq is not None
                and pg_seq >= max_calls_seq
                and pg_seq >= ckpt_seq
                and (planle_seq is None or pg_seq >= planle_seq)
            )
            if consistent:
                if planle_seq is not None and planle_seq < pg_seq:
                    now = datetime.now(timezone.utc)
                    event_id = hashlib.sha256(
                        f"planle-behind:{pg_seq}:{planle_seq}:{now.isoformat()}".encode(
                            "utf-8"
                        )
                    ).hexdigest()
                    conn.execute(
                        """
                        INSERT INTO call_lifecycle_events (
                            event_id, call_key, action, previous_status,
                            new_status, reason, occurred_at
                        ) VALUES (%s, NULL, 'reconcile_sequence', '', '', 'planle_behind_high_water_mark', %s)
                        """,
                        (event_id, now),
                    )
                return pg_seq

            if operator_id is None:
                raise SequenceRecoveryRequiredError(
                    "Sequence history mismatch requires authorized operator recovery"
                )
            admin = require_operator_actor(operator_id)
            if not isinstance(reason, str) or not reason.strip():
                raise SequenceReferenceInvalidError("Recovery reason is required")

            target_seq = max(pg_seq, max_calls_seq, ckpt_seq or 0, planle_seq or 0)
            now = datetime.now(timezone.utc)
            audit_id = hashlib.sha256(
                f"recovery:{SEQUENCE_NAME}:{pg_seq}:{target_seq}:{now.isoformat()}".encode(
                    "utf-8"
                )
            ).hexdigest()
            conn.execute(
                """
                UPDATE inbound_sequence_state
                SET last_seq = GREATEST(last_seq, %s),
                    last_reference_id = COALESCE(%s, last_reference_id),
                    updated_at = %s
                WHERE sequence_name = %s
                """,
                (Decimal(target_seq), planle_reference_id, now, SEQUENCE_NAME),
            )
            conn.execute(
                """
                INSERT INTO sequence_bootstrap_audit (
                    audit_id, sequence_name, action, approved_seed,
                    previous_seq, new_seq, approver_issuer, approver_subject,
                    reason, occurred_at
                ) VALUES (%s, %s, 'admin_recovery', %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    audit_id,
                    SEQUENCE_NAME,
                    Decimal(target_seq),
                    Decimal(pg_seq),
                    Decimal(target_seq),
                    "api_backend",
                    admin,
                    reason.strip(),
                    now,
                ),
            )
            self._checkpoint.advance_to(target_seq, occurred_at=now)
            return target_seq

    def allocate_or_get_inbound_id(
        self,
        *,
        auth_id: str,
        call_uuid: str,
        caller_phone_e164: str,
        occurred_at: datetime | None = None,
    ) -> str:
        if not _E164_RE.fullmatch(caller_phone_e164):
            raise StorageError("Caller phone number must be valid E.164")
        now_utc = occurred_at.astimezone(timezone.utc) if occurred_at else datetime.now(timezone.utc)
        call_key = compute_inbound_call_key(auth_id, call_uuid)

        with db_transaction(self._pool) as conn:
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (call_key,),
            )
            existing = conn.execute(
                "SELECT inbound_call_id FROM inbound_calls WHERE call_key = %s",
                (call_key,),
            ).fetchone()
            if existing is not None:
                return str(existing[0])

            seq_row = conn.execute(
                "SELECT last_seq FROM inbound_sequence_state WHERE sequence_name = %s FOR UPDATE",
                (SEQUENCE_NAME,),
            ).fetchone()
            if seq_row is None:
                raise SequenceNotInitializedError(
                    "Inbound sequence must be explicitly bootstrapped before allocation"
                )
            current_seq = _to_int_seq(seq_row[0])
            assert current_seq is not None

            ckpt_seq = self._checkpoint.read_high_water_mark()
            if ckpt_seq is None or current_seq < ckpt_seq:
                raise SequenceRecoveryRequiredError(
                    "PostgreSQL sequence is behind or missing independent checkpoint"
                )

            updated_row = conn.execute(
                """
                UPDATE inbound_sequence_state
                SET last_seq = last_seq + 1, updated_at = %s
                WHERE sequence_name = %s AND last_seq < %s
                RETURNING last_seq
                """,
                (now_utc, SEQUENCE_NAME, Decimal(MAX_SEQUENCE_NUMBER)),
            ).fetchone()
            if updated_row is None:
                raise SequenceExhaustedError(
                    "Inbound sequence reached its operational limit"
                )
            next_seq = _to_int_seq(updated_row[0])
            assert next_seq is not None

            inbound_call_id = format_inbound_call_id(next_seq, now_utc)
            conn.execute(
                """
                INSERT INTO inbound_calls (
                    call_key, inbound_call_id, auth_id, call_uuid,
                    caller_phone_e164, call_status, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    call_key,
                    inbound_call_id,
                    auth_id.strip(),
                    call_uuid.strip(),
                    caller_phone_e164,
                    CallStatus.IN_PROGRESS.value,
                    now_utc,
                    now_utc,
                ),
            )
            self._checkpoint.advance_to(next_seq, occurred_at=now_utc)
            return inbound_call_id

    def update_customer_details(
        self,
        inbound_call_id: str,
        *,
        customer_name: str | None = None,
        customer_place: str | None = None,
        property: str | None = None,
    ) -> tuple[str, ...]:
        changes: dict[str, str] = {}
        for field_name, value in (
            ("customer_name", customer_name),
            ("customer_place", customer_place),
            ("property", property),
        ):
            if value is None:
                continue
            if not isinstance(value, str):
                raise StorageError(f"Field {field_name} must be a string")
            normalized = value.strip()
            if not normalized:
                continue
            if any(ord(char) < 32 or ord(char) == 127 for char in normalized):
                raise StorageError(f"Field {field_name} contains a control character")
            if field_name == "customer_name" and len(normalized) > 120:
                raise StorageError("customer_name exceeds allowed length")
            if field_name == "customer_place" and len(normalized) > 160:
                raise StorageError("customer_place exceeds allowed length")
            if field_name == "property" and normalized not in {"rental", "own"}:
                raise StorageError("property must be rental or own")
            changes[field_name] = normalized
        if not changes:
            return ()

        now = datetime.now(timezone.utc)
        with db_transaction(self._pool) as conn:
            call_row = conn.execute(
                "SELECT call_key FROM inbound_calls WHERE inbound_call_id = %s",
                (inbound_call_id,),
            ).fetchone()
            if call_row is None:
                raise KeyError("inbound_call_id")
            call_key = str(call_row[0])
            conn.execute(
                """
                INSERT INTO inbound_customer_details (
                    call_key, customer_name, customer_place, property, updated_at
                ) VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (call_key) DO UPDATE SET
                    customer_name = COALESCE(EXCLUDED.customer_name, inbound_customer_details.customer_name),
                    customer_place = COALESCE(EXCLUDED.customer_place, inbound_customer_details.customer_place),
                    property = COALESCE(EXCLUDED.property, inbound_customer_details.property),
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

    def update_call_status(
        self,
        inbound_call_id: str,
        call_status: str,
        *,
        expected_status: str | None = None,
    ) -> None:
        if call_status not in {
            CallStatus.IN_PROGRESS.value,
            CallStatus.COMPLETED.value,
            CallStatus.FAILED.value,
        }:
            raise StorageError("Invalid inbound call status")
        now = datetime.now(timezone.utc)
        finalized = now if call_status != CallStatus.IN_PROGRESS.value else None

        with db_transaction(self._pool) as conn:
            row = conn.execute(
                "SELECT call_status FROM inbound_calls WHERE inbound_call_id = %s FOR UPDATE",
                (inbound_call_id,),
            ).fetchone()
            if row is None:
                raise KeyError("inbound_call_id")
            current = str(row[0])
            if expected_status is not None and current != expected_status:
                raise StorageError("Call status changed before transition")
            if current not in {CallStatus.IN_PROGRESS.value, call_status}:
                raise StorageError("Terminal call status cannot be changed")
            conn.execute(
                """
                UPDATE inbound_calls
                SET call_status = %s,
                    updated_at = %s,
                    finalized_at = COALESCE(finalized_at, %s)
                WHERE inbound_call_id = %s
                """,
                (call_status, now, finalized, inbound_call_id),
            )

    def get_inbound_call(self, inbound_call_id: str) -> dict[str, Any] | None:
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT call_key, inbound_call_id, auth_id, call_uuid,
                       caller_phone_e164, call_status
                FROM inbound_calls
                WHERE inbound_call_id = %s
                """,
                (inbound_call_id,),
            ).fetchone()
            if row is None:
                return None
            return {
                "call_key": str(row[0]),
                "inbound_call_id": str(row[1]),
                "auth_id": str(row[2]),
                "call_uuid": str(row[3]),
                "caller_phone_e164": str(row[4]),
                "call_status": str(row[5]),
            }

    def get_inbound_call_result_snapshot(
        self, inbound_call_id: str
    ) -> dict[str, Any] | None:
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT c.inbound_call_id, c.caller_phone_e164, c.call_status,
                       c.created_at, d.customer_name, d.customer_place, d.property
                FROM inbound_calls c
                LEFT JOIN inbound_customer_details d ON d.call_key = c.call_key
                WHERE c.inbound_call_id = %s
                """,
                (inbound_call_id,),
            ).fetchone()
            if row is None:
                return None
            return {
                "unique_id": str(row[0]),
                "phone_number": str(row[1]),
                "call_status": str(row[2]),
                "called_at": row[3],
                "customer_name": str(row[4]) if row[4] is not None else None,
                "customer_place": str(row[5]) if row[5] is not None else None,
                "property": str(row[6]) if row[6] is not None else None,
            }

    def get_inbound_call_by_call_key(self, call_key: str) -> dict[str, Any] | None:
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT call_key, inbound_call_id, auth_id, call_uuid,
                       caller_phone_e164, call_status
                FROM inbound_calls
                WHERE call_key = %s
                """,
                (call_key,),
            ).fetchone()
            if row is None:
                return None
            return {
                "call_key": str(row[0]),
                "inbound_call_id": str(row[1]),
                "auth_id": str(row[2]),
                "call_uuid": str(row[3]),
                "caller_phone_e164": str(row[4]),
                "call_status": str(row[5]),
            }

    def reconcile_one_interrupted_call(
        self,
        inbound_call_id: str,
        *,
        reason: str,
    ) -> bool:
        if reason not in {"process_restart", "pending_session_expired"}:
            raise StorageError("Invalid reconciliation reason")
        now = datetime.now(timezone.utc)
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT call_key, call_status
                FROM inbound_calls
                WHERE inbound_call_id = %s
                FOR UPDATE
                """,
                (inbound_call_id,),
            ).fetchone()
            if row is None or str(row[1]) != CallStatus.IN_PROGRESS.value:
                return False
            call_key = str(row[0])
            event_id = hashlib.sha256(
                f"inbound-call-reconcile:{reason}:{call_key}".encode("utf-8")
            ).hexdigest()
            conn.execute(
                """
                INSERT INTO call_lifecycle_events (
                    event_id, call_key, action, previous_status,
                    new_status, reason, occurred_at
                ) VALUES (%s, %s, 'reconcile', %s, %s, %s, %s)
                ON CONFLICT (event_id) DO NOTHING
                """,
                (
                    event_id,
                    call_key,
                    CallStatus.IN_PROGRESS.value,
                    CallStatus.FAILED.value,
                    reason,
                    now,
                ),
            )
            conn.execute(
                """
                UPDATE inbound_calls
                SET call_status = %s,
                    updated_at = %s,
                    finalized_at = COALESCE(finalized_at, %s)
                WHERE call_key = %s
                """,
                (CallStatus.FAILED.value, now, now, call_key),
            )
            return True

    def reconcile_interrupted_calls_returning_ids(
        self,
        *,
        reason: str,
        skip_call_keys: frozenset[str] = frozenset(),
    ) -> list[str]:
        if reason not in {"process_restart", "pending_session_expired"}:
            raise StorageError("Invalid reconciliation reason")
        now = datetime.now(timezone.utc)
        reconciled_ids: list[str] = []
        with db_transaction(self._pool) as conn:
            rows = conn.execute(
                """
                SELECT call_key, inbound_call_id
                FROM inbound_calls
                WHERE call_status = %s
                FOR UPDATE
                """,
                (CallStatus.IN_PROGRESS.value,),
            ).fetchall()
            for raw_call_key, raw_inbound_id in rows:
                call_key = str(raw_call_key)
                if call_key in skip_call_keys:
                    continue
                event_id = hashlib.sha256(
                    f"inbound-call-reconcile:{reason}:{call_key}".encode("utf-8")
                ).hexdigest()
                conn.execute(
                    """
                    INSERT INTO call_lifecycle_events (
                        event_id, call_key, action, previous_status,
                        new_status, reason, occurred_at
                    ) VALUES (%s, %s, 'reconcile', %s, %s, %s, %s)
                    ON CONFLICT (event_id) DO NOTHING
                    """,
                    (
                        event_id,
                        call_key,
                        CallStatus.IN_PROGRESS.value,
                        CallStatus.FAILED.value,
                        reason,
                        now,
                    ),
                )
                conn.execute(
                    """
                    UPDATE inbound_calls
                    SET call_status = %s,
                        updated_at = %s,
                        finalized_at = COALESCE(finalized_at, %s)
                    WHERE call_key = %s
                    """,
                    (CallStatus.FAILED.value, now, now, call_key),
                )
                reconciled_ids.append(str(raw_inbound_id))
        return reconciled_ids

    def reconcile_interrupted_calls(
        self,
        *,
        reason: str,
        skip_call_keys: frozenset[str] = frozenset(),
    ) -> int:
        return len(
            self.reconcile_interrupted_calls_returning_ids(
                reason=reason,
                skip_call_keys=skip_call_keys,
            )
        )


class PostgresCallbackLedgerRepository:
    """PostgreSQL V3 nonce replay protection and callback event deduplication."""

    def __init__(
        self,
        pool: ConnectionPool,
        *,
        nonce_retention_seconds: int = 300,
    ) -> None:
        if not 1 <= nonce_retention_seconds <= 86400:
            raise ValueError("Nonce retention must be between 1 and 86400 seconds")
        self._pool = pool
        self.nonce_retention_seconds = nonce_retention_seconds

    def claim_nonce_hash(
        self,
        nonce_hash: str,
        *,
        received_at: str,
        auth_id: str,
    ) -> bool:
        if not _SHA256_RE.fullmatch(nonce_hash):
            raise StorageError("Nonce hash must be a lowercase SHA-256 digest")
        now = datetime.fromisoformat(received_at.replace("Z", "+00:00"))
        if now.tzinfo is None:
            raise StorageError("received_at must include timezone")
        expiry = now + timedelta(seconds=self.nonce_retention_seconds)

        with db_transaction(self._pool) as conn:
            conn.execute("DELETE FROM callback_nonces WHERE expires_at <= %s", (now,))
            row = conn.execute(
                """
                INSERT INTO callback_nonces (nonce_hash, auth_id, expires_at, claimed_at)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (nonce_hash) DO NOTHING
                RETURNING nonce_hash
                """,
                (nonce_hash, auth_id, expiry, now),
            ).fetchone()
            return row is not None

    def record_verified_callback(
        self,
        event_identity: CallbackEventIdentity,
        *,
        signature_version: str,
        received_at: str,
        nonce_hash: str | None = None,
    ) -> CallbackLedgerClaim:
        if signature_version not in {"V1", "V1+V3"}:
            raise StorageError("Callback event requires V1 signature verification")
        if (signature_version == "V1+V3") != (nonce_hash is not None):
            raise StorageError("V3 signature and nonce digest must be supplied together")
        if nonce_hash is not None and not _SHA256_RE.fullmatch(nonce_hash):
            raise StorageError("Nonce hash must be a lowercase SHA-256 digest")
        now = datetime.fromisoformat(received_at.replace("Z", "+00:00"))
        if now.tzinfo is None:
            raise StorageError("received_at must include timezone")

        identity_fields = (
            event_identity.account_id,
            event_identity.call_uuid,
            event_identity.event,
            event_identity.provider_timestamp,
            event_identity.stream_id,
            event_identity.checkpoint_name,
        )
        if any(
            not isinstance(value, str)
            or any(ord(char) < 32 for char in value)
            or len(value) > 256
            for value in identity_fields
        ):
            raise StorageError("Callback event identity contains invalid fields")
        if not all((event_identity.account_id, event_identity.call_uuid, event_identity.event)):
            raise StorageError("Callback event identity is incomplete")
        if (
            event_identity.family is CallbackEventFamily.STREAM
            and not event_identity.stream_id
        ):
            raise StorageError("Stream callbacks require a documented StreamID")
        if event_identity.family is CallbackEventFamily.STREAM_CHECKPOINT and (
            not event_identity.stream_id or not event_identity.checkpoint_name
        ):
            raise StorageError("Checkpoint callbacks require StreamID and Name")
        if event_identity.family is CallbackEventFamily.CALL and (
            event_identity.stream_id or event_identity.checkpoint_name
        ):
            raise StorageError("Call callbacks cannot contain stream identity fields")
        event_key = hashlib.sha256(
            "\x1f".join((event_identity.family.value, *identity_fields)).encode("utf-8")
        ).hexdigest()

        with db_transaction(self._pool) as conn:
            conn.execute("DELETE FROM callback_nonces WHERE expires_at <= %s", (now,))
            nonce_recorded = False
            if nonce_hash is not None:
                expiry = now + timedelta(seconds=self.nonce_retention_seconds)
                nonce_row = conn.execute(
                    """
                    INSERT INTO callback_nonces (nonce_hash, auth_id, expires_at, claimed_at)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (nonce_hash) DO NOTHING
                    RETURNING nonce_hash
                    """,
                    (nonce_hash, event_identity.account_id, expiry, now),
                ).fetchone()
                if nonce_row is None:
                    return CallbackLedgerClaim(
                        entry_key=event_key,
                        event_inserted=False,
                        nonce_recorded=False,
                        nonce_replayed=True,
                    )
                nonce_recorded = True

            event_row = conn.execute(
                """
                INSERT INTO callback_events (
                    entry_key, event_family, signature_version, auth_id, call_uuid,
                    event, event_timestamp, stream_id, checkpoint_name,
                    state, received_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'received', %s)
                ON CONFLICT (entry_key) DO NOTHING
                RETURNING entry_key
                """,
                (
                    event_key,
                    event_identity.family.value,
                    signature_version,
                    event_identity.account_id,
                    event_identity.call_uuid,
                    event_identity.event,
                    event_identity.provider_timestamp,
                    event_identity.stream_id,
                    event_identity.checkpoint_name,
                    now,
                ),
            ).fetchone()
            return CallbackLedgerClaim(
                entry_key=event_key,
                event_inserted=event_row is not None,
                nonce_recorded=nonce_recorded,
                nonce_replayed=False,
            )

    def mark_event_processed(self, entry_key: str, *, processed_at: str) -> None:
        ts = datetime.fromisoformat(processed_at.replace("Z", "+00:00"))
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                UPDATE callback_events
                SET state = 'processed',
                    processed_at = COALESCE(processed_at, %s)
                WHERE entry_key = %s
                RETURNING entry_key
                """,
                (ts, entry_key),
            ).fetchone()
            if row is None:
                raise KeyError("Callback event ledger entry is unavailable")

    def recover_received_events(self) -> int:
        with db_transaction(self._pool) as conn:
            cur = conn.execute(
                "UPDATE callback_events SET state = 'recoverable' WHERE state = 'received'"
            )
            return cur.rowcount or 0

    def event_state(self, entry_key: str) -> str | None:
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                "SELECT state FROM callback_events WHERE entry_key = %s",
                (entry_key,),
            ).fetchone()
            return str(row[0]) if row is not None else None

    def recoverable_events(self) -> list[dict[str, str]]:
        with db_transaction(self._pool) as conn:
            rows = conn.execute(
                """
                SELECT entry_key, event_family, auth_id, call_uuid, event, received_at
                FROM callback_events
                WHERE state = 'recoverable'
                ORDER BY received_at ASC
                """
            ).fetchall()
            result: list[dict[str, str]] = []
            for entry_key, event_family, auth_id, call_uuid, event, received_at in rows:
                ts = (
                    received_at.astimezone(timezone.utc).isoformat()
                    if isinstance(received_at, datetime)
                    else str(received_at)
                )
                result.append(
                    {
                        "entry_key": str(entry_key),
                        "event_family": str(event_family),
                        "auth_id": str(auth_id),
                        "call_uuid": str(call_uuid),
                        "event": str(event),
                        "received_at": ts,
                    }
                )
            return result


class PostgresCrmSubmissionRepository:
    """PostgreSQL write-ahead state machine for at-most-once CRM submissions."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def begin_submission(
        self,
        *,
        call_key: str,
        call_direction: str,
        unique_id: str,
        mapped_status: str,
    ) -> bool:
        now = datetime.now(timezone.utc)
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                INSERT INTO crm_submissions (
                    call_key, call_direction, unique_id, mapped_status,
                    state, created_at, updated_at
                ) VALUES (%s, %s, %s, %s, 'submitting', %s, %s)
                ON CONFLICT (call_key) DO NOTHING
                RETURNING call_key
                """,
                (call_key, call_direction, unique_id, mapped_status, now, now),
            ).fetchone()
            return row is not None

    def complete_submission(
        self,
        *,
        call_key: str,
        state: str,
        http_status: int | None = None,
        reason: str = "",
        response_unique_id: str | None = None,
        response_call_status: str | None = None,
    ) -> None:
        if state not in {"confirmed_success", "confirmed_rejection", "ambiguous"}:
            raise StorageError("Invalid terminal CRM submission state")
        now = datetime.now(timezone.utc)
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                UPDATE crm_submissions
                SET state = %s,
                    http_status = %s,
                    reason = %s,
                    response_unique_id = %s,
                    response_call_status = %s,
                    updated_at = %s
                WHERE call_key = %s AND state = 'submitting'
                RETURNING call_key
                """,
                (
                    state,
                    http_status,
                    reason,
                    response_unique_id,
                    response_call_status,
                    now,
                    call_key,
                ),
            ).fetchone()
            if row is None:
                raise StorageError("CRM submission is not in submitting state")

    def recover_in_flight_submissions(self) -> int:
        now = datetime.now(timezone.utc)
        with db_transaction(self._pool) as conn:
            cur = conn.execute(
                """
                UPDATE crm_submissions
                SET state = 'ambiguous',
                    reason = 'process_restart_in_flight',
                    updated_at = %s
                WHERE state = 'submitting'
                """,
                (now,),
            )
            return cur.rowcount or 0


class PostgresSuppressionRepository:
    """Opt-out and DNC suppression list replacing the dedicated consent module."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def is_suppressed(self, phone_e164: str) -> bool:
        if not _E164_RE.fullmatch(phone_e164):
            raise StorageError("phone_e164 must be valid E.164")
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                "SELECT 1 FROM suppression_list WHERE phone_e164 = %s",
                (phone_e164,),
            ).fetchone()
            return row is not None

    def suppress(
        self,
        phone_e164: str,
        *,
        source: str,
        reason: str,
        recorded_by: str,
        suppressed_at: datetime | None = None,
    ) -> None:
        if not _E164_RE.fullmatch(phone_e164):
            raise StorageError("phone_e164 must be valid E.164")
        ts = suppressed_at.astimezone(timezone.utc) if suppressed_at else datetime.now(timezone.utc)
        with db_transaction(self._pool) as conn:
            conn.execute(
                """
                INSERT INTO suppression_list (
                    phone_e164, source, reason, suppressed_at, recorded_by
                ) VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (phone_e164) DO UPDATE SET
                    source = EXCLUDED.source,
                    reason = EXCLUDED.reason,
                    suppressed_at = EXCLUDED.suppressed_at,
                    recorded_by = EXCLUDED.recorded_by
                """,
                (phone_e164, source, reason, ts, recorded_by),
            )


_SUBMISSION_TRANSITIONS: dict[str, frozenset[str]] = {
    SubmissionState.PREPARED.value: frozenset(
        {SubmissionState.SUBMITTING.value, SubmissionState.FAILED.value}
    ),
    SubmissionState.SUBMITTING.value: frozenset(
        {
            SubmissionState.QUEUED.value,
            SubmissionState.AMBIGUOUS.value,
            SubmissionState.FAILED.value,
        }
    ),
    SubmissionState.QUEUED.value: frozenset(
        {
            SubmissionState.RECONCILED.value,
            SubmissionState.AMBIGUOUS.value,
            SubmissionState.FAILED.value,
        }
    ),
    SubmissionState.AMBIGUOUS.value: frozenset(
        {SubmissionState.RECONCILED.value, SubmissionState.FAILED.value}
    ),
    SubmissionState.RECONCILED.value: frozenset(),
    SubmissionState.FAILED.value: frozenset(),
}

_CAMPAIGN_TRANSITIONS: dict[str, frozenset[str]] = {
    CampaignState.DRAFT.value: frozenset(
        {
            CampaignState.AUTHORIZED.value,
            CampaignState.REVOKED.value,
            CampaignState.FAILED.value,
        }
    ),
    CampaignState.AUTHORIZED.value: frozenset(
        {
            CampaignState.RUNNING.value,
            CampaignState.PAUSED.value,
            CampaignState.REVOKED.value,
            CampaignState.FAILED.value,
        }
    ),
    CampaignState.RUNNING.value: frozenset(
        {
            CampaignState.PAUSED.value,
            CampaignState.COMPLETED.value,
            CampaignState.REVOKED.value,
            CampaignState.FAILED.value,
        }
    ),
    CampaignState.PAUSED.value: frozenset(
        {
            CampaignState.RUNNING.value,
            CampaignState.COMPLETED.value,
            CampaignState.REVOKED.value,
            CampaignState.FAILED.value,
        }
    ),
    CampaignState.COMPLETED.value: frozenset(),
    CampaignState.REVOKED.value: frozenset(),
    CampaignState.FAILED.value: frozenset(),
}

_OUTBOUND_JOB_STATES = frozenset(
    {
        "pending",
        "dispatched",
        "in_progress",
        "completed",
        "failed",
        "ambiguous_hold",
        "suppressed",
        "cancelled",
    }
)

_OUTBOUND_JOB_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"dispatched", "suppressed", "cancelled"}),
    "dispatched": frozenset(
        {"in_progress", "completed", "failed", "ambiguous_hold", "cancelled"}
    ),
    "in_progress": frozenset({"completed", "failed", "ambiguous_hold"}),
    "ambiguous_hold": frozenset({"completed", "failed", "cancelled"}),
    "completed": frozenset(),
    "failed": frozenset(),
    "suppressed": frozenset(),
    "cancelled": frozenset(),
}


def _utc_now(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if not isinstance(now, datetime) or now.tzinfo is None:
        raise StorageError("Timestamp must be a timezone-aware datetime")
    return now.astimezone(timezone.utc)


class PostgresContactRepository:
    """PostgreSQL repository for outbound campaign contacts (001 contacts table)."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def upsert_contact(
        self,
        *,
        record_id: str,
        phone_e164: str,
        active: bool = True,
        now: datetime | None = None,
    ) -> Contact:
        clean_id = _validate_clean_text(
            record_id, field_name="record_id", max_length=128, required=True
        )
        assert clean_id is not None
        clean_phone = normalize_phone_e164(phone_e164)
        ts = _utc_now(now)

        with db_transaction(self._pool) as conn:
            conflict = conn.execute(
                """
                SELECT record_id
                FROM contacts
                WHERE phone_e164 = %s AND record_id <> %s
                """,
                (clean_phone, clean_id),
            ).fetchone()
            if conflict is not None:
                raise StorageError("phone_e164 is already assigned to another contact")
            conn.execute(
                """
                INSERT INTO contacts (record_id, phone_e164, active, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (record_id) DO UPDATE SET
                    phone_e164 = EXCLUDED.phone_e164,
                    active = EXCLUDED.active,
                    updated_at = EXCLUDED.updated_at
                """,
                (clean_id, clean_phone, bool(active), ts, ts),
            )
        return Contact(record_id=clean_id, phone_e164=clean_phone, active=bool(active))

    def deactivate_contact(
        self,
        record_id: str,
        *,
        now: datetime | None = None,
    ) -> Contact:
        clean_id = _validate_clean_text(
            record_id, field_name="record_id", max_length=128, required=True
        )
        assert clean_id is not None
        ts = _utc_now(now)
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                UPDATE contacts
                SET active = FALSE, updated_at = %s
                WHERE record_id = %s
                RETURNING record_id, phone_e164, active
                """,
                (ts, clean_id),
            ).fetchone()
            if row is None:
                raise KeyError("record_id")
            return Contact(
                record_id=str(row[0]),
                phone_e164=str(row[1]),
                active=bool(row[2]),
            )

    def get_contact(self, record_id: str) -> Contact | None:
        clean_id = _validate_clean_text(
            record_id, field_name="record_id", max_length=128, required=True
        )
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                "SELECT record_id, phone_e164, active FROM contacts WHERE record_id = %s",
                (clean_id,),
            ).fetchone()
            if row is None:
                return None
            return Contact(
                record_id=str(row[0]),
                phone_e164=str(row[1]),
                active=bool(row[2]),
            )

    def get_by_phone(self, phone_e164: str) -> Contact | None:
        clean_phone = normalize_phone_e164(phone_e164)
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                "SELECT record_id, phone_e164, active FROM contacts WHERE phone_e164 = %s",
                (clean_phone,),
            ).fetchone()
            if row is None:
                return None
            return Contact(
                record_id=str(row[0]),
                phone_e164=str(row[1]),
                active=bool(row[2]),
            )

    def list_active_contacts(
        self, *, limit: int = 100, offset: int = 0
    ) -> list[Contact]:
        if limit < 1 or limit > 1000 or offset < 0:
            raise StorageError("Invalid pagination bounds")
        with db_transaction(self._pool) as conn:
            rows = conn.execute(
                """
                SELECT record_id, phone_e164, active
                FROM contacts
                WHERE active = TRUE
                ORDER BY record_id ASC
                LIMIT %s OFFSET %s
                """,
                (limit, offset),
            ).fetchall()
            return [
                Contact(
                    record_id=str(r[0]),
                    phone_e164=str(r[1]),
                    active=bool(r[2]),
                )
                for r in rows
            ]


class PostgresOutboundAttemptRepository:
    """Transactional outbound attempt persistence guarded by contacts and suppression."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def append_outbound_intent_if_allowed(
        self,
        attempt: Mapping[str, str],
        *,
        checked_at: str,
    ) -> dict[str, str]:
        ts = datetime.fromisoformat(checked_at.replace("Z", "+00:00"))
        if ts.tzinfo is None:
            raise StorageError("checked_at must include timezone")
        if attempt.get("call_direction") != CallDirection.OUTBOUND.value:
            raise SuppressionViolationError("Only outbound attempts are permitted")

        with db_transaction(self._pool) as conn:
            contact_row = conn.execute(
                "SELECT phone_e164, active FROM contacts WHERE record_id = %s FOR SHARE",
                (attempt["record_id"],),
            ).fetchone()
            if (
                contact_row is None
                or not bool(contact_row[1])
                or str(contact_row[0]) != attempt["phone_number"]
            ):
                raise SuppressionViolationError("Contact is missing, inactive, or mismatched")

            suppressed = conn.execute(
                "SELECT 1 FROM suppression_list WHERE phone_e164 = %s",
                (attempt["phone_number"],),
            ).fetchone()
            if suppressed is not None:
                raise SuppressionViolationError("Destination phone number is suppressed")

            created_at = datetime.fromisoformat(attempt["created_at"].replace("Z", "+00:00"))
            updated_at = datetime.fromisoformat(attempt["updated_at"].replace("Z", "+00:00"))
            inserted = conn.execute(
                """
                INSERT INTO call_attempts (
                    attempt_id, campaign_id, record_id, phone_number, call_direction,
                    call_status, submission_state, caller_id, suppression_checked_at,
                    provider_request_uuid, ambiguity_reason, reconciliation_status,
                    created_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (attempt_id) DO NOTHING
                RETURNING attempt_id
                """,
                (
                    attempt["attempt_id"],
                    attempt["campaign_id"],
                    attempt["record_id"],
                    attempt["phone_number"],
                    attempt["call_direction"],
                    attempt["call_status"],
                    attempt["submission_state"],
                    attempt["caller_id"],
                    ts,
                    attempt.get("provider_request_uuid", ""),
                    attempt.get("ambiguity_reason", ""),
                    attempt.get("reconciliation_status", ""),
                    created_at,
                    updated_at,
                ),
            ).fetchone()
            if inserted is None:
                raise SuppressionViolationError("Outbound attempt intent already exists")
        result = dict(attempt)
        result["suppression_checked_at"] = checked_at
        return result

    def correlate_provider_uuid(
        self,
        *,
        attempt_id: str,
        provider_request_uuid: str,
        submission_state: str = SubmissionState.QUEUED.value,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        clean_attempt_id = _validate_clean_text(
            attempt_id, field_name="attempt_id", max_length=128, required=True
        )
        clean_uuid = _validate_clean_text(
            provider_request_uuid,
            field_name="provider_request_uuid",
            max_length=128,
            required=True,
        )
        if submission_state not in {
            SubmissionState.QUEUED.value,
            SubmissionState.AMBIGUOUS.value,
            SubmissionState.RECONCILED.value,
        }:
            raise StorageError("Invalid submission_state for provider correlation")
        ts = _utc_now(now)

        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT attempt_id, campaign_id, record_id, phone_number, call_direction,
                       call_status, submission_state, caller_id, suppression_checked_at,
                       provider_request_uuid, ambiguity_reason, reconciliation_status,
                       created_at, updated_at
                FROM call_attempts
                WHERE attempt_id = %s
                FOR UPDATE
                """,
                (clean_attempt_id,),
            ).fetchone()
            if row is None:
                raise KeyError("attempt_id")
            current = self._row_to_dict(row)
            existing_uuid = current["provider_request_uuid"]
            existing_state = current["submission_state"]
            if existing_uuid == clean_uuid and existing_state == submission_state:
                return current
            if existing_uuid and existing_uuid != clean_uuid:
                raise StorageError("Conflicting provider_request_uuid for attempt")
            if existing_state != submission_state and submission_state not in _SUBMISSION_TRANSITIONS.get(
                existing_state, frozenset()
            ):
                raise StorageError("Invalid submission_state transition")

            conn.execute(
                """
                UPDATE call_attempts
                SET provider_request_uuid = %s,
                    submission_state = %s,
                    updated_at = %s
                WHERE attempt_id = %s
                """,
                (clean_uuid, submission_state, ts, clean_attempt_id),
            )
            current["provider_request_uuid"] = clean_uuid
            current["submission_state"] = submission_state
            current["updated_at"] = ts
            return current

    def transition_submission_state(
        self,
        *,
        attempt_id: str,
        new_submission_state: str,
        call_status: str | None = None,
        ambiguity_reason: str | None = None,
        reconciliation_status: str | None = None,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        clean_attempt_id = _validate_clean_text(
            attempt_id, field_name="attempt_id", max_length=128, required=True
        )
        if new_submission_state not in _SUBMISSION_TRANSITIONS:
            raise StorageError("Invalid submission_state")
        if call_status is not None and call_status not in {
            CallStatus.QUEUED.value,
            CallStatus.IN_PROGRESS.value,
            CallStatus.COMPLETED.value,
            CallStatus.FAILED.value,
        }:
            raise StorageError("Invalid call_status for attempt")
        clean_ambiguity = (
            _validate_clean_text(
                ambiguity_reason, field_name="ambiguity_reason", max_length=128, required=False
            )
            or ""
            if ambiguity_reason is not None
            else None
        )
        clean_recon = (
            _validate_clean_text(
                reconciliation_status,
                field_name="reconciliation_status",
                max_length=64,
                required=False,
            )
            or ""
            if reconciliation_status is not None
            else None
        )
        ts = _utc_now(now)

        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT attempt_id, campaign_id, record_id, phone_number, call_direction,
                       call_status, submission_state, caller_id, suppression_checked_at,
                       provider_request_uuid, ambiguity_reason, reconciliation_status,
                       created_at, updated_at
                FROM call_attempts
                WHERE attempt_id = %s
                FOR UPDATE
                """,
                (clean_attempt_id,),
            ).fetchone()
            if row is None:
                raise KeyError("attempt_id")
            current = self._row_to_dict(row)
            cur_sub = current["submission_state"]
            next_call_status = call_status if call_status is not None else current["call_status"]
            next_ambiguity = (
                clean_ambiguity if clean_ambiguity is not None else current["ambiguity_reason"]
            )
            next_recon = (
                clean_recon if clean_recon is not None else current["reconciliation_status"]
            )

            if (
                cur_sub == new_submission_state
                and current["call_status"] == next_call_status
                and current["ambiguity_reason"] == next_ambiguity
                and current["reconciliation_status"] == next_recon
            ):
                return current

            if cur_sub in {SubmissionState.RECONCILED.value, SubmissionState.FAILED.value}:
                raise StorageError("Terminal submission_state cannot be overwritten")
            if cur_sub != new_submission_state and new_submission_state not in _SUBMISSION_TRANSITIONS[cur_sub]:
                raise StorageError("Invalid submission_state transition")

            conn.execute(
                """
                UPDATE call_attempts
                SET submission_state = %s,
                    call_status = %s,
                    ambiguity_reason = %s,
                    reconciliation_status = %s,
                    updated_at = %s
                WHERE attempt_id = %s
                """,
                (
                    new_submission_state,
                    next_call_status,
                    next_ambiguity,
                    next_recon,
                    ts,
                    clean_attempt_id,
                ),
            )
            current["submission_state"] = new_submission_state
            current["call_status"] = next_call_status
            current["ambiguity_reason"] = next_ambiguity
            current["reconciliation_status"] = next_recon
            current["updated_at"] = ts
            return current

    def get_attempt(self, attempt_id: str) -> dict[str, Any] | None:
        clean_id = _validate_clean_text(
            attempt_id, field_name="attempt_id", max_length=128, required=True
        )
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT attempt_id, campaign_id, record_id, phone_number, call_direction,
                       call_status, submission_state, caller_id, suppression_checked_at,
                       provider_request_uuid, ambiguity_reason, reconciliation_status,
                       created_at, updated_at
                FROM call_attempts
                WHERE attempt_id = %s
                """,
                (clean_id,),
            ).fetchone()
            return self._row_to_dict(row) if row is not None else None

    def get_by_provider_request_uuid(
        self, provider_request_uuid: str
    ) -> dict[str, Any] | None:
        clean_uuid = _validate_clean_text(
            provider_request_uuid,
            field_name="provider_request_uuid",
            max_length=128,
            required=True,
        )
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT attempt_id, campaign_id, record_id, phone_number, call_direction,
                       call_status, submission_state, caller_id, suppression_checked_at,
                       provider_request_uuid, ambiguity_reason, reconciliation_status,
                       created_at, updated_at
                FROM call_attempts
                WHERE provider_request_uuid = %s
                """,
                (clean_uuid,),
            ).fetchone()
            return self._row_to_dict(row) if row is not None else None

    @staticmethod
    def _row_to_dict(row: tuple[Any, ...]) -> dict[str, Any]:
        return {
            "attempt_id": str(row[0]),
            "campaign_id": str(row[1]),
            "record_id": str(row[2]),
            "phone_number": str(row[3]),
            "call_direction": str(row[4]),
            "call_status": str(row[5]),
            "submission_state": str(row[6]),
            "caller_id": str(row[7]),
            "suppression_checked_at": row[8],
            "provider_request_uuid": str(row[9]),
            "ambiguity_reason": str(row[10]),
            "reconciliation_status": str(row[11]),
            "created_at": row[12],
            "updated_at": row[13],
        }


class PostgresCampaignRepository:
    """PostgreSQL campaign state and administrator authorization audit."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    @staticmethod
    def _validate_sha256(snapshot_sha256: str) -> str:
        clean = _validate_clean_text(
            snapshot_sha256, field_name="snapshot_sha256", max_length=64, required=True
        )
        assert clean is not None
        if re.fullmatch(r"[0-9a-fA-F]{64}", clean) is None:
            raise StorageError("snapshot_sha256 must be a 64-character hex digest")
        return clean.lower()

    @staticmethod
    def _row_to_record(row: tuple[Any, ...]) -> CampaignRecord:
        return CampaignRecord(
            campaign_id=str(row[0]),
            snapshot_sha256=str(row[1]),
            state=str(row[2]),
            authorization_id=str(row[3]),
            authorized_until=row[4].isoformat() if row[4] is not None else "",
            last_error_code=str(row[5]),
            created_at=row[6].isoformat() if row[6] is not None else "",
            updated_at=row[7].isoformat() if row[7] is not None else "",
            paused_at=row[8].isoformat() if row[8] is not None else "",
            resumed_at=row[9].isoformat() if row[9] is not None else "",
        )

    def create_campaign(
        self,
        *,
        campaign_id: str,
        snapshot_sha256: str,
        now: datetime | None = None,
    ) -> CampaignRecord:
        clean_id = _validate_clean_text(
            campaign_id, field_name="campaign_id", max_length=128, required=True
        )
        assert clean_id is not None
        clean_sha = self._validate_sha256(snapshot_sha256)
        ts = _utc_now(now)

        with db_transaction(self._pool) as conn:
            inserted = conn.execute(
                """
                INSERT INTO campaigns (
                    campaign_id, snapshot_sha256, state, authorization_id,
                    authorized_until, last_error_code, created_at, updated_at,
                    paused_at, resumed_at
                ) VALUES (%s, %s, %s, '', NULL, '', %s, %s, NULL, NULL)
                ON CONFLICT (campaign_id) DO NOTHING
                RETURNING campaign_id, snapshot_sha256, state, authorization_id,
                          authorized_until, last_error_code, created_at, updated_at,
                          paused_at, resumed_at
                """,
                (clean_id, clean_sha, CampaignState.DRAFT.value, ts, ts),
            ).fetchone()
            if inserted is None:
                raise StorageError("Campaign already exists")
            return self._row_to_record(inserted)

    def get_campaign(self, campaign_id: str) -> CampaignRecord | None:
        clean_id = _validate_clean_text(
            campaign_id, field_name="campaign_id", max_length=128, required=True
        )
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT campaign_id, snapshot_sha256, state, authorization_id,
                       authorized_until, last_error_code, created_at, updated_at,
                       paused_at, resumed_at
                FROM campaigns
                WHERE campaign_id = %s
                """,
                (clean_id,),
            ).fetchone()
            return self._row_to_record(row) if row is not None else None

    def update_snapshot(
        self,
        *,
        campaign_id: str,
        snapshot_sha256: str,
        now: datetime | None = None,
    ) -> CampaignRecord:
        clean_id = _validate_clean_text(
            campaign_id, field_name="campaign_id", max_length=128, required=True
        )
        clean_sha = self._validate_sha256(snapshot_sha256)
        ts = _utc_now(now)
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                "SELECT state FROM campaigns WHERE campaign_id = %s FOR UPDATE",
                (clean_id,),
            ).fetchone()
            if row is None:
                raise KeyError("campaign_id")
            if str(row[0]) != CampaignState.DRAFT.value:
                raise StorageError("Campaign snapshot can only be updated while in draft")
            updated = conn.execute(
                """
                UPDATE campaigns
                SET snapshot_sha256 = %s, updated_at = %s
                WHERE campaign_id = %s
                RETURNING campaign_id, snapshot_sha256, state, authorization_id,
                          authorized_until, last_error_code, created_at, updated_at,
                          paused_at, resumed_at
                """,
                (clean_sha, ts, clean_id),
            ).fetchone()
            assert updated is not None
            return self._row_to_record(updated)

    def authorize_campaign(
        self,
        operator_id: str | None,
        *,
        campaign_id: str,
        snapshot_sha256: str,
        expires_at: datetime,
        reason: str,
        policy_version: str = "v1",
        now: datetime | None = None,
    ) -> tuple[CampaignRecord, CampaignAuthorizationAudit]:
        admin = require_operator_actor(operator_id)
        clean_id = _validate_clean_text(
            campaign_id, field_name="campaign_id", max_length=128, required=True
        )
        clean_sha = self._validate_sha256(snapshot_sha256)
        clean_reason = _validate_clean_text(
            reason, field_name="reason", max_length=256, required=True
        )
        clean_policy = _validate_clean_text(
            policy_version, field_name="policy_version", max_length=32, required=True
        )
        assert clean_id is not None and clean_reason is not None and clean_policy is not None
        ts = _utc_now(now)
        exp = _utc_now(expires_at)
        if exp <= ts:
            raise StorageError("Authorization expires_at must be in the future")

        auth_id = f"auth_{uuid4().hex}"
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT snapshot_sha256, state
                FROM campaigns
                WHERE campaign_id = %s
                FOR UPDATE
                """,
                (clean_id,),
            ).fetchone()
            if row is None:
                raise KeyError("campaign_id")
            if str(row[0]) != clean_sha:
                raise StorageError("Campaign snapshot mismatch")
            if str(row[1]) != CampaignState.DRAFT.value:
                raise StorageError("Only draft campaigns can be newly authorized")

            audit = self._insert_audit(
                conn,
                authorization_id=auth_id,
                campaign_id=clean_id,
                snapshot_sha256=clean_sha,
                administrator_id=f"api_backend:{admin}",
                action="authorize",
                occurred_at=ts,
                expires_at=exp,
                reason=clean_reason,
                policy_version=clean_policy,
            )
            updated = conn.execute(
                """
                UPDATE campaigns
                SET state = %s,
                    authorization_id = %s,
                    authorized_until = %s,
                    last_error_code = '',
                    updated_at = %s
                WHERE campaign_id = %s
                RETURNING campaign_id, snapshot_sha256, state, authorization_id,
                          authorized_until, last_error_code, created_at, updated_at,
                          paused_at, resumed_at
                """,
                (CampaignState.AUTHORIZED.value, auth_id, exp, ts, clean_id),
            ).fetchone()
            assert updated is not None
            return self._row_to_record(updated), audit

    def start_campaign(
        self,
        operator_id: str | None,
        *,
        campaign_id: str,
        reason: str,
        policy_version: str = "v1",
        now: datetime | None = None,
    ) -> tuple[CampaignRecord, CampaignAuthorizationAudit]:
        admin = require_operator_actor(operator_id)
        clean_id = _validate_clean_text(
            campaign_id, field_name="campaign_id", max_length=128, required=True
        )
        clean_reason = _validate_clean_text(
            reason, field_name="reason", max_length=256, required=True
        )
        clean_policy = _validate_clean_text(
            policy_version, field_name="policy_version", max_length=32, required=True
        )
        assert clean_id is not None and clean_reason is not None and clean_policy is not None
        ts = _utc_now(now)

        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT snapshot_sha256, state, authorization_id, authorized_until
                FROM campaigns
                WHERE campaign_id = %s
                FOR UPDATE
                """,
                (clean_id,),
            ).fetchone()
            if row is None:
                raise KeyError("campaign_id")
            snap, state, auth_id_cur, auth_until = (
                str(row[0]),
                str(row[1]),
                str(row[2]),
                row[3],
            )
            if state != CampaignState.AUTHORIZED.value or not auth_id_cur or auth_until is None:
                raise StorageError("Campaign must be authorized before starting")
            if _utc_now(auth_until) <= ts:
                raise StorageError("Campaign authorization has expired")

            audit = self._insert_audit(
                conn,
                authorization_id=f"start_{uuid4().hex}",
                campaign_id=clean_id,
                snapshot_sha256=snap,
                administrator_id=f"api_backend:{admin}",
                action="start",
                occurred_at=ts,
                expires_at=_utc_now(auth_until),
                reason=clean_reason,
                policy_version=clean_policy,
            )
            updated = conn.execute(
                """
                UPDATE campaigns
                SET state = %s,
                    last_error_code = '',
                    updated_at = %s
                WHERE campaign_id = %s
                RETURNING campaign_id, snapshot_sha256, state, authorization_id,
                          authorized_until, last_error_code, created_at, updated_at,
                          paused_at, resumed_at
                """,
                (CampaignState.RUNNING.value, ts, clean_id),
            ).fetchone()
            assert updated is not None
            return self._row_to_record(updated), audit

    def pause_campaign(
        self,
        operator_id: str | None,
        *,
        campaign_id: str,
        reason: str,
        policy_version: str = "v1",
        now: datetime | None = None,
    ) -> tuple[CampaignRecord, CampaignAuthorizationAudit]:
        admin = require_operator_actor(operator_id)
        clean_id = _validate_clean_text(
            campaign_id, field_name="campaign_id", max_length=128, required=True
        )
        clean_reason = _validate_clean_text(
            reason, field_name="reason", max_length=256, required=True
        )
        clean_policy = _validate_clean_text(
            policy_version, field_name="policy_version", max_length=32, required=True
        )
        assert clean_id is not None and clean_reason is not None and clean_policy is not None
        ts = _utc_now(now)

        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT snapshot_sha256, state, authorized_until
                FROM campaigns
                WHERE campaign_id = %s
                FOR UPDATE
                """,
                (clean_id,),
            ).fetchone()
            if row is None:
                raise KeyError("campaign_id")
            snap, state, auth_until = str(row[0]), str(row[1]), row[2]
            if state not in {CampaignState.AUTHORIZED.value, CampaignState.RUNNING.value}:
                raise StorageError("Campaign cannot be paused from its current state")
            exp = _utc_now(auth_until) if auth_until is not None else ts
            audit = self._insert_audit(
                conn,
                authorization_id=f"pause_{uuid4().hex}",
                campaign_id=clean_id,
                snapshot_sha256=snap,
                administrator_id=f"api_backend:{admin}",
                action="pause",
                occurred_at=ts,
                expires_at=exp,
                reason=clean_reason,
                policy_version=clean_policy,
            )
            updated = conn.execute(
                """
                UPDATE campaigns
                SET state = %s,
                    paused_at = %s,
                    updated_at = %s
                WHERE campaign_id = %s
                RETURNING campaign_id, snapshot_sha256, state, authorization_id,
                          authorized_until, last_error_code, created_at, updated_at,
                          paused_at, resumed_at
                """,
                (CampaignState.PAUSED.value, ts, ts, clean_id),
            ).fetchone()
            assert updated is not None
            return self._row_to_record(updated), audit

    def resume_campaign(
        self,
        operator_id: str | None,
        *,
        campaign_id: str,
        expires_at: datetime,
        reason: str,
        policy_version: str = "v1",
        now: datetime | None = None,
    ) -> tuple[CampaignRecord, CampaignAuthorizationAudit]:
        admin = require_operator_actor(operator_id)
        clean_id = _validate_clean_text(
            campaign_id, field_name="campaign_id", max_length=128, required=True
        )
        clean_reason = _validate_clean_text(
            reason, field_name="reason", max_length=256, required=True
        )
        clean_policy = _validate_clean_text(
            policy_version, field_name="policy_version", max_length=32, required=True
        )
        assert clean_id is not None and clean_reason is not None and clean_policy is not None
        ts = _utc_now(now)
        exp = _utc_now(expires_at)
        if exp <= ts:
            raise StorageError("Resume expires_at must be in the future")

        auth_id = f"resume_{uuid4().hex}"
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT snapshot_sha256, state
                FROM campaigns
                WHERE campaign_id = %s
                FOR UPDATE
                """,
                (clean_id,),
            ).fetchone()
            if row is None:
                raise KeyError("campaign_id")
            snap, state = str(row[0]), str(row[1])
            if state != CampaignState.PAUSED.value:
                raise StorageError("Only paused campaigns can be resumed")
            audit = self._insert_audit(
                conn,
                authorization_id=auth_id,
                campaign_id=clean_id,
                snapshot_sha256=snap,
                administrator_id=f"api_backend:{admin}",
                action="resume",
                occurred_at=ts,
                expires_at=exp,
                reason=clean_reason,
                policy_version=clean_policy,
            )
            updated = conn.execute(
                """
                UPDATE campaigns
                SET state = %s,
                    authorization_id = %s,
                    authorized_until = %s,
                    resumed_at = %s,
                    last_error_code = '',
                    updated_at = %s
                WHERE campaign_id = %s
                RETURNING campaign_id, snapshot_sha256, state, authorization_id,
                          authorized_until, last_error_code, created_at, updated_at,
                          paused_at, resumed_at
                """,
                (CampaignState.RUNNING.value, auth_id, exp, ts, ts, clean_id),
            ).fetchone()
            assert updated is not None
            return self._row_to_record(updated), audit

    def revoke_campaign(
        self,
        operator_id: str | None,
        *,
        campaign_id: str,
        reason: str,
        policy_version: str = "v1",
        now: datetime | None = None,
    ) -> tuple[CampaignRecord, CampaignAuthorizationAudit, int]:
        admin = require_operator_actor(operator_id)
        clean_id = _validate_clean_text(
            campaign_id, field_name="campaign_id", max_length=128, required=True
        )
        clean_reason = _validate_clean_text(
            reason, field_name="reason", max_length=256, required=True
        )
        clean_policy = _validate_clean_text(
            policy_version, field_name="policy_version", max_length=32, required=True
        )
        assert clean_id is not None and clean_reason is not None and clean_policy is not None
        ts = _utc_now(now)

        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT snapshot_sha256, state
                FROM campaigns
                WHERE campaign_id = %s
                FOR UPDATE
                """,
                (clean_id,),
            ).fetchone()
            if row is None:
                raise KeyError("campaign_id")
            snap, state = str(row[0]), str(row[1])
            if CampaignState.REVOKED.value not in _CAMPAIGN_TRANSITIONS.get(state, frozenset()):
                raise StorageError("Campaign cannot be revoked from its current state")
            audit = self._insert_audit(
                conn,
                authorization_id=f"revoke_{uuid4().hex}",
                campaign_id=clean_id,
                snapshot_sha256=snap,
                administrator_id=f"api_backend:{admin}",
                action="revoke",
                occurred_at=ts,
                expires_at=ts,
                reason=clean_reason,
                policy_version=clean_policy,
            )
            updated = conn.execute(
                """
                UPDATE campaigns
                SET state = %s,
                    authorized_until = %s,
                    updated_at = %s
                WHERE campaign_id = %s
                RETURNING campaign_id, snapshot_sha256, state, authorization_id,
                          authorized_until, last_error_code, created_at, updated_at,
                          paused_at, resumed_at
                """,
                (CampaignState.REVOKED.value, ts, ts, clean_id),
            ).fetchone()
            assert updated is not None
            cancelled = conn.execute(
                """
                UPDATE outbound_jobs
                SET state = 'cancelled', updated_at = %s
                WHERE campaign_id = %s AND state = 'pending'
                """,
                (ts, clean_id),
            )
            return self._row_to_record(updated), audit, cancelled.rowcount or 0

    def cancel_pending_jobs(
        self,
        operator_id: str | None,
        *,
        campaign_id: str,
        now: datetime | None = None,
    ) -> int:
        require_operator_actor(operator_id)
        clean_id = _validate_clean_text(
            campaign_id, field_name="campaign_id", max_length=128, required=True
        )
        ts = _utc_now(now)
        with db_transaction(self._pool) as conn:
            cur = conn.execute(
                """
                UPDATE outbound_jobs
                SET state = 'cancelled', updated_at = %s
                WHERE campaign_id = %s AND state = 'pending'
                """,
                (ts, clean_id),
            )
            return cur.rowcount or 0

    def list_authorization_audits(
        self, campaign_id: str
    ) -> list[CampaignAuthorizationAudit]:
        clean_id = _validate_clean_text(
            campaign_id, field_name="campaign_id", max_length=128, required=True
        )
        with db_transaction(self._pool) as conn:
            rows = conn.execute(
                """
                SELECT authorization_id, campaign_id, snapshot_sha256, administrator_id,
                       action, occurred_at, expires_at, reason, policy_version
                FROM campaign_authorization_audit
                WHERE campaign_id = %s
                ORDER BY occurred_at ASC
                """,
                (clean_id,),
            ).fetchall()
            return [
                CampaignAuthorizationAudit(
                    authorization_id=str(r[0]),
                    campaign_id=str(r[1]),
                    snapshot_sha256=str(r[2]),
                    administrator_id=str(r[3]),
                    action=str(r[4]),
                    occurred_at=r[5].isoformat(),
                    expires_at=r[6].isoformat(),
                    reason=str(r[7]),
                    policy_version=str(r[8]),
                )
                for r in rows
            ]

    @staticmethod
    def _insert_audit(
        conn: Any,
        *,
        authorization_id: str,
        campaign_id: str,
        snapshot_sha256: str,
        administrator_id: str,
        action: str,
        occurred_at: datetime,
        expires_at: datetime,
        reason: str,
        policy_version: str,
    ) -> CampaignAuthorizationAudit:
        conn.execute(
            """
            INSERT INTO campaign_authorization_audit (
                authorization_id, campaign_id, snapshot_sha256, administrator_id,
                action, occurred_at, expires_at, reason, policy_version
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                authorization_id,
                campaign_id,
                snapshot_sha256,
                administrator_id,
                action,
                occurred_at,
                expires_at,
                reason,
                policy_version,
            ),
        )
        return CampaignAuthorizationAudit(
            authorization_id=authorization_id,
            campaign_id=campaign_id,
            snapshot_sha256=snapshot_sha256,
            administrator_id=administrator_id,
            action=action,
            occurred_at=occurred_at.isoformat(),
            expires_at=expires_at.isoformat(),
            reason=reason,
            policy_version=policy_version,
        )

    def recover_after_restart(self, *, now: str) -> int:
        ts = datetime.fromisoformat(now.replace("Z", "+00:00"))
        with db_transaction(self._pool) as conn:
            cur = conn.execute(
                """
                UPDATE campaigns
                SET state = %s,
                    paused_at = %s,
                    updated_at = %s,
                    last_error_code = 'restart_requires_admin_resume'
                WHERE state = %s
                """,
                (CampaignState.PAUSED.value, ts, ts, CampaignState.RUNNING.value),
            )
            return cur.rowcount or 0


class PostgresOutboundJobRepository:
    """PostgreSQL repository for outbound_jobs with FOR UPDATE SKIP LOCKED claiming."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    @staticmethod
    def _row_to_dict(row: tuple[Any, ...]) -> dict[str, Any]:
        return {
            "job_id": str(row[0]),
            "campaign_id": str(row[1]),
            "record_id": str(row[2]),
            "phone_e164": str(row[3]),
            "state": str(row[4]),
            "attempt_count": int(row[5]),
            "last_attempt_id": str(row[6]) if row[6] is not None else None,
            "updated_at": row[7],
        }

    def create_job(
        self,
        *,
        job_id: str,
        campaign_id: str,
        record_id: str,
        phone_e164: str,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        clean_job_id = _validate_clean_text(
            job_id, field_name="job_id", max_length=128, required=True
        )
        clean_campaign_id = _validate_clean_text(
            campaign_id, field_name="campaign_id", max_length=128, required=True
        )
        clean_record_id = _validate_clean_text(
            record_id, field_name="record_id", max_length=128, required=True
        )
        assert clean_job_id and clean_campaign_id and clean_record_id
        clean_phone = normalize_phone_e164(phone_e164)
        ts = _utc_now(now)

        with db_transaction(self._pool) as conn:
            inserted = conn.execute(
                """
                INSERT INTO outbound_jobs (
                    job_id, campaign_id, record_id, phone_e164, state,
                    attempt_count, last_attempt_id, updated_at
                ) VALUES (%s, %s, %s, %s, 'pending', 0, NULL, %s)
                ON CONFLICT (campaign_id, record_id) DO NOTHING
                RETURNING job_id, campaign_id, record_id, phone_e164, state,
                          attempt_count, last_attempt_id, updated_at
                """,
                (clean_job_id, clean_campaign_id, clean_record_id, clean_phone, ts),
            ).fetchone()
            if inserted is None:
                raise StorageError("Duplicate outbound job for campaign and contact")
            return self._row_to_dict(inserted)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        clean_id = _validate_clean_text(
            job_id, field_name="job_id", max_length=128, required=True
        )
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT job_id, campaign_id, record_id, phone_e164, state,
                       attempt_count, last_attempt_id, updated_at
                FROM outbound_jobs
                WHERE job_id = %s
                """,
                (clean_id,),
            ).fetchone()
            return self._row_to_dict(row) if row is not None else None

    def list_pending_jobs(
        self, campaign_id: str, *, limit: int = 100
    ) -> list[dict[str, Any]]:
        clean_campaign = _validate_clean_text(
            campaign_id, field_name="campaign_id", max_length=128, required=True
        )
        if limit < 1 or limit > 1000:
            raise StorageError("Invalid pagination limit")
        with db_transaction(self._pool) as conn:
            rows = conn.execute(
                """
                SELECT job_id, campaign_id, record_id, phone_e164, state,
                       attempt_count, last_attempt_id, updated_at
                FROM outbound_jobs
                WHERE campaign_id = %s AND state = 'pending'
                ORDER BY updated_at ASC, job_id ASC
                LIMIT %s
                """,
                (clean_campaign, limit),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def claim_next_pending_job(
        self, campaign_id: str, *, now: datetime | None = None
    ) -> dict[str, Any] | None:
        clean_campaign = _validate_clean_text(
            campaign_id, field_name="campaign_id", max_length=128, required=True
        )
        ts = _utc_now(now)
        with db_transaction(self._pool) as conn:
            camp = conn.execute(
                """
                SELECT state, authorized_until
                FROM campaigns
                WHERE campaign_id = %s
                FOR SHARE
                """,
                (clean_campaign,),
            ).fetchone()
            if camp is None:
                raise KeyError("campaign_id")
            if str(camp[0]) != CampaignState.RUNNING.value or camp[1] is None or _utc_now(camp[1]) <= ts:
                raise StorageError("Campaign is not running or authorization expired")

            row = conn.execute(
                """
                SELECT job_id, campaign_id, record_id, phone_e164, state,
                       attempt_count, last_attempt_id, updated_at
                FROM outbound_jobs
                WHERE campaign_id = %s AND state = 'pending'
                ORDER BY updated_at ASC, job_id ASC
                FOR UPDATE SKIP LOCKED
                LIMIT 1
                """,
                (clean_campaign,),
            ).fetchone()
            if row is None:
                return None

            job = self._row_to_dict(row)
            contact = conn.execute(
                "SELECT active, phone_e164 FROM contacts WHERE record_id = %s FOR SHARE",
                (job["record_id"],),
            ).fetchone()
            suppressed = conn.execute(
                "SELECT 1 FROM suppression_list WHERE phone_e164 = %s",
                (job["phone_e164"],),
            ).fetchone()
            if (
                contact is None
                or not bool(contact[0])
                or str(contact[1]) != job["phone_e164"]
                or suppressed is not None
            ):
                conn.execute(
                    """
                    UPDATE outbound_jobs
                    SET state = 'suppressed', updated_at = %s
                    WHERE job_id = %s
                    """,
                    (ts, job["job_id"]),
                )
                return None

            updated = conn.execute(
                """
                UPDATE outbound_jobs
                SET state = 'dispatched', updated_at = %s
                WHERE job_id = %s
                RETURNING job_id, campaign_id, record_id, phone_e164, state,
                          attempt_count, last_attempt_id, updated_at
                """,
                (ts, job["job_id"]),
            ).fetchone()
            assert updated is not None
            return self._row_to_dict(updated)

    def associate_attempt(
        self,
        *,
        job_id: str,
        attempt_id: str,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        clean_job = _validate_clean_text(
            job_id, field_name="job_id", max_length=128, required=True
        )
        clean_attempt = _validate_clean_text(
            attempt_id, field_name="attempt_id", max_length=128, required=True
        )
        ts = _utc_now(now)
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                "SELECT state, last_attempt_id FROM outbound_jobs WHERE job_id = %s FOR UPDATE",
                (clean_job,),
            ).fetchone()
            if row is None:
                raise KeyError("job_id")
            if str(row[0]) not in {"dispatched", "in_progress"}:
                raise StorageError("Job must be dispatched or in_progress to associate attempt")
            if row[1] == clean_attempt:
                existing = conn.execute(
                    """
                    SELECT job_id, campaign_id, record_id, phone_e164, state,
                           attempt_count, last_attempt_id, updated_at
                    FROM outbound_jobs WHERE job_id = %s
                    """,
                    (clean_job,),
                ).fetchone()
                assert existing is not None
                return self._row_to_dict(existing)

            updated = conn.execute(
                """
                UPDATE outbound_jobs
                SET attempt_count = attempt_count + 1,
                    last_attempt_id = %s,
                    updated_at = %s
                WHERE job_id = %s
                RETURNING job_id, campaign_id, record_id, phone_e164, state,
                          attempt_count, last_attempt_id, updated_at
                """,
                (clean_attempt, ts, clean_job),
            ).fetchone()
            assert updated is not None
            return self._row_to_dict(updated)

    def transition_job_state(
        self,
        *,
        job_id: str,
        new_state: str,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        clean_job = _validate_clean_text(
            job_id, field_name="job_id", max_length=128, required=True
        )
        if new_state not in _OUTBOUND_JOB_STATES:
            raise StorageError("Invalid outbound_jobs state")
        ts = _utc_now(now)
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT job_id, campaign_id, record_id, phone_e164, state,
                       attempt_count, last_attempt_id, updated_at
                FROM outbound_jobs
                WHERE job_id = %s
                FOR UPDATE
                """,
                (clean_job,),
            ).fetchone()
            if row is None:
                raise KeyError("job_id")
            current = self._row_to_dict(row)
            if current["state"] == new_state:
                return current
            if new_state not in _OUTBOUND_JOB_TRANSITIONS.get(current["state"], frozenset()):
                raise StorageError("Invalid outbound_jobs state transition")
            updated = conn.execute(
                """
                UPDATE outbound_jobs
                SET state = %s, updated_at = %s
                WHERE job_id = %s
                RETURNING job_id, campaign_id, record_id, phone_e164, state,
                          attempt_count, last_attempt_id, updated_at
                """,
                (new_state, ts, clean_job),
            ).fetchone()
            assert updated is not None
            return self._row_to_dict(updated)

    def enter_ambiguous_hold(
        self, *, job_id: str, now: datetime | None = None
    ) -> dict[str, Any]:
        return self.transition_job_state(
            job_id=job_id, new_state="ambiguous_hold", now=now
        )

    def mark_suppressed(
        self, *, job_id: str, now: datetime | None = None
    ) -> dict[str, Any]:
        return self.transition_job_state(
            job_id=job_id, new_state="suppressed", now=now
        )

    def cancel_job(
        self, *, job_id: str, now: datetime | None = None
    ) -> dict[str, Any]:
        return self.transition_job_state(
            job_id=job_id, new_state="cancelled", now=now
        )


def _validate_clean_text(
    value: str | None,
    *,
    field_name: str,
    max_length: int,
    required: bool,
) -> str | None:
    if value is None:
        if required:
            raise StorageError(f"Field {field_name} is required")
        return None
    if not isinstance(value, str):
        raise StorageError(f"Field {field_name} must be a string")
    normalized = value.strip()
    if not normalized:
        if required:
            raise StorageError(f"Field {field_name} is required")
        return None
    if any(ord(char) < 32 or ord(char) == 127 for char in normalized):
        raise StorageError(f"Field {field_name} contains a control character")
    if len(normalized) > max_length:
        raise StorageError(f"Field {field_name} exceeds allowed length")
    return normalized


OUTBOUND_CONTACTS_NOTIFY_CHANNEL = "outbound_contacts_inserted"


def notify_outbound_contact_inserted(
    pool: ConnectionPool,
    *,
    unique_id: str,
    channel: str = OUTBOUND_CONTACTS_NOTIFY_CHANNEL,
) -> None:
    """Emit a post-commit PostgreSQL NOTIFY event for an outbound contact change."""
    payload = json.dumps(
        {
            "event": "outbound_contact_inserted",
            "unique_id": unique_id,
        },
        separators=(",", ":"),
    )
    with db_transaction(pool) as conn:
        conn.execute("SELECT pg_notify(%s, %s)", (channel, payload))


class PostgresOutboundContactsRepository:
    """PostgreSQL repository for the outbound_contacts business table."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def upsert_contact(
        self,
        *,
        unique_id: str,
        name: str,
        mobile_number: str,
    ) -> dict[str, str]:
        clean_id = _validate_clean_text(
            unique_id, field_name="unique_id", max_length=128, required=True
        )
        clean_name = _validate_clean_text(
            name, field_name="name", max_length=120, required=True
        )
        clean_phone = normalize_phone_e164(mobile_number)
        assert clean_id is not None and clean_name is not None

        with db_transaction(self._pool) as conn:
            conn.execute(
                """
                INSERT INTO outbound_contacts (unique_id, name, mobile_number)
                VALUES (%s, %s, %s)
                ON CONFLICT (unique_id) DO UPDATE SET
                    name = EXCLUDED.name,
                    mobile_number = EXCLUDED.mobile_number
                """,
                (clean_id, clean_name, clean_phone),
            )
        return {
            "unique_id": clean_id,
            "name": clean_name,
            "mobile_number": clean_phone,
        }

    def notify_contact_inserted(
        self,
        *,
        unique_id: str,
        channel: str = OUTBOUND_CONTACTS_NOTIFY_CHANNEL,
    ) -> None:
        """Emit a post-commit PostgreSQL NOTIFY event for the given contact ID."""
        notify_outbound_contact_inserted(
            self._pool,
            unique_id=unique_id,
            channel=channel,
        )

    def get_by_unique_id(self, unique_id: str) -> dict[str, str] | None:
        clean_id = _validate_clean_text(
            unique_id, field_name="unique_id", max_length=128, required=True
        )
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT unique_id, name, mobile_number
                FROM outbound_contacts
                WHERE unique_id = %s
                """,
                (clean_id,),
            ).fetchone()
            if row is None:
                return None
            return {
                "unique_id": str(row[0]),
                "name": str(row[1]),
                "mobile_number": str(row[2]),
            }

    def list_by_mobile_number(self, mobile_number: str) -> list[dict[str, str]]:
        clean_phone = normalize_phone_e164(mobile_number)
        with db_transaction(self._pool) as conn:
            rows = conn.execute(
                """
                SELECT unique_id, name, mobile_number
                FROM outbound_contacts
                WHERE mobile_number = %s
                ORDER BY unique_id ASC
                """,
                (clean_phone,),
            ).fetchall()
            return [
                {
                    "unique_id": str(row[0]),
                    "name": str(row[1]),
                    "mobile_number": str(row[2]),
                }
                for row in rows
            ]

    def get_by_mobile_number(self, mobile_number: str) -> dict[str, str] | None:
        matches = self.list_by_mobile_number(mobile_number)
        if not matches:
            return None
        return matches[0]

    def list_contacts(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, str]]:
        if limit < 1 or limit > 1000 or offset < 0:
            raise StorageError("Invalid pagination bounds")
        with db_transaction(self._pool) as conn:
            rows = conn.execute(
                """
                SELECT unique_id, name, mobile_number
                FROM outbound_contacts
                ORDER BY unique_id ASC
                LIMIT %s OFFSET %s
                """,
                (limit, offset),
            ).fetchall()
            return [
                {
                    "unique_id": str(r[0]),
                    "name": str(r[1]),
                    "mobile_number": str(r[2]),
                }
                for r in rows
            ]


def _allocate_outbound_result_id_on_conn(
    conn: Any,
    *,
    occurred_at: datetime | None = None,
) -> str:
    now_utc = (
        occurred_at.astimezone(timezone.utc)
        if occurred_at is not None
        else datetime.now(timezone.utc)
    )
    if occurred_at is not None and occurred_at.tzinfo is None:
        raise SequenceReferenceInvalidError("occurred_at must be timezone-aware")
    ist_dt = now_utc.astimezone(IST)
    datetime(ist_dt.year, ist_dt.month, ist_dt.day, tzinfo=IST)

    current = conn.execute(
        """
        SELECT last_seq
        FROM outbound_sequence_state
        WHERE sequence_name = %s
        FOR UPDATE
        """,
        (OUTBOUND_SEQUENCE_NAME,),
    ).fetchone()
    if current is None:
        raise SequenceNotInitializedError(
            "Outbound result sequence is not initialized; administrator bootstrap is required"
        )
    row = conn.execute(
        """
        UPDATE outbound_sequence_state
        SET last_seq = last_seq + 1,
            updated_at = %s
        WHERE sequence_name = %s AND last_seq < %s
        RETURNING last_seq
        """,
        (
            now_utc,
            OUTBOUND_SEQUENCE_NAME,
            Decimal(MAX_SEQUENCE_NUMBER),
        ),
    ).fetchone()
    if row is None:
        raise SequenceExhaustedError(
            "Outbound result sequence reached its operational limit"
        )
    seq = _to_int_seq(row[0])
    assert seq is not None and seq >= 1
    return f"OUT-{ist_dt.day:02d}{ist_dt.month:02d}-{seq:04d}"



class PostgresCallResultsRepository:
    """PostgreSQL repository for the append-only call_results business table."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def bootstrap_outbound_sequence(
        self,
        operator_id: str | None,
        *,
        approved_seed: int,
        reason: str,
    ) -> int:
        """Explicitly initialize the global outbound result sequence once."""
        admin = require_operator_actor(operator_id)
        if not isinstance(reason, str) or not reason.strip():
            raise SequenceReferenceInvalidError("Bootstrap reason is required")
        if (
            isinstance(approved_seed, bool)
            or not isinstance(approved_seed, int)
            or approved_seed < 0
            or approved_seed > MAX_SEQUENCE_NUMBER
        ):
            raise SequenceReferenceInvalidError(
                "approved_seed must be a non-negative integer within operational limit"
            )

        now_utc = datetime.now(timezone.utc)
        clean_reason = reason.strip()[:256]
        with db_transaction(self._pool) as conn:
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended('outbound_sequence_bootstrap', 0))"
            )
            existing = conn.execute(
                """
                SELECT last_seq
                FROM outbound_sequence_state
                WHERE sequence_name = %s
                FOR UPDATE
                """,
                (OUTBOUND_SEQUENCE_NAME,),
            ).fetchone()
            if existing is not None:
                raise SequenceAlreadyInitializedError(
                    "Outbound result sequence is already initialized"
                )
            conn.execute(
                """
                INSERT INTO outbound_sequence_state (
                    sequence_name, last_seq, initialized_at, updated_at
                ) VALUES (%s, %s, %s, %s)
                """,
                (
                    OUTBOUND_SEQUENCE_NAME,
                    Decimal(approved_seed),
                    now_utc,
                    now_utc,
                ),
            )
            audit_id = hashlib.sha256(
                f"bootstrap:{OUTBOUND_SEQUENCE_NAME}:{approved_seed}:{now_utc.isoformat()}:{uuid4().hex}".encode(
                    "utf-8"
                )
            ).hexdigest()
            conn.execute(
                """
                INSERT INTO sequence_bootstrap_audit (
                    audit_id,
                    sequence_name,
                    action,
                    approved_seed,
                    previous_seq,
                    new_seq,
                    approver_issuer,
                    approver_subject,
                    reason,
                    occurred_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    audit_id,
                    OUTBOUND_SEQUENCE_NAME,
                    "initial_seed",
                    Decimal(approved_seed),
                    None,
                    Decimal(approved_seed),
                    "api_backend",
                    admin,
                    clean_reason,
                    now_utc,
                ),
            )
        return approved_seed

    def allocate_outbound_result_id(
        self,
        *,
        occurred_at: datetime | None = None,
    ) -> str:
        with db_transaction(self._pool) as conn:
            return _allocate_outbound_result_id_on_conn(
                conn, occurred_at=occurred_at
            )

    def record_call_result(
        self,
        *,
        unique_id: str,
        phone_number: str,
        call_direction: str,
        call_status: str,
        called_at: datetime,
        customer_name: str | None = None,
        customer_place: str | None = None,
        property: str | None = None,
        contact_unique_id: str | None = None,
    ) -> dict[str, Any]:
        clean_id = _validate_clean_text(
            unique_id, field_name="unique_id", max_length=64, required=True
        )
        assert clean_id is not None
        if call_direction not in {
            CallDirection.INBOUND.value,
            CallDirection.OUTBOUND.value,
        }:
            raise StorageError("Invalid call_direction")
        if call_direction == CallDirection.INBOUND.value:
            if _INBOUND_ID_RE.fullmatch(clean_id) is None:
                raise StorageError("Inbound call_results.unique_id must use INC-DDMM-NNNN... format")
        else:
            is_track_a_id = _OUTBOUND_ID_RE.fullmatch(clean_id) is not None
            is_mobile_id = _MOBILE_OUTBOUND_ID_RE.fullmatch(clean_id) is not None
            if not (is_track_a_id or is_mobile_id):
                raise StorageError(
                    "Outbound call_results.unique_id must use OUT-DDMM-NNNN... or MBT-DDMM-NNNN... format"
                )
            if is_track_a_id and contact_unique_id is not None and clean_id == contact_unique_id.strip():
                raise StorageError(
                    "call_results.unique_id must never reuse outbound_contacts.unique_id"
                )

        if call_status not in _CALL_RESULT_STATUSES:
            raise StorageError("Invalid call_status")
        if not isinstance(called_at, datetime) or called_at.tzinfo is None:
            raise StorageError("called_at must be a timezone-aware datetime")

        clean_phone = normalize_phone_e164(phone_number)
        clean_name = _validate_clean_text(
            customer_name, field_name="customer_name", max_length=120, required=False
        )
        clean_place = _validate_clean_text(
            customer_place, field_name="customer_place", max_length=160, required=False
        )
        clean_property = _validate_clean_text(
            property, field_name="property", max_length=16, required=False
        )
        if clean_property is not None and clean_property not in {"rental", "own"}:
            raise StorageError("property must be rental, own, or null")

        called_utc = called_at.astimezone(timezone.utc)
        with db_transaction(self._pool) as conn:
            inserted = conn.execute(
                """
                INSERT INTO call_results (
                    unique_id, phone_number, call_direction, call_status,
                    customer_name, customer_place, property, called_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (unique_id) DO NOTHING
                RETURNING unique_id
                """,
                (
                    clean_id,
                    clean_phone,
                    call_direction,
                    call_status,
                    clean_name,
                    clean_place,
                    clean_property,
                    called_utc,
                ),
            ).fetchone()
            if inserted is None:
                raise StorageError(
                    "Duplicate call_results.unique_id rejected; previous rows cannot be overwritten"
                )
        return {
            "unique_id": clean_id,
            "phone_number": clean_phone,
            "call_direction": call_direction,
            "call_status": call_status,
            "customer_name": clean_name,
            "customer_place": clean_place,
            "property": clean_property,
            "called_at": called_utc,
        }

    def finalize_inbound_result(
        self,
        *,
        unique_id: str,
        phone_number: str,
        call_status: str,
        called_at: datetime,
        customer_name: str | None = None,
        customer_place: str | None = None,
        property: str | None = None,
    ) -> dict[str, Any]:
        """Idempotently persist a finalized inbound call_results row without overwriting conflicts."""
        with db_transaction(self._pool) as conn:
            return _finalize_inbound_result_on_conn(
                conn,
                unique_id=unique_id,
                phone_number=phone_number,
                call_status=call_status,
                called_at=called_at,
                customer_name=customer_name,
                customer_place=customer_place,
                property=property,
            )

    def list_by_phone_number(self, phone_number: str) -> list[dict[str, Any]]:
        clean_phone = normalize_phone_e164(phone_number)
        with db_transaction(self._pool) as conn:
            rows = conn.execute(
                """
                SELECT unique_id, phone_number, call_direction, call_status,
                       customer_name, customer_place, property, called_at
                FROM call_results
                WHERE phone_number = %s
                ORDER BY called_at DESC
                """,
                (clean_phone,),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def count_and_latest_by_phone(
        self, phone_number: str
    ) -> tuple[int, dict[str, Any] | None]:
        rows = self.list_by_phone_number(phone_number)
        if not rows:
            return 0, None
        return len(rows), rows[0]

    def list_call_results(
        self,
        *,
        call_direction: str | None = None,
        call_status: str | None = None,
        phone_number: str | None = None,
        unique_id: str | None = None,
        call_source: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        if limit < 1 or limit > 500 or offset < 0:
            raise StorageError("Invalid pagination bounds")
        clauses: list[str] = []
        params: list[Any] = []
        if call_direction is not None:
            if call_direction not in {
                CallDirection.INBOUND.value,
                CallDirection.OUTBOUND.value,
            }:
                raise StorageError("Invalid call_direction filter")
            clauses.append("call_direction = %s")
            params.append(call_direction)
        if call_status is not None:
            if call_status not in _CALL_RESULT_STATUSES:
                raise StorageError("Invalid call_status filter")
            clauses.append("call_status = %s")
            params.append(call_status)
        if phone_number is not None:
            clauses.append("phone_number = %s")
            params.append(normalize_phone_e164(phone_number))
        if unique_id is not None:
            clean_uid = _validate_clean_text(
                unique_id, field_name="unique_id", max_length=64, required=True
            )
            clauses.append("unique_id = %s")
            params.append(clean_uid)
        if call_source is not None:
            source_prefixes = {
                "inbound": "INC-%",
                "track_a": "OUT-%",
                "mobile": "MBT-%",
            }
            prefix_like = source_prefixes.get(call_source.strip().casefold())
            if prefix_like is None:
                raise StorageError("Invalid call_source filter")
            clauses.append("unique_id LIKE %s")
            params.append(prefix_like)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT unique_id, phone_number, call_direction, call_status,
                   customer_name, customer_place, property, called_at
            FROM call_results
            {where_sql}
            ORDER BY called_at DESC, unique_id DESC
            LIMIT %s OFFSET %s
        """
        params.extend((limit, offset))
        with db_transaction(self._pool) as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [self._row_to_dict(r) for r in rows]

    @staticmethod
    def _row_to_dict(row: tuple[Any, ...]) -> dict[str, Any]:
        return {
            "unique_id": str(row[0]),
            "phone_number": str(row[1]),
            "call_direction": str(row[2]),
            "call_status": str(row[3]),
            "customer_name": str(row[4]) if row[4] is not None else None,
            "customer_place": str(row[5]) if row[5] is not None else None,
            "property": str(row[6]) if row[6] is not None else None,
            "called_at": row[7],
        }


def _finalize_inbound_result_on_conn(
    conn: Any,
    *,
    unique_id: str,
    phone_number: str,
    call_status: str,
    called_at: datetime,
    customer_name: str | None = None,
    customer_place: str | None = None,
    property: str | None = None,
) -> dict[str, Any]:
    """Idempotently persist a finalized inbound call_results row on an active connection."""
    clean_id = _validate_clean_text(
        unique_id, field_name="unique_id", max_length=64, required=True
    )
    assert clean_id is not None
    if _INBOUND_ID_RE.fullmatch(clean_id) is None:
        raise StorageError("Inbound call_results.unique_id must use INC-DDMM-NNNN... format")
    if call_status not in _CALL_RESULT_STATUSES:
        raise StorageError("Invalid call_status")
    if not isinstance(called_at, datetime) or called_at.tzinfo is None:
        raise StorageError("called_at must be a timezone-aware datetime")

    clean_phone = normalize_phone_e164(phone_number)
    clean_name = _validate_clean_text(
        customer_name, field_name="customer_name", max_length=120, required=False
    )
    clean_place = _validate_clean_text(
        customer_place, field_name="customer_place", max_length=160, required=False
    )
    clean_property = _validate_clean_text(
        property, field_name="property", max_length=16, required=False
    )
    if clean_property is not None and clean_property not in {"rental", "own"}:
        raise StorageError("property must be rental, own, or null")
    called_utc = called_at.astimezone(timezone.utc)

    inserted = conn.execute(
        """
        INSERT INTO call_results (
            unique_id, phone_number, call_direction, call_status,
            customer_name, customer_place, property, called_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (unique_id) DO NOTHING
        RETURNING unique_id
        """,
        (
            clean_id,
            clean_phone,
            CallDirection.INBOUND.value,
            call_status,
            clean_name,
            clean_place,
            clean_property,
            called_utc,
        ),
    ).fetchone()
    if inserted is not None:
        return {
            "unique_id": clean_id,
            "phone_number": clean_phone,
            "call_direction": CallDirection.INBOUND.value,
            "call_status": call_status,
            "customer_name": clean_name,
            "customer_place": clean_place,
            "property": clean_property,
            "called_at": called_utc,
        }

    existing_row = conn.execute(
        """
        SELECT unique_id, phone_number, call_direction, call_status,
               customer_name, customer_place, property, called_at
        FROM call_results
        WHERE unique_id = %s
        """,
        (clean_id,),
    ).fetchone()
    if existing_row is None:
        raise StorageError("Unable to read existing finalized call_results row")
    existing = PostgresCallResultsRepository._row_to_dict(existing_row)
    existing_called_at = existing["called_at"]
    if isinstance(existing_called_at, datetime) and existing_called_at.tzinfo is not None:
        existing_called_utc = existing_called_at.astimezone(timezone.utc)
    else:
        existing_called_utc = existing_called_at
    if (
        existing["phone_number"] != clean_phone
        or existing["call_direction"] != CallDirection.INBOUND.value
        or existing["call_status"] != call_status
        or existing["customer_name"] != clean_name
        or existing["customer_place"] != clean_place
        or existing["property"] != clean_property
        or existing_called_utc != called_utc
    ):
        raise StorageError(
            "Existing finalized call_results row conflicts with new finalization"
        )
    return existing


def _validate_customer_details_changes(
    *,
    customer_name: str | None = None,
    customer_place: str | None = None,
    property: str | None = None,
) -> dict[str, str]:
    changes: dict[str, str] = {}
    for field_name, value in (
        ("customer_name", customer_name),
        ("customer_place", customer_place),
        ("property", property),
    ):
        if value is None:
            continue
        if not isinstance(value, str):
            raise StorageError(f"Field {field_name} must be a string")
        normalized = value.strip()
        if not normalized:
            continue
        if any(ord(char) < 32 or ord(char) == 127 for char in normalized):
            raise StorageError(f"Field {field_name} contains a control character")
        if field_name == "customer_name" and len(normalized) > 120:
            raise StorageError("customer_name exceeds allowed length")
        if field_name == "customer_place" and len(normalized) > 160:
            raise StorageError("customer_place exceeds allowed length")
        if field_name == "property" and normalized not in {"rental", "own"}:
            raise StorageError("property must be rental or own")
        changes[field_name] = normalized
    return changes


class PostgresDedicatedInboundCallRepository:
    """Dedicated-schema (002) inbound call store and atomic INC-DDMM-NNNN... allocator."""

    def __init__(
        self,
        pool: ConnectionPool,
        checkpoint: IndependentSequenceCheckpoint,
    ) -> None:
        self._pool = pool
        self._checkpoint = checkpoint

    @staticmethod
    def _max_existing_inbound_seq(conn: Any) -> int:
        row = conn.execute(
            """
            SELECT GREATEST(
                COALESCE((
                    SELECT MAX(
                        SUBSTRING(call_result_unique_id FROM '^INC-[0-9]{4}-([0-9]+)$')::NUMERIC(38, 0)
                    )
                    FROM active_calls
                    WHERE call_direction = 'inbound'
                ), 0),
                COALESCE((
                    SELECT MAX(
                        SUBSTRING(unique_id FROM '^INC-[0-9]{4}-([0-9]+)$')::NUMERIC(38, 0)
                    )
                    FROM call_results
                    WHERE call_direction = 'inbound'
                ), 0)
            )
            """
        ).fetchone()
        return _to_int_seq(row[0] if row else None) or 0

    def bootstrap_sequence(
        self,
        operator_id: str | None,
        *,
        approved_seed: int | None = None,
        planle_reference_id: str | None = None,
        planle_reference_timestamp: datetime | None = None,
        reason: str,
    ) -> int:
        admin = require_operator_actor(operator_id)
        if not isinstance(reason, str) or not reason.strip():
            raise SequenceReferenceInvalidError("Bootstrap reason is required")
        if approved_seed is None and planle_reference_id is None:
            raise SequenceReferenceInvalidError(
                "Explicit approved_seed or verified PlanLe reference is required"
            )

        candidates: list[int] = []
        action = "initial_seed"
        reference_source = "admin_seed"
        if approved_seed is not None:
            if type(approved_seed) is not int or not 0 <= approved_seed <= MAX_SEQUENCE_NUMBER:
                raise SequenceReferenceInvalidError("approved_seed is out of range")
            candidates.append(approved_seed)
        if planle_reference_id is not None:
            if planle_reference_timestamp is None:
                raise SequenceReferenceInvalidError(
                    "planle_reference_timestamp is required to establish year"
                )
            _, ref_seq = parse_inbound_call_id(
                planle_reference_id,
                reference_timestamp=planle_reference_timestamp,
            )
            candidates.append(ref_seq)
            action = "planle_bootstrap"
            reference_source = "planle_reference"

        initial_seq = max(candidates)
        approved_seed_record = approved_seed if approved_seed is not None else initial_seq
        now = datetime.now(timezone.utc)
        audit_id = hashlib.sha256(
            f"bootstrap:{SEQUENCE_NAME}:{initial_seq}:{now.isoformat()}".encode("utf-8")
        ).hexdigest()

        with db_transaction(self._pool) as conn:
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                ("inbound_sequence_bootstrap",),
            )
            existing = conn.execute(
                "SELECT last_seq FROM inbound_sequence_state WHERE sequence_name = %s",
                (SEQUENCE_NAME,),
            ).fetchone()
            if existing is not None:
                raise SequenceAlreadyInitializedError(
                    "Inbound sequence is already initialized"
                )

            max_calls_seq = self._max_existing_inbound_seq(conn)
            if initial_seq < max_calls_seq:
                raise SequenceRecoveryRequiredError(
                    "Bootstrap seed is lower than existing inbound call history"
                )

            ckpt_seq = self._checkpoint.read_high_water_mark()
            if ckpt_seq is not None and initial_seq < ckpt_seq:
                raise SequenceRecoveryRequiredError(
                    "Bootstrap seed is lower than independent sequence checkpoint"
                )

            conn.execute(
                """
                INSERT INTO inbound_sequence_state (
                    sequence_name, last_seq, last_reference_id,
                    reference_source, initialized_at, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    SEQUENCE_NAME,
                    Decimal(initial_seq),
                    planle_reference_id,
                    reference_source,
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO sequence_bootstrap_audit (
                    audit_id, sequence_name, action, approved_seed,
                    previous_seq, new_seq, approver_issuer, approver_subject,
                    reason, occurred_at
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    audit_id,
                    SEQUENCE_NAME,
                    action,
                    Decimal(approved_seed_record),
                    None,
                    Decimal(initial_seq),
                    "api_backend",
                    admin,
                    reason.strip(),
                    now,
                ),
            )
            self._checkpoint.advance_to(initial_seq, occurred_at=now)
        return initial_seq

    def verify_and_recover_sequence(
        self,
        operator_id: str | None = None,
        *,
        reason: str | None = None,
        planle_reference_id: str | None = None,
        planle_reference_timestamp: datetime | None = None,
    ) -> int:
        planle_seq: int | None = None
        if planle_reference_id is not None:
            if planle_reference_timestamp is None:
                raise SequenceReferenceInvalidError(
                    "planle_reference_timestamp is required"
                )
            _, planle_seq = parse_inbound_call_id(
                planle_reference_id,
                reference_timestamp=planle_reference_timestamp,
            )

        with db_transaction(self._pool) as conn:
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                ("inbound_sequence_bootstrap",),
            )
            row = conn.execute(
                "SELECT last_seq FROM inbound_sequence_state WHERE sequence_name = %s FOR UPDATE",
                (SEQUENCE_NAME,),
            ).fetchone()
            if row is None:
                raise SequenceNotInitializedError(
                    "Inbound sequence has not been explicitly initialized"
                )
            pg_seq = _to_int_seq(row[0])
            assert pg_seq is not None

            max_calls_seq = self._max_existing_inbound_seq(conn)
            ckpt_seq = self._checkpoint.read_high_water_mark()

            consistent = (
                ckpt_seq is not None
                and pg_seq >= max_calls_seq
                and pg_seq >= ckpt_seq
                and (planle_seq is None or pg_seq >= planle_seq)
            )
            if consistent:
                if planle_seq is not None and planle_seq < pg_seq:
                    now = datetime.now(timezone.utc)
                    event_id = hashlib.sha256(
                        f"planle-behind:{pg_seq}:{planle_seq}:{now.isoformat()}".encode("utf-8")
                    ).hexdigest()
                    conn.execute(
                        """
                        INSERT INTO call_lifecycle_events (
                            event_id, call_key, action, previous_status,
                            new_status, reason, occurred_at
                        ) VALUES (%s, NULL, 'sequence_audit', %s, %s, %s, %s)
                        ON CONFLICT (event_id) DO NOTHING
                        """,
                        (
                            event_id,
                            str(planle_seq),
                            str(pg_seq),
                            "planle_behind_high_water_mark",
                            now,
                        ),
                    )
                return pg_seq

            if operator_id is None:
                raise SequenceRecoveryRequiredError(
                    "Sequence history is inconsistent or checkpoint is missing; operator recovery is required"
                )
            admin = require_operator_actor(operator_id)
            if not isinstance(reason, str) or not reason.strip():
                raise SequenceReferenceInvalidError("Recovery reason is required")

            target_seq = max(
                pg_seq,
                max_calls_seq,
                ckpt_seq if ckpt_seq is not None else 0,
                planle_seq if planle_seq is not None else 0,
            )
            if target_seq > MAX_SEQUENCE_NUMBER:
                raise SequenceExhaustedError(
                    "Recovered sequence exceeds operational limit"
                )
            now = datetime.now(timezone.utc)
            audit_id = hashlib.sha256(
                f"recover:{SEQUENCE_NAME}:{pg_seq}:{target_seq}:{now.isoformat()}".encode("utf-8")
            ).hexdigest()
            conn.execute(
                """
                UPDATE inbound_sequence_state
                SET last_seq = %s, updated_at = %s
                WHERE sequence_name = %s
                """,
                (Decimal(target_seq), now, SEQUENCE_NAME),
            )
            conn.execute(
                """
                INSERT INTO sequence_bootstrap_audit (
                    audit_id, sequence_name, action, approved_seed,
                    previous_seq, new_seq, approver_issuer, approver_subject,
                    reason, occurred_at
                ) VALUES (%s, %s, 'admin_recovery', %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    audit_id,
                    SEQUENCE_NAME,
                    Decimal(target_seq),
                    Decimal(pg_seq),
                    Decimal(target_seq),
                    "api_backend",
                    admin,
                    reason.strip(),
                    now,
                ),
            )
            self._checkpoint.advance_to(target_seq, occurred_at=now)
            return target_seq

    def allocate_or_get_inbound_id(
        self,
        *,
        auth_id: str,
        call_uuid: str,
        caller_phone_e164: str,
        occurred_at: datetime | None = None,
    ) -> str:
        if not _E164_RE.fullmatch(caller_phone_e164):
            raise StorageError("Caller phone number must be valid E.164")
        now_utc = occurred_at.astimezone(timezone.utc) if occurred_at else datetime.now(timezone.utc)
        call_key = compute_inbound_call_key(auth_id, call_uuid)

        with db_transaction(self._pool) as conn:
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (call_key,),
            )
            existing = conn.execute(
                "SELECT call_result_unique_id FROM active_calls WHERE call_key = %s",
                (call_key,),
            ).fetchone()
            if existing is not None:
                return str(existing[0])

            seq_row = conn.execute(
                "SELECT last_seq FROM inbound_sequence_state WHERE sequence_name = %s FOR UPDATE",
                (SEQUENCE_NAME,),
            ).fetchone()
            if seq_row is None:
                raise SequenceNotInitializedError(
                    "Inbound sequence must be explicitly bootstrapped before allocation"
                )
            current_seq = _to_int_seq(seq_row[0])
            assert current_seq is not None

            ckpt_seq = self._checkpoint.read_high_water_mark()
            if ckpt_seq is None or current_seq < ckpt_seq:
                raise SequenceRecoveryRequiredError(
                    "PostgreSQL sequence is behind or missing independent checkpoint"
                )

            updated_row = conn.execute(
                """
                UPDATE inbound_sequence_state
                SET last_seq = last_seq + 1, updated_at = %s
                WHERE sequence_name = %s AND last_seq < %s
                RETURNING last_seq
                """,
                (now_utc, SEQUENCE_NAME, Decimal(MAX_SEQUENCE_NUMBER)),
            ).fetchone()
            if updated_row is None:
                raise SequenceExhaustedError(
                    "Inbound sequence reached its operational limit"
                )
            next_seq = _to_int_seq(updated_row[0])
            assert next_seq is not None

            inbound_call_id = format_inbound_call_id(next_seq, now_utc)
            conn.execute(
                """
                INSERT INTO active_calls (
                    call_key, call_result_unique_id, call_direction, auth_id,
                    call_uuid, phone_number, lifecycle_state, called_at, updated_at
                ) VALUES (%s, %s, 'inbound', %s, %s, %s, 'in_progress', %s, %s)
                """,
                (
                    call_key,
                    inbound_call_id,
                    auth_id.strip(),
                    call_uuid.strip(),
                    caller_phone_e164,
                    now_utc,
                    now_utc,
                ),
            )
            self._checkpoint.advance_to(next_seq, occurred_at=now_utc)
            return inbound_call_id

    def update_customer_details(
        self,
        inbound_call_id: str,
        *,
        customer_name: str | None = None,
        customer_place: str | None = None,
        property: str | None = None,
    ) -> tuple[str, ...]:
        changes = _validate_customer_details_changes(
            customer_name=customer_name,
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
                WHERE call_result_unique_id = %s AND call_direction = 'inbound'
                """,
                (inbound_call_id,),
            ).fetchone()
            if call_row is None:
                raise KeyError("inbound_call_id")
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

    def update_call_status(
        self,
        inbound_call_id: str,
        call_status: str,
        *,
        expected_status: str | None = None,
    ) -> None:
        if call_status != CallStatus.IN_PROGRESS.value and call_status not in _CALL_RESULT_STATUSES:
            raise StorageError("Invalid inbound call status")
        now = datetime.now(timezone.utc)

        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT a.call_key, a.lifecycle_state, a.phone_number, a.called_at,
                       d.customer_name, d.customer_place, d.property
                FROM active_calls a
                LEFT JOIN active_call_customer_details d ON d.call_key = a.call_key
                WHERE a.call_result_unique_id = %s AND a.call_direction = 'inbound'
                FOR UPDATE OF a
                """,
                (inbound_call_id,),
            ).fetchone()
            if row is None:
                raise KeyError("inbound_call_id")
            call_key = str(row[0])
            lifecycle_state = str(row[1])
            phone_number = str(row[2])
            called_at = row[3]
            customer_name = str(row[4]) if row[4] is not None else None
            customer_place = str(row[5]) if row[5] is not None else None
            prop = str(row[6]) if row[6] is not None else None

            if call_status == CallStatus.IN_PROGRESS.value:
                if expected_status is not None and lifecycle_state != expected_status:
                    raise StorageError("Call status changed before transition")
                if lifecycle_state != "in_progress":
                    raise StorageError("Terminal call status cannot be changed")
                conn.execute(
                    "UPDATE active_calls SET updated_at = %s WHERE call_key = %s",
                    (now, call_key),
                )
                return

            if expected_status == CallStatus.IN_PROGRESS.value and lifecycle_state != "in_progress":
                raise StorageError("Call status changed before transition")

            _finalize_inbound_result_on_conn(
                conn,
                unique_id=inbound_call_id,
                phone_number=phone_number,
                call_status=call_status,
                called_at=called_at,
                customer_name=customer_name,
                customer_place=customer_place,
                property=prop,
            )
            if lifecycle_state == "in_progress":
                conn.execute(
                    """
                    UPDATE active_calls
                    SET lifecycle_state = 'finalized',
                        updated_at = %s,
                        finished_at = COALESCE(finished_at, %s)
                    WHERE call_key = %s
                    """,
                    (now, now, call_key),
                )
                event_id = hashlib.sha256(
                    f"inbound-call-finalize:{call_key}:{call_status}".encode("utf-8")
                ).hexdigest()
                conn.execute(
                    """
                    INSERT INTO call_lifecycle_events (
                        event_id, call_key, action, previous_status,
                        new_status, reason, occurred_at
                    ) VALUES (%s, %s, 'finalize', %s, %s, 'call_finalized', %s)
                    ON CONFLICT (event_id) DO NOTHING
                    """,
                    (
                        event_id,
                        call_key,
                        CallStatus.IN_PROGRESS.value,
                        call_status,
                        now,
                    ),
                )

    def get_inbound_call(self, inbound_call_id: str) -> dict[str, Any] | None:
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT a.call_key, a.call_result_unique_id, a.auth_id, a.call_uuid,
                       a.phone_number, COALESCE(r.call_status, a.lifecycle_state)
                FROM active_calls a
                LEFT JOIN call_results r ON r.unique_id = a.call_result_unique_id
                WHERE a.call_result_unique_id = %s AND a.call_direction = 'inbound'
                """,
                (inbound_call_id,),
            ).fetchone()
            if row is None:
                return None
            return {
                "call_key": str(row[0]),
                "inbound_call_id": str(row[1]),
                "auth_id": str(row[2]),
                "call_uuid": str(row[3]),
                "caller_phone_e164": str(row[4]),
                "call_status": str(row[5]),
            }

    def get_inbound_call_by_call_key(self, call_key: str) -> dict[str, Any] | None:
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT a.call_key, a.call_result_unique_id, a.auth_id, a.call_uuid,
                       a.phone_number, COALESCE(r.call_status, a.lifecycle_state)
                FROM active_calls a
                LEFT JOIN call_results r ON r.unique_id = a.call_result_unique_id
                WHERE a.call_key = %s AND a.call_direction = 'inbound'
                """,
                (call_key,),
            ).fetchone()
            if row is None:
                return None
            return {
                "call_key": str(row[0]),
                "inbound_call_id": str(row[1]),
                "auth_id": str(row[2]),
                "call_uuid": str(row[3]),
                "caller_phone_e164": str(row[4]),
                "call_status": str(row[5]),
            }

    def get_inbound_call_result_snapshot(
        self, inbound_call_id: str
    ) -> dict[str, Any] | None:
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT a.call_result_unique_id, a.phone_number,
                       COALESCE(r.call_status, a.lifecycle_state), a.called_at,
                       d.customer_name, d.customer_place, d.property
                FROM active_calls a
                LEFT JOIN active_call_customer_details d ON d.call_key = a.call_key
                LEFT JOIN call_results r ON r.unique_id = a.call_result_unique_id
                WHERE a.call_result_unique_id = %s AND a.call_direction = 'inbound'
                """,
                (inbound_call_id,),
            ).fetchone()
            if row is None:
                return None
            return {
                "unique_id": str(row[0]),
                "phone_number": str(row[1]),
                "call_status": str(row[2]),
                "called_at": row[3],
                "customer_name": str(row[4]) if row[4] is not None else None,
                "customer_place": str(row[5]) if row[5] is not None else None,
                "property": str(row[6]) if row[6] is not None else None,
            }

    def reconcile_one_interrupted_call(
        self,
        inbound_call_id: str,
        *,
        reason: str,
    ) -> bool:
        if reason not in {"process_restart", "pending_session_expired"}:
            raise StorageError("Invalid reconciliation reason")
        now = datetime.now(timezone.utc)
        with db_transaction(self._pool) as conn:
            row = conn.execute(
                """
                SELECT a.call_key, a.lifecycle_state, a.phone_number, a.called_at,
                       d.customer_name, d.customer_place, d.property
                FROM active_calls a
                LEFT JOIN active_call_customer_details d ON d.call_key = a.call_key
                WHERE a.call_result_unique_id = %s AND a.call_direction = 'inbound'
                FOR UPDATE OF a
                """,
                (inbound_call_id,),
            ).fetchone()
            if row is None or str(row[1]) != "in_progress":
                return False
            call_key = str(row[0])
            self._reconcile_row_on_conn(
                conn,
                call_key=call_key,
                inbound_call_id=inbound_call_id,
                phone_number=str(row[2]),
                called_at=row[3],
                customer_name=str(row[4]) if row[4] is not None else None,
                customer_place=str(row[5]) if row[5] is not None else None,
                property=str(row[6]) if row[6] is not None else None,
                reason=reason,
                now=now,
            )
            return True

    def reconcile_interrupted_calls_returning_ids(
        self,
        *,
        reason: str,
        skip_call_keys: frozenset[str] = frozenset(),
    ) -> list[str]:
        if reason not in {"process_restart", "pending_session_expired"}:
            raise StorageError("Invalid reconciliation reason")
        now = datetime.now(timezone.utc)
        reconciled_ids: list[str] = []
        with db_transaction(self._pool) as conn:
            rows = conn.execute(
                """
                SELECT a.call_key, a.call_result_unique_id, a.phone_number, a.called_at,
                       d.customer_name, d.customer_place, d.property
                FROM active_calls a
                LEFT JOIN active_call_customer_details d ON d.call_key = a.call_key
                WHERE a.lifecycle_state = 'in_progress' AND a.call_direction = 'inbound'
                FOR UPDATE OF a
                """,
            ).fetchall()
            for row in rows:
                call_key = str(row[0])
                if call_key in skip_call_keys:
                    continue
                inbound_id = str(row[1])
                self._reconcile_row_on_conn(
                    conn,
                    call_key=call_key,
                    inbound_call_id=inbound_id,
                    phone_number=str(row[2]),
                    called_at=row[3],
                    customer_name=str(row[4]) if row[4] is not None else None,
                    customer_place=str(row[5]) if row[5] is not None else None,
                    property=str(row[6]) if row[6] is not None else None,
                    reason=reason,
                    now=now,
                )
                reconciled_ids.append(inbound_id)
        return reconciled_ids

    def reconcile_interrupted_calls(
        self,
        *,
        reason: str,
        skip_call_keys: frozenset[str] = frozenset(),
    ) -> int:
        return len(
            self.reconcile_interrupted_calls_returning_ids(
                reason=reason,
                skip_call_keys=skip_call_keys,
            )
        )

    @staticmethod
    def _reconcile_row_on_conn(
        conn: Any,
        *,
        call_key: str,
        inbound_call_id: str,
        phone_number: str,
        called_at: datetime,
        customer_name: str | None,
        customer_place: str | None,
        property: str | None,
        reason: str,
        now: datetime,
    ) -> None:
        event_id = hashlib.sha256(
            f"inbound-call-reconcile:{reason}:{call_key}".encode("utf-8")
        ).hexdigest()
        conn.execute(
            """
            INSERT INTO call_lifecycle_events (
                event_id, call_key, action, previous_status,
                new_status, reason, occurred_at
            ) VALUES (%s, %s, 'reconcile', %s, %s, %s, %s)
            ON CONFLICT (event_id) DO NOTHING
            """,
            (
                event_id,
                call_key,
                CallStatus.IN_PROGRESS.value,
                CallStatus.FAILED.value,
                reason,
                now,
            ),
        )
        conn.execute(
            """
            UPDATE active_calls
            SET lifecycle_state = 'finalized',
                updated_at = %s,
                finished_at = COALESCE(finished_at, %s)
            WHERE call_key = %s
            """,
            (now, now, call_key),
        )
        _finalize_inbound_result_on_conn(
            conn,
            unique_id=inbound_call_id,
            phone_number=phone_number,
            call_status=CallStatus.FAILED.value,
            called_at=called_at,
            customer_name=customer_name,
            customer_place=customer_place,
            property=property,
        )

