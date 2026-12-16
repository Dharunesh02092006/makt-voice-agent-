"""Provider-neutral interfaces for the future application layer."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping, Protocol

from .models import (
    CallbackEventIdentity,
    CallbackLedgerClaim,
    ReadinessComponent,
    ReadinessEvidence,
)


class StorageError(RuntimeError):
    """Base class for storage-agnostic persistence failures."""


class SequenceNotInitializedError(StorageError):
    """Inbound sequence high-water mark has not been explicitly initialized."""


class SequenceAlreadyInitializedError(StorageError):
    """Inbound sequence has already been initialized and cannot be re-seeded."""


class SequenceExhaustedError(StorageError):
    """Inbound sequence reached its configured operational maximum."""


class SequenceRecoveryRequiredError(StorageError):
    """Sequence history is inconsistent or unverified; fail closed until admin recovery."""


class SequenceReferenceInvalidError(StorageError):
    """External sequence reference or calendar date is invalid."""


class SuppressionViolationError(StorageError):
    """An outbound attempt was blocked by suppression or contact rules."""


class Diagnostics(Protocol):
    def emit(self, event: str, **fields: Any) -> None: ...


class ReadinessProbe(Protocol):
    def check(self) -> ReadinessEvidence:
        """Return evidence from an explicitly invoked probe."""


class CustomerDetailWriter(Protocol):
    def update_customer_details(
        self,
        unique_id: str,
        *,
        customer_name: str | None = None,
        customer_place: str | None = None,
        property: str | None = None,
    ) -> tuple[str, ...]: ...


class GeminiConversationEngine(Protocol):
    async def run(self, *args: Any, **kwargs: Any) -> Any:
        """Adapt the existing Gemini Live engine without duplicating its logic."""


class AudioMediaTransport(Protocol):
    async def receive(self) -> bytes | None: ...

    async def send(self, payload: bytes) -> None: ...

    async def clear(self) -> None: ...


class ReadinessReporter(Protocol):
    def status(self, component: ReadinessComponent) -> Any: ...


class IndependentSequenceCheckpoint(Protocol):
    """Durable, monotonic high-water-mark checkpoint independent of pg_dump."""

    def read_high_water_mark(self) -> int | None: ...

    def advance_to(self, sequence_number: int, *, occurred_at: datetime) -> int: ...


class InboundCallStore(Protocol):
    def allocate_or_get_inbound_id(
        self,
        *,
        auth_id: str,
        call_uuid: str,
        caller_phone_e164: str,
        occurred_at: datetime | None = None,
    ) -> str: ...

    def update_customer_details(
        self,
        inbound_call_id: str,
        *,
        customer_name: str | None = None,
        customer_place: str | None = None,
        property: str | None = None,
    ) -> tuple[str, ...]: ...

    def update_call_status(
        self,
        inbound_call_id: str,
        call_status: str,
        *,
        expected_status: str | None = None,
    ) -> None: ...


class CallbackLedgerStore(Protocol):
    def claim_nonce_hash(
        self,
        nonce_hash: str,
        *,
        received_at: str,
        auth_id: str,
    ) -> bool: ...

    def record_verified_callback(
        self,
        event_identity: CallbackEventIdentity,
        *,
        signature_version: str,
        received_at: str,
        nonce_hash: str | None = None,
    ) -> CallbackLedgerClaim: ...

    def mark_event_processed(self, entry_key: str, *, processed_at: str) -> None: ...


class SuppressionStore(Protocol):
    def is_suppressed(self, phone_e164: str) -> bool: ...

    def suppress(
        self,
        phone_e164: str,
        *,
        source: str,
        reason: str,
        recorded_by: str,
        suppressed_at: datetime | None = None,
    ) -> None: ...


class CrmSubmissionStore(Protocol):
    def begin_submission(
        self,
        *,
        call_key: str,
        call_direction: str,
        unique_id: str,
        mapped_status: str,
    ) -> bool: ...

    def complete_submission(
        self,
        *,
        call_key: str,
        state: str,
        http_status: int | None = None,
        reason: str = "",
        response_unique_id: str | None = None,
        response_call_status: str | None = None,
    ) -> None: ...


class OutboundAttemptStore(Protocol):
    def append_outbound_intent_if_allowed(
        self,
        attempt: Mapping[str, str],
        *,
        checked_at: str,
    ) -> dict[str, str]: ...


class SequenceBootstrapController(Protocol):
    def bootstrap_sequence(
        self,
        operator_id: str | None,
        *,
        approved_seed: int | None = None,
        planle_reference_id: str | None = None,
        planle_reference_timestamp: datetime | None = None,
        reason: str,
    ) -> int: ...
