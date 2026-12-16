"""Domain types for the Vobiz bridge foundation."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class CallDirection(str, Enum):
    INBOUND = "inbound"
    OUTBOUND = "outbound"


class CallStatus(str, Enum):
    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class CallResultStatus(str, Enum):
    COMPLETED = "completed"
    NO_ANSWER = "no_answer"
    BUSY = "busy"
    FAILED = "failed"
    REJECTED = "rejected"


class SubmissionState(str, Enum):
    PREPARED = "prepared"
    SUBMITTING = "submitting"
    QUEUED = "queued"
    AMBIGUOUS = "ambiguous"
    RECONCILED = "reconciled"
    FAILED = "failed"


class CampaignState(str, Enum):
    DRAFT = "draft"
    AUTHORIZED = "authorized"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    REVOKED = "revoked"
    FAILED = "failed"


class CallbackEventFamily(str, Enum):
    CALL = "call"
    STREAM = "stream"
    STREAM_CHECKPOINT = "stream_checkpoint"


class CallbackVerificationFailure(str, Enum):
    CONFIGURATION_MISSING = "configuration_missing"
    INVALID_FORM = "invalid_form"
    DUPLICATE_FORM_KEY = "duplicate_form_key"
    AMBIGUOUS_FORM_ENCODING = "ambiguous_form_encoding"
    ACCOUNT_MISMATCH = "account_mismatch"
    INVALID_V1_SIGNATURE = "invalid_v1_signature"
    INCOMPLETE_V3_SIGNATURE = "incomplete_v3_signature"
    INVALID_V3_NONCE = "invalid_v3_nonce"
    INVALID_V3_SIGNATURE = "invalid_v3_signature"
    REPLAYED_NONCE = "replayed_nonce"
    DUPLICATE_EVENT = "duplicate_event"
    LEDGER_UNAVAILABLE = "ledger_unavailable"
    INVALID_EVENT_IDENTITY = "invalid_event_identity"


class ReadinessStatus(str, Enum):
    UNKNOWN = "unknown"
    CHECKING = "checking"
    WARMING = "warming"
    READY = "ready"
    DEGRADED = "degraded"
    FAILED = "failed"


class ReadinessComponent(str, Enum):
    GEMINI_LIVE = "gemini_live"
    MAKT_RAG = "makt_rag"
    VOBIZ_SDK = "vobiz_sdk"
    INBOUND_CALLING = "inbound_calling"
    OUTBOUND_CALLING = "outbound_calling"


@dataclass(frozen=True)
class Contact:
    record_id: str
    phone_e164: str = field(repr=False)
    active: bool = True


@dataclass(frozen=True)
class CallResult:
    unique_id: str
    phone_number: str = field(repr=False)
    call_direction: str
    call_status: str
    customer_name: str = field(repr=False)
    customer_place: str = field(repr=False)
    property: str


@dataclass(frozen=True)
class CallAttempt:
    attempt_id: str
    campaign_id: str
    record_id: str
    phone_number: str = field(repr=False)
    call_direction: str
    call_status: str
    submission_state: str
    caller_id: str = field(repr=False)
    consent_checked_at: str
    provider_request_uuid: str
    created_at: str
    updated_at: str
    ambiguity_reason: str
    reconciliation_status: str


@dataclass(frozen=True)
class CampaignRecord:
    campaign_id: str
    snapshot_sha256: str
    state: str
    created_at: str
    updated_at: str
    paused_at: str
    resumed_at: str
    authorization_id: str
    authorized_until: str
    last_error_code: str


@dataclass(frozen=True)
class CampaignAuthorizationAudit:
    authorization_id: str
    campaign_id: str
    snapshot_sha256: str
    administrator_id: str = field(repr=False)
    action: str
    occurred_at: str
    expires_at: str
    reason: str
    policy_version: str


@dataclass(frozen=True)
class CampaignAuthorizationRequest:
    campaign_id: str
    snapshot_sha256: str
    expires_at: str
    action: str
    reason: str


@dataclass(frozen=True)
class CallbackLedgerEntry:
    record_type: str
    event_family: str
    entry_key: str
    signature_version: str
    nonce_hash: str
    expires_at: str
    auth_id: str
    call_uuid: str
    event: str
    event_timestamp: str
    stream_id: str
    checkpoint_name: str
    state: str
    received_at: str
    processed_at: str


@dataclass(frozen=True)
class CallbackEventIdentity:
    family: CallbackEventFamily
    account_id: str = field(repr=False)
    call_uuid: str = field(repr=False)
    event: str
    provider_timestamp: str = field(default="", repr=False)
    stream_id: str = field(default="", repr=False)
    checkpoint_name: str = field(default="", repr=False)


@dataclass(frozen=True)
class CallbackLedgerClaim:
    entry_key: str = field(repr=False)
    event_inserted: bool
    nonce_recorded: bool
    nonce_replayed: bool = False


@dataclass(frozen=True)
class CallbackVerificationResult:
    valid: bool
    failure: CallbackVerificationFailure | None = None
    v1_verified: bool = False
    v3_verified: bool = False
    account_context_verified: bool = False
    nonce_recorded: bool = False
    event_recorded: bool = False
    duplicate_event: bool = False
    event_entry_key: str = field(default="", repr=False)

    @property
    def actionable(self) -> bool:
        """Only a durably claimed nonce or new event can authorize side effects."""
        return self.valid and (self.nonce_recorded or self.event_recorded)


@dataclass(frozen=True)
class ProviderCallReceipt:
    local_attempt_id: str
    provider_request_uuid: str


@dataclass(frozen=True)
class ReadinessEvidence:
    configuration_validated: bool = False
    network_verified: bool = False
    gemini_session_verified: bool = False
    vobiz_sdk_imported: bool = False
    vobiz_account_verified: bool = False
    model_cache_present: bool = False
    model_initialized: bool = False
    retriever_initialized: bool = False
    retrieval_smoke_test_passed: bool = False
    public_endpoint_verified: bool = False


@dataclass(frozen=True)
class AccountCapabilities:
    inbound_provisioned: bool = False
    outbound_authorized: bool = False
    media_format_verified: bool = False
    caller_id_authorized: bool = False
    destination_authorized: bool = False
