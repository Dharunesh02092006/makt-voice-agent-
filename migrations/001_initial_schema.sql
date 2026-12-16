-- Stage 1: Forward-only initial PostgreSQL schema for Vobiz voice bridge.
-- Do not add destructive down-migrations that could erase sequence or audit history.

BEGIN;

CREATE TABLE IF NOT EXISTS inbound_sequence_state (
    sequence_name VARCHAR(32) PRIMARY KEY,
    last_seq NUMERIC(38, 0) NOT NULL CHECK (
        last_seq >= 0 AND last_seq <= 99999999999999999999999999999999999999
    ),
    last_reference_id VARCHAR(64) NULL,
    reference_source VARCHAR(32) NOT NULL,
    initialized_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS sequence_bootstrap_audit (
    audit_id CHAR(64) PRIMARY KEY,
    sequence_name VARCHAR(32) NOT NULL REFERENCES inbound_sequence_state(sequence_name) ON DELETE RESTRICT,
    action VARCHAR(32) NOT NULL CHECK (action IN ('initial_seed', 'planle_bootstrap', 'admin_recovery')),
    approved_seed NUMERIC(38, 0) NOT NULL CHECK (
        approved_seed >= 0 AND approved_seed <= 99999999999999999999999999999999999999
    ),
    previous_seq NUMERIC(38, 0) NULL,
    new_seq NUMERIC(38, 0) NOT NULL CHECK (
        new_seq >= 0 AND new_seq <= 99999999999999999999999999999999999999
    ),
    approver_issuer VARCHAR(128) NOT NULL,
    approver_subject VARCHAR(128) NOT NULL,
    reason VARCHAR(256) NOT NULL,
    occurred_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS inbound_calls (
    call_key CHAR(64) PRIMARY KEY,
    inbound_call_id VARCHAR(64) NOT NULL UNIQUE CHECK (
        inbound_call_id ~ '^INC-[0-9]{4}-[0-9]{4,}$'
    ),
    auth_id VARCHAR(128) NOT NULL,
    call_uuid VARCHAR(128) NOT NULL,
    caller_phone_e164 VARCHAR(20) NOT NULL,
    call_status VARCHAR(24) NOT NULL CHECK (
        call_status IN ('in_progress', 'completed', 'failed', 'unknown')
    ),
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    finalized_at TIMESTAMPTZ NULL,
    UNIQUE (auth_id, call_uuid)
);

CREATE TABLE IF NOT EXISTS inbound_customer_details (
    call_key CHAR(64) PRIMARY KEY REFERENCES inbound_calls(call_key) ON DELETE RESTRICT,
    customer_name VARCHAR(120) NULL,
    customer_place VARCHAR(160) NULL,
    property VARCHAR(16) NULL CHECK (property IS NULL OR property IN ('rental', 'own')),
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS callback_nonces (
    nonce_hash CHAR(64) PRIMARY KEY,
    auth_id VARCHAR(128) NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    claimed_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS callback_events (
    entry_key CHAR(64) PRIMARY KEY,
    event_family VARCHAR(32) NOT NULL CHECK (
        event_family IN ('call', 'stream', 'stream_checkpoint')
    ),
    signature_version VARCHAR(16) NOT NULL CHECK (
        signature_version IN ('V1', 'V1+V3')
    ),
    auth_id VARCHAR(128) NOT NULL,
    call_uuid VARCHAR(128) NOT NULL,
    event VARCHAR(64) NOT NULL,
    event_timestamp VARCHAR(256) NOT NULL DEFAULT '',
    stream_id VARCHAR(128) NOT NULL DEFAULT '',
    checkpoint_name VARCHAR(128) NOT NULL DEFAULT '',
    state VARCHAR(16) NOT NULL CHECK (state IN ('received', 'recoverable', 'processed')),
    received_at TIMESTAMPTZ NOT NULL,
    processed_at TIMESTAMPTZ NULL
);

CREATE TABLE IF NOT EXISTS call_lifecycle_events (
    event_id CHAR(64) PRIMARY KEY,
    call_key CHAR(64) NULL REFERENCES inbound_calls(call_key) ON DELETE RESTRICT,
    action VARCHAR(32) NOT NULL,
    previous_status VARCHAR(24) NOT NULL DEFAULT '',
    new_status VARCHAR(24) NOT NULL DEFAULT '',
    reason VARCHAR(64) NOT NULL,
    occurred_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS crm_submissions (
    call_key CHAR(64) PRIMARY KEY REFERENCES inbound_calls(call_key) ON DELETE RESTRICT,
    call_direction VARCHAR(16) NOT NULL CHECK (call_direction IN ('inbound', 'outbound')),
    unique_id VARCHAR(64) NOT NULL CHECK (unique_id ~ '^INC-[0-9]{4}-[0-9]{4,}$'),
    mapped_status VARCHAR(16) NOT NULL CHECK (
        mapped_status IN ('completed', 'no_answer', 'busy', 'failed', 'rejected', 'unknown')
    ),
    state VARCHAR(24) NOT NULL CHECK (
        state IN ('pending_attempt', 'submitting', 'confirmed_success', 'confirmed_rejection', 'ambiguous')
    ),
    http_status INTEGER NULL,
    reason VARCHAR(64) NOT NULL DEFAULT '',
    response_unique_id VARCHAR(64) NULL,
    response_call_status VARCHAR(16) NULL,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS contacts (
    record_id VARCHAR(128) PRIMARY KEY,
    phone_e164 VARCHAR(20) NOT NULL UNIQUE,
    active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS suppression_list (
    phone_e164 VARCHAR(20) PRIMARY KEY,
    source VARCHAR(64) NOT NULL,
    reason VARCHAR(128) NOT NULL,
    suppressed_at TIMESTAMPTZ NOT NULL,
    recorded_by VARCHAR(128) NOT NULL
);

CREATE TABLE IF NOT EXISTS campaigns (
    campaign_id VARCHAR(128) PRIMARY KEY,
    snapshot_sha256 CHAR(64) NOT NULL,
    state VARCHAR(24) NOT NULL CHECK (
        state IN ('draft', 'authorized', 'running', 'paused', 'completed', 'revoked', 'failed')
    ),
    authorization_id VARCHAR(128) NOT NULL DEFAULT '',
    authorized_until TIMESTAMPTZ NULL,
    last_error_code VARCHAR(64) NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    paused_at TIMESTAMPTZ NULL,
    resumed_at TIMESTAMPTZ NULL
);

CREATE TABLE IF NOT EXISTS campaign_authorization_audit (
    authorization_id VARCHAR(128) PRIMARY KEY,
    campaign_id VARCHAR(128) NOT NULL REFERENCES campaigns(campaign_id) ON DELETE RESTRICT,
    snapshot_sha256 CHAR(64) NOT NULL,
    administrator_id VARCHAR(128) NOT NULL,
    action VARCHAR(24) NOT NULL CHECK (
        action IN ('authorize', 'start', 'pause', 'resume', 'revoke')
    ),
    occurred_at TIMESTAMPTZ NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    reason VARCHAR(256) NOT NULL,
    policy_version VARCHAR(32) NOT NULL
);

CREATE TABLE IF NOT EXISTS call_attempts (
    attempt_id VARCHAR(128) PRIMARY KEY,
    campaign_id VARCHAR(128) NOT NULL REFERENCES campaigns(campaign_id) ON DELETE RESTRICT,
    record_id VARCHAR(128) NOT NULL REFERENCES contacts(record_id) ON DELETE RESTRICT,
    phone_number VARCHAR(20) NOT NULL,
    call_direction VARCHAR(16) NOT NULL CHECK (call_direction IN ('inbound', 'outbound')),
    call_status VARCHAR(24) NOT NULL CHECK (
        call_status IN ('queued', 'in_progress', 'completed', 'failed', 'unknown')
    ),
    submission_state VARCHAR(24) NOT NULL CHECK (
        submission_state IN ('prepared', 'submitting', 'queued', 'ambiguous', 'reconciled', 'failed')
    ),
    caller_id VARCHAR(20) NOT NULL,
    suppression_checked_at TIMESTAMPTZ NOT NULL,
    provider_request_uuid VARCHAR(128) NOT NULL DEFAULT '',
    ambiguity_reason VARCHAR(128) NOT NULL DEFAULT '',
    reconciliation_status VARCHAR(64) NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS historical_consent_audit (
    event_id VARCHAR(128) PRIMARY KEY,
    record_id VARCHAR(128) NOT NULL,
    decision VARCHAR(16) NOT NULL,
    effective_at TIMESTAMPTZ NOT NULL,
    source VARCHAR(128) NOT NULL,
    evidence_ref VARCHAR(256) NOT NULL DEFAULT '',
    captured_by VARCHAR(128) NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_callback_nonces_expires_at
    ON callback_nonces (expires_at);
CREATE INDEX IF NOT EXISTS idx_callback_events_state_received_at
    ON callback_events (state, received_at);
CREATE INDEX IF NOT EXISTS idx_inbound_calls_status_updated_at
    ON inbound_calls (call_status, updated_at);
CREATE INDEX IF NOT EXISTS idx_crm_submissions_state_updated_at
    ON crm_submissions (state, updated_at);
CREATE INDEX IF NOT EXISTS idx_call_lifecycle_events_call_key_occurred_at
    ON call_lifecycle_events (call_key, occurred_at);
CREATE INDEX IF NOT EXISTS idx_call_attempts_campaign_submission
    ON call_attempts (campaign_id, submission_state);

COMMIT;
