-- Stage A: Standalone DDL for the NEW dedicated PostgreSQL database.
-- Do NOT run this file against an existing 001_initial_schema.sql database.
-- Intentionally omits IF NOT EXISTS so schema collisions fail loudly.

BEGIN;

-- ============================================================================
-- BUSINESS TABLES (2)
-- ============================================================================

CREATE TABLE outbound_contacts (
    unique_id VARCHAR(128) PRIMARY KEY,
    name VARCHAR(120) NOT NULL CHECK (char_length(btrim(name)) > 0),
    mobile_number VARCHAR(20) NOT NULL CHECK (
        mobile_number ~ '^\+[1-9][0-9]{1,14}$'
    )
);

-- Non-unique index: multiple CRM contacts may share a phone number.
CREATE INDEX idx_outbound_contacts_mobile_number
    ON outbound_contacts (mobile_number);

CREATE TABLE call_results (
    unique_id VARCHAR(64) PRIMARY KEY CHECK (
        unique_id ~ '^(INC|OUT)-[0-9]{4}-[0-9]{4,}$'
    ),
    phone_number VARCHAR(20) NOT NULL CHECK (
        phone_number ~ '^\+[1-9][0-9]{1,14}$'
    ),
    call_direction VARCHAR(16) NOT NULL CHECK (
        call_direction IN ('inbound', 'outbound')
    ),
    call_status VARCHAR(16) NOT NULL CHECK (
        call_status IN ('completed', 'no_answer', 'busy', 'failed', 'rejected')
    ),
    customer_name VARCHAR(120) NULL,
    customer_place VARCHAR(160) NULL,
    property VARCHAR(16) NULL CHECK (
        property IS NULL OR property IN ('rental', 'own')
    ),
    called_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX idx_call_results_phone_called_at
    ON call_results (phone_number, called_at DESC);
CREATE INDEX idx_call_results_direction_status_called_at
    ON call_results (call_direction, call_status, called_at DESC);

-- ============================================================================
-- SUPPORTING OPERATIONAL TABLES
-- ============================================================================

-- 1. Atomic non-resetting inbound ID allocator (INC-DDMM-NNNN...).
CREATE TABLE inbound_sequence_state (
    sequence_name VARCHAR(32) PRIMARY KEY,
    last_seq NUMERIC(38, 0) NOT NULL CHECK (
        last_seq >= 0 AND last_seq <= 99999999999999999999999999999999999999
    ),
    last_reference_id VARCHAR(64) NULL,
    reference_source VARCHAR(32) NOT NULL,
    initialized_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

-- 2. Atomic non-resetting outbound per-attempt ID allocator (OUT-DDMM-NNNN...).
--    Must be explicitly bootstrapped via sequence_bootstrap_audit; never auto-initialized.
CREATE TABLE outbound_sequence_state (
    sequence_name VARCHAR(32) PRIMARY KEY,
    last_seq NUMERIC(38, 0) NOT NULL CHECK (
        last_seq >= 0 AND last_seq <= 99999999999999999999999999999999999999
    ),
    initialized_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

-- 3. Administrator bootstrap & recovery audit for both sequence allocators.
CREATE TABLE sequence_bootstrap_audit (
    audit_id CHAR(64) PRIMARY KEY,
    sequence_name VARCHAR(32) NOT NULL,
    action VARCHAR(32) NOT NULL CHECK (
        action IN ('initial_seed', 'planle_bootstrap', 'admin_recovery')
    ),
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

-- 4. Active in-progress call & mid-call customer-detail staging before a
--    finalized outcome is written to call_results.
CREATE TABLE active_calls (
    call_key CHAR(64) PRIMARY KEY,
    call_result_unique_id VARCHAR(64) NOT NULL UNIQUE CHECK (
        call_result_unique_id ~ '^(INC|OUT)-[0-9]{4}-[0-9]{4,}$'
    ),
    call_direction VARCHAR(16) NOT NULL CHECK (
        call_direction IN ('inbound', 'outbound')
    ),
    auth_id VARCHAR(128) NOT NULL,
    call_uuid VARCHAR(128) NOT NULL,
    phone_number VARCHAR(20) NOT NULL CHECK (
        phone_number ~ '^\+[1-9][0-9]{1,14}$'
    ),
    lifecycle_state VARCHAR(24) NOT NULL CHECK (
        lifecycle_state IN ('in_progress', 'finalized')
    ),
    called_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ NULL,
    UNIQUE (auth_id, call_uuid)
);

CREATE TABLE active_call_customer_details (
    call_key CHAR(64) PRIMARY KEY REFERENCES active_calls(call_key) ON DELETE RESTRICT,
    customer_name VARCHAR(120) NULL,
    customer_place VARCHAR(160) NULL,
    property VARCHAR(16) NULL CHECK (
        property IS NULL OR property IN ('rental', 'own')
    ),
    updated_at TIMESTAMPTZ NOT NULL
);

-- 5. Outbound provider dispatch state, source-contact & attempt linkage,
--    ambiguous reconciliation hold, and actual completion time (finished_at)
--    for the 40-second post-completion pacing interval.
CREATE TABLE outbound_dispatch_state (
    call_result_unique_id VARCHAR(64) PRIMARY KEY CHECK (
        call_result_unique_id ~ '^OUT-[0-9]{4}-[0-9]{4,}$'
    ),
    outbound_contact_unique_id VARCHAR(128) NOT NULL REFERENCES outbound_contacts(unique_id) ON DELETE RESTRICT,
    attempt_number INTEGER NOT NULL CHECK (attempt_number BETWEEN 1 AND 3),
    phone_number VARCHAR(20) NOT NULL CHECK (
        phone_number ~ '^\+[1-9][0-9]{1,14}$'
    ),
    submission_state VARCHAR(24) NOT NULL CHECK (
        submission_state IN (
            'prepared', 'submitting', 'queued', 'ambiguous', 'reconciled', 'failed'
        )
    ),
    provider_request_uuid VARCHAR(128) NOT NULL DEFAULT '',
    ambiguity_reason VARCHAR(128) NOT NULL DEFAULT '',
    called_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    UNIQUE (outbound_contact_unique_id, attempt_number)
);

-- Prevent concurrent duplicate outbound calls (including ambiguous holds) to
-- the same phone number even when multiple CRM contacts share a mobile_number.
CREATE UNIQUE INDEX idx_outbound_dispatch_active_phone
    ON outbound_dispatch_state (phone_number)
    WHERE submission_state IN ('prepared', 'submitting', 'queued', 'ambiguous');

CREATE INDEX idx_outbound_dispatch_contact_state
    ON outbound_dispatch_state (outbound_contact_unique_id, submission_state);
CREATE INDEX idx_outbound_dispatch_finished_at
    ON outbound_dispatch_state (finished_at DESC);

-- 6. Callback replay protection (V3 nonces & V1/V3 event deduplication).
CREATE TABLE callback_nonces (
    nonce_hash CHAR(64) PRIMARY KEY,
    auth_id VARCHAR(128) NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    claimed_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE callback_events (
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
    state VARCHAR(16) NOT NULL CHECK (
        state IN ('received', 'recoverable', 'processed')
    ),
    received_at TIMESTAMPTZ NOT NULL,
    processed_at TIMESTAMPTZ NULL
);

CREATE INDEX idx_callback_nonces_expires_at
    ON callback_nonces (expires_at);
CREATE INDEX idx_callback_events_state_received_at
    ON callback_events (state, received_at);

-- 7. Sanitized call lifecycle audit events (zero PII).
CREATE TABLE call_lifecycle_events (
    event_id CHAR(64) PRIMARY KEY,
    call_key CHAR(64) NULL,
    action VARCHAR(32) NOT NULL,
    previous_status VARCHAR(24) NOT NULL DEFAULT '',
    new_status VARCHAR(24) NOT NULL DEFAULT '',
    reason VARCHAR(64) NOT NULL,
    occurred_at TIMESTAMPTZ NOT NULL
);

COMMIT;
