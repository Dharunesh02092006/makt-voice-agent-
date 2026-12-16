-- C38: Forward-only Track A extension for Mobile-Triggered Outbound Calling
-- and Unified Global Single-Call Capacity Management.
-- Preserves all historical call_results, outbound_contacts, outbound_dispatch_state,
-- active_calls, and sequences. Do NOT apply to Track B databases.
--
-- Rollback notes (if needed before any MBT data is relied upon):
--   DROP TABLE IF EXISTS mobile_triggered_dispatch_outbox;
--   DROP TABLE IF EXISTS mobile_triggered_contacts;
--   DROP TABLE IF EXISTS global_call_capacity;
--   DELETE FROM inbound_sequence_state WHERE sequence_name LIKE 'mobile_call_seq_%';
--   -- Restore original CHECK constraints on call_results and active_calls if no MBT rows exist.

BEGIN;

-- 1. Allow MBT-DDMM-NNNN... IDs alongside INC-... and OUT-... in shared call_results and active_calls.
ALTER TABLE call_results
    DROP CONSTRAINT IF EXISTS call_results_unique_id_check;

ALTER TABLE call_results
    ADD CONSTRAINT call_results_unique_id_check CHECK (
        unique_id ~ '^(INC|OUT|MBT)-[0-9]{4}-[0-9]{4,}$'
    );

ALTER TABLE active_calls
    DROP CONSTRAINT IF EXISTS active_calls_call_result_unique_id_check;

ALTER TABLE active_calls
    ADD CONSTRAINT active_calls_call_result_unique_id_check CHECK (
        call_result_unique_id ~ '^(INC|OUT|MBT)-[0-9]{4}-[0-9]{4,}$'
    );

-- 2. Dedicated mobile-triggered contacts table (strictly separate from outbound_contacts).
--    MBT-DDMM-NNNN... IDs are allocated from the shared inbound_sequence_state table
--    using independent per-date namespaces (mobile_call_seq_DDMM).
CREATE TABLE mobile_triggered_contacts (
    unique_id VARCHAR(64) PRIMARY KEY CHECK (
        unique_id ~ '^MBT-[0-9]{4}-[0-9]{4,}$'
    ),
    name VARCHAR(120) NOT NULL CHECK (char_length(btrim(name)) > 0),
    mobile_number VARCHAR(20) NOT NULL CHECK (
        mobile_number ~ '^\+[1-9][0-9]{1,14}$'
    ),
    triggered_at TIMESTAMPTZ NOT NULL,
    request_fingerprint CHAR(64) NOT NULL UNIQUE CHECK (
        request_fingerprint ~ '^[0-9a-f]{64}$'
    ),
    dispatch_status VARCHAR(24) NOT NULL CHECK (
        dispatch_status IN (
            'queued',
            'reserved',
            'submitting',
            'submitted',
            'in_progress',
            'completed',
            'failed',
            'ambiguous'
        )
    ),
    submission_attempts INTEGER NOT NULL DEFAULT 0 CHECK (submission_attempts >= 0),
    provider_request_uuid VARCHAR(128) NOT NULL DEFAULT '',
    call_uuid VARCHAR(128) NOT NULL DEFAULT '',
    call_status VARCHAR(16) NULL CHECK (
        call_status IS NULL
        OR call_status IN ('completed', 'no_answer', 'busy', 'failed', 'rejected')
    ),
    last_error_code VARCHAR(64) NOT NULL DEFAULT '',
    failure_reason VARCHAR(256) NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX idx_mbt_contacts_triggered_at_uid
    ON mobile_triggered_contacts (triggered_at ASC, unique_id ASC);
CREATE INDEX idx_mbt_contacts_dispatch_status
    ON mobile_triggered_contacts (dispatch_status, triggered_at DESC);
CREATE INDEX idx_mbt_contacts_mobile_number
    ON mobile_triggered_contacts (mobile_number);
CREATE INDEX idx_mbt_contacts_call_uuid
    ON mobile_triggered_contacts (call_uuid)
    WHERE call_uuid <> '';

-- 4. Transactional outbox for durable mobile-triggered dispatch jobs.
CREATE TABLE mobile_triggered_dispatch_outbox (
    job_id CHAR(36) PRIMARY KEY,
    mobile_contact_unique_id VARCHAR(64) NOT NULL UNIQUE
        REFERENCES mobile_triggered_contacts(unique_id) ON DELETE RESTRICT,
    status VARCHAR(24) NOT NULL CHECK (
        status IN (
            'pending',
            'reserved',
            'submitting',
            'submitted',
            'in_progress',
            'completed',
            'failed',
            'ambiguous'
        )
    ),
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    max_attempts INTEGER NOT NULL DEFAULT 3 CHECK (max_attempts >= 1),
    next_retry_at TIMESTAMPTZ NOT NULL,
    last_error_code VARCHAR(64) NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE INDEX idx_mbt_outbox_pending_retry
    ON mobile_triggered_dispatch_outbox (next_retry_at ASC, mobile_contact_unique_id ASC)
    WHERE status = 'pending';

-- 5. Global single-call capacity coordinator across inbound, Track A, and mobile-triggered calls.
CREATE TABLE global_call_capacity (
    slot_id INTEGER PRIMARY KEY CHECK (slot_id = 1),
    state VARCHAR(24) NOT NULL CHECK (
        state IN ('free', 'occupied', 'ambiguous_hold', 'persistence_pending')
    ),
    call_source VARCHAR(24) NULL CHECK (
        call_source IS NULL OR call_source IN ('inbound', 'track_a', 'mobile')
    ),
    call_direction VARCHAR(16) NULL CHECK (
        call_direction IS NULL OR call_direction IN ('inbound', 'outbound')
    ),
    contact_unique_id VARCHAR(128) NULL,
    call_result_unique_id VARCHAR(64) NULL,
    call_uuid VARCHAR(128) NULL,
    lifecycle_status VARCHAR(24) NULL,
    reserved_at TIMESTAMPTZ NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

INSERT INTO global_call_capacity (
    slot_id, state, call_source, call_direction,
    contact_unique_id, call_result_unique_id, call_uuid,
    lifecycle_status, reserved_at, updated_at
) VALUES (
    1, 'free', NULL, NULL, NULL, NULL, NULL, NULL, NULL, NOW()
);

COMMIT;
