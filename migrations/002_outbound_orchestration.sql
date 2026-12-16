-- Stage C (O2): Forward-only, non-destructive PostgreSQL outbound orchestration
-- foundation extending migrations/001_initial_schema.sql.

BEGIN;

-- 1. Outbound campaign job queue & durable per-contact state.
CREATE TABLE outbound_jobs (
    job_id VARCHAR(128) PRIMARY KEY,
    campaign_id VARCHAR(128) NOT NULL REFERENCES campaigns(campaign_id) ON DELETE RESTRICT,
    record_id VARCHAR(128) NOT NULL REFERENCES contacts(record_id) ON DELETE RESTRICT,
    phone_e164 VARCHAR(20) NOT NULL CHECK (
        phone_e164 ~ '^\+[1-9][0-9]{1,14}$'
    ),
    state VARCHAR(24) NOT NULL CHECK (
        state IN (
            'pending',
            'dispatched',
            'in_progress',
            'completed',
            'failed',
            'ambiguous_hold',
            'suppressed',
            'cancelled'
        )
    ),
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK (attempt_count >= 0),
    last_attempt_id VARCHAR(128) NULL REFERENCES call_attempts(attempt_id) ON DELETE RESTRICT,
    updated_at TIMESTAMPTZ NOT NULL,
    UNIQUE (campaign_id, record_id)
);

CREATE INDEX idx_outbound_jobs_campaign_state
    ON outbound_jobs (campaign_id, state);
CREATE INDEX idx_outbound_jobs_state_updated_at
    ON outbound_jobs (state, updated_at);
CREATE INDEX idx_outbound_jobs_updated_at
    ON outbound_jobs (updated_at DESC);

-- 2. Customer details collected during an outbound call attempt.
CREATE TABLE outbound_customer_details (
    attempt_id VARCHAR(128) PRIMARY KEY REFERENCES call_attempts(attempt_id) ON DELETE RESTRICT,
    customer_name VARCHAR(120) NULL,
    customer_place VARCHAR(160) NULL,
    property VARCHAR(16) NULL CHECK (
        property IS NULL OR property IN ('rental', 'own')
    ),
    updated_at TIMESTAMPTZ NOT NULL
);

-- 3. Provider correlation & submission-state indexes on call_attempts.
CREATE UNIQUE INDEX idx_call_attempts_provider_request_uuid
    ON call_attempts (provider_request_uuid)
    WHERE provider_request_uuid <> '';
CREATE INDEX idx_call_attempts_submission_state
    ON call_attempts (submission_state, updated_at);
CREATE INDEX idx_call_attempts_updated_at
    ON call_attempts (updated_at DESC);

COMMIT;
