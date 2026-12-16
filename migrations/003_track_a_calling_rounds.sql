-- Forward-only Track A extension for auditable fresh calling rounds.
-- Preserves all historical call_results, outbound_dispatch_state, and sequences.
-- Do NOT apply to Track B databases.

CREATE TABLE outbound_calling_rounds (
    round_id VARCHAR(64) PRIMARY KEY,
    authorized_by VARCHAR(128) NOT NULL,
    reason VARCHAR(256) NOT NULL,
    status VARCHAR(24) NOT NULL CHECK (status IN ('active', 'paused', 'completed')),
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL
);

CREATE UNIQUE INDEX idx_outbound_calling_rounds_single_active
    ON outbound_calling_rounds ((1))
    WHERE status = 'active';

INSERT INTO outbound_calling_rounds (
    round_id, authorized_by, reason, status, created_at, updated_at
) VALUES (
    'round-1',
    'system-baseline',
    'Historical pre-round Track A outbound dispatch attempts',
    'completed',
    NOW(),
    NOW()
);

CREATE TABLE outbound_round_contacts (
    round_id VARCHAR(64) NOT NULL REFERENCES outbound_calling_rounds(round_id) ON DELETE RESTRICT,
    outbound_contact_unique_id VARCHAR(128) NOT NULL REFERENCES outbound_contacts(unique_id) ON DELETE RESTRICT,
    authorized_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (round_id, outbound_contact_unique_id)
);

ALTER TABLE outbound_dispatch_state
    ADD COLUMN round_id VARCHAR(64) NOT NULL DEFAULT 'round-1'
        REFERENCES outbound_calling_rounds(round_id) ON DELETE RESTRICT;

ALTER TABLE outbound_dispatch_state
    DROP CONSTRAINT outbound_dispatch_state_outbound_contact_unique_id_attempt__key;

ALTER TABLE outbound_dispatch_state
    ADD CONSTRAINT outbound_dispatch_state_round_contact_attempt_key
        UNIQUE (round_id, outbound_contact_unique_id, attempt_number);

CREATE INDEX idx_outbound_dispatch_round_contact
    ON outbound_dispatch_state (round_id, outbound_contact_unique_id, attempt_number DESC);
