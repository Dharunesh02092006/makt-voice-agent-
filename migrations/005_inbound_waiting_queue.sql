-- C39: Forward-only Track A extension for Durable FIFO Inbound Call Waiting Queue.
-- Preserves all historical call_results, outbound_contacts, mobile_triggered_contacts,
-- active_calls, global_call_capacity, and sequences.
-- Do NOT apply to Track B databases.
--
-- Rollback notes:
--   DROP TABLE IF EXISTS inbound_waiting_queue;

BEGIN;

CREATE TABLE inbound_waiting_queue (
    call_key CHAR(64) PRIMARY KEY,
    auth_id VARCHAR(128) NOT NULL,
    call_uuid VARCHAR(128) NOT NULL,
    caller_phone_e164 VARCHAR(20) NOT NULL CHECK (
        caller_phone_e164 ~ '^\+[1-9][0-9]{1,14}$'
    ),
    status VARCHAR(24) NOT NULL CHECK (
        status IN ('waiting', 'connected', 'abandoned', 'failed')
    ),
    enqueued_at TIMESTAMPTZ NOT NULL,
    last_seen_at TIMESTAMPTZ NOT NULL,
    connected_at TIMESTAMPTZ NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    UNIQUE (auth_id, call_uuid)
);

CREATE INDEX idx_inbound_waiting_queue_fifo
    ON inbound_waiting_queue (enqueued_at ASC, call_key ASC)
    WHERE status = 'waiting';

COMMIT;
