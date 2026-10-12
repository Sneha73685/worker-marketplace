-- Marketplace M6: the service-request event ledger (docs/marketplace.md,
-- "Lifecycle events"). Additive: applied by marketplace.db.init_db() after
-- schema.sql, which it never changes. Every statement is IF NOT EXISTS, so
-- initializing a database created before Marketplace M6 adds the ledger and
-- leaves every existing row untouched (no history is backfilled).
--
-- One row per committed lifecycle event of one service request, written in
-- the same transaction as the change it records. Identifiers, statuses,
-- timestamps and recommendation attribution only: never a description,
-- name, phone, password, session or recommendation score.

CREATE TABLE IF NOT EXISTS service_request_event (
    id                       TEXT PRIMARY KEY,
    request_id               TEXT NOT NULL REFERENCES service_request (id),
    -- 1, 2, 3, ... per request, in commit order (assigned under the
    -- database write lock the recorded change already holds).
    sequence                 INTEGER NOT NULL CHECK (sequence >= 1),
    event_type               TEXT NOT NULL CHECK (event_type IN (
                                 'created', 'worker_requested', 'accepted', 'declined', 'completed', 'cancelled')),
    from_status              TEXT CHECK (from_status IS NULL OR from_status IN ('OPEN', 'REQUESTED', 'ACCEPTED')),
    to_status                TEXT NOT NULL CHECK (to_status IN ('OPEN', 'REQUESTED', 'ACCEPTED', 'COMPLETED', 'CANCELLED')),
    -- The worker the event concerns: the requested worker, or the assigned
    -- worker who accepted, declined or completed, or who held the request
    -- when it was cancelled. NULL for created and for a cancel from OPEN.
    worker_id                TEXT REFERENCES worker (id),
    actor_role               TEXT NOT NULL CHECK (actor_role IN ('customer', 'worker', 'system')),
    occurred_at              TEXT NOT NULL,
    -- worker_requested only: the request's latest stored recommendation set
    -- at that moment (NULL if it had none), and the worker's rank in it
    -- (NULL if the worker was not in it -- "off-list").
    recommendation_set_id    TEXT REFERENCES recommendation_set (id),
    recommended_rank         INTEGER CHECK (recommended_rank IS NULL OR recommended_rank >= 1),
    -- accepted / declined / completed, and a cancel from REQUESTED or
    -- ACCEPTED: the worker_requested event of the attempt it ends or
    -- advances. NULL when that attempt predates the ledger.
    worker_request_event_id  TEXT REFERENCES service_request_event (id),
    UNIQUE (request_id, sequence),
    CHECK (
        (event_type = 'created' AND from_status IS NULL AND to_status = 'OPEN' AND worker_id IS NULL
            AND worker_request_event_id IS NULL)
        OR (event_type = 'worker_requested' AND from_status = 'OPEN' AND to_status = 'REQUESTED'
            AND worker_id IS NOT NULL AND worker_request_event_id IS NULL)
        OR (event_type = 'accepted' AND from_status = 'REQUESTED' AND to_status = 'ACCEPTED' AND worker_id IS NOT NULL)
        OR (event_type = 'declined' AND from_status = 'REQUESTED' AND to_status = 'OPEN' AND worker_id IS NOT NULL)
        OR (event_type = 'completed' AND from_status = 'ACCEPTED' AND to_status = 'COMPLETED' AND worker_id IS NOT NULL)
        OR (event_type = 'cancelled' AND to_status = 'CANCELLED' AND (
            (from_status = 'OPEN' AND worker_id IS NULL AND worker_request_event_id IS NULL)
            OR (from_status IN ('REQUESTED', 'ACCEPTED') AND worker_id IS NOT NULL)))
    ),
    -- Attribution belongs to worker_requested only; a rank needs its set.
    CHECK (event_type = 'worker_requested' OR (recommendation_set_id IS NULL AND recommended_rank IS NULL)),
    CHECK (recommended_rank IS NULL OR recommendation_set_id IS NOT NULL)
);

-- Ordered retrieval by request is UNIQUE (request_id, sequence) above.
CREATE INDEX IF NOT EXISTS service_request_event_set_idx
    ON service_request_event (recommendation_set_id) WHERE recommendation_set_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS service_request_event_attempt_idx
    ON service_request_event (worker_request_event_id) WHERE worker_request_event_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS service_request_event_type_idx ON service_request_event (event_type, request_id);

-- One created event per request; per attempt, at most one acceptance and at
-- most one ending (declined, completed or cancelled).
CREATE UNIQUE INDEX IF NOT EXISTS service_request_event_one_created_idx
    ON service_request_event (request_id) WHERE event_type = 'created';
CREATE UNIQUE INDEX IF NOT EXISTS service_request_event_one_acceptance_idx
    ON service_request_event (worker_request_event_id) WHERE event_type = 'accepted';
CREATE UNIQUE INDEX IF NOT EXISTS service_request_event_one_ending_idx
    ON service_request_event (worker_request_event_id) WHERE event_type IN ('declined', 'completed', 'cancelled');

-- Append-only: no application path edits or removes an event, and the
-- database refuses it too.
CREATE TRIGGER IF NOT EXISTS service_request_event_no_update
    BEFORE UPDATE ON service_request_event
    BEGIN SELECT RAISE(ABORT, 'service_request_event is append-only'); END;
CREATE TRIGGER IF NOT EXISTS service_request_event_no_delete
    BEFORE DELETE ON service_request_event
    BEGIN SELECT RAISE(ABORT, 'service_request_event is append-only'); END;
