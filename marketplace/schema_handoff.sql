-- Marketplace M8: accepted-job handoff (docs/marketplace.md). Additive:
-- applied by marketplace.db.init_db() after schema.sql and
-- schema_events.sql, which it never changes. Every statement is
-- IF NOT EXISTS, so initializing a Marketplace M7 database adds this table
-- and leaves every existing row untouched. Nothing is backfilled: an
-- assignment accepted before M8 has no consent and never discloses contact.
--
-- One row per worker-request attempt whose worker explicitly agreed, when
-- accepting it, that the customer may see their profile contact phone. The
-- row is written in the same transaction as the acceptance (and its
-- `accepted` event), never on its own. It records consent only: whether
-- anything is disclosed now is decided at read time from the request's
-- current status and attempt (marketplace/db.py), so a past consent never
-- outlives its attempt. Identifiers and a timestamp only -- never a phone.

CREATE TABLE IF NOT EXISTS assignment_contact_share (
    -- The attempt (its worker_requested event): at most one consent each.
    worker_request_event_id  TEXT NOT NULL PRIMARY KEY REFERENCES service_request_event (id),
    -- The acceptance of that attempt the consent was given with.
    accepted_event_id        TEXT NOT NULL UNIQUE REFERENCES service_request_event (id),
    request_id               TEXT NOT NULL REFERENCES service_request (id),
    worker_id                TEXT NOT NULL REFERENCES worker (id),
    -- The acceptance's occurred_at: consent and acceptance are one instant.
    shared_at                TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS assignment_contact_share_request_idx ON assignment_contact_share (request_id);

-- The foreign keys only prove the events exist. A consent must name a
-- worker_requested event of the same request and worker, and that
-- attempt's own acceptance, at the same instant.
CREATE TRIGGER IF NOT EXISTS assignment_contact_share_valid_attempt
    BEFORE INSERT ON assignment_contact_share
    WHEN NOT EXISTS (
            SELECT 1 FROM service_request_event AS attempt
            WHERE attempt.id = NEW.worker_request_event_id AND attempt.event_type = 'worker_requested'
              AND attempt.request_id = NEW.request_id AND attempt.worker_id = NEW.worker_id)
        OR NOT EXISTS (
            SELECT 1 FROM service_request_event AS accepted
            WHERE accepted.id = NEW.accepted_event_id AND accepted.event_type = 'accepted'
              AND accepted.worker_request_event_id = NEW.worker_request_event_id
              AND accepted.request_id = NEW.request_id AND accepted.worker_id = NEW.worker_id
              AND accepted.occurred_at = NEW.shared_at)
    BEGIN SELECT RAISE(ABORT, 'assignment_contact_share must name an attempt and its own acceptance'); END;

-- Append-only, like the M6 ledger.
CREATE TRIGGER IF NOT EXISTS assignment_contact_share_no_update
    BEFORE UPDATE ON assignment_contact_share
    BEGIN SELECT RAISE(ABORT, 'assignment_contact_share is append-only'); END;
CREATE TRIGGER IF NOT EXISTS assignment_contact_share_no_delete
    BEFORE DELETE ON assignment_contact_share
    BEGIN SELECT RAISE(ABORT, 'assignment_contact_share is append-only'); END;
