-- Marketplace M9: customer ratings of completed jobs (docs/marketplace.md).
-- Additive: applied by marketplace.db.init_db() after schema.sql,
-- schema_events.sql and schema_handoff.sql, which it never changes. Every
-- statement is IF NOT EXISTS, so initializing a Marketplace M8 database adds
-- this table and leaves every existing row untouched. Nothing is backfilled.
--
-- One row per COMPLETED service request: its customer's rating of the worker
-- who completed it. COMPLETED is terminal and only one worker-request
-- attempt can reach it, so the request identifies the job. Written only by
-- marketplace.db.submit_rating, which takes customer_id and worker_id from
-- the request itself. Ratings are product feedback only: nothing here is
-- read by the recommender, the feature pipeline or the M6 outcome report.

CREATE TABLE IF NOT EXISTS service_request_rating (
    request_id   TEXT NOT NULL PRIMARY KEY REFERENCES service_request (id),
    customer_id  TEXT NOT NULL REFERENCES customer (id),
    worker_id    TEXT NOT NULL REFERENCES worker (id),
    -- Deliberately no declared type: an INTEGER column would convert '4' or
    -- 4.0 to 4 before the CHECK runs, so typeof() could not refuse them.
    score        NOT NULL CHECK (typeof(score) = 'integer' AND score BETWEEN 1 AND 5),
    -- NULL, or 1-500 characters that are not all whitespace (the application
    -- stores comments with surrounding whitespace removed).
    comment      TEXT CHECK (comment IS NULL OR (
                     typeof(comment) = 'text' AND length(comment) BETWEEN 1 AND 500
                     AND length(trim(comment, ' ' || char(9, 10, 11, 12, 13))) > 0)),
    created_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS service_request_rating_worker_idx ON service_request_rating (worker_id);

-- The foreign keys only prove the rows exist. A rating must name a COMPLETED
-- request, that request's own customer, and the worker it was completed by.
CREATE TRIGGER IF NOT EXISTS service_request_rating_completed_job
    BEFORE INSERT ON service_request_rating
    WHEN NOT EXISTS (
        SELECT 1 FROM service_request AS sr
        WHERE sr.id = NEW.request_id AND sr.status = 'COMPLETED'
          AND sr.customer_id = NEW.customer_id AND sr.requested_worker_id = NEW.worker_id)
    BEGIN SELECT RAISE(ABORT, 'service_request_rating must name a COMPLETED request, its customer and its worker'); END;

-- Immutable: no application path edits or removes a rating, and the
-- database refuses it too.
CREATE TRIGGER IF NOT EXISTS service_request_rating_no_update
    BEFORE UPDATE ON service_request_rating
    BEGIN SELECT RAISE(ABORT, 'service_request_rating is append-only'); END;
CREATE TRIGGER IF NOT EXISTS service_request_rating_no_delete
    BEFORE DELETE ON service_request_rating
    BEGIN SELECT RAISE(ABORT, 'service_request_rating is append-only'); END;
