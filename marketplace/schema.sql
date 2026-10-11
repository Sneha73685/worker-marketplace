-- Worker Marketplace persistence (docs/marketplace.md). Real product state
-- only -- never simulator worlds, tasks or interactions. IDs are UUID
-- strings; timestamps are ISO-8601 UTC strings.

CREATE TABLE IF NOT EXISTS customer (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    phone       TEXT NOT NULL,
    zone_id     TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS worker (
    id                   TEXT PRIMARY KEY,
    name                 TEXT NOT NULL,
    phone                TEXT NOT NULL,
    zone_id              TEXT NOT NULL,
    service_radius_km    REAL NOT NULL CHECK (service_radius_km > 0),
    category_id          TEXT NOT NULL,
    years_experience     INTEGER NOT NULL CHECK (years_experience >= 0),
    price                INTEGER NOT NULL CHECK (price >= 1),
    bio                  TEXT,
    verification_status  TEXT NOT NULL CHECK (verification_status IN ('unverified', 'verified')),
    availability         TEXT NOT NULL CHECK (availability IN ('available', 'unavailable')),
    created_at           TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS worker_category_zone_idx ON worker (category_id, zone_id);
CREATE INDEX IF NOT EXISTS worker_availability_idx ON worker (availability);

CREATE TABLE IF NOT EXISTS worker_skill (
    worker_id  TEXT NOT NULL REFERENCES worker (id) ON DELETE CASCADE,
    skill_id   TEXT NOT NULL,
    PRIMARY KEY (worker_id, skill_id)
);

CREATE INDEX IF NOT EXISTS worker_skill_skill_idx ON worker_skill (skill_id);

CREATE TABLE IF NOT EXISTS service_request (
    id                   TEXT PRIMARY KEY,
    customer_id          TEXT NOT NULL REFERENCES customer (id),
    description          TEXT NOT NULL,
    category_id          TEXT,
    zone_id              TEXT NOT NULL,
    budget               INTEGER CHECK (budget IS NULL OR budget >= 0),
    urgency              TEXT,
    status               TEXT NOT NULL CHECK (status IN ('OPEN', 'REQUESTED', 'ACCEPTED', 'COMPLETED', 'CANCELLED')),
    requested_worker_id  TEXT REFERENCES worker (id),
    created_at           TEXT NOT NULL,
    requested_at         TEXT,
    accepted_at          TEXT,
    completed_at         TEXT,
    cancelled_at         TEXT,
    -- Which worker/timestamp fields each status requires (docs/marketplace.md).
    CHECK (
        (status = 'OPEN' AND requested_worker_id IS NULL AND requested_at IS NULL
            AND accepted_at IS NULL AND completed_at IS NULL AND cancelled_at IS NULL)
        OR (status = 'REQUESTED' AND requested_worker_id IS NOT NULL AND requested_at IS NOT NULL
            AND accepted_at IS NULL AND completed_at IS NULL AND cancelled_at IS NULL)
        OR (status = 'ACCEPTED' AND requested_worker_id IS NOT NULL AND requested_at IS NOT NULL
            AND accepted_at IS NOT NULL AND completed_at IS NULL AND cancelled_at IS NULL)
        OR (status = 'COMPLETED' AND requested_worker_id IS NOT NULL AND requested_at IS NOT NULL
            AND accepted_at IS NOT NULL AND completed_at IS NOT NULL AND cancelled_at IS NULL)
        OR (status = 'CANCELLED' AND cancelled_at IS NOT NULL AND completed_at IS NULL)
    )
);

CREATE INDEX IF NOT EXISTS service_request_customer_idx ON service_request (customer_id, created_at);
CREATE INDEX IF NOT EXISTS service_request_worker_idx ON service_request (requested_worker_id, status);
CREATE INDEX IF NOT EXISTS service_request_status_idx ON service_request (status);

-- One row per request created through a keyed POST /service-requests
-- (docs/marketplace.md, "Idempotent creation"): the client's
-- Idempotency-Key, the request it created, and the SHA-256 of the
-- normalized body it was created from. Written in the same transaction as
-- its service_request row and never updated or deleted, so a late retry of
-- the same key always finds it. Kept out of service_request so a request's
-- API representation is unchanged.
CREATE TABLE IF NOT EXISTS service_request_idempotency (
    idempotency_key  TEXT PRIMARY KEY,
    request_id       TEXT NOT NULL UNIQUE REFERENCES service_request (id),
    payload_sha256   TEXT NOT NULL,
    created_at       TEXT NOT NULL
);

-- One recommender run for one request (docs/marketplace.md). A request can
-- be recommended for more than once (edited while OPEN, new workers), so
-- every run is its own set. request_snapshot is the exact observable task
-- row the recommender saw, as deterministic JSON.
CREATE TABLE IF NOT EXISTS recommendation_set (
    id                TEXT PRIMARY KEY,
    request_id        TEXT NOT NULL REFERENCES service_request (id),
    model_version     TEXT NOT NULL,
    generated_at      TEXT NOT NULL,
    candidate_count   INTEGER NOT NULL CHECK (candidate_count >= 0),
    request_snapshot  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS recommendation_set_request_idx ON recommendation_set (request_id, generated_at);

-- The ranked workers shown for a set (top N only).
CREATE TABLE IF NOT EXISTS recommendation (
    set_id     TEXT NOT NULL REFERENCES recommendation_set (id),
    worker_id  TEXT NOT NULL REFERENCES worker (id),
    rank       INTEGER NOT NULL CHECK (rank >= 1),
    score      REAL NOT NULL,
    PRIMARY KEY (set_id, worker_id),
    UNIQUE (set_id, rank)
);

-- Sign-in accounts (docs/marketplace.md, "Authentication"). Additive: the
-- link to a profile lives here, so customer and worker are unchanged and a
-- profile may have no account (every profile created before accounts
-- existed, and any still created through POST /customers or /workers).
-- Each account has exactly one profile, of its own role, and no profile has
-- two accounts. login_phone is normalized (spaces and hyphens removed) and
-- is an identifier only: nothing has verified that the caller owns it.
CREATE TABLE IF NOT EXISTS account (
    id             TEXT PRIMARY KEY,
    role           TEXT NOT NULL CHECK (role IN ('customer', 'worker')),
    login_phone    TEXT NOT NULL UNIQUE,
    password_hash  TEXT NOT NULL,
    customer_id    TEXT UNIQUE REFERENCES customer (id),
    worker_id      TEXT UNIQUE REFERENCES worker (id),
    disabled_at    TEXT,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    CHECK (
        (role = 'customer' AND customer_id IS NOT NULL AND worker_id IS NULL)
        OR (role = 'worker' AND worker_id IS NOT NULL AND customer_id IS NULL)
    )
);

-- Server-side sign-in sessions. Only the SHA-256 of the bearer token is
-- stored, never the token. expires_at is the absolute expiry; idle expiry
-- is measured from last_seen_at. A revoked session is never valid again.
CREATE TABLE IF NOT EXISTS auth_session (
    id            TEXT PRIMARY KEY,
    account_id    TEXT NOT NULL REFERENCES account (id),
    token_sha256  TEXT NOT NULL UNIQUE,
    created_at    TEXT NOT NULL,
    last_seen_at  TEXT NOT NULL,
    expires_at    TEXT NOT NULL,
    revoked_at    TEXT
);

CREATE INDEX IF NOT EXISTS auth_session_account_idx ON auth_session (account_id);
