"""
marketplace/db.py

Small, explicit SQLite access layer for the Worker Marketplace
(docs/marketplace.md). No ORM and no shared connection: every caller opens
its own short-lived connection through `transaction()` and passes it to the
functions below, which take that connection as their first argument.

    from marketplace import db
    db.init_db()
    with db.transaction() as conn:
        customer = db.create_customer(conn, name="Asha", phone="9800000000", zone_id="jayanagar")

The database lives at instance/marketplace.db (override with the
MARKETPLACE_DB_PATH environment variable or a `db_path` argument). It is
never placed under data/ or runs/, which belong to the research system.

Field rules live in marketplace/validation.py (config/taxonomy.yaml and
config/zones.yaml are the source of truth; no simulator code is imported).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from marketplace import lifecycle
from marketplace.validation import (  # noqa: F401 -- ValidationError re-exported for callers
    ValidationError, canonical_login_phone, normalize_login_phone, normalize_rating_comment, require_role,
    validate_customer, validate_rating_score, validate_service_request, validate_worker,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = REPO_ROOT / "instance" / "marketplace.db"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
# Marketplace M6's additive event ledger, applied after SCHEMA_PATH (which it
# never changes): see "Lifecycle events" below.
EVENTS_SCHEMA_PATH = Path(__file__).resolve().parent / "schema_events.sql"
# Marketplace M8's additive contact-share consents, applied after both: see
# "Accepted-job handoff" below.
HANDOFF_SCHEMA_PATH = Path(__file__).resolve().parent / "schema_handoff.sql"
# Marketplace M9's additive ratings, applied after all three: see "Ratings"
# below.
FEEDBACK_SCHEMA_PATH = Path(__file__).resolve().parent / "schema_feedback.sql"

# Research-owned directories the marketplace database may never live in.
RESEARCH_DATA_DIRS = (REPO_ROOT / "data", REPO_ROOT / "runs")

# How long a connection waits for another connection's lock before sqlite3
# raises OperationalError ("database is locked"). sqlite3's own default,
# named so it is explicit (and adjustable in tests).
BUSY_TIMEOUT_SECONDS = 5.0

# The service-request fields a customer may set (at creation) or edit
# (while OPEN). Everything else -- customer_id, status, the requested
# worker, timestamps -- is owned by the marketplace.
SERVICE_REQUEST_EDITABLE_FIELDS = ("description", "zone_id", "category_id", "budget", "urgency")

WORKER_FIELDS = (
    "name", "phone", "zone_id", "service_radius_km", "category_id", "years_experience",
    "price", "bio", "verification_status", "availability",
)

# Marketplace M6 lifecycle events (schema_events.sql; "Lifecycle events" below).
EVENT_CREATED = "created"
EVENT_WORKER_REQUESTED = "worker_requested"
EVENT_ACCEPTED = "accepted"
EVENT_DECLINED = "declined"
EVENT_COMPLETED = "completed"
EVENT_CANCELLED = "cancelled"
EVENT_TYPES = (EVENT_CREATED, EVENT_WORKER_REQUESTED, EVENT_ACCEPTED, EVENT_DECLINED, EVENT_COMPLETED, EVENT_CANCELLED)

# Who caused an event: the signed-in customer or worker whose operation it
# is, or "system" for a direct call outside those operations (scripts,
# tests). Never taken from a request body.
ACTOR_CUSTOMER = "customer"
ACTOR_WORKER = "worker"
ACTOR_SYSTEM = "system"
ACTOR_ROLES = (ACTOR_CUSTOMER, ACTOR_WORKER, ACTOR_SYSTEM)


class NotFound(LookupError):
    """A marketplace record that does not exist. `code` names which kind
    (e.g. "worker_not_found") for callers that report it."""

    def __init__(self, message: str, code: str = "not_found"):
        super().__init__(message)
        self.code = code


class Conflict(Exception):
    """An action the record's current state or ownership does not allow,
    with a machine-readable `code` (e.g. "worker_not_assigned")."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------------------
# Connections
# ---------------------------------------------------------------------------

def resolve_db_path(db_path: str | os.PathLike | None = None) -> Path:
    """The database file to use: `db_path`, else MARKETPLACE_DB_PATH, else
    instance/marketplace.db. Refuses any path inside data/ or runs/."""
    path = Path(db_path or os.environ.get("MARKETPLACE_DB_PATH") or DEFAULT_DB_PATH).resolve()
    for research_dir in RESEARCH_DATA_DIRS:
        if path.is_relative_to(research_dir.resolve()):
            raise ValueError(f"marketplace database may not live under research data directory {research_dir}: {path}")
    return path


def connect(db_path: str | os.PathLike | None = None) -> sqlite3.Connection:
    """A new connection with foreign keys enabled and dict-like rows.
    Creates the database's parent directory if needed."""
    path = resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=BUSY_TIMEOUT_SECONDS)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def transaction(db_path: str | os.PathLike | None = None, *, immediate: bool = False) -> Iterator[sqlite3.Connection]:
    """One connection, one transaction: commits on success, rolls back on
    any exception, always closes. Whoever opens it owns it: the functions
    below never begin or commit a transaction themselves (they nest
    savepoints inside the caller's).

    By default the transaction is deferred -- sqlite3 begins it at the
    first write, so reads before that run outside it. `immediate=True`
    begins it with BEGIN IMMEDIATE before anything runs, taking the
    database's write lock up front, so a read-then-write (an idempotency-key
    lookup and the inserts it decides on) cannot interleave with another
    writer. A connection that cannot get the lock within
    BUSY_TIMEOUT_SECONDS raises sqlite3.OperationalError ("database is
    locked") having written nothing."""
    conn = connect(db_path)
    try:
        if immediate:
            conn.execute("BEGIN IMMEDIATE")
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


@contextmanager
def _savepoint(conn: sqlite3.Connection, name: str) -> Iterator[None]:
    """All-or-nothing block inside the caller's transaction: on any error
    every write made inside it is undone, and the error propagates.

    A SAVEPOINT opened while no transaction is active starts one of its own,
    and RELEASE of that outermost savepoint COMMITS it -- before the
    caller's transaction() has decided anything. So when nothing is open yet
    (a deferred transaction() that has only read so far), the caller's
    transaction is begun first, deferred exactly as the savepoint would have
    begun it; the savepoint then nests inside it, and only transaction()
    commits or rolls back."""
    if not conn.in_transaction:
        conn.execute("BEGIN")
    conn.execute(f"SAVEPOINT {name}")
    try:
        yield
    except BaseException:
        conn.execute(f"ROLLBACK TO SAVEPOINT {name}")
        conn.execute(f"RELEASE SAVEPOINT {name}")
        raise
    conn.execute(f"RELEASE SAVEPOINT {name}")


def begin_read(conn: sqlite3.Connection) -> None:
    """Begin a deferred transaction on a `transaction()` connection that has
    not started one, so every later read in it sees one snapshot (sqlite3
    opens no transaction for reads on its own). Takes no write lock.
    RuntimeError if a transaction is already open."""
    if conn.in_transaction:
        raise RuntimeError("begin_read needs a connection with no open transaction")
    conn.execute("BEGIN")


def begin_immediate(conn: sqlite3.Connection) -> None:
    """Take the write lock now, on a `transaction()` connection that has
    only read so far (sqlite3 opens no transaction for reads). For work that
    must read, compute without holding the lock, then re-check and write
    atomically. RuntimeError if a transaction is already open."""
    if conn.in_transaction:
        raise RuntimeError("begin_immediate needs a connection with no open transaction")
    conn.execute("BEGIN IMMEDIATE")


def init_db(db_path: str | os.PathLike | None = None) -> Path:
    """Create the schema if it does not exist yet. Safe to call repeatedly.
    Also adds the Marketplace M6 event ledger (EVENTS_SCHEMA_PATH), the
    Marketplace M8 contact-share table (HANDOFF_SCHEMA_PATH) and the
    Marketplace M9 rating table (FEEDBACK_SCHEMA_PATH) to a database created
    before them, leaving existing rows untouched."""
    with transaction(db_path) as conn:
        conn.executescript(SCHEMA_PATH.read_text())
        conn.executescript(EVENTS_SCHEMA_PATH.read_text())
        conn.executescript(HANDOFF_SCHEMA_PATH.read_text())
        conn.executescript(FEEDBACK_SCHEMA_PATH.read_text())
    return resolve_db_path(db_path)


def _new_id() -> str:
    return str(uuid.uuid4())


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Customers
# ---------------------------------------------------------------------------

def create_customer(conn: sqlite3.Connection, *, name: str, phone: str, zone_id: str) -> dict:
    validate_customer({"name": name, "phone": phone, "zone_id": zone_id})
    customer = {"id": _new_id(), "name": name, "phone": phone, "zone_id": zone_id, "created_at": _now()}
    conn.execute(
        "INSERT INTO customer (id, name, phone, zone_id, created_at) VALUES (:id, :name, :phone, :zone_id, :created_at)",
        customer,
    )
    return customer


def get_customer(conn: sqlite3.Connection, customer_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM customer WHERE id = ?", (customer_id,)).fetchone()
    return dict(row) if row else None


# ---------------------------------------------------------------------------
# Workers -- returned with their sorted `skills` list
# ---------------------------------------------------------------------------

def _worker_skills(conn: sqlite3.Connection, worker_id: str) -> list[str]:
    rows = conn.execute("SELECT skill_id FROM worker_skill WHERE worker_id = ? ORDER BY skill_id", (worker_id,))
    return [row["skill_id"] for row in rows]


def _replace_worker_skills(conn: sqlite3.Connection, worker_id: str, skills) -> None:
    conn.execute("DELETE FROM worker_skill WHERE worker_id = ?", (worker_id,))
    conn.executemany(
        "INSERT INTO worker_skill (worker_id, skill_id) VALUES (?, ?)",
        [(worker_id, skill_id) for skill_id in sorted(set(skills))],
    )


def create_worker(
    conn: sqlite3.Connection,
    *,
    name: str,
    phone: str,
    zone_id: str,
    service_radius_km: float,
    category_id: str,
    years_experience: int,
    price: int,
    bio: str | None = None,
    skills=(),
    verification_status: str = "unverified",
    availability: str = "available",
    worker_id: str | None = None,
) -> dict:
    """`worker_id` exists for the development seed only (marketplace/demo_seed.py),
    which needs stable ids to stay idempotent. Routes never pass it: POST
    /workers rejects an `id`/`worker_id` field."""
    worker = {
        "name": name, "phone": phone, "zone_id": zone_id, "service_radius_km": service_radius_km,
        "category_id": category_id, "years_experience": years_experience, "price": price, "bio": bio,
        "verification_status": verification_status, "availability": availability,
    }
    validate_worker(worker, skills)
    worker = {"id": worker_id or _new_id(), **worker, "created_at": _now()}
    with _savepoint(conn, "create_worker"):
        conn.execute(
            """INSERT INTO worker (id, name, phone, zone_id, service_radius_km, category_id, years_experience,
                                   price, bio, verification_status, availability, created_at)
               VALUES (:id, :name, :phone, :zone_id, :service_radius_km, :category_id, :years_experience,
                       :price, :bio, :verification_status, :availability, :created_at)""",
            worker,
        )
        _replace_worker_skills(conn, worker["id"], skills)
    return get_worker(conn, worker["id"])


def get_worker(conn: sqlite3.Connection, worker_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM worker WHERE id = ?", (worker_id,)).fetchone()
    if row is None:
        return None
    return {**dict(row), "skills": _worker_skills(conn, worker_id)}


def list_workers(
    conn: sqlite3.Connection,
    *,
    category_id: str | None = None,
    zone_id: str | None = None,
    availability: str | None = None,
) -> list[dict]:
    """Workers matching every filter given, oldest first."""
    rows = conn.execute(
        """SELECT id FROM worker
           WHERE (:category_id IS NULL OR category_id = :category_id)
             AND (:zone_id IS NULL OR zone_id = :zone_id)
             AND (:availability IS NULL OR availability = :availability)
           ORDER BY created_at, id""",
        {"category_id": category_id, "zone_id": zone_id, "availability": availability},
    )
    return [get_worker(conn, row["id"]) for row in rows.fetchall()]


def update_worker(conn: sqlite3.Connection, worker_id: str, *, skills=None, **changes) -> dict:
    """Change any of WORKER_FIELDS (and, if given, replace `skills`). The
    full updated profile is re-validated before anything is written."""
    unknown = sorted(set(changes) - set(WORKER_FIELDS))
    if unknown:
        raise ValidationError(f"cannot update worker field(s) {unknown}")
    current = get_worker(conn, worker_id)
    if current is None:
        raise NotFound(f"no worker with id {worker_id!r}")
    updated = {field: current[field] for field in WORKER_FIELDS} | changes
    validate_worker(updated, current["skills"] if skills is None else skills)
    with _savepoint(conn, "update_worker"):
        if changes:
            assignments = ", ".join(f"{field} = :{field}" for field in changes)  # field names come from WORKER_FIELDS only
            conn.execute(f"UPDATE worker SET {assignments} WHERE id = :id", {**changes, "id": worker_id})
        if skills is not None:
            _replace_worker_skills(conn, worker_id, skills)
    return get_worker(conn, worker_id)


# ---------------------------------------------------------------------------
# Service requests
# ---------------------------------------------------------------------------

def create_service_request(
    conn: sqlite3.Connection,
    *,
    customer_id: str,
    description: str,
    zone_id: str,
    category_id: str | None = None,
    budget: int | None = None,
    urgency: str | None = None,
    actor_role: str = ACTOR_SYSTEM,
) -> dict:
    """A new request, always created OPEN, together with its `created`
    event (all-or-nothing). Status changes go through
    `transition_service_request` only. A nonexistent `customer_id` fails the
    customer foreign key (sqlite3.IntegrityError). `actor_role` is who
    created it: the customer route passes ACTOR_CUSTOMER, never a client
    value."""
    _check_actor_role(actor_role)
    validate_service_request(
        {"description": description, "zone_id": zone_id, "category_id": category_id, "budget": budget, "urgency": urgency},
    )
    request = {
        "id": _new_id(), "customer_id": customer_id, "description": description, "category_id": category_id,
        "zone_id": zone_id, "budget": budget, "urgency": urgency, "status": lifecycle.OPEN, "created_at": _now(),
    }
    with _savepoint(conn, "create_service_request"):
        conn.execute(
            """INSERT INTO service_request (id, customer_id, description, category_id, zone_id, budget, urgency,
                                            status, created_at)
               VALUES (:id, :customer_id, :description, :category_id, :zone_id, :budget, :urgency,
                       :status, :created_at)""",
            request,
        )
        _insert_event(
            conn, request_id=request["id"], event_type=EVENT_CREATED, from_status=None, to_status=lifecycle.OPEN,
            actor_role=actor_role, occurred_at=request["created_at"],
        )
    return get_service_request(conn, request["id"])


def get_service_request(conn: sqlite3.Connection, request_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM service_request WHERE id = ?", (request_id,)).fetchone()
    return dict(row) if row else None


def get_service_request_for_customer(conn: sqlite3.Connection, request_id: str, customer_id: str) -> dict | None:
    """The request only if it belongs to `customer_id`: None alike for a
    request that does not exist and for another customer's (one query, so
    the two cannot be told apart)."""
    row = conn.execute(
        "SELECT * FROM service_request WHERE id = ? AND customer_id = ?", (request_id, customer_id),
    ).fetchone()
    return dict(row) if row else None


def get_service_request_for_worker(conn: sqlite3.Connection, request_id: str, worker_id: str) -> dict | None:
    """The request only if it is assigned to `worker_id` (its
    requested_worker_id), whatever its status: None alike for a request that
    does not exist and for one assigned to another worker or to none (one
    query, so they cannot be told apart). Assignment changes over time
    (a decline clears it), so a caller that acts on the answer must hold
    the write lock -- transaction(immediate=True) -- until it has acted."""
    row = conn.execute(
        "SELECT * FROM service_request WHERE id = ? AND requested_worker_id = ?", (request_id, worker_id),
    ).fetchone()
    return dict(row) if row else None


# ---------------------------------------------------------------------------
# Idempotent creation (docs/marketplace.md, "Idempotent creation"). The
# client's Idempotency-Key identifies the logical submission; the payload
# fingerprint only detects a key reused for a different body -- it never
# identifies a request.
# ---------------------------------------------------------------------------

# The optional create fields: omitting one means the same as sending null.
SERVICE_REQUEST_OPTIONAL_FIELDS = ("category_id", "budget", "urgency")


def _canonical_json_value(value):
    """JSON numbers compare by value: an integral float (5.0, 5e0) becomes
    the int it equals, so it fingerprints like 5. Booleans stay booleans
    (True is not 1). Every other value is kept as decoded."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: _canonical_json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_canonical_json_value(item) for item in value]
    return value


def service_request_fingerprint(body: dict) -> str:
    """SHA-256 (hex) of the normalized create body: every field the client
    sent -- including ones the create would reject, so a key's mismatch
    check never depends on validation -- with omitted optional fields set to
    null and numbers compared by value. Strings are compared exactly (no
    trimming or Unicode normalization). Canonical JSON: sorted keys, no
    whitespace, ASCII-escaped."""
    normalized = {field: None for field in SERVICE_REQUEST_OPTIONAL_FIELDS} | _canonical_json_value(body)
    canonical = json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def get_idempotency_record(conn: sqlite3.Connection, idempotency_key: str) -> dict | None:
    """The {request_id, payload_sha256} committed under this key, or None."""
    row = conn.execute(
        "SELECT request_id, payload_sha256 FROM service_request_idempotency WHERE idempotency_key = ?",
        (idempotency_key,),
    ).fetchone()
    return dict(row) if row else None


def get_service_request_by_idempotency_key(conn: sqlite3.Connection, idempotency_key: str) -> dict | None:
    """The request created under this key, or None if none is committed."""
    row = conn.execute(
        """SELECT service_request.* FROM service_request_idempotency
           JOIN service_request ON service_request.id = service_request_idempotency.request_id
           WHERE service_request_idempotency.idempotency_key = ?""",
        (idempotency_key,),
    ).fetchone()
    return dict(row) if row else None


def get_service_request_by_idempotency_key_for_customer(
    conn: sqlite3.Connection, idempotency_key: str, customer_id: str,
) -> dict | None:
    """The request created under this key only if it belongs to
    `customer_id`: None alike for a key with nothing committed and for
    another customer's key."""
    row = conn.execute(
        """SELECT service_request.* FROM service_request_idempotency
           JOIN service_request ON service_request.id = service_request_idempotency.request_id
           WHERE service_request_idempotency.idempotency_key = ? AND service_request.customer_id = ?""",
        (idempotency_key, customer_id),
    ).fetchone()
    return dict(row) if row else None


def create_keyed_service_request(
    conn: sqlite3.Connection, *, idempotency_key: str, payload_sha256: str, **fields,
) -> dict:
    """create_service_request plus its idempotency row, all-or-nothing. The
    caller owns the transaction and must have opened it with
    `transaction(immediate=True)` and found no row for the key in it, so no
    other writer can have recorded the key in between."""
    if not conn.in_transaction:
        raise RuntimeError("create_keyed_service_request needs the caller's transaction(immediate=True)")
    with _savepoint(conn, "create_keyed_service_request"):
        service_request = create_service_request(conn, **fields)
        conn.execute(
            """INSERT INTO service_request_idempotency (idempotency_key, request_id, payload_sha256, created_at)
               VALUES (?, ?, ?, ?)""",
            (idempotency_key, service_request["id"], payload_sha256, _now()),
        )
    return service_request


def list_service_requests(
    conn: sqlite3.Connection,
    *,
    customer_id: str | None = None,
    requested_worker_id: str | None = None,
    status: str | None = None,
) -> list[dict]:
    """Requests matching every filter given, newest first."""
    rows = conn.execute(
        """SELECT * FROM service_request
           WHERE (:customer_id IS NULL OR customer_id = :customer_id)
             AND (:requested_worker_id IS NULL OR requested_worker_id = :requested_worker_id)
             AND (:status IS NULL OR status = :status)
           ORDER BY created_at DESC, id""",
        {"customer_id": customer_id, "requested_worker_id": requested_worker_id, "status": status},
    )
    return [dict(row) for row in rows]


def list_service_requests_for_customer(conn: sqlite3.Connection, customer_id: str) -> list[dict]:
    """One customer's requests only, newest first."""
    return list_service_requests(conn, customer_id=customer_id)


def _iso(moment: datetime) -> str:
    """`moment` in the same UTC isoformat() the service-request and
    recommendation timestamps are stored in, so they compare as strings."""
    return _aware("moment", moment).astimezone(timezone.utc).isoformat()


def count_open_service_requests(conn: sqlite3.Connection, customer_id: str) -> int:
    """How many of this customer's requests are OPEN right now."""
    row = conn.execute(
        "SELECT COUNT(*) FROM service_request WHERE customer_id = ? AND status = ?", (customer_id, lifecycle.OPEN),
    ).fetchone()
    return row[0]


def service_requests_created_since(conn: sqlite3.Connection, customer_id: str, since: datetime) -> tuple[int, str | None]:
    """(how many requests this customer created at or after `since`, the
    oldest of their created_at values or None)."""
    row = conn.execute(
        "SELECT COUNT(*), MIN(created_at) FROM service_request WHERE customer_id = ? AND created_at >= ?",
        (customer_id, _iso(since)),
    ).fetchone()
    return row[0], row[1]


def latest_recommendation_generated_at(conn: sqlite3.Connection, request_id: str) -> str | None:
    """When the most recent recommendation set for this request was generated."""
    row = conn.execute("SELECT MAX(generated_at) FROM recommendation_set WHERE request_id = ?", (request_id,)).fetchone()
    return row[0]


def recommendation_sets_since(conn: sqlite3.Connection, customer_id: str, since: datetime) -> tuple[int, str | None]:
    """(how many recommendation sets were generated at or after `since` for
    this customer's requests, the oldest generated_at among them or None)."""
    row = conn.execute(
        """SELECT COUNT(*), MIN(recommendation_set.generated_at) FROM recommendation_set
           JOIN service_request ON service_request.id = recommendation_set.request_id
           WHERE service_request.customer_id = ? AND recommendation_set.generated_at >= ?""",
        (customer_id, _iso(since)),
    ).fetchone()
    return row[0], row[1]


def update_service_request(conn: sqlite3.Connection, request_id: str, **changes) -> dict:
    """Edit SERVICE_REQUEST_EDITABLE_FIELDS of an OPEN request. The full
    resulting request is validated before anything is written; a request
    that is no longer OPEN raises lifecycle.InvalidTransition."""
    unknown = sorted(set(changes) - set(SERVICE_REQUEST_EDITABLE_FIELDS))
    if unknown:
        raise ValidationError(f"cannot update service request field(s) {unknown}")
    if not changes:
        raise ValidationError("an update needs at least one field")
    current = get_service_request(conn, request_id)
    if current is None:
        raise NotFound(f"no service request with id {request_id!r}")
    if current["status"] != lifecycle.OPEN:
        raise lifecycle.InvalidTransition(f"only an OPEN request can be edited; this one is {current['status']}")
    validate_service_request({field: current[field] for field in SERVICE_REQUEST_EDITABLE_FIELDS} | changes)

    assignments = ", ".join(f"{field} = :{field}" for field in changes)  # field names come from SERVICE_REQUEST_EDITABLE_FIELDS only
    with _savepoint(conn, "update_service_request"):
        updated = conn.execute(
            f"UPDATE service_request SET {assignments} WHERE id = :id AND status = :open",
            {**changes, "id": request_id, "open": lifecycle.OPEN},
        )
        if updated.rowcount != 1:
            raise lifecycle.InvalidTransition(f"request {request_id!r} stopped being OPEN while it was being edited")
    return get_service_request(conn, request_id)


def transition_service_request(
    conn: sqlite3.Connection, request_id: str, next_status: str, *, worker_id: str | None = None,
    actor_role: str = ACTOR_SYSTEM,
) -> dict:
    """The one status-mutation primitive: move a request to `next_status`
    through lifecycle.transition_request, stamping the matching timestamp.
    Requesting a worker (OPEN -> REQUESTED) needs `worker_id`; a decline
    (REQUESTED -> OPEN) clears it.

    The status change and its lifecycle event (record_transition_event) are
    written together or not at all; the event's occurred_at is the same
    moment as the status timestamp.

    It checks only the lifecycle, not who is acting. Routes never call it:
    they use the explicit operations below (cancel_service_request,
    request_worker, accept/decline/complete_service_request), which verify
    the actor first and pass their own `actor_role`."""
    _check_actor_role(actor_role)
    current = get_service_request(conn, request_id)
    if current is None:
        raise NotFound(f"no service request with id {request_id!r}")
    lifecycle.transition_request(current["status"], next_status)

    now = _now()
    changes: dict = {"status": next_status}
    if next_status == lifecycle.REQUESTED:
        if worker_id is None:
            raise ValidationError("requesting a worker needs worker_id")
        changes |= {"requested_worker_id": worker_id, "requested_at": now}
    elif worker_id is not None:
        raise ValidationError(f"worker_id is only accepted when moving to {lifecycle.REQUESTED}")
    elif next_status == lifecycle.OPEN:
        changes |= {"requested_worker_id": None, "requested_at": None}
    elif next_status == lifecycle.ACCEPTED:
        changes["accepted_at"] = now
    elif next_status == lifecycle.COMPLETED:
        changes["completed_at"] = now
    elif next_status == lifecycle.CANCELLED:
        changes["cancelled_at"] = now

    assignments = ", ".join(f"{field} = :{field}" for field in changes)  # fixed field names only
    with _savepoint(conn, "transition_service_request"):
        updated = conn.execute(
            f"UPDATE service_request SET {assignments} WHERE id = :id AND status = :expected_status",
            {**changes, "id": request_id, "expected_status": current["status"]},
        )
        if updated.rowcount != 1:
            raise lifecycle.InvalidTransition(f"request {request_id!r} changed status concurrently")
        record_transition_event(
            conn, current, next_status, worker_id=worker_id, actor_role=actor_role, occurred_at=now,
        )
    return get_service_request(conn, request_id)


# ---------------------------------------------------------------------------
# Recommendations -- a set and its ranked rows are written together or not
# at all
# ---------------------------------------------------------------------------

def create_recommendation_rows(conn: sqlite3.Connection, set_id: str, ranked: list) -> None:
    conn.executemany(
        "INSERT INTO recommendation (set_id, worker_id, rank, score) VALUES (?, ?, ?, ?)",
        [(set_id, row["worker_id"], row["rank"], row["score"]) for row in ranked],
    )


def create_recommendation_set(
    conn: sqlite3.Connection,
    *,
    request_id: str,
    model_version: str,
    generated_at: str,
    candidate_count: int,
    request_snapshot: str,
    ranked: list,
) -> dict:
    """Persist one recommender run: the set row plus its ranked rows,
    atomically. Returns the set with its `recommendations`."""
    recommendation_set = {
        "id": _new_id(), "request_id": request_id, "model_version": model_version, "generated_at": generated_at,
        "candidate_count": candidate_count, "request_snapshot": request_snapshot,
    }
    with _savepoint(conn, "create_recommendation_set"):
        conn.execute(
            """INSERT INTO recommendation_set (id, request_id, model_version, generated_at, candidate_count, request_snapshot)
               VALUES (:id, :request_id, :model_version, :generated_at, :candidate_count, :request_snapshot)""",
            recommendation_set,
        )
        create_recommendation_rows(conn, recommendation_set["id"], ranked)
    return {**recommendation_set, "recommendations": get_recommendation_rows(conn, recommendation_set["id"])}


def get_recommendation_rows(conn: sqlite3.Connection, set_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT worker_id, rank, score FROM recommendation WHERE set_id = ? ORDER BY rank", (set_id,),
    )
    return [dict(row) for row in rows]


def get_latest_recommendation_set(conn: sqlite3.Connection, request_id: str) -> dict | None:
    """The most recently generated set for a request, with its rows; None
    if the request has never been recommended for."""
    row = conn.execute(
        "SELECT * FROM recommendation_set WHERE request_id = ? ORDER BY generated_at DESC, rowid DESC LIMIT 1",
        (request_id,),
    ).fetchone()
    if row is None:
        return None
    return {**dict(row), "recommendations": get_recommendation_rows(conn, row["id"])}


# ---------------------------------------------------------------------------
# Lifecycle events (Marketplace M6; docs/marketplace.md, "Lifecycle events").
# An append-only ledger: one service_request_event row per committed
# creation or status change, inserted by create_service_request and
# transition_service_request inside the same savepoint as the change, so a
# rollback removes both. Rows are never updated or deleted (the schema's
# triggers refuse it).
# ---------------------------------------------------------------------------

# Each lifecycle transition and the one event type that records it.
TRANSITION_EVENTS = {
    (lifecycle.OPEN, lifecycle.REQUESTED): EVENT_WORKER_REQUESTED,
    (lifecycle.REQUESTED, lifecycle.ACCEPTED): EVENT_ACCEPTED,
    (lifecycle.REQUESTED, lifecycle.OPEN): EVENT_DECLINED,
    (lifecycle.ACCEPTED, lifecycle.COMPLETED): EVENT_COMPLETED,
    (lifecycle.OPEN, lifecycle.CANCELLED): EVENT_CANCELLED,
    (lifecycle.REQUESTED, lifecycle.CANCELLED): EVENT_CANCELLED,
    (lifecycle.ACCEPTED, lifecycle.CANCELLED): EVENT_CANCELLED,
}

# The events that end a worker-request attempt; an attempt has at most one.
ATTEMPT_ENDING_EVENTS = (EVENT_DECLINED, EVENT_COMPLETED, EVENT_CANCELLED)


def _check_actor_role(actor_role: str) -> None:
    if actor_role not in ACTOR_ROLES:
        raise ValueError(f"actor_role must be one of {list(ACTOR_ROLES)}, got {actor_role!r}")


def _insert_event(
    conn: sqlite3.Connection,
    *,
    request_id: str,
    event_type: str,
    from_status: str | None,
    to_status: str,
    actor_role: str,
    occurred_at: str,
    worker_id: str | None = None,
    recommendation_set_id: str | None = None,
    recommended_rank: int | None = None,
    worker_request_event_id: str | None = None,
) -> dict:
    """Append one event. Its `sequence` is the next for its request; the
    caller has already written in this transaction (the request insert or
    its status change), so it holds the database write lock and no other
    writer can take the same number (UNIQUE (request_id, sequence) backs
    this up)."""
    (sequence,) = conn.execute(
        "SELECT COALESCE(MAX(sequence), 0) + 1 FROM service_request_event WHERE request_id = ?", (request_id,),
    ).fetchone()
    event = {
        "id": _new_id(), "request_id": request_id, "sequence": sequence, "event_type": event_type,
        "from_status": from_status, "to_status": to_status, "worker_id": worker_id, "actor_role": actor_role,
        "occurred_at": occurred_at, "recommendation_set_id": recommendation_set_id,
        "recommended_rank": recommended_rank, "worker_request_event_id": worker_request_event_id,
    }
    conn.execute(
        """INSERT INTO service_request_event (id, request_id, sequence, event_type, from_status, to_status, worker_id,
                                              actor_role, occurred_at, recommendation_set_id, recommended_rank,
                                              worker_request_event_id)
           VALUES (:id, :request_id, :sequence, :event_type, :from_status, :to_status, :worker_id,
                   :actor_role, :occurred_at, :recommendation_set_id, :recommended_rank,
                   :worker_request_event_id)""",
        event,
    )
    return event


def recommendation_attribution(conn: sqlite3.Connection, request_id: str, worker_id: str) -> tuple[str | None, int | None]:
    """(set id, rank) for requesting `worker_id` now: the request's latest
    stored recommendation set -- the one GET .../recommendations serves,
    get_latest_recommendation_set's order -- and the worker's rank in it.
    (set id, None) if the worker is not in that set; (None, None) if the
    request has no set. Reads stored rows only; never runs the ranker."""
    latest = get_latest_recommendation_set(conn, request_id)
    if latest is None:
        return None, None
    rank = next((row["rank"] for row in latest["recommendations"] if row["worker_id"] == worker_id), None)
    return latest["id"], rank


def active_worker_request_event_id(conn: sqlite3.Connection, request_id: str, worker_id: str) -> str | None:
    """The worker_requested event of the attempt that currently holds
    `request_id` for `worker_id`: that worker's most recent
    worker_requested event for the request that no declined, completed or
    cancelled event has ended yet. None when the assignment predates the
    ledger (partial history)."""
    row = conn.execute(
        """SELECT attempt.id FROM service_request_event AS attempt
           WHERE attempt.request_id = ? AND attempt.worker_id = ? AND attempt.event_type = ?
             AND NOT EXISTS (
                 SELECT 1 FROM service_request_event AS ending
                 WHERE ending.worker_request_event_id = attempt.id AND ending.event_type IN (?, ?, ?))
           ORDER BY attempt.sequence DESC LIMIT 1""",
        (request_id, worker_id, EVENT_WORKER_REQUESTED, *ATTEMPT_ENDING_EVENTS),
    ).fetchone()
    return row["id"] if row else None


def record_transition_event(
    conn: sqlite3.Connection, current: dict, next_status: str, *, worker_id: str | None, actor_role: str,
    occurred_at: str,
) -> dict:
    """Append the event for moving `current` (the request as read before its
    compare-and-set update) to `next_status`. Called by
    transition_service_request inside its savepoint, after the update.

    - worker_requested: `worker_id` with its recommendation attribution.
    - accepted / declined / completed, and cancelled from REQUESTED or
      ACCEPTED: the assigned worker (current.requested_worker_id, which a
      decline is about to clear) and the attempt being advanced or ended.
    - cancelled from OPEN: no worker, no attempt."""
    from_status = current["status"]
    event_type = TRANSITION_EVENTS[(from_status, next_status)]
    request_id = current["id"]
    if event_type == EVENT_WORKER_REQUESTED:
        set_id, rank = recommendation_attribution(conn, request_id, worker_id)
        return _insert_event(
            conn, request_id=request_id, event_type=event_type, from_status=from_status, to_status=next_status,
            actor_role=actor_role, occurred_at=occurred_at, worker_id=worker_id, recommendation_set_id=set_id,
            recommended_rank=rank,
        )
    assigned = current["requested_worker_id"] if from_status in (lifecycle.REQUESTED, lifecycle.ACCEPTED) else None
    attempt = active_worker_request_event_id(conn, request_id, assigned) if assigned is not None else None
    return _insert_event(
        conn, request_id=request_id, event_type=event_type, from_status=from_status, to_status=next_status,
        actor_role=actor_role, occurred_at=occurred_at, worker_id=assigned, worker_request_event_id=attempt,
    )


def list_service_request_events(conn: sqlite3.Connection, request_id: str) -> list[dict]:
    """One request's events in commit order. Read-only; no route serves it."""
    rows = conn.execute(
        "SELECT * FROM service_request_event WHERE request_id = ? ORDER BY sequence", (request_id,),
    )
    return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# Hiring -- one explicit operation per action. Each loads the current state,
# checks the actor and preconditions, moves the status through
# transition_service_request (and so lifecycle.transition_request), and is
# all-or-nothing.
# ---------------------------------------------------------------------------

def _service_request_or_raise(conn: sqlite3.Connection, request_id: str) -> dict:
    service_request = get_service_request(conn, request_id)
    if service_request is None:
        raise NotFound(f"no service request with id {request_id!r}", code="service_request_not_found")
    return service_request


def _worker_or_raise(conn: sqlite3.Connection, worker_id) -> dict:
    if not isinstance(worker_id, str) or not worker_id:
        raise ValidationError("worker_id must be a non-empty string")
    worker = get_worker(conn, worker_id)
    if worker is None:
        raise NotFound(f"no worker with id {worker_id!r}", code="worker_not_found")
    return worker


# The statuses a customer may cancel from: every non-final one, so a request
# whose worker never answers (or never finishes) is never stuck.
CUSTOMER_CANCELLABLE_STATUSES = (lifecycle.OPEN, lifecycle.REQUESTED, lifecycle.ACCEPTED)


def cancel_service_request(conn: sqlite3.Connection, request_id: str) -> dict:
    """The customer's cancel: OPEN, REQUESTED or ACCEPTED -> CANCELLED.
    COMPLETED and CANCELLED requests raise Conflict("request_not_cancellable").
    The status change is a compare-and-set (transition_service_request), so
    a status that changed since it was read is never overwritten."""
    with _savepoint(conn, "cancel_service_request"):
        service_request = _service_request_or_raise(conn, request_id)
        if service_request["status"] not in CUSTOMER_CANCELLABLE_STATUSES:
            raise Conflict(
                "request_not_cancellable",
                f"a {service_request['status']} request can no longer be cancelled",
            )
        return transition_service_request(conn, request_id, lifecycle.CANCELLED, actor_role=ACTOR_CUSTOMER)


def worker_can_receive_requests(conn: sqlite3.Connection, worker_id: str) -> bool:
    """Whether this worker profile has an account that is not disabled --
    someone who can sign in to accept or decline. Account-less profiles
    (created before accounts, or by the development POST /workers) and
    disabled accounts cannot."""
    row = conn.execute("SELECT disabled_at FROM account WHERE worker_id = ?", (worker_id,)).fetchone()
    return row is not None and row["disabled_at"] is None


def request_worker(
    conn: sqlite3.Connection, request_id: str, worker_id, *, is_eligible, check_assignment=None,
) -> dict:
    """The customer chooses a worker: OPEN -> REQUESTED. The worker must be
    available and pass `is_eligible(service_request, worker)` -- the same
    candidate eligibility recommendations use -- but need not have been
    recommended. `check_assignment(service_request, worker)`, if given, runs
    last, before anything is written, and may raise to refuse the
    assignment (marketplace/routes.py: account, cooldown and quota checks)."""
    with _savepoint(conn, "request_worker"):
        service_request = _service_request_or_raise(conn, request_id)
        if service_request["status"] != lifecycle.OPEN:
            raise Conflict(
                "request_not_open",
                f"a worker can only be requested for an OPEN request; this one is {service_request['status']}",
            )
        worker = _worker_or_raise(conn, worker_id)
        if worker["availability"] != "available":
            raise Conflict("worker_not_available", f"worker {worker_id!r} is not currently available")
        if not is_eligible(service_request, worker):
            raise Conflict(
                "worker_not_eligible",
                f"worker {worker_id!r} does not cover this request (category, skills, service area or join date)",
            )
        if check_assignment is not None:
            check_assignment(service_request, worker)
        return transition_service_request(
            conn, request_id, lifecycle.REQUESTED, worker_id=worker_id, actor_role=ACTOR_CUSTOMER,
        )


def _assigned_worker_transition(
    conn: sqlite3.Connection, request_id: str, worker_id, *, expected_status: str, next_status: str, action: str,
    before_transition=None,
) -> dict:
    """`before_transition(service_request, worker)`, if given, runs after the
    assignment and status checks and before anything is written, and may
    raise to refuse the action (accept_service_request's consent checks)."""
    with _savepoint(conn, action):
        service_request = _service_request_or_raise(conn, request_id)
        worker = _worker_or_raise(conn, worker_id)
        if service_request["status"] != expected_status:
            raise Conflict(
                "invalid_request_state",
                f"only a {expected_status} request can be {action}; this one is {service_request['status']}",
            )
        if service_request["requested_worker_id"] != worker_id:
            raise Conflict("worker_not_assigned", f"worker {worker_id!r} is not the worker this request is assigned to")
        if before_transition is not None:
            before_transition(service_request, worker)
        return transition_service_request(conn, request_id, next_status, actor_role=ACTOR_WORKER)


def accept_service_request(
    conn: sqlite3.Connection, request_id: str, worker_id, *, share_contact: bool, contact_phone: str | None = None,
) -> dict:
    """The requested worker accepts: REQUESTED -> ACCEPTED (Marketplace M8).

    `share_contact` is required -- there is no default to omit -- and is the
    worker's answer to sharing their profile contact phone with this
    request's customer while this attempt stays ACCEPTED. With True,
    `contact_phone` is required: the exact profile phone the worker was
    shown and agreed to share. Which answer is allowed is decided here,
    from the ledger, never by the caller:
      - an attempt recorded in the ledger (every assignment since
        Marketplace M6) is accepted only with share_contact=True, and the
        consent is recorded for exactly that attempt; False raises
        Conflict("contact_share_required");
      - an assignment from before the ledger has no attempt to attach
        consent to: it is accepted only with share_contact=False and never
        discloses anything; True raises Conflict("contact_share_unavailable");
      - consent is to one number: a `contact_phone` other than the worker's
        current profile phone raises Conflict("contact_phone_changed").
    Every refusal is decided after the assignment and status checks (a
    request in the wrong state is still invalid_request_state) and before
    anything is written; the caller's write lock (the accept route's BEGIN
    IMMEDIATE) keeps the phone from changing between the check and the
    commit. The acceptance, its event and the consent are one savepoint."""
    if not isinstance(share_contact, bool):
        raise ValidationError("share_contact must be a boolean")
    if share_contact and (not isinstance(contact_phone, str) or not contact_phone):
        raise ValidationError("contact_phone must be the profile phone being shared")
    if not share_contact and contact_phone is not None:
        raise ValidationError("contact_phone is only given when sharing it")

    def check_consent(service_request: dict, worker: dict) -> None:
        tracked = active_worker_request_event_id(conn, request_id, worker_id) is not None
        if share_contact and not tracked:
            raise Conflict(
                "contact_share_unavailable", "contact sharing is not available for a request sent before it existed",
            )
        if not share_contact and tracked:
            raise Conflict(
                "contact_share_required", "accepting this request needs your consent to share your contact phone",
            )
        if share_contact and worker["phone"] != contact_phone:
            raise Conflict(
                "contact_phone_changed", "your profile contact phone has changed; review it and accept again",
            )

    with _savepoint(conn, "accept_service_request"):
        accepted = _assigned_worker_transition(
            conn, request_id, worker_id, expected_status=lifecycle.REQUESTED, next_status=lifecycle.ACCEPTED,
            action="accepted", before_transition=check_consent,
        )
        if share_contact:
            _record_contact_share(conn, request_id, worker_id)
        return accepted


def decline_service_request(conn: sqlite3.Connection, request_id: str, worker_id) -> dict:
    """The requested worker declines: REQUESTED -> OPEN, clearing the worker
    and requested_at so the customer can request someone else."""
    return _assigned_worker_transition(
        conn, request_id, worker_id, expected_status=lifecycle.REQUESTED, next_status=lifecycle.OPEN, action="declined",
    )


def complete_service_request(conn: sqlite3.Connection, request_id: str, worker_id) -> dict:
    """The assigned worker marks the job done: ACCEPTED -> COMPLETED."""
    return _assigned_worker_transition(
        conn, request_id, worker_id, expected_status=lifecycle.ACCEPTED, next_status=lifecycle.COMPLETED,
        action="completed",
    )


WORKER_INBOX_STATUSES = (lifecycle.REQUESTED, lifecycle.ACCEPTED)


def list_worker_service_requests(conn: sqlite3.Connection, worker_id: str) -> list[dict]:
    """Requests currently addressed to this worker (REQUESTED or ACCEPTED),
    most recently requested first."""
    rows = conn.execute(
        """SELECT * FROM service_request
           WHERE requested_worker_id = ? AND status IN (?, ?)
           ORDER BY requested_at DESC, id""",
        (worker_id, *WORKER_INBOX_STATUSES),
    )
    return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# Accepted-job handoff (Marketplace M8). assignment_contact_share holds one
# append-only consent per attempt, written only by accept_service_request.
# Consent never discloses anything by itself: every read below requires the
# request to be ACCEPTED now, for the attempt that holds it now, so a
# completion, cancellation, decline or reassignment ends disclosure.
# ---------------------------------------------------------------------------

def _record_contact_share(conn: sqlite3.Connection, request_id: str, worker_id: str) -> dict:
    """Record consent for the attempt `worker_id` has just accepted. Runs
    inside accept_service_request's savepoint, after the acceptance and its
    event, under the caller's write lock."""
    attempt_id = active_worker_request_event_id(conn, request_id, worker_id)
    accepted = None
    if attempt_id is not None:
        accepted = conn.execute(
            "SELECT id, occurred_at FROM service_request_event WHERE worker_request_event_id = ? AND event_type = ?",
            (attempt_id, EVENT_ACCEPTED),
        ).fetchone()
    if accepted is None:
        raise Conflict(
            "contact_share_unavailable", "contact sharing is not available for a request sent before it existed",
        )
    share = {
        "worker_request_event_id": attempt_id, "accepted_event_id": accepted["id"], "request_id": request_id,
        "worker_id": worker_id, "shared_at": accepted["occurred_at"],
    }
    conn.execute(
        """INSERT INTO assignment_contact_share (worker_request_event_id, accepted_event_id, request_id, worker_id, shared_at)
           VALUES (:worker_request_event_id, :accepted_event_id, :request_id, :worker_id, :shared_at)""",
        share,
    )
    return share


def get_contact_share(conn: sqlite3.Connection, worker_request_event_id: str) -> dict | None:
    """The consent recorded for one attempt, or None. Says nothing about
    whether anything may be disclosed now."""
    row = conn.execute(
        "SELECT * FROM assignment_contact_share WHERE worker_request_event_id = ?", (worker_request_event_id,),
    ).fetchone()
    return dict(row) if row else None


# The request `sr` is in its current handoff: ACCEPTED, and `share` is the
# consent of the attempt that holds it now (its assigned worker's latest
# worker_requested event that nothing has ended -- the rule of
# active_worker_request_event_id). Used inside one statement, so status,
# assignment, attempt and consent are read from one snapshot.
_CURRENT_HANDOFF_CONDITION = """
    sr.status = 'ACCEPTED'
    AND share.request_id = sr.id AND share.worker_id = sr.requested_worker_id
    AND share.worker_request_event_id = (
        SELECT attempt.id FROM service_request_event AS attempt
        WHERE attempt.request_id = sr.id AND attempt.worker_id = sr.requested_worker_id
          AND attempt.event_type = 'worker_requested'
          AND NOT EXISTS (
              SELECT 1 FROM service_request_event AS ending
              WHERE ending.worker_request_event_id = attempt.id
                AND ending.event_type IN ('declined', 'completed', 'cancelled'))
        ORDER BY attempt.sequence DESC LIMIT 1)
"""


def get_accepted_job_worker_contact(conn: sqlite3.Connection, request_id: str, customer_id: str) -> dict | None:
    """For the customer who owns `request_id`: the assigned worker's id and
    current profile contact phone, only while the request is ACCEPTED, its
    current attempt carries the worker's consent, and the worker's account
    exists and is not disabled. None otherwise -- alike for another
    customer's request, a missing one, any other status, no consent, and a
    disabled or account-less worker. Never the account's login phone."""
    row = conn.execute(
        f"""SELECT sr.id AS request_id, worker.id AS worker_id, worker.phone AS contact_phone
            FROM service_request AS sr
            JOIN assignment_contact_share AS share ON share.request_id = sr.id
            JOIN worker ON worker.id = sr.requested_worker_id
            JOIN account ON account.worker_id = worker.id AND account.role = 'worker' AND account.disabled_at IS NULL
            WHERE sr.id = ? AND sr.customer_id = ? AND {_CURRENT_HANDOFF_CONDITION}""",
        (request_id, customer_id),
    ).fetchone()
    return dict(row) if row else None


def get_accepted_job_customer(conn: sqlite3.Connection, request_id: str, worker_id: str) -> dict | None:
    """For the worker who holds `request_id`: the customer's name, only
    while the request is ACCEPTED by this worker for an attempt they
    consented to share contact on. None otherwise -- alike for a missing
    request, one assigned to another worker or to none, any other status,
    and an acceptance without consent. Never the customer's phone."""
    row = conn.execute(
        f"""SELECT sr.id AS request_id, customer.name AS customer_name
            FROM service_request AS sr
            JOIN assignment_contact_share AS share ON share.request_id = sr.id
            JOIN customer ON customer.id = sr.customer_id
            WHERE sr.id = ? AND sr.requested_worker_id = ? AND {_CURRENT_HANDOFF_CONDITION}""",
        (request_id, worker_id),
    ).fetchone()
    return dict(row) if row else None


# What a worker's job history shows of a request: the job itself, never the
# customer (no customer_id).
WORKER_JOB_HISTORY_FIELDS = (
    "id", "description", "category_id", "zone_id", "budget", "urgency", "status", "created_at", "requested_at",
    "accepted_at", "completed_at", "cancelled_at",
)


def list_worker_job_history(conn: sqlite3.Connection, worker_id: str) -> list[dict]:
    """The worker's finished jobs: COMPLETED requests they completed, and
    CANCELLED requests that were assigned to them (REQUESTED or ACCEPTED)
    when cancelled -- a cancel keeps the assigned worker, a decline clears
    it, so a request this worker declined never appears, even if it was
    later cancelled or completed by someone else. Most recently finished
    first. No customer-identifying fields."""
    columns = ", ".join(WORKER_JOB_HISTORY_FIELDS)  # fixed field names only
    rows = conn.execute(
        f"""SELECT {columns} FROM service_request
            WHERE requested_worker_id = ? AND status IN (?, ?)
            ORDER BY COALESCE(completed_at, cancelled_at) DESC, id""",
        (worker_id, lifecycle.COMPLETED, lifecycle.CANCELLED),
    )
    return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# Ratings (Marketplace M9). service_request_rating holds at most one
# immutable rating per COMPLETED request, by that request's customer, of the
# worker who completed it. The customer and worker always come from the
# request row, never from the caller's rating fields. Ratings are product
# feedback only: the recommender and the outcome report never read them.
# ---------------------------------------------------------------------------

# What a rating read returns: the rating itself, never the customer or
# worker ids it is stored with.
RATING_FIELDS = ("request_id", "score", "comment", "created_at")


def _rating(row) -> dict:
    return {field: row[field] for field in RATING_FIELDS}


def submit_rating(conn: sqlite3.Connection, request_id: str, customer_id: str, *, score, comment=None) -> tuple[dict, bool]:
    """The customer's rating of their own COMPLETED request. Returns
    (rating, created):
      - no rating yet: it is stored, with the request's customer_id and
        requested_worker_id, and `created` is True;
      - a rating with the same score and (normalized) comment already
        exists: it is returned unchanged and `created` is False -- a safe
        retry of a submission whose response was lost;
      - a different rating exists: Conflict("rating_already_submitted"),
        nothing changed. A rating is never overwritten.
    The score must be an integer from 1 to 5 (ValidationError, booleans
    included); the comment is None or text, stored without its surrounding
    whitespace, 1-500 characters after that (ValidationError for blank or
    longer). Then: NotFound("service_request_not_found") alike for a missing
    request and another customer's; Conflict("request_not_completed") for
    any status but COMPLETED.

    The caller holds the write lock (transaction(immediate=True)), so the
    status read, the duplicate check and the insert cannot interleave with
    another writer."""
    validate_rating_score(score)
    comment = normalize_rating_comment(comment)
    with _savepoint(conn, "submit_rating"):
        service_request = get_service_request_for_customer(conn, request_id, customer_id)
        if service_request is None:
            raise NotFound(f"no service request with id {request_id!r}", "service_request_not_found")
        if service_request["status"] != lifecycle.COMPLETED:
            raise Conflict(
                "request_not_completed",
                f"only a {lifecycle.COMPLETED} request can be rated; this one is {service_request['status']}",
            )
        existing = conn.execute("SELECT * FROM service_request_rating WHERE request_id = ?", (request_id,)).fetchone()
        if existing is not None:
            if existing["score"] == score and existing["comment"] == comment:
                return _rating(existing), False
            raise Conflict("rating_already_submitted", "this job has already been rated; a rating cannot be changed")
        rating = {
            "request_id": request_id, "customer_id": service_request["customer_id"],
            "worker_id": service_request["requested_worker_id"], "score": score, "comment": comment,
            "created_at": _now(),
        }
        conn.execute(
            """INSERT INTO service_request_rating (request_id, customer_id, worker_id, score, comment, created_at)
               VALUES (:request_id, :customer_id, :worker_id, :score, :comment, :created_at)""",
            rating,
        )
        return _rating(rating), True


def get_rating_for_customer(conn: sqlite3.Connection, request_id: str, customer_id: str) -> dict | None:
    """The rating of `customer_id`'s own request, or None -- alike for an
    unrated request, a missing one and another customer's. A caller that
    must tell those apart checks ownership first
    (get_service_request_for_customer)."""
    row = conn.execute(
        """SELECT rating.* FROM service_request_rating AS rating
           JOIN service_request AS sr ON sr.id = rating.request_id
           WHERE rating.request_id = ? AND sr.customer_id = ?""",
        (request_id, customer_id),
    ).fetchone()
    return _rating(row) if row else None


def list_worker_job_ratings(conn: sqlite3.Connection, worker_id: str) -> dict[str, dict]:
    """The ratings of the COMPLETED jobs this worker completed, keyed by
    request id, for the worker's job history (list_worker_job_history).
    No customer-identifying fields."""
    rows = conn.execute(
        """SELECT rating.* FROM service_request_rating AS rating
           JOIN service_request AS sr ON sr.id = rating.request_id
           WHERE rating.worker_id = ? AND sr.requested_worker_id = rating.worker_id AND sr.status = ?""",
        (worker_id, lifecycle.COMPLETED),
    )
    return {row["request_id"]: _rating(row) for row in rows}


# ---------------------------------------------------------------------------
# Accounts and sessions (docs/marketplace.md, "Authentication"). An account
# is created together with its own new profile, never attached to an
# existing one: profiles created any other way stay account-less. Password
# hashing and token generation belong to marketplace/auth.py -- this layer
# stores the hash and the token's SHA-256 it is given, never a password or
# a token.
# ---------------------------------------------------------------------------

# The profile fields a signup supplies, per role. The phone comes from the
# login phone; id, verification_status and created_at are never accepted.
ACCOUNT_PROFILE_REQUIRED = {
    "customer": ("name", "zone_id"),
    "worker": ("name", "zone_id", "service_radius_km", "category_id", "years_experience", "price"),
}
ACCOUNT_PROFILE_OPTIONAL = {
    "customer": (),
    "worker": ("bio", "skills", "availability"),
}

_TOKEN_SHA256 = re.compile(r"[0-9a-f]{64}")
# Werkzeug's generate_password_hash encodings ("method$salt$hexdigest") for
# the methods marketplace/auth.py may use -- exactly the shapes Werkzeug
# itself parses, with positive integer parameters (no leading zeros):
#   scrypt:<n>:<r>:<p>$<salt>$<hex>   pbkdf2:sha256|sha512:<iterations>$<salt>$<hex>
# Anything else -- above all a plaintext password -- is refused.
_PASSWORD_HASH = re.compile(
    r"(?:scrypt:(?P<n>[1-9][0-9]{0,9}):(?P<r>[1-9][0-9]{0,9}):(?P<p>[1-9][0-9]{0,9})"
    r"|pbkdf2:sha(?:256|512):(?P<iterations>[1-9][0-9]{0,9}))"
    r"\$[A-Za-z0-9]+\$[0-9a-f]+"
)
# Cost ceilings, so a corrupted or hostile stored value cannot make one
# verification arbitrarily slow or memory-hungry. Werkzeug's defaults --
# scrypt:32768:8:1 (32 MiB) and pbkdf2 1,000,000 iterations -- sit well
# inside them: at most 2x the default scrypt memory and 4x its work, 2x the
# default pbkdf2 iterations.
#
# And a deliberate scrypt floor, for two reasons. Security: no stored hash
# may be cheaper than half the production work factor. Compatibility:
# Werkzeug verifies with maxmem = 132*n*r*p while scrypt needs about
# 128*r*(n + p + 2) bytes, so small powers of two (n < 128 when p = 1) are
# refused by hashlib with "memory limit exceeded" -- syntactically valid,
# yet unverifiable. Every n from SCRYPT_MIN_N up verifies.
SCRYPT_MIN_N = 2**14
SCRYPT_MAX_N = 2**16
SCRYPT_MAX_R = 8
SCRYPT_MAX_P = 2
PBKDF2_MAX_ITERATIONS = 2_000_000


def _aware(name: str, moment) -> datetime:
    """`moment` itself if it is a timezone-aware datetime; ValueError for
    anything else (a naive datetime, a date, a string, None)."""
    if not isinstance(moment, datetime) or moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware datetime, got {moment!r}")
    return moment


def _moment(now: datetime | None) -> datetime:
    """The caller's aware `now`, or the current UTC time when omitted."""
    return datetime.now(timezone.utc) if now is None else _aware("now", now)


def _timestamp(moment: datetime | None = None) -> str:
    """UTC ISO-8601 with fixed microsecond precision, so stored session
    times compare correctly as strings. ValueError unless `moment` (default:
    now) is a timezone-aware datetime."""
    return _moment(moment).astimezone(timezone.utc).isoformat(timespec="microseconds")


def _unique_violation(exc: sqlite3.IntegrityError, column: str) -> bool:
    return str(exc) == f"UNIQUE constraint failed: {column}"


def is_supported_password_hash(password_hash) -> bool:
    """Whether a stored value is a Werkzeug scrypt or pbkdf2 hash this
    marketplace may store and verify: one of the exact shapes above, with
    parameters Werkzeug and hashlib can verify (scrypt: n a power of two from
    SCRYPT_MIN_N to SCRYPT_MAX_N, n < 2**(16*r)) and within the cost
    ceilings."""
    match = _PASSWORD_HASH.fullmatch(password_hash) if isinstance(password_hash, str) else None
    if match is None:
        return False
    if match["iterations"] is not None:
        return int(match["iterations"]) <= PBKDF2_MAX_ITERATIONS
    n, r, p = int(match["n"]), int(match["r"]), int(match["p"])
    return (
        SCRYPT_MIN_N <= n <= SCRYPT_MAX_N and n & (n - 1) == 0 and n < 2 ** (16 * r)
        and r <= SCRYPT_MAX_R and p <= SCRYPT_MAX_P
    )


def _require_password_hash(password_hash) -> None:
    if not is_supported_password_hash(password_hash):
        raise ValidationError("password_hash must be a supported Werkzeug scrypt or pbkdf2 password hash")


def create_account_with_profile(
    conn: sqlite3.Connection, *, role: str, phone: str, password_hash: str, profile: dict,
) -> dict:
    """A new account and its new role-specific profile, all-or-nothing:
    {"account": ..., "profile": ...}. The profile's phone is the normalized
    login phone. A login phone already registered (by either role) raises
    Conflict("phone_already_registered") and writes nothing.

    The caller owns the transaction and must have opened it with
    `transaction(immediate=True)`, so the registration check and the inserts
    cannot interleave with another signup; the UNIQUE constraint backs it up."""
    if not conn.in_transaction:
        raise RuntimeError("create_account_with_profile needs the caller's transaction(immediate=True)")
    require_role(role)
    login_phone = normalize_login_phone(phone)
    _require_password_hash(password_hash)
    if not isinstance(profile, dict):
        raise ValidationError("profile must be an object")
    required, optional = ACCOUNT_PROFILE_REQUIRED[role], ACCOUNT_PROFILE_OPTIONAL[role]
    unknown = sorted(set(profile) - set(required) - set(optional))
    if unknown:
        raise ValidationError(f"a {role} profile cannot set field(s) {unknown}")
    missing = [field for field in required if field not in profile]
    if missing:
        raise ValidationError(f"a {role} profile needs field(s) {missing}")
    if get_account_by_login_phone(conn, login_phone) is not None:
        raise Conflict("phone_already_registered", "this phone number is already registered")

    now = _timestamp()
    try:
        with _savepoint(conn, "create_account_with_profile"):
            if role == "customer":
                created = create_customer(conn, phone=login_phone, **profile)
            else:
                created = create_worker(conn, phone=login_phone, **profile)
            account = {
                "id": _new_id(), "role": role, "login_phone": login_phone, "password_hash": password_hash,
                "customer_id": created["id"] if role == "customer" else None,
                "worker_id": created["id"] if role == "worker" else None,
                "created_at": now, "updated_at": now,
            }
            conn.execute(
                """INSERT INTO account (id, role, login_phone, password_hash, customer_id, worker_id, created_at, updated_at)
                   VALUES (:id, :role, :login_phone, :password_hash, :customer_id, :worker_id, :created_at, :updated_at)""",
                account,
            )
    except sqlite3.IntegrityError as exc:
        if _unique_violation(exc, "account.login_phone"):
            raise Conflict("phone_already_registered", "this phone number is already registered") from None
        raise
    return {"account": get_account(conn, account["id"]), "profile": created}


def get_account(conn: sqlite3.Connection, account_id: str) -> dict | None:
    """The full account row, password_hash included -- never a response body."""
    row = conn.execute("SELECT * FROM account WHERE id = ?", (account_id,)).fetchone()
    return dict(row) if row else None


def get_account_by_login_phone(conn: sqlite3.Connection, phone) -> dict | None:
    """The account whose login phone this phone normalizes to; None for an
    unregistered or invalid phone."""
    login_phone = canonical_login_phone(phone)
    if login_phone is None:
        return None
    row = conn.execute("SELECT * FROM account WHERE login_phone = ?", (login_phone,)).fetchone()
    return dict(row) if row else None


def get_account_for_profile(conn: sqlite3.Connection, role: str, profile_id: str) -> dict | None:
    """The account that owns this customer or worker profile, if any."""
    require_role(role)
    column = "customer_id" if role == "customer" else "worker_id"  # fixed column names only
    row = conn.execute(f"SELECT * FROM account WHERE {column} = ?", (profile_id,)).fetchone()
    return dict(row) if row else None


def create_account_for_existing_worker(
    conn: sqlite3.Connection, *, worker_id: str, phone: str, password_hash: str,
) -> dict:
    """A worker account for a worker profile that ALREADY exists. Only for
    marketplace/demo_seed.py, which alone decides which profiles qualify
    (its fixed demo profiles); no route calls it -- signup always creates a
    new profile, so a user can never claim an existing one. Raises NotFound
    for an unknown worker and Conflict if the profile already has an account
    ("profile_has_account") or the phone is registered
    ("phone_already_registered"). Needs the caller's
    transaction(immediate=True), like create_account_with_profile."""
    if not conn.in_transaction:
        raise RuntimeError("create_account_for_existing_worker needs the caller's transaction(immediate=True)")
    login_phone = normalize_login_phone(phone)
    _require_password_hash(password_hash)
    if get_worker(conn, worker_id) is None:
        raise NotFound(f"no worker with id {worker_id!r}", code="worker_not_found")
    if get_account_for_profile(conn, "worker", worker_id) is not None:
        raise Conflict("profile_has_account", "this worker profile already has an account")
    if get_account_by_login_phone(conn, login_phone) is not None:
        raise Conflict("phone_already_registered", "this phone number is already registered")
    now = _timestamp()
    account = {
        "id": _new_id(), "role": "worker", "login_phone": login_phone, "password_hash": password_hash,
        "customer_id": None, "worker_id": worker_id, "created_at": now, "updated_at": now,
    }
    try:
        conn.execute(
            """INSERT INTO account (id, role, login_phone, password_hash, customer_id, worker_id, created_at, updated_at)
               VALUES (:id, :role, :login_phone, :password_hash, :customer_id, :worker_id, :created_at, :updated_at)""",
            account,
        )
    except sqlite3.IntegrityError as exc:
        if _unique_violation(exc, "account.login_phone"):
            raise Conflict("phone_already_registered", "this phone number is already registered") from None
        if _unique_violation(exc, "account.worker_id"):
            raise Conflict("profile_has_account", "this worker profile already has an account") from None
        raise
    return get_account(conn, account["id"])


def set_account_password_hash(
    conn: sqlite3.Connection, account_id: str, *, password_hash: str, now: datetime | None = None,
) -> dict:
    """Replace an account's password hash and revoke every live session it
    has, all-or-nothing and at one moment (updated_at == every revoked_at).
    The account's disabled state is left as it is."""
    _require_password_hash(password_hash)
    moment = _moment(now)
    with _savepoint(conn, "set_account_password_hash"):
        updated = conn.execute(
            "UPDATE account SET password_hash = :hash, updated_at = :now WHERE id = :id",
            {"hash": password_hash, "now": _timestamp(moment), "id": account_id},
        )
        if updated.rowcount != 1:
            raise NotFound(f"no account with id {account_id!r}", code="account_not_found")
        revoke_account_sessions(conn, account_id, now=moment)
    return get_account(conn, account_id)


def disable_account(conn: sqlite3.Connection, account_id: str, *, now: datetime | None = None) -> dict:
    """Disable an account (idempotent: the first disabled_at is kept) and
    revoke every session it has, all at one moment: disabled_at (when set
    by this call), updated_at and every revoked_at are the same timestamp."""
    moment = _moment(now)
    stamp = _timestamp(moment)
    with _savepoint(conn, "disable_account"):
        updated = conn.execute(
            "UPDATE account SET disabled_at = COALESCE(disabled_at, :now), updated_at = :now WHERE id = :id",
            {"now": stamp, "id": account_id},
        )
        if updated.rowcount != 1:
            raise NotFound(f"no account with id {account_id!r}", code="account_not_found")
        revoke_account_sessions(conn, account_id, now=moment)
    return get_account(conn, account_id)


def create_session(
    conn: sqlite3.Connection, *, account_id: str, token_sha256: str, expires_at: datetime,
    now: datetime | None = None,
) -> dict:
    """A new session for an active account, identified by the SHA-256 (hex)
    of its bearer token. `now` (default: the current time) and `expires_at`
    must be timezone-aware datetimes -- ValueError otherwise, before anything
    is read or written."""
    if not isinstance(token_sha256, str) or not _TOKEN_SHA256.fullmatch(token_sha256):
        raise ValidationError("token_sha256 must be 64 lowercase hex characters")
    now = _moment(now)
    expires_at = _aware("expires_at", expires_at)
    if expires_at <= now:
        raise ValidationError("a session must expire after it is created")
    account = get_account(conn, account_id)
    if account is None:
        raise NotFound(f"no account with id {account_id!r}", code="account_not_found")
    if account["disabled_at"] is not None:
        raise Conflict("account_disabled", "a disabled account cannot sign in")
    session = {
        "id": _new_id(), "account_id": account_id, "token_sha256": token_sha256, "created_at": _timestamp(now),
        "last_seen_at": _timestamp(now), "expires_at": _timestamp(expires_at), "revoked_at": None,
    }
    try:
        conn.execute(
            """INSERT INTO auth_session (id, account_id, token_sha256, created_at, last_seen_at, expires_at)
               VALUES (:id, :account_id, :token_sha256, :created_at, :last_seen_at, :expires_at)""",
            session,
        )
    except sqlite3.IntegrityError as exc:
        if _unique_violation(exc, "auth_session.token_sha256"):
            raise Conflict("session_token_conflict", "this session token is already in use") from None
        raise
    return session


def get_session_by_token_hash(conn: sqlite3.Connection, token_sha256: str) -> dict | None:
    """The stored session row, whatever its state: deciding whether it is
    still valid (revoked, idle, expired, account disabled) is the caller's."""
    row = conn.execute("SELECT * FROM auth_session WHERE token_sha256 = ?", (token_sha256,)).fetchone()
    return dict(row) if row else None


def get_session_with_account(conn: sqlite3.Connection, token_sha256: str) -> dict | None:
    """The session and its account's role, profile and disabled state, read
    in one statement (so one consistent snapshot), whatever their state.
    No password hash: only the fields session resolution needs."""
    row = conn.execute(
        """SELECT auth_session.id AS session_id, auth_session.account_id, auth_session.created_at,
                  auth_session.last_seen_at, auth_session.expires_at, auth_session.revoked_at,
                  account.role, account.customer_id, account.worker_id, account.disabled_at
           FROM auth_session JOIN account ON account.id = auth_session.account_id
           WHERE auth_session.token_sha256 = ?""",
        (token_sha256,),
    ).fetchone()
    return dict(row) if row else None


def touch_session(conn: sqlite3.Connection, session_id: str, *, now: datetime, idle_cutoff: datetime) -> bool:
    """Record activity at `now` on a session that is still valid then; False
    (and nothing changes) if it is unknown, revoked, expired, idle or its
    account is disabled. The boundaries are delete_stale_sessions': expired
    when expires_at <= now, idle when last_seen_at < idle_cutoff. Both times
    are explicit, so an invalid session can never be refreshed back to life.
    last_seen_at never moves backwards: a `now` older than it (an
    out-of-order request) leaves it as it is, and still returns True."""
    updated = conn.execute(
        """UPDATE auth_session SET last_seen_at = MAX(last_seen_at, :now)
           WHERE id = :id AND revoked_at IS NULL AND expires_at > :now AND last_seen_at >= :idle_cutoff
             AND account_id IN (SELECT id FROM account WHERE disabled_at IS NULL)""",
        {
            "now": _timestamp(_aware("now", now)),
            "idle_cutoff": _timestamp(_aware("idle_cutoff", idle_cutoff)),
            "id": session_id,
        },
    )
    return updated.rowcount == 1


def revoke_session(conn: sqlite3.Connection, session_id: str, *, now: datetime | None = None) -> bool:
    """Revoke one session; False if it was already revoked or is unknown."""
    updated = conn.execute(
        "UPDATE auth_session SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL", (_timestamp(now), session_id),
    )
    return updated.rowcount == 1


def revoke_account_sessions(conn: sqlite3.Connection, account_id: str, *, now: datetime | None = None) -> int:
    """Revoke every live session of an account; the number revoked."""
    updated = conn.execute(
        "UPDATE auth_session SET revoked_at = ? WHERE account_id = ? AND revoked_at IS NULL",
        (_timestamp(now), account_id),
    )
    return updated.rowcount


def revoke_excess_sessions(
    conn: sqlite3.Connection, account_id: str, *, keep: int, now: datetime, idle_cutoff: datetime,
) -> int:
    """Revoke every live session of an account except the `keep` newest (by
    created_at, then insertion order); the number revoked. Live means what
    touch_session accepts: not revoked, expires_at > now, last_seen_at >=
    idle_cutoff."""
    stamp = _timestamp(_aware("now", now))
    updated = conn.execute(
        """UPDATE auth_session SET revoked_at = :now
           WHERE id IN (
               SELECT id FROM auth_session
               WHERE account_id = :account_id AND revoked_at IS NULL AND expires_at > :now
                 AND last_seen_at >= :idle_cutoff
               ORDER BY created_at DESC, rowid DESC
               LIMIT -1 OFFSET :keep
           )""",
        {"now": stamp, "account_id": account_id, "idle_cutoff": _timestamp(_aware("idle_cutoff", idle_cutoff)),
         "keep": keep},
    )
    return updated.rowcount


def delete_stale_sessions(conn: sqlite3.Connection, *, now: datetime, idle_cutoff: datetime) -> int:
    """Delete sessions that can never be valid again: revoked, expired
    (expires_at <= now) or idle (last_seen_at < idle_cutoff) -- exactly the
    sessions touch_session refuses. Both times are explicit (no clock read)."""
    deleted = conn.execute(
        "DELETE FROM auth_session WHERE revoked_at IS NOT NULL OR expires_at <= ? OR last_seen_at < ?",
        (_timestamp(_aware("now", now)), _timestamp(_aware("idle_cutoff", idle_cutoff))),
    )
    return deleted.rowcount
