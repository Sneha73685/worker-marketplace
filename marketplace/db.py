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
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from marketplace import lifecycle
from marketplace.validation import (  # noqa: F401 -- ValidationError re-exported for callers
    ValidationError, validate_customer, validate_service_request, validate_worker,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = REPO_ROOT / "instance" / "marketplace.db"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"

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
    every write made inside it is undone, and the error propagates."""
    conn.execute(f"SAVEPOINT {name}")
    try:
        yield
    except BaseException:
        conn.execute(f"ROLLBACK TO SAVEPOINT {name}")
        conn.execute(f"RELEASE SAVEPOINT {name}")
        raise
    conn.execute(f"RELEASE SAVEPOINT {name}")


def init_db(db_path: str | os.PathLike | None = None) -> Path:
    """Create the schema if it does not exist yet. Safe to call repeatedly."""
    with transaction(db_path) as conn:
        conn.executescript(SCHEMA_PATH.read_text())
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
) -> dict:
    """A new request, always created OPEN. Status changes go through
    `transition_service_request` only. A nonexistent `customer_id` fails the
    customer foreign key (sqlite3.IntegrityError)."""
    validate_service_request(
        {"description": description, "zone_id": zone_id, "category_id": category_id, "budget": budget, "urgency": urgency},
    )
    request = {
        "id": _new_id(), "customer_id": customer_id, "description": description, "category_id": category_id,
        "zone_id": zone_id, "budget": budget, "urgency": urgency, "status": lifecycle.OPEN, "created_at": _now(),
    }
    conn.execute(
        """INSERT INTO service_request (id, customer_id, description, category_id, zone_id, budget, urgency,
                                        status, created_at)
           VALUES (:id, :customer_id, :description, :category_id, :zone_id, :budget, :urgency,
                   :status, :created_at)""",
        request,
    )
    return get_service_request(conn, request["id"])


def get_service_request(conn: sqlite3.Connection, request_id: str) -> dict | None:
    row = conn.execute("SELECT * FROM service_request WHERE id = ?", (request_id,)).fetchone()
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
) -> dict:
    """The one status-mutation primitive: move a request to `next_status`
    through lifecycle.transition_request, stamping the matching timestamp.
    Requesting a worker (OPEN -> REQUESTED) needs `worker_id`; a decline
    (REQUESTED -> OPEN) clears it.

    It checks only the lifecycle, not who is acting. Routes never call it:
    they use the explicit operations below (cancel_service_request,
    request_worker, accept/decline/complete_service_request), which verify
    the actor first."""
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
    updated = conn.execute(
        f"UPDATE service_request SET {assignments} WHERE id = :id AND status = :expected_status",
        {**changes, "id": request_id, "expected_status": current["status"]},
    )
    if updated.rowcount != 1:
        raise lifecycle.InvalidTransition(f"request {request_id!r} changed status concurrently")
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


def cancel_service_request(conn: sqlite3.Connection, request_id: str) -> dict:
    """The customer's cancel: OPEN -> CANCELLED only. (The lifecycle also
    allows REQUESTED/ACCEPTED -> CANCELLED; that is deliberately not offered
    to customers here.)"""
    with _savepoint(conn, "cancel_service_request"):
        service_request = _service_request_or_raise(conn, request_id)
        if service_request["status"] != lifecycle.OPEN:
            raise Conflict(
                "request_not_open", f"only an OPEN request can be cancelled; this one is {service_request['status']}",
            )
        return transition_service_request(conn, request_id, lifecycle.CANCELLED)


def request_worker(conn: sqlite3.Connection, request_id: str, worker_id, *, is_eligible) -> dict:
    """The customer chooses a worker: OPEN -> REQUESTED. The worker must be
    available and pass `is_eligible(service_request, worker)` -- the same
    candidate eligibility recommendations use -- but need not have been
    recommended."""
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
        return transition_service_request(conn, request_id, lifecycle.REQUESTED, worker_id=worker_id)


def _assigned_worker_transition(
    conn: sqlite3.Connection, request_id: str, worker_id, *, expected_status: str, next_status: str, action: str,
) -> dict:
    with _savepoint(conn, action):
        service_request = _service_request_or_raise(conn, request_id)
        _worker_or_raise(conn, worker_id)
        if service_request["status"] != expected_status:
            raise Conflict(
                "invalid_request_state",
                f"only a {expected_status} request can be {action}; this one is {service_request['status']}",
            )
        if service_request["requested_worker_id"] != worker_id:
            raise Conflict("worker_not_assigned", f"worker {worker_id!r} is not the worker this request is assigned to")
        return transition_service_request(conn, request_id, next_status)


def accept_service_request(conn: sqlite3.Connection, request_id: str, worker_id) -> dict:
    """The requested worker accepts: REQUESTED -> ACCEPTED."""
    return _assigned_worker_transition(
        conn, request_id, worker_id, expected_status=lifecycle.REQUESTED, next_status=lifecycle.ACCEPTED, action="accepted",
    )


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
