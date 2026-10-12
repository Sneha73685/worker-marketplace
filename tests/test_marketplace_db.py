"""
marketplace/db.py against a temporary SQLite file -- never the developer's
instance/marketplace.db.
"""

import sqlite3
import uuid

import pytest

from marketplace import db, lifecycle
from marketplace.db import NotFound, ValidationError
from marketplace.lifecycle import InvalidTransition


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "marketplace.db"
    db.init_db(path)
    return path


@pytest.fixture
def conn(db_path):
    with db.transaction(db_path) as connection:
        yield connection


def _worker_args(**overrides):
    return {
        "name": "Ravi", "phone": "9800000001", "zone_id": "jayanagar", "service_radius_km": 8.0,
        "category_id": "plumbing", "years_experience": 6, "price": 400, "bio": "Pipes and leaks.",
        "skills": ["plumbing_leak_repair", "plumbing_pipe_fitting"],
    } | overrides


@pytest.fixture
def customer(conn):
    return db.create_customer(conn, name="Asha", phone="9800000000", zone_id="koramangala")


@pytest.fixture
def worker(conn):
    return db.create_worker(conn, **_worker_args())


# ---------------------------------------------------------------------------
# Schema and connections
# ---------------------------------------------------------------------------

def test_schema_initializes_all_tables(db_path):
    with db.transaction(db_path) as conn:
        tables = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"customer", "worker", "worker_skill", "service_request"} <= tables


def test_init_db_is_idempotent(db_path):
    db.init_db(db_path)
    db.init_db(db_path)


def test_connections_enable_foreign_keys_and_dict_rows(conn):
    assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert conn.row_factory is sqlite3.Row


def test_transaction_rolls_back_on_error(db_path):
    with pytest.raises(RuntimeError):
        with db.transaction(db_path) as conn:
            db.create_customer(conn, name="Asha", phone="9800000009", zone_id="jayanagar")
            raise RuntimeError("boom")
    with db.transaction(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM customer").fetchone()[0] == 0


def test_default_database_lives_in_instance(monkeypatch):
    monkeypatch.delenv("MARKETPLACE_DB_PATH", raising=False)
    assert db.resolve_db_path() == db.REPO_ROOT / "instance" / "marketplace.db"


@pytest.mark.parametrize("research_path", ["data/marketplace.db", "data/observable/m.db", "data/cache/m.db", "runs/m.db"])
def test_database_refuses_research_data_directories(research_path):
    with pytest.raises(ValueError):
        db.resolve_db_path(db.REPO_ROOT / research_path)


# ---------------------------------------------------------------------------
# Customers
# ---------------------------------------------------------------------------

def test_customer_create_and_get(conn, customer):
    assert uuid.UUID(customer["id"])
    assert db.get_customer(conn, customer["id"]) == customer
    assert db.get_customer(conn, str(uuid.uuid4())) is None


@pytest.mark.parametrize("overrides", [{"name": ""}, {"phone": "  "}, {"zone_id": "atlantis"}, {"name": None}])
def test_customer_invalid_data_is_rejected(conn, overrides):
    with pytest.raises(ValidationError):
        db.create_customer(conn, **({"name": "Asha", "phone": "9800000009", "zone_id": "jayanagar"} | overrides))


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------

def test_worker_create_and_get(conn, worker):
    assert uuid.UUID(worker["id"])
    assert worker["verification_status"] == "unverified"
    assert worker["availability"] == "available"
    assert worker["skills"] == ["plumbing_leak_repair", "plumbing_pipe_fitting"]
    assert db.get_worker(conn, worker["id"]) == worker
    assert db.get_worker(conn, "worker_000017") is None


def test_worker_skills_persist_across_connections(db_path):
    with db.transaction(db_path) as conn:
        worker_id = db.create_worker(conn, **_worker_args())["id"]
    with db.transaction(db_path) as conn:
        rows = conn.execute("SELECT skill_id FROM worker_skill WHERE worker_id = ? ORDER BY skill_id", (worker_id,))
        assert [row["skill_id"] for row in rows] == ["plumbing_leak_repair", "plumbing_pipe_fitting"]


def test_list_workers_filters(conn):
    plumber = db.create_worker(conn, **_worker_args())
    electrician = db.create_worker(conn, **_worker_args(category_id="electrical", skills=["electrical_wiring"]))
    away = db.create_worker(conn, **_worker_args(availability="unavailable"))
    assert [w["id"] for w in db.list_workers(conn)] == [plumber["id"], electrician["id"], away["id"]]
    assert [w["id"] for w in db.list_workers(conn, category_id="plumbing", availability="available")] == [plumber["id"]]
    assert db.list_workers(conn, zone_id="whitefield") == []


def test_update_worker_fields_and_skills(conn, worker):
    updated = db.update_worker(conn, worker["id"], price=550, availability="unavailable", skills=["plumbing_drainage"])
    assert updated["price"] == 550
    assert updated["availability"] == "unavailable"
    assert updated["skills"] == ["plumbing_drainage"]
    assert updated["name"] == worker["name"]
    assert db.update_worker(conn, worker["id"], verification_status="verified")["skills"] == ["plumbing_drainage"]


def test_update_worker_rejects_invalid_and_unknown(conn, worker):
    with pytest.raises(ValidationError):
        db.update_worker(conn, worker["id"], price=-1)
    with pytest.raises(ValidationError):
        db.update_worker(conn, worker["id"], id="other")
    with pytest.raises(ValidationError):
        db.update_worker(conn, worker["id"], created_at="2020-01-01")
    with pytest.raises(NotFound):
        db.update_worker(conn, str(uuid.uuid4()), price=1)
    assert db.get_worker(conn, worker["id"]) == worker


@pytest.mark.parametrize("overrides", [
    {"category_id": "astrology"},
    {"zone_id": "atlantis"},
    {"service_radius_km": 0},
    {"service_radius_km": -3.0},
    {"service_radius_km": float("nan")},
    {"years_experience": -1},
    {"years_experience": 2.5},
    {"price": -10},
    {"price": True},
    {"verification_status": "pending"},
    {"availability": "busy"},
    {"skills": ["not_a_skill"]},
    {"skills": ["plumbing"]},
    {"skills": ["bridge_basic_carpentry"]},
    {"skills": ["crosscutting_safety"]},
    {"skills": "plumbing_drainage"},
    {"name": ""},
])
def test_worker_invalid_data_is_rejected(conn, overrides):
    with pytest.raises(ValidationError):
        db.create_worker(conn, **_worker_args(**overrides))
    assert db.list_workers(conn) == []


# ---------------------------------------------------------------------------
# Service requests
# ---------------------------------------------------------------------------

def test_service_request_create_get_and_list(conn, customer):
    request = db.create_service_request(
        conn, customer_id=customer["id"], description="Kitchen tap is leaking", zone_id="koramangala",
        category_id="plumbing", budget=500, urgency="urgent",
    )
    assert uuid.UUID(request["id"])
    assert request["status"] == lifecycle.OPEN
    assert request["requested_worker_id"] is None
    assert db.get_service_request(conn, request["id"]) == request

    uncategorised = db.create_service_request(conn, customer_id=customer["id"], description="Something odd", zone_id="jayanagar")
    assert uncategorised["category_id"] is None and uncategorised["budget"] is None
    assert {r["id"] for r in db.list_service_requests(conn, customer_id=customer["id"])} == {request["id"], uncategorised["id"]}
    assert db.list_service_requests(conn, status=lifecycle.REQUESTED) == []


@pytest.mark.parametrize("overrides", [
    {"zone_id": "atlantis"},
    {"category_id": "astrology"},
    {"budget": -1},
    {"budget": 99.5},
    {"description": ""},
])
def test_service_request_invalid_data_is_rejected(conn, customer, overrides):
    args = {"customer_id": customer["id"], "description": "Fix fan", "zone_id": "jayanagar"} | overrides
    with pytest.raises(ValidationError):
        db.create_service_request(conn, **args)


def test_service_request_full_lifecycle(conn, customer, worker):
    request = db.create_service_request(conn, customer_id=customer["id"], description="Fix tap", zone_id="jayanagar")
    requested = db.transition_service_request(conn, request["id"], lifecycle.REQUESTED, worker_id=worker["id"])
    assert requested["requested_worker_id"] == worker["id"] and requested["requested_at"]
    assert db.list_service_requests(conn, requested_worker_id=worker["id"]) == [requested]

    reopened = db.transition_service_request(conn, request["id"], lifecycle.OPEN)
    assert reopened["status"] == lifecycle.OPEN
    assert reopened["requested_worker_id"] is None and reopened["requested_at"] is None

    db.transition_service_request(conn, request["id"], lifecycle.REQUESTED, worker_id=worker["id"])
    assert db.transition_service_request(conn, request["id"], lifecycle.ACCEPTED)["accepted_at"]
    completed = db.transition_service_request(conn, request["id"], lifecycle.COMPLETED)
    assert completed["status"] == lifecycle.COMPLETED and completed["completed_at"]

    with pytest.raises(InvalidTransition):
        db.transition_service_request(conn, request["id"], lifecycle.CANCELLED)


def test_service_request_transition_guards(conn, customer, worker):
    request = db.create_service_request(conn, customer_id=customer["id"], description="Fix tap", zone_id="jayanagar")
    with pytest.raises(InvalidTransition):
        db.transition_service_request(conn, request["id"], lifecycle.COMPLETED)
    with pytest.raises(ValidationError):
        db.transition_service_request(conn, request["id"], lifecycle.REQUESTED)
    with pytest.raises(ValidationError):
        db.transition_service_request(conn, request["id"], lifecycle.CANCELLED, worker_id=worker["id"])
    with pytest.raises(NotFound):
        db.transition_service_request(conn, str(uuid.uuid4()), lifecycle.CANCELLED)
    assert db.transition_service_request(conn, request["id"], lifecycle.CANCELLED)["cancelled_at"]


# ---------------------------------------------------------------------------
# Foreign keys and schema checks
# ---------------------------------------------------------------------------

def test_service_request_requires_existing_customer(conn):
    with pytest.raises(sqlite3.IntegrityError):
        db.create_service_request(conn, customer_id=str(uuid.uuid4()), description="Fix tap", zone_id="jayanagar")


def test_requested_worker_must_exist(conn, customer):
    request = db.create_service_request(conn, customer_id=customer["id"], description="Fix tap", zone_id="jayanagar")
    with pytest.raises(sqlite3.IntegrityError):
        db.transition_service_request(conn, request["id"], lifecycle.REQUESTED, worker_id="worker_000017")


def test_worker_skill_requires_existing_worker(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO worker_skill (worker_id, skill_id) VALUES (?, ?)", (str(uuid.uuid4()), "plumbing_drainage"))


def test_schema_rejects_unknown_status_written_directly(conn, customer):
    request = db.create_service_request(conn, customer_id=customer["id"], description="Fix tap", zone_id="jayanagar")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("UPDATE service_request SET status = 'DONE' WHERE id = ?", (request["id"],))


def test_worker_accepts_bridge_skills(conn):
    worker = db.create_worker(conn, **_worker_args(skills=["plumbing_drainage", "bridge_basic_plumbing_fixture_work"]))
    assert worker["skills"] == ["bridge_basic_plumbing_fixture_work", "plumbing_drainage"]
    assert worker["category_id"] == "plumbing"


def test_failed_skill_replacement_leaves_worker_unchanged(conn, worker, monkeypatch):
    def fail_after_delete(connection, worker_id, skills):
        connection.execute("DELETE FROM worker_skill WHERE worker_id = ?", (worker_id,))
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(db, "_replace_worker_skills", fail_after_delete)
    with pytest.raises(sqlite3.OperationalError):
        db.update_worker(conn, worker["id"], price=999, skills=["plumbing_drainage"])
    # Undone inside the caller's still-open transaction, not only on its rollback.
    assert db.get_worker(conn, worker["id"]) == worker


# ---------------------------------------------------------------------------
# Customer-scoped reads (M3): another customer's record reads exactly like
# a missing one
# ---------------------------------------------------------------------------

def _other_customer(conn):
    return db.create_customer(conn, name="Bilal", phone="9800000002", zone_id="jayanagar")


def test_service_request_for_customer_returns_only_the_owners_request(conn, customer):
    other = _other_customer(conn)
    request = db.create_service_request(conn, customer_id=customer["id"], description="Fix tap", zone_id="koramangala")
    assert db.get_service_request_for_customer(conn, request["id"], customer["id"]) == request
    assert db.get_service_request_for_customer(conn, request["id"], other["id"]) is None
    assert db.get_service_request_for_customer(conn, str(uuid.uuid4()), customer["id"]) is None
    assert db.get_service_request_for_customer(conn, request["id"], str(uuid.uuid4())) is None


@pytest.mark.parametrize("hostile", ["' OR '1'='1", "%", "*"])
def test_service_request_for_customer_treats_ids_as_plain_values(conn, customer, hostile):
    request = db.create_service_request(conn, customer_id=customer["id"], description="Fix tap", zone_id="koramangala")
    assert db.get_service_request_for_customer(conn, request["id"], hostile) is None
    assert db.get_service_request_for_customer(conn, hostile, customer["id"]) is None


def test_request_by_idempotency_key_for_customer_returns_only_the_owners_request(db_path):
    key = str(uuid.uuid4())
    with db.transaction(db_path, immediate=True) as conn:
        owner = db.create_customer(conn, name="Asha", phone="9800000000", zone_id="koramangala")
        other = _other_customer(conn)
        request = db.create_keyed_service_request(
            conn, idempotency_key=key, payload_sha256="a", customer_id=owner["id"], description="Fix tap",
            zone_id="koramangala",
        )
    with db.transaction(db_path) as conn:
        assert db.get_service_request_by_idempotency_key_for_customer(conn, key, owner["id"]) == request
        assert db.get_service_request_by_idempotency_key_for_customer(conn, key, other["id"]) is None
        assert db.get_service_request_by_idempotency_key_for_customer(conn, str(uuid.uuid4()), owner["id"]) is None
        # The unscoped lookup is unchanged.
        assert db.get_service_request_by_idempotency_key(conn, key) == request


# ---------------------------------------------------------------------------
# Worker-scoped reads (M4): a request not assigned to the worker reads
# exactly like a missing one
# ---------------------------------------------------------------------------

def test_service_request_for_worker_returns_only_the_assigned_workers_request(conn, customer, worker):
    other = db.create_worker(conn, **_worker_args(phone="9800000003"))
    request = db.create_service_request(conn, customer_id=customer["id"], description="Fix tap", zone_id="jayanagar")
    # OPEN: assigned to no one.
    assert db.get_service_request_for_worker(conn, request["id"], worker["id"]) is None
    requested = db.transition_service_request(conn, request["id"], lifecycle.REQUESTED, worker_id=worker["id"])
    assert db.get_service_request_for_worker(conn, request["id"], worker["id"]) == requested
    assert db.get_service_request_for_worker(conn, request["id"], other["id"]) is None
    assert db.get_service_request_for_worker(conn, str(uuid.uuid4()), worker["id"]) is None
    # Any status, while assigned; a decline unassigns it.
    accepted = db.transition_service_request(conn, request["id"], lifecycle.ACCEPTED)
    assert db.get_service_request_for_worker(conn, request["id"], worker["id"]) == accepted


def test_service_request_for_worker_follows_a_decline_and_reassignment(conn, customer, worker):
    other = db.create_worker(conn, **_worker_args(phone="9800000003"))
    request = db.create_service_request(conn, customer_id=customer["id"], description="Fix tap", zone_id="jayanagar")
    db.transition_service_request(conn, request["id"], lifecycle.REQUESTED, worker_id=worker["id"])
    db.transition_service_request(conn, request["id"], lifecycle.OPEN)  # declined
    assert db.get_service_request_for_worker(conn, request["id"], worker["id"]) is None
    db.transition_service_request(conn, request["id"], lifecycle.REQUESTED, worker_id=other["id"])
    assert db.get_service_request_for_worker(conn, request["id"], worker["id"]) is None
    assert db.get_service_request_for_worker(conn, request["id"], other["id"])["requested_worker_id"] == other["id"]


@pytest.mark.parametrize("hostile", ["' OR '1'='1", "%", None])
def test_service_request_for_worker_treats_ids_as_plain_values(conn, customer, worker, hostile):
    request = db.create_service_request(conn, customer_id=customer["id"], description="Fix tap", zone_id="jayanagar")
    db.transition_service_request(conn, request["id"], lifecycle.REQUESTED, worker_id=worker["id"])
    assert db.get_service_request_for_worker(conn, request["id"], hostile) is None
    assert db.get_service_request_for_worker(conn, hostile, worker["id"]) is None
