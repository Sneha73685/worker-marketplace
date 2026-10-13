"""
Marketplace M6: the service-request event ledger (docs/marketplace.md,
"Lifecycle events"). Every committed creation and status change appends
exactly one service_request_event in the same transaction; refused or
rolled-back operations append none; a worker request records its
recommendation attribution; later outcomes name the attempt they belong to.

Against a temporary marketplace database with a stub ranker (score =
years_experience), installed through the hook demo/app.py uses. The customer
acts through `client`; every worker that is requested is a real account.
"""

import hashlib
import sqlite3
import threading
import uuid
from contextlib import closing

import numpy as np
import pytest
import yaml

from conftest import age_recommendation_sets
from marketplace import db, lifecycle, outcomes, security
from marketplace.routes import RECOMMENDER_CONFIG_KEY, install_recommender
from marketplace.validation import TAXONOMY_PATH, ZONES_PATH

REQUESTS = "/api/marketplace/service-requests"
INTERNAL_ERROR = {"error": "internal_error", "message": "an unexpected server error occurred"}

# SHA-256 of marketplace/schema.sql at 329117f (Marketplace M5). M6 leaves
# that file unchanged and adds its table through schema_events.sql.
M5_SCHEMA_SHA256 = "eacf264c23ff8c53a706f3a9f6bca4677c3534ff4ffba92a154cefe9f75f1835"

_ACCOUNTS: dict = {}


class StubRanker:
    def score(self, frame):
        return np.asarray(frame["years_experience"], dtype=float)


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "marketplace.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(path))
    return path


@pytest.fixture
def app():
    from demo.app import app as flask_app
    saved = flask_app.config.get(RECOMMENDER_CONFIG_KEY)
    install_recommender(
        flask_app, ranker=StubRanker(), fitted_price_state={"category_medians": {}, "global_median": 500.0},
        detour_factor=1.3, taxonomy=yaml.safe_load(TAXONOMY_PATH.read_text()),
        zones=yaml.safe_load(ZONES_PATH.read_text()), model_version="stub-ranker/test",
    )
    yield flask_app
    if saved is None:
        flask_app.config.pop(RECOMMENDER_CONFIG_KEY, None)
    else:
        flask_app.config[RECOMMENDER_CONFIG_KEY] = saved


@pytest.fixture
def client(app, db_path):
    return app.test_client()


@pytest.fixture(autouse=True)
def _accounts(customer_accounts, worker_accounts):
    _ACCOUNTS.update(customers=customer_accounts, workers=worker_accounts)
    yield
    _ACCOUNTS.clear()


@pytest.fixture
def customer(client, customer_accounts):
    return customer_accounts.sign_up(client)


def _worker(client, name, years):
    """A requestable worker (an account), electrical in koramangala."""
    return _ACCOUNTS["workers"].sign_up(client.application.test_client(), name=name, years_experience=years)


@pytest.fixture
def workers(client):
    """A (12 years), B (7) and C (3): the stub ranker ranks them 1, 2, 3."""
    return {name: _worker(client, f"Worker {name}", years) for name, years in (("A", 12), ("B", 7), ("C", 3))}


def _worker_client(client, worker):
    return _ACCOUNTS["workers"].act_as(client.application.test_client(), worker)


def _ok(response, status=(200, 201)):
    assert response.status_code in status, response.get_json()
    return response.get_json()


def _new_request(client, customer, **overrides):
    return _ok(client.post(REQUESTS, json={
        "customer_id": customer["id"], "description": "Ceiling fan sparks", "zone_id": "koramangala",
        "category_id": "electrical", "budget": 500,
    } | overrides))


def _recommend(client, request):
    return _ok(client.post(f"{REQUESTS}/{request['id']}/recommendations"))


def _request_worker(client, request, worker):
    return client.post(f"{REQUESTS}/{request['id']}/request-worker", json={"worker_id": worker["id"]})


def _act(client, request, worker, action):
    # M8: accepting needs consent to share the worker's own profile phone.
    consent = {"share_contact": True, "contact_phone": worker["phone"]} if action == "accept" else {}
    return _worker_client(client, worker).post(
        f"{REQUESTS}/{request['id']}/{action}", json={"worker_id": worker["id"]} | consent,
    )


def _cancel(client, request):
    return client.post(f"{REQUESTS}/{request['id']}/cancel")


def _events(db_path, request_id):
    with db.transaction(db_path) as conn:
        return db.list_service_request_events(conn, request_id)


def _all_events(db_path):
    with db.transaction(db_path) as conn:
        return [dict(row) for row in conn.execute("SELECT * FROM service_request_event ORDER BY request_id, sequence")]


def _state(db_path):
    """Every row of every table: what a refused or rolled-back call must leave alone."""
    with db.transaction(db_path) as conn:
        tables = [row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        return repr([(table, sorted(map(tuple, conn.execute(f"SELECT * FROM {table}")))) for table in tables])


def _status(db_path, request_id):
    with db.transaction(db_path) as conn:
        return db.get_service_request(conn, request_id)


def _types(events):
    return [event["event_type"] for event in events]


def _report(path):
    with closing(outcomes.open_read_only(path)) as conn:
        return outcomes.build_report(conn)


def _customer_client(client, customer):
    """Another client of the same app, signed in as `customer` (one per thread)."""
    return _ACCOUNTS["customers"].act_as(client.application.test_client(), customer)


# ---------------------------------------------------------------------------
# Schema and the transition table
# ---------------------------------------------------------------------------

def test_every_lifecycle_transition_has_exactly_one_event_type():
    allowed = {(current, nxt) for current, nexts in lifecycle.ALLOWED_TRANSITIONS.items() for nxt in nexts}
    assert set(db.TRANSITION_EVENTS) == allowed
    assert set(db.TRANSITION_EVENTS.values()) | {db.EVENT_CREATED} == set(db.EVENT_TYPES)


def test_schema_sql_is_still_the_m5_schema():
    assert hashlib.sha256(db.SCHEMA_PATH.read_bytes()).hexdigest() == M5_SCHEMA_SHA256


def test_init_db_creates_the_event_table_indexes_and_triggers(db_path):
    db.init_db(db_path)
    with db.transaction(db_path) as conn:
        names = {(row["type"], row["name"]) for row in conn.execute("SELECT type, name FROM sqlite_master")}
        columns = [row["name"] for row in conn.execute("PRAGMA table_info(service_request_event)")]
        refs = {tuple(row)[2:5] for row in conn.execute("PRAGMA foreign_key_list(service_request_event)")}
    assert ("table", "service_request_event") in names
    assert {
        ("index", "service_request_event_set_idx"), ("index", "service_request_event_attempt_idx"),
        ("index", "service_request_event_type_idx"), ("index", "service_request_event_one_created_idx"),
        ("index", "service_request_event_one_acceptance_idx"), ("index", "service_request_event_one_ending_idx"),
        ("trigger", "service_request_event_no_update"), ("trigger", "service_request_event_no_delete"),
    } <= names
    assert columns == [
        "id", "request_id", "sequence", "event_type", "from_status", "to_status", "worker_id", "actor_role",
        "occurred_at", "recommendation_set_id", "recommended_rank", "worker_request_event_id",
    ]
    assert refs == {
        ("service_request", "request_id", "id"), ("worker", "worker_id", "id"),
        ("recommendation_set", "recommendation_set_id", "id"),
        ("service_request_event", "worker_request_event_id", "id"),
    }


def test_events_are_append_only_in_the_database(client, customer, db_path):
    request = _new_request(client, customer)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        with db.transaction(db_path) as conn:
            conn.execute("UPDATE service_request_event SET actor_role = 'system' WHERE request_id = ?", (request["id"],))
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        with db.transaction(db_path) as conn:
            conn.execute("DELETE FROM service_request_event WHERE request_id = ?", (request["id"],))
    assert _types(_events(db_path, request["id"])) == ["created"]


def test_an_attempt_cannot_have_two_endings_or_two_acceptances(client, customer, workers, db_path):
    request = _new_request(client, customer)
    _ok(_request_worker(client, request, workers["A"]))
    _ok(_act(client, request, workers["A"], "accept"))
    _ok(_act(client, request, workers["A"], "complete"))
    events = _events(db_path, request["id"])
    attempt, accepted, completed = events[1], events[2], events[3]
    for duplicate in (accepted, completed | {"event_type": "cancelled", "from_status": "ACCEPTED", "to_status": "CANCELLED"}):
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
            with db.transaction(db_path) as conn:
                db._insert_event(
                    conn, request_id=request["id"], event_type=duplicate["event_type"],
                    from_status=duplicate["from_status"], to_status=duplicate["to_status"],
                    actor_role="system", occurred_at=duplicate["occurred_at"], worker_id=workers["A"]["id"],
                    worker_request_event_id=attempt["id"],
                )
    assert len(_events(db_path, request["id"])) == 4


# ---------------------------------------------------------------------------
# Creation
# ---------------------------------------------------------------------------

def test_creation_without_a_key_writes_one_created_event(client, customer, db_path):
    request = _new_request(client, customer)
    [event] = _events(db_path, request["id"])
    assert event | {"id": None} == {
        "id": None, "request_id": request["id"], "sequence": 1, "event_type": "created", "from_status": None,
        "to_status": "OPEN", "worker_id": None, "actor_role": "customer", "occurred_at": request["created_at"],
        "recommendation_set_id": None, "recommended_rank": None, "worker_request_event_id": None,
    }
    uuid.UUID(event["id"])


def test_creation_with_a_key_writes_one_event_and_a_replay_writes_none(client, customer, db_path):
    key = str(uuid.uuid4())
    body = {"customer_id": customer["id"], "description": "Fan", "zone_id": "koramangala"}
    created = client.post(REQUESTS, json=body, headers={"Idempotency-Key": key})
    assert created.status_code == 201
    request_id = created.get_json()["id"]
    assert _types(_events(db_path, request_id)) == ["created"]
    before = _state(db_path)
    for _ in range(2):
        replayed = client.post(REQUESTS, json=body, headers={"Idempotency-Key": key})
        assert (replayed.status_code, replayed.headers["Idempotent-Replayed"]) == (200, "true")
    assert _state(db_path) == before
    assert len(_all_events(db_path)) == 1


def test_a_body_cannot_choose_the_actor_role(client, customer, db_path):
    before = _state(db_path)
    response = client.post(REQUESTS, json={
        "customer_id": customer["id"], "description": "Fan", "zone_id": "koramangala", "actor_role": "system",
    })
    assert (response.status_code, response.get_json()["error"]) == (400, "unknown_field")
    assert _state(db_path) == before


def test_direct_database_calls_are_the_system_actor_and_roles_are_validated(db_path):
    db.init_db(db_path)
    with db.transaction(db_path) as conn:
        customer = db.create_customer(conn, name="Asha", phone="9800000000", zone_id="jayanagar")
        request = db.create_service_request(conn, customer_id=customer["id"], description="Fan", zone_id="jayanagar")
        with pytest.raises(ValueError, match="actor_role"):
            db.create_service_request(
                conn, customer_id=customer["id"], description="Fan", zone_id="jayanagar", actor_role="admin",
            )
        with pytest.raises(ValueError, match="actor_role"):
            db.transition_service_request(conn, request["id"], lifecycle.CANCELLED, actor_role="admin")
        db.transition_service_request(conn, request["id"], lifecycle.CANCELLED)
    assert [(e["event_type"], e["actor_role"]) for e in _events(db_path, request["id"])] == [
        ("created", "system"), ("cancelled", "system"),
    ]


# ---------------------------------------------------------------------------
# Lifecycle: one event per committed transition
# ---------------------------------------------------------------------------

def test_the_full_hiring_lifecycle_and_a_decline_keep_every_attempt(client, customer, workers, db_path):
    request = _new_request(client, customer)
    _recommend(client, request)
    _ok(_request_worker(client, request, workers["A"]))
    declined = _ok(_act(client, request, workers["A"], "decline"))
    assert (declined["status"], declined["requested_worker_id"]) == ("OPEN", None)  # the row forgets A ...
    _ok(_request_worker(client, request, workers["B"]))
    _ok(_act(client, request, workers["B"], "accept"))
    completed = _ok(_act(client, request, workers["B"], "complete"))

    events = _events(db_path, request["id"])
    a_attempt, b_attempt = events[1], events[3]
    rows = [
        (e["sequence"], e["event_type"], e["from_status"], e["to_status"], e["worker_id"], e["actor_role"],
         e["worker_request_event_id"])
        for e in events
    ]
    a, b = workers["A"]["id"], workers["B"]["id"]
    assert rows == [
        (1, "created", None, "OPEN", None, "customer", None),
        (2, "worker_requested", "OPEN", "REQUESTED", a, "customer", None),
        (3, "declined", "REQUESTED", "OPEN", a, "worker", a_attempt["id"]),  # ... the ledger does not
        (4, "worker_requested", "OPEN", "REQUESTED", b, "customer", None),
        (5, "accepted", "REQUESTED", "ACCEPTED", b, "worker", b_attempt["id"]),
        (6, "completed", "ACCEPTED", "COMPLETED", b, "worker", b_attempt["id"]),
    ]
    # Each event's time is the transition's own timestamp.
    assert events[4]["occurred_at"] == completed["accepted_at"]
    assert events[5]["occurred_at"] == completed["completed_at"]
    assert events[3]["occurred_at"] == completed["requested_at"]


@pytest.mark.parametrize("from_status", ["OPEN", "REQUESTED", "ACCEPTED"])
def test_cancellation_from_every_allowed_state(client, customer, workers, db_path, from_status):
    request = _new_request(client, customer)
    if from_status != "OPEN":
        _ok(_request_worker(client, request, workers["A"]))
    if from_status == "ACCEPTED":
        _ok(_act(client, request, workers["A"], "accept"))
    _ok(_cancel(client, request))

    events = _events(db_path, request["id"])
    cancelled = events[-1]
    assert (cancelled["event_type"], cancelled["from_status"], cancelled["to_status"], cancelled["actor_role"]) == (
        "cancelled", from_status, "CANCELLED", "customer",
    )
    if from_status == "OPEN":
        assert (cancelled["worker_id"], cancelled["worker_request_event_id"]) == (None, None)
        assert _types(events) == ["created", "cancelled"]
    else:
        assert cancelled["worker_id"] == workers["A"]["id"]
        assert cancelled["worker_request_event_id"] == events[1]["id"]  # the attempt the cancel ended
    assert len(events) == {"OPEN": 2, "REQUESTED": 3, "ACCEPTED": 4}[from_status]


def test_each_committed_transition_adds_exactly_one_event_and_refusals_add_none(client, customer, workers, db_path):
    request = _new_request(client, customer)
    steps = [
        (lambda: _request_worker(client, request, workers["A"]), 200),
        (lambda: _request_worker(client, request, workers["B"]), 409),   # request_not_open
        (lambda: _act(client, request, workers["B"], "accept"), 404),    # not B's
        (lambda: _act(client, request, workers["A"], "complete"), 409),  # not ACCEPTED yet
        (lambda: _act(client, request, workers["A"], "decline"), 200),
        (lambda: _act(client, request, workers["A"], "decline"), 404),   # no longer assigned
        (lambda: _request_worker(client, request, workers["A"]), 429),   # decline cooldown
        (lambda: _request_worker(client, request, workers["B"]), 200),
        (lambda: _act(client, request, workers["B"], "accept"), 200),
        (lambda: _act(client, request, workers["B"], "accept"), 409),
        (lambda: _act(client, request, workers["B"], "complete"), 200),
        (lambda: _cancel(client, request), 409),                          # COMPLETED
        (lambda: _act(client, request, workers["B"], "complete"), 409),
    ]
    count = len(_events(db_path, request["id"]))
    for step, status in steps:
        before = _state(db_path)
        response = step()
        assert response.status_code == status, response.get_json()
        after = len(_events(db_path, request["id"]))
        if status == 200:
            assert after == count + 1
        else:
            assert _state(db_path) == before
        count = after
    assert _types(_events(db_path, request["id"])) == [
        "created", "worker_requested", "declined", "worker_requested", "accepted", "completed",
    ]


def test_editing_an_open_request_is_not_a_lifecycle_event(client, customer, db_path):
    request = _new_request(client, customer)
    _ok(client.patch(f"{REQUESTS}/{request['id']}", json={"budget": 900}))
    assert _types(_events(db_path, request["id"])) == ["created"]


def test_events_hold_no_personal_text_or_scores(client, customer, workers, db_path):
    request = _new_request(client, customer, description="Flat 4B, call 9811122233 after six")
    recommended = _recommend(client, request)
    _ok(_request_worker(client, request, workers["A"]))
    _ok(_act(client, request, workers["A"], "accept"))
    events = _all_events(db_path)
    assert not {"score", "description", "name", "phone"} & {key for event in events for key in event}
    text = repr(events)
    for secret in ("Flat 4B", "9811122233", customer["name"], customer["phone"], workers["A"]["name"],
                   workers["A"]["phone"], "correct horse battery"):
        assert secret not in text, secret
    assert recommended["recommendation_set"]["id"] in text  # attribution is there


# ---------------------------------------------------------------------------
# Recommendation attribution (the latest stored set at request time)
# ---------------------------------------------------------------------------

def _attribution(db_path, request_id):
    event = [e for e in _events(db_path, request_id) if e["event_type"] == "worker_requested"][-1]
    return event["recommendation_set_id"], event["recommended_rank"]


@pytest.mark.parametrize(("name", "rank"), [("A", 1), ("B", 2), ("C", 3)])
def test_a_worker_in_the_latest_set_gets_its_rank(client, customer, workers, db_path, name, rank):
    request = _new_request(client, customer)
    set_id = _recommend(client, request)["recommendation_set"]["id"]
    _ok(_request_worker(client, request, workers[name]))
    assert _attribution(db_path, request["id"]) == (set_id, rank)


def test_an_off_list_worker_gets_the_set_and_no_rank(client, customer, workers, db_path):
    request = _new_request(client, customer)
    set_id = _recommend(client, request)["recommendation_set"]["id"]
    newcomer = _worker(client, "Newcomer", 30)  # joined after the set was stored: eligible, not recommended
    _ok(_request_worker(client, request, newcomer))
    assert _attribution(db_path, request["id"]) == (set_id, None)


def test_no_set_means_no_attribution(client, customer, workers, db_path):
    request = _new_request(client, customer)
    _ok(_request_worker(client, request, workers["B"]))
    assert _attribution(db_path, request["id"]) == (None, None)


def test_an_empty_set_attributes_the_set_with_no_rank(client, customer, db_path):
    request = _new_request(client, customer)
    empty = _recommend(client, request)
    assert empty["workers"] == []
    worker = _worker(client, "Late", 4)
    _ok(_request_worker(client, request, worker))
    assert _attribution(db_path, request["id"]) == (empty["recommendation_set"]["id"], None)


def test_with_several_sets_the_latest_one_is_used(client, customer, workers, db_path):
    request = _new_request(client, customer)
    older = _recommend(client, request)["recommendation_set"]["id"]  # A 1, B 2, C 3
    age_recommendation_sets(db_path, request["id"])
    senior = _worker(client, "Senior", 40)
    latest = _recommend(client, request)  # Senior 1, A 2, B 3, C 4
    assert [w["worker"]["id"] for w in latest["workers"]][:2] == [senior["id"], workers["A"]["id"]]
    _ok(_request_worker(client, request, workers["A"]))
    assert _attribution(db_path, request["id"]) == (latest["recommendation_set"]["id"], 2)
    assert older != latest["recommendation_set"]["id"]


def test_attribution_never_reruns_the_ranker(app, client, customer, workers, db_path, monkeypatch):
    request = _new_request(client, customer)
    set_id = _recommend(client, request)["recommendation_set"]["id"]
    ranker = app.config[RECOMMENDER_CONFIG_KEY].ranker
    monkeypatch.setattr(ranker, "score", lambda frame: pytest.fail("the ranker ran during request-worker"))
    _ok(_request_worker(client, request, workers["C"]))
    assert _attribution(db_path, request["id"]) == (set_id, 3)


# ---------------------------------------------------------------------------
# Repeated attempts stay separately attributable
# ---------------------------------------------------------------------------

def test_decline_then_another_worker_accepts_and_completes(client, customer, workers, db_path):
    request = _new_request(client, customer)
    set_id = _recommend(client, request)["recommendation_set"]["id"]
    _ok(_request_worker(client, request, workers["A"]))
    _ok(_act(client, request, workers["A"], "decline"))
    _ok(_request_worker(client, request, workers["B"]))
    _ok(_act(client, request, workers["B"], "accept"))
    _ok(_act(client, request, workers["B"], "complete"))

    events = _events(db_path, request["id"])
    attempts = {e["worker_id"]: e for e in events if e["event_type"] == "worker_requested"}
    linked = {(e["event_type"], e["worker_request_event_id"]) for e in events if e["worker_request_event_id"]}
    assert linked == {
        ("declined", attempts[workers["A"]["id"]]["id"]),
        ("accepted", attempts[workers["B"]["id"]]["id"]),
        ("completed", attempts[workers["B"]["id"]]["id"]),
    }
    version = _report(db_path)["by_model_version"]["stub-ranker/test"]
    assert version["requested_rank_distribution"] == {"1": 1, "2": 1}
    assert (version["outcomes_by_rank"]["1"]["declined"], version["outcomes_by_rank"]["1"]["accepted"]) == (1, 0)
    assert (version["outcomes_by_rank"]["2"]["completed"], version["outcomes_by_rank"]["2"]["declined"]) == (1, 0)
    assert {e["recommendation_set_id"] for e in attempts.values()} == {set_id}


def test_the_same_worker_requested_twice_gives_two_attempts(client, customer, workers, db_path):
    request = _new_request(client, customer)
    _recommend(client, request)
    _ok(_request_worker(client, request, workers["A"]))
    _ok(_act(client, request, workers["A"], "decline"))
    security.reset_state()  # as after a restart: the decline cooldown is process-local
    _ok(_request_worker(client, request, workers["A"]))
    _ok(_act(client, request, workers["A"], "accept"))
    _ok(_act(client, request, workers["A"], "complete"))

    events = _events(db_path, request["id"])
    first, second = [e for e in events if e["event_type"] == "worker_requested"]
    assert first["id"] != second["id"]
    assert first["worker_id"] == second["worker_id"] == workers["A"]["id"]
    assert [(e["event_type"], e["worker_request_event_id"]) for e in events if e["worker_request_event_id"]] == [
        ("declined", first["id"]), ("accepted", second["id"]), ("completed", second["id"]),
    ]
    by_rank = _report(db_path)["by_model_version"]["stub-ranker/test"]["outcomes_by_rank"]
    assert {key: (b["attempts"], b["declined"], b["completed"]) for key, b in by_rank.items()} == {"1": (2, 1, 1)}


# ---------------------------------------------------------------------------
# Rollback: neither the transition nor its event survives a failure
# ---------------------------------------------------------------------------

def _fail_after_event_insert(patch, event_type):
    """Insert the event for real, then fail -- still inside the transaction."""
    real = db._insert_event
    inserted = []

    def insert_then_fail(conn, **fields):
        event = real(conn, **fields)
        if fields["event_type"] == event_type:
            inserted.append(conn.execute(
                "SELECT COUNT(*) FROM service_request_event WHERE id = ?", (event["id"],),
            ).fetchone()[0])
            raise sqlite3.OperationalError("disk I/O error")
        return event

    patch.setattr(db, "_insert_event", insert_then_fail)
    return inserted


@pytest.mark.parametrize("action", ["worker_requested", "accepted", "declined", "completed", "cancelled"])
def test_a_failure_after_the_event_insert_rolls_back_the_transition_and_the_event(
    client, customer, workers, db_path, monkeypatch, action,
):
    request = _new_request(client, customer)
    if action != "worker_requested":
        _ok(_request_worker(client, request, workers["A"]))
    if action == "completed":
        _ok(_act(client, request, workers["A"], "accept"))
    before, status = _state(db_path), _status(db_path, request["id"])["status"]

    with monkeypatch.context() as patch:  # scoped: the fixtures' own patches (the database path) must stay
        inserted = _fail_after_event_insert(patch, action)
        response = {
            "worker_requested": lambda: _request_worker(client, request, workers["A"]),
            "accepted": lambda: _act(client, request, workers["A"], "accept"),
            "declined": lambda: _act(client, request, workers["A"], "decline"),
            "completed": lambda: _act(client, request, workers["A"], "complete"),
            "cancelled": lambda: _cancel(client, request),
        }[action]()

    assert inserted == [1]  # the event row existed inside the transaction
    assert (response.status_code, response.get_json()) == (500, INTERNAL_ERROR)
    assert _state(db_path) == before
    assert _status(db_path, request["id"])["status"] == status


def test_a_failure_after_the_created_event_rolls_back_the_request(client, customer, db_path, monkeypatch):
    before = _state(db_path)
    with monkeypatch.context() as patch:
        inserted = _fail_after_event_insert(patch, "created")
        response = client.post(
            REQUESTS, json={"customer_id": customer["id"], "description": "Fan", "zone_id": "koramangala"},
            headers={"Idempotency-Key": str(uuid.uuid4())},
        )
    assert inserted == [1]
    assert (response.status_code, response.get_json()) == (500, INTERNAL_ERROR)
    assert _state(db_path) == before


def test_an_error_later_in_the_callers_transaction_discards_the_event(client, customer, db_path):
    request = _new_request(client, customer)
    before = _state(db_path)
    with pytest.raises(RuntimeError):
        with db.transaction(db_path, immediate=True) as conn:
            db.cancel_service_request(conn, request["id"])
            assert _types(db.list_service_request_events(conn, request["id"])) == ["created", "cancelled"]
            raise RuntimeError("the caller fails before commit")
    assert _state(db_path) == before


# A plain (deferred) transaction() whose first write is a savepoint: the
# savepoint must nest inside the caller's transaction, never commit on its
# own when it is released (review finding F1).

@pytest.fixture
def plain_db(db_path):
    """A committed customer and OPEN request in a fresh temporary database."""
    db.init_db(db_path)
    with db.transaction(db_path, immediate=True) as conn:
        customer = db.create_customer(conn, name="Asha", phone="9800000000", zone_id="koramangala")
        worker = db.create_worker(
            conn, name="Ravi", phone="9811111111", zone_id="koramangala", service_radius_km=8,
            category_id="electrical", years_experience=5, price=400,
        )
        request = db.create_service_request(conn, customer_id=customer["id"], description="Fan", zone_id="koramangala")
    return {"customer": customer, "worker": worker, "request": request}


def _fail_after(db_path, operation):
    """Run `operation(conn)` as the first write of a plain transaction(), record
    what it wrote as seen from inside, then fail before the commit."""
    seen = {}
    with pytest.raises(RuntimeError, match="the caller fails"):
        with db.transaction(db_path) as conn:
            assert not conn.in_transaction  # deferred, nothing begun yet
            seen.update(operation(conn))
            raise RuntimeError("the caller fails after the operation")
    return seen


def test_a_plain_transaction_rolls_back_a_created_request_and_its_event(db_path, plain_db):
    before = _state(db_path)

    def create(conn):
        request = db.create_service_request(
            conn, customer_id=plain_db["customer"]["id"], description="Tap", zone_id="koramangala",
        )
        return {"request": request["id"], "events": _types(db.list_service_request_events(conn, request["id"]))}

    seen = _fail_after(db_path, create)
    assert seen["events"] == ["created"]  # the event existed inside the transaction
    assert _state(db_path) == before
    assert _status(db_path, seen["request"]) is None


@pytest.mark.parametrize("operation", ["cancel", "request_worker", "transition"])
def test_a_plain_transaction_rolls_back_a_transition_and_its_event(db_path, plain_db, operation):
    request_id, worker_id = plain_db["request"]["id"], plain_db["worker"]["id"]
    before = _state(db_path)

    def transition(conn):
        if operation == "cancel":
            db.cancel_service_request(conn, request_id)
        elif operation == "request_worker":
            db.request_worker(conn, request_id, worker_id, is_eligible=lambda *_: True)
        else:
            db.transition_service_request(conn, request_id, lifecycle.CANCELLED)
        return {
            "status": db.get_service_request(conn, request_id)["status"],
            "events": _types(db.list_service_request_events(conn, request_id)),
        }

    seen = _fail_after(db_path, transition)
    expected = "worker_requested" if operation == "request_worker" else "cancelled"
    assert seen["events"] == ["created", expected]
    assert seen["status"] == ("REQUESTED" if operation == "request_worker" else "CANCELLED")
    assert _state(db_path) == before
    assert _status(db_path, request_id)["status"] == "OPEN"
    assert _types(_events(db_path, request_id)) == ["created"]


def test_older_savepoint_callers_no_longer_commit_on_their_own(db_path, plain_db):
    """create_worker / update_worker used the same helper: a later failure in a
    plain transaction now undoes them too, as their docstrings promise."""
    before = _state(db_path)

    def worker_writes(conn):
        created = db.create_worker(
            conn, name="Mohan", phone="9822222222", zone_id="jayanagar", service_radius_km=5,
            category_id="carpentry", years_experience=3, price=300,
        )
        db.update_worker(conn, plain_db["worker"]["id"], availability="unavailable")
        return {"created": created["id"]}

    seen = _fail_after(db_path, worker_writes)
    assert _state(db_path) == before
    with db.transaction(db_path) as conn:
        assert db.get_worker(conn, seen["created"]) is None
        assert db.get_worker(conn, plain_db["worker"]["id"])["availability"] == "available"


def test_a_failed_savepoint_still_rolls_back_alone_inside_a_plain_transaction(db_path, plain_db):
    """Nesting is preserved: an operation that fails inside its savepoint undoes
    only itself; the caller may carry on and commit the rest."""
    with db.transaction(db_path) as conn:
        request = db.create_service_request(
            conn, customer_id=plain_db["customer"]["id"], description="Tap", zone_id="koramangala",
        )
        with pytest.raises(lifecycle.InvalidTransition):
            db.transition_service_request(conn, request["id"], lifecycle.COMPLETED)  # OPEN -> COMPLETED
        assert conn.in_transaction
    assert _status(db_path, request["id"])["status"] == "OPEN"
    assert _types(_events(db_path, request["id"])) == ["created"]


def test_the_savepoint_helper_leaves_an_open_transaction_alone(db_path, plain_db):
    """BEGIN IMMEDIATE (and any transaction the caller already began) is kept:
    the helper begins nothing when one is open."""
    statements = []
    with db.transaction(db_path, immediate=True) as conn:
        conn.set_trace_callback(statements.append)
        db.cancel_service_request(conn, plain_db["request"]["id"])
        conn.set_trace_callback(None)
    assert not any(statement.strip().upper() == "BEGIN" for statement in statements)
    assert any(statement.startswith("SAVEPOINT") for statement in statements)
    assert _status(db_path, plain_db["request"]["id"])["status"] == "CANCELLED"


# ---------------------------------------------------------------------------
# Concurrency: events match committed transitions exactly
# ---------------------------------------------------------------------------

def _assert_ledger_matches_rows(db_path):
    """Every request's latest event agrees with its row, and no attempt has
    two mutually exclusive outcomes."""
    with db.transaction(db_path) as conn:
        requests = [dict(row) for row in conn.execute("SELECT * FROM service_request")]
    for request in requests:
        events = _events(db_path, request["id"])
        assert [e["sequence"] for e in events] == list(range(1, len(events) + 1))
        assert events[-1]["to_status"] == request["status"]
        for previous, event in zip(events, events[1:]):
            assert event["from_status"] == previous["to_status"]
        for attempt in (e for e in events if e["event_type"] == "worker_requested"):
            linked = [e for e in events if e["worker_request_event_id"] == attempt["id"]]
            assert outcomes.attempt_state(linked) != outcomes.INCONSISTENT, linked


def _race(*calls):
    barrier = threading.Barrier(len(calls))
    results = [None] * len(calls)

    def run(index, call):
        barrier.wait()
        results[index] = call()

    threads = [threading.Thread(target=run, args=(i, call)) for i, call in enumerate(calls)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert all(result is not None for result in results)
    return results


@pytest.mark.parametrize("round_", range(4))
def test_cancel_racing_accept(client, customer, workers, db_path, round_):
    request = _new_request(client, customer)
    _ok(_request_worker(client, request, workers["A"]))
    tab = _customer_client(client, customer)
    cancel, accept = _race(lambda: _cancel(tab, request), lambda: _act(client, request, workers["A"], "accept"))

    events = _events(db_path, request["id"])
    committed = [r for r in (cancel, accept) if r.status_code == 200]
    assert cancel.status_code == 200  # cancel succeeds from REQUESTED or ACCEPTED
    assert accept.status_code in (200, 409), accept.get_json()
    assert len(events) == 2 + len(committed)
    attempt = events[1]
    if accept.status_code == 200:
        assert _types(events) == ["created", "worker_requested", "accepted", "cancelled"]
        assert events[3]["from_status"] == "ACCEPTED"
    else:
        assert _types(events) == ["created", "worker_requested", "cancelled"]
        assert events[2]["from_status"] == "REQUESTED"
    assert {e["worker_request_event_id"] for e in events[2:]} == {attempt["id"]}
    _assert_ledger_matches_rows(db_path)


def test_a_cancel_cannot_land_between_an_accept_and_its_event(app, client, customer, workers, db_path, monkeypatch):
    """The accept is paused right after inserting its event, still holding
    the write lock: the cancel cannot get in (lock timeout, nothing written).
    Once the accept commits, the cancel ends the accepted attempt."""
    request = _new_request(client, customer)
    _ok(_request_worker(client, request, workers["A"]))
    inserted, release = threading.Event(), threading.Event()
    real = db._insert_event

    def paused(conn, **fields):
        event = real(conn, **fields)
        if fields["event_type"] == "accepted":
            inserted.set()
            assert release.wait(timeout=30)
        return event

    outcome = {}
    with monkeypatch.context() as patch:
        patch.setattr(db, "BUSY_TIMEOUT_SECONDS", 0.5)
        patch.setattr(db, "_insert_event", paused)
        thread = threading.Thread(target=lambda: outcome.update(accept=_act(client, request, workers["A"], "accept")))
        thread.start()
        try:
            assert inserted.wait(timeout=30)
            blocked = _cancel(client, request)
            assert (blocked.status_code, blocked.get_json()) == (500, INTERNAL_ERROR)  # database is locked
        finally:
            release.set()
            thread.join(timeout=30)
    assert outcome["accept"].status_code == 200
    _ok(_cancel(client, request))
    events = _events(db_path, request["id"])
    assert [(e["event_type"], e["from_status"]) for e in events] == [
        ("created", None), ("worker_requested", "OPEN"), ("accepted", "REQUESTED"), ("cancelled", "ACCEPTED"),
    ]
    assert events[2]["worker_request_event_id"] == events[3]["worker_request_event_id"] == events[1]["id"]
    _assert_ledger_matches_rows(db_path)


@pytest.mark.parametrize("round_", range(4))
def test_duplicate_accepts_commit_one_event(client, customer, workers, db_path, round_):
    request = _new_request(client, customer)
    _ok(_request_worker(client, request, workers["A"]))
    responses = _race(*(lambda: _act(client, request, workers["A"], "accept") for _ in range(3)))
    assert sorted(r.status_code for r in responses) == [200, 409, 409]
    assert {r.get_json()["error"] for r in responses if r.status_code == 409} == {"invalid_request_state"}
    assert _types(_events(db_path, request["id"])) == ["created", "worker_requested", "accepted"]
    _assert_ledger_matches_rows(db_path)


def test_concurrent_requests_for_different_requests_keep_their_own_sequences(client, customer, workers, db_path):
    requests = [_new_request(client, customer) for _ in range(3)]
    results = _race(*(
        lambda r=r, w=w, tab=_customer_client(client, customer): _request_worker(tab, r, workers[w])
        for r, w in zip(requests, "ABC")
    ))
    assert [r.status_code for r in results] == [200, 200, 200]
    for request in requests:
        assert [(e["sequence"], e["event_type"]) for e in _events(db_path, request["id"])] == [
            (1, "created"), (2, "worker_requested"),
        ]
    _assert_ledger_matches_rows(db_path)


# ---------------------------------------------------------------------------
# Upgrading a Marketplace M5 database
# ---------------------------------------------------------------------------

def _m5_database(path):
    """A database built with the M5 schema only, holding representative rows:
    an OPEN, a REQUESTED and an ACCEPTED request, a stored set, an account,
    a session and an idempotency row. No ledger, no events."""
    assert hashlib.sha256(db.SCHEMA_PATH.read_bytes()).hexdigest() == M5_SCHEMA_SHA256
    conn = sqlite3.connect(path)
    conn.executescript(db.SCHEMA_PATH.read_text())
    t = "2026-09-01T10:00:00+00:00"
    conn.execute("INSERT INTO customer VALUES ('c1', 'Asha', '9800000000', 'koramangala', ?)", (t,))
    for worker_id in ("w1", "w2"):
        conn.execute(
            "INSERT INTO worker VALUES (?, 'Ravi', '9811111111', 'koramangala', 8, 'electrical', 5, 400, NULL,"
            " 'unverified', 'available', ?)", (worker_id, t),
        )
    conn.execute("INSERT INTO worker_skill VALUES ('w1', 'electrical_wiring')")
    conn.execute(
        "INSERT INTO service_request (id, customer_id, description, category_id, zone_id, budget, urgency, status,"
        " created_at) VALUES ('r-open', 'c1', 'Fan', 'electrical', 'koramangala', 500, 'soon', 'OPEN', ?)", (t,),
    )
    conn.execute(
        "INSERT INTO service_request (id, customer_id, description, category_id, zone_id, status, requested_worker_id,"
        " created_at, requested_at) VALUES ('r-requested', 'c1', 'Plug', 'electrical', 'koramangala', 'REQUESTED',"
        " 'w1', ?, ?)", (t, t),
    )
    conn.execute(
        "INSERT INTO service_request (id, customer_id, description, category_id, zone_id, status, requested_worker_id,"
        " created_at, requested_at, accepted_at) VALUES ('r-accepted', 'c1', 'Light', 'electrical', 'koramangala',"
        " 'ACCEPTED', 'w2', ?, ?, ?)", (t, t, t),
    )
    conn.execute("INSERT INTO service_request_idempotency VALUES (?, 'r-open', 'abc', ?)", (str(uuid.uuid4()), t))
    conn.execute("INSERT INTO recommendation_set VALUES ('s1', 'r-requested', 'm/old', ?, 2, '{}')", (t,))
    conn.execute("INSERT INTO recommendation VALUES ('s1', 'w1', 1, 0.5)")
    conn.execute("INSERT INTO recommendation VALUES ('s1', 'w2', 2, 0.25)")
    conn.execute(
        "INSERT INTO account (id, role, login_phone, password_hash, worker_id, created_at, updated_at)"
        " VALUES ('a1', 'worker', '9811111111', 'hash', 'w1', ?, ?)", (t, t),
    )
    conn.execute("INSERT INTO auth_session VALUES ('sess', 'a1', 'digest', ?, ?, ?, NULL)", (t, t, t))
    conn.commit()
    conn.close()


def _rows(path):
    conn = sqlite3.connect(path)
    tables = [row[0] for row in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'"
        " AND name NOT IN ('service_request_event', 'assignment_contact_share', 'service_request_rating')"
        " ORDER BY name",
    )]
    rows = {table: sorted(conn.execute(f"SELECT * FROM {table}").fetchall()) for table in tables}
    conn.close()
    return rows


def test_init_db_upgrades_an_m5_database_without_touching_its_rows(tmp_path):
    path = tmp_path / "m5.db"
    _m5_database(path)
    before = _rows(path)
    assert "service_request_event" not in {row[0] for row in sqlite3.connect(path).execute(
        "SELECT name FROM sqlite_master WHERE type = 'table'")}

    db.init_db(path)
    db.init_db(path)  # idempotent

    assert _rows(path) == before
    with db.transaction(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM service_request_event").fetchone()[0] == 0  # nothing fabricated
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_transitions_of_pre_ledger_requests_record_partial_history(tmp_path):
    path = tmp_path / "m5.db"
    _m5_database(path)
    db.init_db(path)
    with db.transaction(path, immediate=True) as conn:
        db.accept_service_request(conn, "r-requested", "w1", share_contact=False)
        db.cancel_service_request(conn, "r-accepted")
    accepted = _events(path, "r-requested")
    cancelled = _events(path, "r-accepted")
    assert [(e["sequence"], e["event_type"], e["worker_id"], e["worker_request_event_id"]) for e in accepted] == [
        (1, "accepted", "w1", None),  # the attempt predates the ledger
    ]
    assert [(e["event_type"], e["from_status"], e["worker_id"], e["worker_request_event_id"]) for e in cancelled] == [
        ("cancelled", "ACCEPTED", "w2", None),
    ]
    report = _report(path)
    assert report["totals"]["service_requests_with_partial_history"] == 3
    assert report["totals"]["outcome_events_without_attempt"] == 2
    assert report["totals"]["worker_request_attempts"] == 0
