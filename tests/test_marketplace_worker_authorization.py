"""
Worker authorization (M4): every worker endpoint needs a signed-in worker
account and acts only for that account's own worker profile. Another
worker's profile or inbox must read exactly like one that does not exist;
an action on a request not assigned to the signed-in worker must read
exactly like an action on a missing request -- before its status is looked
at -- with no change to the database and nothing of the request in the
answer. POST /workers is development-only.

Customer authorization (M3) is test_marketplace_customer_authorization.py.

Against temporary marketplace databases, with a stub ranker installed
through the same hook demo/app.py uses, and cheap password hashing.
"""

import sqlite3
import threading
import uuid

import numpy as np
import pytest
import yaml

from marketplace import auth, db, demo_seed, lifecycle, routes
from marketplace.routes import DEV_ENDPOINTS_ENV, RECOMMENDER_CONFIG_KEY, install_recommender
from marketplace.validation import TAXONOMY_PATH, ZONES_PATH

MARKETPLACE = "/api/marketplace"
WORKERS = f"{MARKETPLACE}/workers"
REQUESTS = f"{MARKETPLACE}/service-requests"
PASSWORD = "correct horse battery"

NOT_AUTHENTICATED = {"error": "not_authenticated", "message": "sign in to continue"}
WRONG_ROLE = {"error": "wrong_role", "message": "this needs a worker account"}
WORKER_MISMATCH = {"error": "worker_mismatch", "message": "worker_id must be the signed-in worker's own id"}
INTERNAL_ERROR = {"error": "internal_error", "message": "an unexpected server error occurred"}
ACTIONS = ("accept", "decline", "complete")


class StubRanker:
    def score(self, frame):
        return np.asarray(frame["years_experience"], dtype=float)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "marketplace.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(path))
    monkeypatch.delenv(DEV_ENDPOINTS_ENV, raising=False)
    return path


@pytest.fixture
def app(db_path):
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
def anonymous(app):
    return app.test_client()


@pytest.fixture
def customer(app, customer_accounts):
    """The customer's client and profile."""
    client = app.test_client()
    return client, customer_accounts.sign_up(client)


@pytest.fixture
def a(app, worker_accounts):
    """Worker A's client and profile."""
    client = app.test_client()
    return client, worker_accounts.sign_up(client, "Worker A", years_experience=12)


@pytest.fixture
def b(app, worker_accounts):
    """Worker B's client and profile."""
    client = app.test_client()
    return client, worker_accounts.sign_up(client, "Worker B", years_experience=3)


def _new_request(customer, **overrides):
    client, profile = customer
    response = client.post(REQUESTS, json={
        "customer_id": profile["id"], "description": "Sparks behind the switchboard at 12 Hidden Lane",
        "zone_id": "koramangala", "category_id": "electrical", "budget": 500,
    } | overrides)
    assert response.status_code == 201, response.get_json()
    return response.get_json()


def _request_worker(customer, request, worker):
    response = customer[0].post(f"{REQUESTS}/{request['id']}/request-worker", json={"worker_id": worker["id"]})
    assert response.status_code == 200, response.get_json()
    return response.get_json()


def _act(worker, request, action, **body):
    client, profile = worker
    # M8: accepting needs consent to share the worker's own profile phone.
    consent = {"share_contact": True, "contact_phone": profile["phone"]} if action == "accept" else {}
    return client.post(f"{REQUESTS}/{request['id']}/{action}", json={"worker_id": profile["id"]} | consent | body)


def _assigned(customer, worker, status):
    """A request assigned to `worker` (a (client, profile) pair) in `status`."""
    request = _new_request(customer)
    if status == lifecycle.OPEN:
        return request
    if status == lifecycle.CANCELLED:
        assert customer[0].post(f"{REQUESTS}/{request['id']}/cancel").status_code == 200
        return customer[0].get(f"{REQUESTS}/{request['id']}").get_json()
    current = _request_worker(customer, request, worker[1])
    for action, reaches in (("accept", lifecycle.ACCEPTED), ("complete", lifecycle.COMPLETED)):
        if status in (lifecycle.ACCEPTED, lifecycle.COMPLETED) and (status == lifecycle.COMPLETED or reaches == status):
            response = _act(worker, request, action)
            assert response.status_code == 200, response.get_json()
            current = response.get_json()
            if reaches == status:
                break
    assert current["status"] == status
    return current


def _snapshot(db_path) -> str:
    """Every row of every table: a refused request must change nothing."""
    with db.transaction(db_path) as conn:
        tables = [row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        return repr([(table, sorted(map(tuple, conn.execute(f"SELECT * FROM {table}")))) for table in tables])


def _worker_routes(worker_id, request_id, body_worker_id=None):
    """The eight session-protected worker endpoints, as (endpoint, method, path, kwargs)."""
    body = {"json": {"worker_id": body_worker_id or worker_id}}
    return [
        ("get_worker", "GET", f"{WORKERS}/{worker_id}", {}),
        ("update_worker", "PATCH", f"{WORKERS}/{worker_id}", {"json": {"availability": "unavailable"}}),
        ("list_worker_service_requests", "GET", f"{WORKERS}/{worker_id}/service-requests", {}),
        ("accept_service_request", "POST", f"{REQUESTS}/{request_id}/accept",
         {"json": body["json"] | {"share_contact": True, "contact_phone": "9000000000"}}),
        ("decline_service_request", "POST", f"{REQUESTS}/{request_id}/decline", body),
        ("complete_service_request", "POST", f"{REQUESTS}/{request_id}/complete", body),
        ("get_accepted_job_customer", "GET", f"{WORKERS}/{worker_id}/service-requests/{request_id}/customer", {}),
        ("list_worker_jobs", "GET", f"{WORKERS}/{worker_id}/jobs", {}),
    ]


def _send(client, method, path, kwargs):
    return client.open(path, method=method, **kwargs)


def _assert_identical_404(foreign, unknown, foreign_id, unknown_id):
    """A foreign resource's answer is the unknown one's, up to the echoed id."""
    assert foreign.status_code == unknown.status_code == 404, (foreign.get_json(), unknown.get_json())
    foreign_body, unknown_body = foreign.get_json(), unknown.get_json()
    assert set(foreign_body) == set(unknown_body) == {"error", "message"}
    assert foreign_body["error"] == unknown_body["error"]
    assert foreign_body["message"].replace(foreign_id, "<id>") == unknown_body["message"].replace(unknown_id, "<id>")
    assert foreign.headers.get("Cache-Control") == unknown.headers.get("Cache-Control") == "no-store"


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------

def test_the_worker_endpoints_are_exactly_the_protected_set(app):
    covered = {f"marketplace.{name}" for name, *_ in _worker_routes("w", "r")} | {"marketplace.create_worker"}
    assert covered == routes.WORKER_ENDPOINTS
    assert covered <= set(app.view_functions)
    assert not routes.WORKER_ENDPOINTS & routes.CUSTOMER_ENDPOINTS


# ---------------------------------------------------------------------------
# Anonymous callers and customer accounts
# ---------------------------------------------------------------------------

def test_anonymous_callers_get_401_on_every_worker_route_and_change_nothing(anonymous, customer, a, db_path):
    _, worker_a = a
    request = _assigned(customer, a, lifecycle.REQUESTED)
    before = _snapshot(db_path)
    for ids in ((worker_a["id"], request["id"]), (str(uuid.uuid4()), str(uuid.uuid4()))):
        for name, method, path, kwargs in _worker_routes(*ids):
            response = _send(anonymous, method, path, kwargs)
            assert (response.status_code, response.get_json()) == (401, NOT_AUTHENTICATED), name
            assert response.headers["Cache-Control"] == "no-store"
    assert _snapshot(db_path) == before


def test_a_customer_session_gets_403_on_every_worker_route_and_changes_nothing(customer, a, db_path):
    customer_client, _ = customer
    _, worker_a = a
    request = _assigned(customer, a, lifecycle.REQUESTED)
    before = _snapshot(db_path)
    for ids in ((worker_a["id"], request["id"]), (str(uuid.uuid4()), str(uuid.uuid4()))):
        for name, method, path, kwargs in _worker_routes(*ids):
            response = _send(customer_client, method, path, kwargs)
            assert (response.status_code, response.get_json()) == (403, WRONG_ROLE), name
            assert response.headers["Cache-Control"] == "no-store"
    assert _snapshot(db_path) == before


def test_a_revoked_session_is_anonymous(a, customer):
    client, worker_a = a
    request = _assigned(customer, a, lifecycle.REQUESTED)
    assert client.post(f"{MARKETPLACE}/auth/logout", json={}).status_code == 200
    for name, method, path, kwargs in _worker_routes(worker_a["id"], request["id"]):
        assert _send(client, method, path, kwargs).get_json() == NOT_AUTHENTICATED, name


# ---------------------------------------------------------------------------
# Another worker's profile and inbox read exactly like missing ones
# ---------------------------------------------------------------------------

def test_a_cannot_read_or_edit_bs_profile_or_inbox(a, b, customer, db_path, monkeypatch):
    a_client, _ = a
    _, worker_b = b
    _assigned(customer, b, lifecycle.REQUESTED)  # B's inbox is not empty
    before = _snapshot(db_path)
    looked_up = []
    real = db.get_worker
    monkeypatch.setattr(db, "get_worker", lambda conn, worker_id: looked_up.append(worker_id) or real(conn, worker_id))

    unknown = str(uuid.uuid4())
    for method, suffix, kwargs in (
        ("GET", "", {}),
        ("PATCH", "", {"json": {"availability": "unavailable", "phone": "9999999999"}}),
        ("GET", "/service-requests", {}),
    ):
        foreign = _send(a_client, method, f"{WORKERS}/{worker_b['id']}{suffix}", kwargs)
        missing = _send(a_client, method, f"{WORKERS}/{unknown}{suffix}", kwargs)
        _assert_identical_404(foreign, missing, worker_b["id"], unknown)
        assert foreign.get_json()["error"] == "worker_not_found"
        text = foreign.get_data(as_text=True)
        assert worker_b["phone"] not in text and worker_b["name"] not in text
    assert looked_up == []  # the foreign profile was never even read
    monkeypatch.undo()
    assert _snapshot(db_path) == before


# ---------------------------------------------------------------------------
# Actions on requests not assigned to the signed-in worker
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("status", [
    lifecycle.OPEN, lifecycle.REQUESTED, lifecycle.ACCEPTED, lifecycle.COMPLETED, lifecycle.CANCELLED,
])
def test_actions_on_bs_or_nobodys_requests_are_indistinguishable_from_missing_ones(a, b, customer, db_path, status):
    request = _assigned(customer, b, status)  # assigned to B, or (OPEN, CANCELLED) to no one
    before = _snapshot(db_path)
    unknown = {"id": str(uuid.uuid4())}
    for action in ACTIONS:
        for _ in range(2):  # repeating it changes nothing either
            foreign = _act(a, request, action)
            missing = _act(a, unknown, action)
            _assert_identical_404(foreign, missing, request["id"], unknown["id"])
            assert foreign.get_json()["error"] == "service_request_not_found"
            text = foreign.get_data(as_text=True)
            for secret in (request["description"], request["customer_id"], status, "worker_not_assigned"):
                assert secret not in text, (action, secret)
    assert _snapshot(db_path) == before


@pytest.mark.parametrize(("action", "status"), [
    ("accept", lifecycle.ACCEPTED), ("accept", lifecycle.COMPLETED), ("decline", lifecycle.ACCEPTED),
    ("decline", lifecycle.COMPLETED), ("complete", lifecycle.REQUESTED), ("complete", lifecycle.COMPLETED),
])
def test_an_own_request_in_the_wrong_state_is_still_409(a, customer, db_path, action, status):
    """The status error exists -- but only for the assigned worker."""
    request = _assigned(customer, a, status)
    before = _snapshot(db_path)
    response = _act(a, request, action)
    assert (response.status_code, response.get_json()["error"]) == (409, "invalid_request_state")
    assert response.headers["Cache-Control"] == "no-store"
    assert _snapshot(db_path) == before


@pytest.mark.parametrize("forged", ["b", "unknown", "", 42, None, True, ["x"], {"id": "x"}])
@pytest.mark.parametrize("action", ACTIONS)
def test_a_forged_body_worker_id_is_403_before_any_business_database_access(a, b, customer, db_path, monkeypatch, forged, action):
    _, worker_b = b
    request = _assigned(customer, a, lifecycle.REQUESTED)
    value = {"b": worker_b["id"], "unknown": str(uuid.uuid4())}.get(forged, forged) if isinstance(forged, str) else forged
    before = _snapshot(db_path)

    opened = []
    real_init = db.init_db
    monkeypatch.setattr(db, "init_db", lambda *args, **kwargs: opened.append(1) or real_init(*args, **kwargs))
    for name in ("get_service_request_for_worker", "get_service_request", "get_worker", f"{action}_service_request"):
        monkeypatch.setattr(db, name, lambda *args, _name=name, **kwargs: pytest.fail(f"{_name} was called"))
    response = _act(a, request, action, worker_id=value)
    assert (response.status_code, response.get_json()) == (403, WORKER_MISMATCH)
    assert response.headers["Cache-Control"] == "no-store"
    assert opened == [1]  # only the session lookup (routes.current_identity) opened the database
    monkeypatch.undo()
    assert _snapshot(db_path) == before


def test_the_body_worker_id_is_still_required(a, customer):
    client, _ = a
    request = _assigned(customer, a, lifecycle.REQUESTED)
    for action in ACTIONS:
        response = client.post(f"{REQUESTS}/{request['id']}/{action}", json={})
        assert (response.status_code, response.get_json()["error"]) == (400, "missing_fields")


# ---------------------------------------------------------------------------
# The reassignment race (assignment check and transition share one lock)
# ---------------------------------------------------------------------------

def test_an_accept_never_lands_on_a_request_reassigned_meanwhile(app, a, b, customer, db_path, monkeypatch):
    """A's accept loads the request (assigned to A) and is paused there.
    Meanwhile A's own decline (from another tab) and the customer's request
    for B try to run. Because the accept holds the write lock from its
    assignment check to its commit, they cannot get in between: the decline
    and the customer's request (which also takes the write lock, M5) both
    fail closed -- the lock times out, nothing is written -- and once the
    accept has committed the customer's request sees it is no longer OPEN.
    Without the lock the decline and the reassignment would commit in the
    gap and the accept would mark the request ACCEPTED while it is assigned
    to B."""
    a_client, worker_a = a
    _, worker_b = b
    request = _assigned(customer, a, lifecycle.REQUESTED)
    loaded, release = threading.Event(), threading.Event()
    real = db.get_service_request_for_worker

    def paused(conn, request_id, worker_id):
        found = real(conn, request_id, worker_id)
        if not loaded.is_set():
            loaded.set()
            assert release.wait(timeout=30), "the test never released the paused accept"
        return found

    outcome = {}
    with monkeypatch.context() as patch:  # scoped: the fixtures' own patches (the database path) must stay
        patch.setattr(db, "BUSY_TIMEOUT_SECONDS", 0.5)
        patch.setattr(db, "get_service_request_for_worker", paused)
        accept = threading.Thread(target=lambda: outcome.update(accept=_act(a, request, "accept")))
        accept.start()
        try:
            assert loaded.wait(timeout=30)  # the accept holds the lock and has checked the assignment

            tab = app.test_client()
            tab.set_cookie(routes.SESSION_COOKIE, a_client.get_cookie(routes.SESSION_COOKIE).value)
            declined = tab.post(f"{REQUESTS}/{request['id']}/decline", json={"worker_id": worker_a["id"]})
            assert (declined.status_code, declined.get_json()) == (500, INTERNAL_ERROR)  # "database is locked"
            reassigned = customer[0].post(f"{REQUESTS}/{request['id']}/request-worker", json={"worker_id": worker_b["id"]})
            assert (reassigned.status_code, reassigned.get_json()) == (500, INTERNAL_ERROR)  # "database is locked"
        finally:
            release.set()
            accept.join(timeout=30)

    accepted = outcome["accept"]
    assert accepted.status_code == 200, accepted.get_json()
    assert (accepted.get_json()["status"], accepted.get_json()["requested_worker_id"]) == ("ACCEPTED", worker_a["id"])
    with db.transaction(db_path) as conn:
        stored = db.get_service_request(conn, request["id"])
    assert (stored["status"], stored["requested_worker_id"]) == ("ACCEPTED", worker_a["id"])
    # Now that the accept has committed, the decline and the reassignment are
    # ordinary wrong-state answers.
    assert _act(a, request, "decline").get_json()["error"] == "invalid_request_state"
    reassigned = customer[0].post(f"{REQUESTS}/{request['id']}/request-worker", json={"worker_id": worker_b["id"]})
    assert (reassigned.status_code, reassigned.get_json()["error"]) == (409, "request_not_open")


def test_a_worker_cannot_accept_a_request_reassigned_to_someone_else(a, b, customer, db_path):
    request = _assigned(customer, a, lifecycle.REQUESTED)
    assert _act(a, request, "decline").status_code == 200
    _request_worker(customer, request, b[1])
    before = _snapshot(db_path)
    for action in ACTIONS:
        assert _act(a, request, action).get_json()["error"] == "service_request_not_found"
    assert _snapshot(db_path) == before
    accepted = _act(b, request, "accept").get_json()
    assert (accepted["status"], accepted["requested_worker_id"]) == ("ACCEPTED", b[1]["id"])


@pytest.mark.parametrize("action", ACTIONS)
def test_a_failed_action_rolls_everything_back(a, customer, db_path, monkeypatch, action):
    request = _assigned(customer, a, lifecycle.ACCEPTED if action == "complete" else lifecycle.REQUESTED)
    before = _snapshot(db_path)

    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(db, "transition_service_request", broken)
    assert (_act(a, request, action).get_json()) == INTERNAL_ERROR
    monkeypatch.undo()
    assert _snapshot(db_path) == before


# ---------------------------------------------------------------------------
# Database failures never become authorization decisions
# ---------------------------------------------------------------------------

def test_a_failing_session_lookup_is_500_never_401(a, customer, monkeypatch):
    _, worker_a = a
    request = _assigned(customer, a, lifecycle.REQUESTED)

    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(auth, "resolve_session", broken)
    for name, method, path, kwargs in _worker_routes(worker_a["id"], request["id"]):
        response = _send(a[0], method, path, kwargs)
        assert (response.status_code, response.get_json()) == (500, INTERNAL_ERROR), name
        assert response.headers["Cache-Control"] == "no-store"


def test_a_failing_assignment_query_is_500_never_404(a, customer, db_path, monkeypatch):
    request = _assigned(customer, a, lifecycle.REQUESTED)
    before = _snapshot(db_path)

    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(db, "get_service_request_for_worker", broken)
    for action in ACTIONS:
        response = _act(a, request, action)
        assert (response.status_code, response.get_json()) == (500, INTERNAL_ERROR), action
    monkeypatch.undo()
    assert _snapshot(db_path) == before


def test_a_failing_profile_or_inbox_query_is_500_never_404(a, monkeypatch):
    client, worker_a = a

    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(db, "get_worker", broken)
    for method, suffix in (("GET", ""), ("GET", "/service-requests")):
        assert _send(client, method, f"{WORKERS}/{worker_a['id']}{suffix}", {}).get_json() == INTERNAL_ERROR


# ---------------------------------------------------------------------------
# Legitimate worker flows
# ---------------------------------------------------------------------------

def test_a_worker_reads_and_edits_their_own_profile(a, db_path):
    client, worker_a = a
    own = client.get(f"{WORKERS}/{worker_a['id']}")
    assert own.status_code == 200 and own.headers["Cache-Control"] == "no-store"
    assert own.get_json() == worker_a and "phone" in own.get_json()
    edited = client.patch(f"{WORKERS}/{worker_a['id']}", json={"availability": "unavailable", "price": 650})
    assert edited.status_code == 200 and edited.headers["Cache-Control"] == "no-store"
    assert (edited.get_json()["availability"], edited.get_json()["price"]) == ("unavailable", 650)
    assert client.get(f"{WORKERS}/{worker_a['id']}").get_json() == edited.get_json()


def test_a_profile_phone_change_does_not_change_the_login_phone(app, a, db_path):
    """Documented limitation: the profile phone and the account's login phone
    are separate; PATCH changes only the profile."""
    client, worker_a = a
    old_phone = worker_a["phone"]
    assert client.patch(f"{WORKERS}/{worker_a['id']}", json={"phone": "9812345678"}).get_json()["phone"] == "9812345678"
    with db.transaction(db_path) as conn:
        assert db.get_account_for_profile(conn, "worker", worker_a["id"])["login_phone"] == old_phone
    fresh = app.test_client()
    assert fresh.post(f"{MARKETPLACE}/auth/login", json={"phone": old_phone, "password": PASSWORD}).status_code == 200
    assert app.test_client().post(f"{MARKETPLACE}/auth/login", json={"phone": "9812345678", "password": PASSWORD}).status_code == 401


def test_a_worker_sees_only_their_own_inbox(a, b, customer):
    client, worker_a = a
    mine = _assigned(customer, a, lifecycle.REQUESTED)
    theirs = _assigned(customer, b, lifecycle.REQUESTED)
    inbox = client.get(f"{WORKERS}/{worker_a['id']}/service-requests")
    assert inbox.status_code == 200 and inbox.headers["Cache-Control"] == "no-store"
    body = inbox.get_json()
    assert (body["worker_id"], body["count"], [r["id"] for r in body["service_requests"]]) == (worker_a["id"], 1, [mine["id"]])
    assert theirs["id"] not in inbox.get_data(as_text=True)
    # Unchanged shape (customer_id included: D7).
    assert set(body["service_requests"][0]) == set(mine)


def test_accept_then_complete(a, customer):
    request = _assigned(customer, a, lifecycle.REQUESTED)
    accepted = _act(a, request, "accept")
    assert accepted.status_code == 200 and accepted.headers["Cache-Control"] == "no-store"
    assert (accepted.get_json()["status"], accepted.get_json()["requested_worker_id"]) == ("ACCEPTED", a[1]["id"])
    completed = _act(a, request, "complete")
    assert completed.status_code == 200 and completed.get_json()["status"] == "COMPLETED"
    assert customer[0].get(f"{REQUESTS}/{request['id']}").get_json() == completed.get_json()
    assert a[0].get(f"{WORKERS}/{a[1]['id']}/service-requests").get_json()["count"] == 0  # done: out of the inbox


def test_decline_reopens_the_request_and_the_customer_can_choose_again(a, b, customer):
    request = _assigned(customer, a, lifecycle.REQUESTED)
    declined = _act(a, request, "decline")
    assert declined.status_code == 200 and declined.headers["Cache-Control"] == "no-store"
    assert (declined.get_json()["status"], declined.get_json()["requested_worker_id"]) == ("OPEN", None)
    assert a[0].get(f"{WORKERS}/{a[1]['id']}/service-requests").get_json()["count"] == 0
    again = _request_worker(customer, request, b[1])
    assert (again["status"], again["requested_worker_id"]) == ("REQUESTED", b[1]["id"])
    assert _act(b, request, "accept").get_json()["status"] == "ACCEPTED"


def test_an_unavailable_worker_still_finishes_work_already_taken(a, customer):
    request = _assigned(customer, a, lifecycle.REQUESTED)
    assert a[0].patch(f"{WORKERS}/{a[1]['id']}", json={"availability": "unavailable"}).status_code == 200
    assert _act(a, request, "accept").status_code == 200
    assert _act(a, request, "complete").status_code == 200


# ---------------------------------------------------------------------------
# POST /workers is development-only
# ---------------------------------------------------------------------------

def _new_worker_body(**overrides):
    return {
        "name": "Dev", "phone": "9800000009", "zone_id": "koramangala", "service_radius_km": 8,
        "category_id": "electrical", "years_experience": 5, "price": 400,
    } | overrides


@pytest.mark.parametrize("value", [None, "", "0", "true", " 1", "01"])
def test_post_workers_is_404_without_the_dev_flag_and_writes_nothing(anonymous, a, db_path, monkeypatch, value):
    if value is not None:
        monkeypatch.setenv(DEV_ENDPOINTS_ENV, value)
    before = _snapshot(db_path)
    for client in (anonymous, a[0]):  # a worker session does not open it either
        response = client.post(WORKERS, json=_new_worker_body())
        assert (response.status_code, response.get_json()) == (404, {"error": "not_found", "message": f"{WORKERS} is not available"})
        assert response.headers["Cache-Control"] == "no-store"
    assert _snapshot(db_path) == before


def test_post_workers_works_with_the_dev_flag_and_the_profile_has_no_account(anonymous, db_path, monkeypatch):
    monkeypatch.setenv(DEV_ENDPOINTS_ENV, "1")
    response = anonymous.post(WORKERS, json=_new_worker_body())
    assert response.status_code == 201 and response.headers["Cache-Control"] == "no-store"
    created = response.get_json()
    with db.transaction(db_path) as conn:
        assert db.get_worker(conn, created["id"]) == created
        assert db.get_account_for_profile(conn, "worker", created["id"]) is None  # no session can act for it
    assert anonymous.get(f"{WORKERS}/{created['id']}").get_json() == NOT_AUTHENTICATED


# ---------------------------------------------------------------------------
# Demo-seeded worker accounts
# ---------------------------------------------------------------------------

def test_a_demo_seeded_worker_signs_in_and_works_their_own_inbox(app, customer, db_path, worker_accounts):
    with db.transaction(immediate=True) as conn:
        demo_seed.seed_demo_workers(conn)
    credentials = {c["worker_id"]: c for c in demo_seed.seed_demo_accounts()["created"]}
    with db.transaction() as conn:
        demo_worker = next(w for w in demo_seed.list_demo_workers(conn)
                           if w["category_id"] == "electrical" and w["availability"] == "available")
    request = _new_request(customer, zone_id=demo_worker["zone_id"])
    _request_worker(customer, request, demo_worker)

    client = app.test_client()
    credential = credentials[demo_worker["id"]]
    assert client.post(f"{MARKETPLACE}/auth/login", json={"phone": credential["phone"], "password": credential["password"]}).status_code == 200
    inbox = client.get(f"{WORKERS}/{demo_worker['id']}/service-requests").get_json()
    assert [r["id"] for r in inbox["service_requests"]] == [request["id"]]
    assert _act((client, demo_worker), request, "accept").get_json()["status"] == "ACCEPTED"
    assert _act((client, demo_worker), request, "complete").get_json()["status"] == "COMPLETED"
    other = next(w for w in demo_seed.DEMO_WORKER_IDS if w != demo_worker["id"])
    assert client.get(f"{WORKERS}/{other}/service-requests").get_json()["error"] == "worker_not_found"


# ---------------------------------------------------------------------------
# Everything else is unchanged
# ---------------------------------------------------------------------------

def test_auth_me_health_dev_and_research_routes_are_unchanged(anonymous, a, monkeypatch):
    client, worker_a = a
    me = client.get(f"{MARKETPLACE}/auth/me").get_json()
    assert me["account"]["role"] == "worker" and me["profile"]["id"] == worker_a["id"] and "phone" not in me["profile"]
    assert anonymous.get(f"{MARKETPLACE}/health").get_json() == {"status": "ok", "service": "marketplace"}
    assert anonymous.get(f"{MARKETPLACE}/dev/demo-workers").status_code == 404
    monkeypatch.setenv(DEV_ENDPOINTS_ENV, "1")
    assert anonymous.get(f"{MARKETPLACE}/dev/demo-workers").get_json() == {"count": 0, "workers": []}
    assert anonymous.get("/health").status_code == 200
    research = anonymous.get("/api/workers")  # the research app's simulated workers, not marketplace profiles
    assert research.status_code == 200 and "count" in research.get_json()


@pytest.mark.parametrize(("method", "path"), [
    ("GET", WORKERS), ("DELETE", f"{WORKERS}/x"), ("POST", f"{WORKERS}/x"), ("POST", f"{WORKERS}/x/service-requests"),
    ("GET", f"{REQUESTS}/x/accept"), ("DELETE", f"{REQUESTS}/x/decline"), ("PUT", f"{REQUESTS}/x/complete"),
])
def test_unsupported_methods_are_still_405_for_anyone(anonymous, method, path):
    response = anonymous.open(path, method=method)
    assert (response.status_code, response.get_json()["error"]) == (405, "method_not_allowed")


def test_recommendations_still_show_workers_without_phones(a, customer):
    _, worker_a = a
    request = _new_request(customer)
    body = customer[0].post(f"{REQUESTS}/{request['id']}/recommendations").get_json()
    assert [w["worker"]["id"] for w in body["workers"]] == [worker_a["id"]]
    assert set(body["workers"][0]["worker"]) == set(routes.PUBLIC_WORKER_FIELDS) and "phone" not in body["workers"][0]["worker"]
