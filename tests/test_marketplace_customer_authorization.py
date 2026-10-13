"""
Customer authorization (M3): every customer-owned marketplace endpoint needs
a signed-in customer account and acts only for that account's own customer
profile. Another customer's profile, request or idempotency key must read
exactly like one that does not exist -- the same status, error code and
message shape, with no change to the database and no hint of its status,
its body, the workers it could go to, or whether the recommender is up.

Worker identity, inbox and assignment authorization (M4) are tested in
test_marketplace_worker_authorization.py; the last test here checks the
customer-facing side of that boundary.

Against temporary marketplace databases, with a stub ranker installed
through the same hook demo/app.py uses, and cheap password hashing.
"""

import sqlite3
import threading
import time
import uuid

import numpy as np
import pytest
import yaml

from marketplace import auth, db, lifecycle, routes
from marketplace.routes import RECOMMENDER_CONFIG_KEY, install_recommender
from marketplace.validation import TAXONOMY_PATH, ZONES_PATH

MARKETPLACE = "/api/marketplace"
CUSTOMERS = f"{MARKETPLACE}/customers"
WORKERS = f"{MARKETPLACE}/workers"
REQUESTS = f"{MARKETPLACE}/service-requests"
BY_KEY = f"{MARKETPLACE}/service-request-by-key"
PASSWORD = "correct horse battery"

NOT_AUTHENTICATED = {"error": "not_authenticated", "message": "sign in to continue"}
WRONG_ROLE = {"error": "wrong_role", "message": "this needs a customer account"}
CUSTOMER_MISMATCH = {"error": "customer_mismatch", "message": "customer_id must be the signed-in customer's own id"}
INTERNAL_ERROR = {"error": "internal_error", "message": "an unexpected server error occurred"}
KEY_REUSED = {
    "error": "idempotency_key_reused",
    "message": "this Idempotency-Key was already used to create a request with a different body",
}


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
def a(app, customer_accounts):
    """Customer A's client and profile."""
    client = app.test_client()
    return client, customer_accounts.sign_up(client, "Asha")


@pytest.fixture
def b(app, customer_accounts):
    """Customer B's client and profile."""
    client = app.test_client()
    return client, customer_accounts.sign_up(client, "Bilal")


@pytest.fixture
def anonymous(app):
    return app.test_client()


@pytest.fixture
def worker_session(app, customer_accounts):
    """A client signed in as a WORKER account (customer_accounts makes the hashing cheap)."""
    client = app.test_client()
    response = client.post(f"{MARKETPLACE}/auth/signup", json={
        "role": "worker", "phone": "9811111111", "password": PASSWORD, "name": "Ravi", "zone_id": "koramangala",
        "service_radius_km": 8, "category_id": "electrical", "years_experience": 5, "price": 400,
    })
    assert response.status_code == 201, response.get_json()
    return client


@pytest.fixture
def worker(app, worker_accounts):
    """An available worker account, eligible for every request _new_request makes."""
    return worker_accounts.sign_up(app.test_client(), years_experience=7)


@pytest.fixture
def worker_client(app, worker, worker_accounts):
    """A client signed in as `worker`."""
    return worker_accounts.act_as(app.test_client(), worker)


def _new_worker(client, **overrides):
    """An account-less pool worker, written straight to the test database
    (POST /workers is development-only)."""
    with db.transaction() as conn:
        return db.create_worker(conn, **{
            "name": "Ravi", "phone": "9822222222", "zone_id": "koramangala", "service_radius_km": 8,
            "category_id": "electrical", "years_experience": 7, "price": 400,
        } | overrides)


def _body(customer, **overrides):
    return {
        "customer_id": customer["id"], "description": "Bilal's ceiling fan sparks at 12 Hidden Lane",
        "zone_id": "koramangala", "category_id": "electrical", "budget": 500,
    } | overrides


def _new_request(client, customer, key=None, **overrides):
    headers = {} if key is None else {"Idempotency-Key": key}
    response = client.post(REQUESTS, json=_body(customer, **overrides), headers=headers)
    assert response.status_code == 201, response.get_json()
    return response.get_json()


def _in_status(client, request, status, worker, worker_client):
    """Move a request (as its owner, and as `worker`) into `status`."""
    path = f"{REQUESTS}/{request['id']}"
    if status == lifecycle.CANCELLED:
        assert client.post(f"{path}/cancel").status_code == 200
    if status in (lifecycle.REQUESTED, lifecycle.ACCEPTED, lifecycle.COMPLETED):
        assert client.post(f"{path}/request-worker", json={"worker_id": worker["id"]}).status_code == 200
    if status in (lifecycle.ACCEPTED, lifecycle.COMPLETED):
        assert worker_client.post(f"{path}/accept", json={"worker_id": worker["id"], "share_contact": True,
                                                                   "contact_phone": worker["phone"]}).status_code == 200
    if status == lifecycle.COMPLETED:
        assert worker_client.post(f"{path}/complete", json={"worker_id": worker["id"]}).status_code == 200
    current = client.get(path).get_json()
    assert current["status"] == status
    return current


def _snapshot(db_path) -> str:
    """Every row of every table: a refused request must change nothing."""
    with db.transaction(db_path) as conn:
        tables = [row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        return repr([(table, sorted(map(tuple, conn.execute(f"SELECT * FROM {table}")))) for table in tables])


def _send(client, method, path, kwargs):
    return client.open(path, method=method, **kwargs)


def _customer_routes(customer_id, request_id, key, worker_id):
    """All thirteen customer-owned endpoints, as (endpoint, method, path, kwargs)."""
    request = f"{REQUESTS}/{request_id}"
    return [
        ("get_customer", "GET", f"{CUSTOMERS}/{customer_id}", {}),
        ("list_customer_service_requests", "GET", f"{CUSTOMERS}/{customer_id}/service-requests", {}),
        ("create_service_request", "POST", REQUESTS, {
            "json": {"customer_id": customer_id, "description": "Fix the fan", "zone_id": "koramangala"},
            "headers": {"Idempotency-Key": key},
        }),
        ("get_service_request_by_key", "GET", BY_KEY, {"headers": {"Idempotency-Key": key}}),
        ("get_service_request", "GET", request, {}),
        ("update_service_request", "PATCH", request, {"json": {"budget": 1}}),
        ("cancel_service_request", "POST", f"{request}/cancel", {}),
        ("create_recommendations", "POST", f"{request}/recommendations", {}),
        ("get_recommendations", "GET", f"{request}/recommendations", {}),
        ("request_worker", "POST", f"{request}/request-worker", {"json": {"worker_id": worker_id}}),
        ("get_service_request_assignment", "GET", f"{request}/assignment", {}),
        ("create_service_request_rating", "POST", f"{request}/rating", {"json": {"score": 5}}),
        ("get_service_request_rating", "GET", f"{request}/rating", {}),
    ]


def _resource_routes(customer_id, request_id, key, worker_id):
    """The twelve that READ or act on an existing resource (not the create)."""
    return [route for route in _customer_routes(customer_id, request_id, key, worker_id) if route[0] != "create_service_request"]


def _assert_identical_404(foreign, unknown, foreign_id, unknown_id):
    """A foreign resource's answer is the unknown one's, up to the echoed id."""
    assert foreign.status_code == unknown.status_code == 404, (foreign.get_json(), unknown.get_json())
    foreign_body, unknown_body = foreign.get_json(), unknown.get_json()
    assert set(foreign_body) == set(unknown_body) == {"error", "message"}
    assert foreign_body["error"] == unknown_body["error"]
    assert foreign_body["message"].replace(foreign_id, "<id>") == unknown_body["message"].replace(unknown_id, "<id>")
    assert foreign.headers.get("Cache-Control") == unknown.headers.get("Cache-Control") == "no-store"
    assert foreign.headers.get("Content-Type") == unknown.headers.get("Content-Type")


# ---------------------------------------------------------------------------
# Coverage: the list above is exactly the protected set
# ---------------------------------------------------------------------------

def test_the_thirteen_customer_routes_are_exactly_the_protected_endpoints(app):
    covered = {f"marketplace.{name}" for name, *_ in _customer_routes("c", "r", "k", "w")}
    assert len(covered) == 13
    assert covered == routes.CUSTOMER_ENDPOINTS
    assert covered <= set(app.view_functions)


# ---------------------------------------------------------------------------
# Anonymous callers and worker accounts
# ---------------------------------------------------------------------------

def test_anonymous_callers_get_401_on_every_customer_route_and_change_nothing(anonymous, b, worker, db_path):
    b_client, customer_b = b
    key = str(uuid.uuid4())
    request = _new_request(b_client, customer_b, key)
    before = _snapshot(db_path)
    for ids in ((customer_b["id"], request["id"], key), (str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4()))):
        for name, method, path, kwargs in _customer_routes(*ids, worker["id"]):
            response = _send(anonymous, method, path, kwargs)
            assert response.status_code == 401, (name, response.get_json())
            assert response.get_json() == NOT_AUTHENTICATED, name
            assert response.headers["Cache-Control"] == "no-store"
    assert _snapshot(db_path) == before


def test_an_expired_or_unknown_session_is_anonymous(anonymous, b, worker):
    b_client, customer_b = b
    request = _new_request(b_client, customer_b)
    anonymous.set_cookie(routes.SESSION_COOKIE, "A" * 43)  # well-formed, but no such session
    response = anonymous.get(f"{REQUESTS}/{request['id']}")
    assert (response.status_code, response.get_json()) == (401, NOT_AUTHENTICATED)


def test_a_worker_session_gets_403_on_every_customer_route_and_changes_nothing(worker_session, b, worker, db_path):
    b_client, customer_b = b
    key = str(uuid.uuid4())
    request = _new_request(b_client, customer_b, key)
    before = _snapshot(db_path)
    for ids in ((customer_b["id"], request["id"], key), (str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4()))):
        for name, method, path, kwargs in _customer_routes(*ids, worker["id"]):
            response = _send(worker_session, method, path, kwargs)
            assert response.status_code == 403, (name, response.get_json())
            assert response.get_json() == WRONG_ROLE, name
            assert response.headers["Cache-Control"] == "no-store"
    assert _snapshot(db_path) == before


def test_a_worker_session_cannot_reach_its_own_profile_through_customer_routes(worker_session):
    worker_id = worker_session.get(f"{MARKETPLACE}/auth/me").get_json()["profile"]["id"]
    for path in (f"{CUSTOMERS}/{worker_id}", f"{CUSTOMERS}/{worker_id}/service-requests"):
        assert worker_session.get(path).get_json() == WRONG_ROLE


# ---------------------------------------------------------------------------
# Another customer's resources read exactly like missing ones
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("status", [
    lifecycle.OPEN, lifecycle.REQUESTED, lifecycle.ACCEPTED, lifecycle.COMPLETED, lifecycle.CANCELLED,
])
def test_foreign_resources_are_indistinguishable_from_unknown_ones(a, b, worker, worker_client, db_path, status):
    a_client, _ = a
    b_client, customer_b = b
    key = str(uuid.uuid4())
    request = _new_request(b_client, customer_b, key)
    assert b_client.post(f"{REQUESTS}/{request['id']}/recommendations").status_code == 201
    _in_status(b_client, request, status, worker, worker_client)
    other_worker = _new_worker(a_client, phone="9833333333")  # available and eligible: no 409 from the worker either
    before = _snapshot(db_path)

    unknown = (str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4()))
    foreign_routes = _resource_routes(customer_b["id"], request["id"], key, other_worker["id"])
    unknown_routes = _resource_routes(*unknown, other_worker["id"])
    for (name, method, path, kwargs), (_, _, unknown_path, unknown_kwargs) in zip(foreign_routes, unknown_routes):
        foreign_response = _send(a_client, method, path, kwargs)
        unknown_response = _send(a_client, method, unknown_path, unknown_kwargs)
        foreign_id = key if name == "get_service_request_by_key" else (
            customer_b["id"] if "customer" in name else request["id"]
        )
        unknown_id = unknown[2] if name == "get_service_request_by_key" else (unknown[0] if "customer" in name else unknown[1])
        _assert_identical_404(foreign_response, unknown_response, foreign_id, unknown_id)
        text = foreign_response.get_data(as_text=True)
        for secret in (customer_b["name"], customer_b["phone"], request["description"], status):
            assert secret not in text, (name, secret)
    assert _snapshot(db_path) == before


def test_a_cannot_mutate_or_recommend_for_bs_request(a, b, worker, db_path):
    a_client, _ = a
    b_client, customer_b = b
    request = _new_request(b_client, customer_b)
    stored = b_client.post(f"{REQUESTS}/{request['id']}/recommendations").get_json()
    before = _snapshot(db_path)
    path = f"{REQUESTS}/{request['id']}"

    for _ in range(3):  # repeated attempts change nothing either
        for response in (
            a_client.patch(path, json={"description": "hijacked", "budget": 1}),
            a_client.post(f"{path}/cancel"),
            a_client.post(f"{path}/recommendations"),
            a_client.get(f"{path}/recommendations"),
            a_client.post(f"{path}/request-worker", json={"worker_id": worker["id"]}),
        ):
            assert response.status_code == 404 and response.get_json()["error"] == "service_request_not_found"

    assert _snapshot(db_path) == before
    assert b_client.get(path).get_json() == request
    assert b_client.get(f"{path}/recommendations").get_json() == stored  # no new set, nothing re-ranked


def test_a_foreign_request_is_never_recommendation_not_found(a, b):
    """The frontend reads recommendation_not_found as "none stored yet --
    generate one"; a foreign request must not invite that."""
    a_client, _ = a
    b_client, customer_b = b
    request = _new_request(b_client, customer_b)  # B has never generated a set
    assert b_client.get(f"{REQUESTS}/{request['id']}/recommendations").get_json()["error"] == "recommendation_not_found"
    assert a_client.get(f"{REQUESTS}/{request['id']}/recommendations").get_json()["error"] == "service_request_not_found"


def test_ownership_is_checked_before_the_recommender_and_the_worker(app, a, b, worker, db_path):
    a_client, customer_a = a
    b_client, customer_b = b
    foreign = _new_request(b_client, customer_b)
    own = _new_request(a_client, customer_a)
    unavailable = _new_worker(a_client, phone="9844444444", availability="unavailable")
    ineligible = _new_worker(a_client, phone="9855555555", category_id="plumbing")
    missing_worker = str(uuid.uuid4())

    for worker_id, own_error in (
        (unavailable["id"], "worker_not_available"), (ineligible["id"], "worker_not_eligible"),
        (missing_worker, "worker_not_found"),
    ):
        own_response = a_client.post(f"{REQUESTS}/{own['id']}/request-worker", json={"worker_id": worker_id})
        assert own_response.get_json()["error"] == own_error  # the check this test guards really exists
        foreign_response = a_client.post(f"{REQUESTS}/{foreign['id']}/request-worker", json={"worker_id": worker_id})
        assert (foreign_response.status_code, foreign_response.get_json()["error"]) == (404, "service_request_not_found")

    install_recommender(app)  # recommender down: an own request is 503 ...
    assert a_client.post(f"{REQUESTS}/{own['id']}/recommendations").status_code == 503
    assert a_client.post(f"{REQUESTS}/{own['id']}/request-worker", json={"worker_id": worker["id"]}).status_code == 503
    before = _snapshot(db_path)
    for response in (  # ... a foreign one is still just "not found"
        a_client.post(f"{REQUESTS}/{foreign['id']}/recommendations"),
        a_client.post(f"{REQUESTS}/{foreign['id']}/request-worker", json={"worker_id": worker["id"]}),
    ):
        assert (response.status_code, response.get_json()["error"]) == (404, "service_request_not_found")
    assert _snapshot(db_path) == before


def test_foreign_profiles_are_404_without_being_looked_up(a, b, monkeypatch):
    a_client, _ = a
    _, customer_b = b
    looked_up = []
    real = db.get_customer
    monkeypatch.setattr(db, "get_customer", lambda conn, customer_id: looked_up.append(customer_id) or real(conn, customer_id))
    unknown = str(uuid.uuid4())
    for suffix in ("", "/service-requests"):
        _assert_identical_404(
            a_client.get(f"{CUSTOMERS}/{customer_b['id']}{suffix}"), a_client.get(f"{CUSTOMERS}/{unknown}{suffix}"),
            customer_b["id"], unknown,
        )
    assert looked_up == []


def test_a_legacy_account_less_customer_is_reachable_by_no_one(a, anonymous, db_path, monkeypatch):
    monkeypatch.setenv(routes.DEV_ENDPOINTS_ENV, "1")  # POST /customers is development-only
    a_client, _ = a
    legacy = anonymous.post(CUSTOMERS, json={"name": "Old", "phone": "9866666666", "zone_id": "koramangala"})
    assert legacy.status_code == 201  # development-only POST /customers: still unauthenticated
    legacy_id = legacy.get_json()["id"]
    with db.transaction(db_path) as conn:
        request = db.create_service_request(conn, customer_id=legacy_id, description="Old job", zone_id="koramangala")
    for path in (f"{CUSTOMERS}/{legacy_id}", f"{CUSTOMERS}/{legacy_id}/service-requests", f"{REQUESTS}/{request['id']}"):
        assert a_client.get(path).status_code == 404
        assert anonymous.get(path).status_code == 401


# ---------------------------------------------------------------------------
# Forged customer ids on create
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("forged", ["b", "unknown", "customer_000001", "", 42, None, True, ["x"], {"id": "x"}])
@pytest.mark.parametrize("keyed", [False, True])
def test_a_forged_customer_id_is_403_before_any_database_access(a, b, db_path, monkeypatch, forged, keyed):
    a_client, _ = a
    _, customer_b = b
    value = {"b": customer_b["id"], "unknown": str(uuid.uuid4())}.get(forged, forged) if isinstance(forged, str) else forged
    before = _snapshot(db_path)

    opened = []
    real_init = db.init_db
    monkeypatch.setattr(db, "init_db", lambda *args, **kwargs: opened.append(1) or real_init(*args, **kwargs))
    for name in ("get_customer", "get_idempotency_record", "create_service_request", "create_keyed_service_request"):
        monkeypatch.setattr(db, name, lambda *args, _name=name, **kwargs: pytest.fail(f"{_name} was called"))

    headers = {"Idempotency-Key": str(uuid.uuid4())} if keyed else {}
    response = a_client.post(REQUESTS, json=_body(customer_b, customer_id=value), headers=headers)
    assert (response.status_code, response.get_json()) == (403, CUSTOMER_MISMATCH)
    assert response.headers["Cache-Control"] == "no-store"
    assert opened == [1]  # only the session lookup (routes.current_identity) opened the database
    monkeypatch.undo()
    assert _snapshot(db_path) == before


def test_a_forged_id_answer_does_not_depend_on_whether_that_customer_exists(a, b):
    a_client, customer_a = a
    _, customer_b = b
    existing = a_client.post(REQUESTS, json=_body(customer_a, customer_id=customer_b["id"]))
    missing = a_client.post(REQUESTS, json=_body(customer_a, customer_id=str(uuid.uuid4())))
    assert existing.get_json() == missing.get_json() == CUSTOMER_MISMATCH
    # Identical but for the per-request ID every response carries.
    assert _without_request_id(existing.headers) == _without_request_id(missing.headers)


def _without_request_id(headers) -> list:
    return [(name, value) for name, value in headers.items() if name != "X-Request-ID"]


def test_a_missing_customer_id_is_still_a_missing_field(a):
    a_client, customer_a = a
    body = _body(customer_a)
    del body["customer_id"]
    response = a_client.post(REQUESTS, json=body)
    assert (response.status_code, response.get_json()["error"]) == (400, "missing_fields")


# ---------------------------------------------------------------------------
# Idempotency keys
# ---------------------------------------------------------------------------

def _counts(db_path):
    with db.transaction(db_path) as conn:
        return (
            conn.execute("SELECT COUNT(*) FROM service_request").fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM service_request_idempotency").fetchone()[0],
        )


def test_a_cannot_look_up_bs_idempotency_key(a, b):
    a_client, _ = a
    b_client, customer_b = b
    key = str(uuid.uuid4())
    created = _new_request(b_client, customer_b, key)
    unknown = str(uuid.uuid4())
    foreign = a_client.get(BY_KEY, headers={"Idempotency-Key": key})
    missing = a_client.get(BY_KEY, headers={"Idempotency-Key": unknown})
    assert foreign.get_json() == missing.get_json() == {
        "error": "idempotency_key_not_found", "message": "no request has been created under this Idempotency-Key",
    }
    assert foreign.status_code == missing.status_code == 404
    assert foreign.headers["Cache-Control"] == "no-store"
    assert b_client.get(BY_KEY, headers={"Idempotency-Key": key}).get_json() == created  # its owner still can


def test_a_cannot_replay_bs_idempotency_key(a, b, db_path):
    a_client, customer_a = a
    b_client, customer_b = b
    key = str(uuid.uuid4())
    created = _new_request(b_client, customer_b, key)
    before = _snapshot(db_path)

    # A's own body under B's key -- and the same body under a key A owns,
    # for the "different body" answer it must be indistinguishable from.
    own_key = str(uuid.uuid4())
    _new_request(a_client, customer_a, own_key)
    own_before = _snapshot(db_path)
    own_conflict = a_client.post(REQUESTS, json=_body(customer_a, description="changed"), headers={"Idempotency-Key": own_key})
    for _ in range(3):
        response = a_client.post(REQUESTS, json=_body(customer_a), headers={"Idempotency-Key": key})
        assert (response.status_code, response.get_json()) == (409, KEY_REUSED)
        assert response.get_json() == own_conflict.get_json()
        assert "Location" not in response.headers and routes.REPLAYED_HEADER not in response.headers
        text = response.get_data(as_text=True)
        for secret in (created["id"], customer_b["id"], created["description"]):
            assert secret not in text
    assert _snapshot(db_path) == own_before
    assert before != own_before  # (A's own request was created in between)

    # B's exact body is refused before the key is even looked at.
    assert a_client.post(REQUESTS, json=_body(customer_b), headers={"Idempotency-Key": key}).get_json() == CUSTOMER_MISMATCH
    replay = b_client.post(REQUESTS, json=_body(customer_b), headers={"Idempotency-Key": key})
    assert replay.status_code == 200 and replay.get_json() == created  # B's own replay still works


def test_ownership_is_checked_before_the_fingerprint(a, b, db_path):
    """Even a foreign key whose stored fingerprint matches A's body exactly
    must not replay: ownership comes first."""
    a_client, customer_a = a
    b_client, customer_b = b
    key = str(uuid.uuid4())
    created = _new_request(b_client, customer_b, key)
    with db.transaction(db_path) as conn:
        conn.execute(
            "UPDATE service_request_idempotency SET payload_sha256 = ? WHERE idempotency_key = ?",
            (db.service_request_fingerprint(_body(customer_a)), key),
        )
    response = a_client.post(REQUESTS, json=_body(customer_a), headers={"Idempotency-Key": key})
    assert (response.status_code, response.get_json()) == (409, KEY_REUSED)
    assert created["id"] not in response.get_data(as_text=True)
    assert _counts(db_path) == (1, 1)


def test_a_legacy_account_less_customers_key_cannot_be_replayed(a, anonymous, db_path, monkeypatch):
    monkeypatch.setenv(routes.DEV_ENDPOINTS_ENV, "1")  # POST /customers is development-only
    a_client, customer_a = a
    legacy_id = anonymous.post(CUSTOMERS, json={"name": "Old", "phone": "9877777777", "zone_id": "koramangala"}).get_json()["id"]
    key = str(uuid.uuid4())
    with db.transaction(db_path, immediate=True) as conn:  # how a keyed POST made it before M3
        legacy = db.create_keyed_service_request(
            conn, idempotency_key=key, payload_sha256=db.service_request_fingerprint(_body(customer_a)),
            **_body({"id": legacy_id}),
        )
    before = _snapshot(db_path)
    response = a_client.post(REQUESTS, json=_body(customer_a), headers={"Idempotency-Key": key})
    assert (response.status_code, response.get_json()) == (409, KEY_REUSED)
    assert legacy["id"] not in response.get_data(as_text=True)
    assert a_client.get(BY_KEY, headers={"Idempotency-Key": key}).status_code == 404
    assert anonymous.get(BY_KEY, headers={"Idempotency-Key": key}).status_code == 401
    assert _snapshot(db_path) == before


def test_two_customers_racing_on_one_key_cannot_both_get_it(app, a, b, db_path, monkeypatch, customer_accounts):
    _, customer_a = a
    _, customer_b = b
    key = str(uuid.uuid4())
    original_create = db.create_service_request
    creations = []

    def slow_create(conn, **fields):
        creations.append(fields["customer_id"])
        time.sleep(0.3)  # hold the write lock while the other POST arrives
        return original_create(conn, **fields)

    monkeypatch.setattr(db, "create_service_request", slow_create)
    barrier = threading.Barrier(2)
    responses = {}

    def submit(customer):
        client = customer_accounts.act_as(app.test_client(), customer)
        barrier.wait()
        responses[customer["id"]] = client.post(REQUESTS, json=_body(customer), headers={"Idempotency-Key": key})

    threads = [threading.Thread(target=submit, args=(customer,)) for customer in (customer_a, customer_b)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert sorted(response.status_code for response in responses.values()) == [201, 409]
    [winner] = [cid for cid, response in responses.items() if response.status_code == 201]
    [loser] = [cid for cid, response in responses.items() if response.status_code == 409]
    created = responses[winner].get_json()
    assert created["customer_id"] == winner and creations == [winner]
    assert responses[loser].get_json() == KEY_REUSED
    assert created["id"] not in responses[loser].get_data(as_text=True)
    assert _counts(db_path) == (1, 1)

    # Retrying changes nothing: the loser still cannot replay or look it up.
    loser_client = customer_accounts.act_as(app.test_client(), customer_a if loser == customer_a["id"] else customer_b)
    loser_customer = customer_a if loser == customer_a["id"] else customer_b
    assert loser_client.post(REQUESTS, json=_body(loser_customer), headers={"Idempotency-Key": key}).status_code == 409
    assert loser_client.get(BY_KEY, headers={"Idempotency-Key": key}).status_code == 404
    assert _counts(db_path) == (1, 1)


def test_an_ambiguous_outcome_resolves_only_for_the_owner(a, b, db_path, monkeypatch):
    """A's create commits but its response is lost; A recovers it by
    lookup and replay, while B -- even holding A's key -- gets nothing."""
    a_client, customer_a = a
    b_client, _ = b
    key = str(uuid.uuid4())
    with monkeypatch.context() as patch:
        patch.setattr(routes, "_created", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("lost")))
        assert a_client.post(REQUESTS, json=_body(customer_a), headers={"Idempotency-Key": key}).status_code == 500
    assert _counts(db_path) == (1, 1)
    assert b_client.get(BY_KEY, headers={"Idempotency-Key": key}).status_code == 404
    found = a_client.get(BY_KEY, headers={"Idempotency-Key": key})
    assert found.status_code == 200 and found.get_json()["customer_id"] == customer_a["id"]
    replay = a_client.post(REQUESTS, json=_body(customer_a), headers={"Idempotency-Key": key})
    assert replay.status_code == 200 and replay.get_json() == found.get_json()
    assert _counts(db_path) == (1, 1)


# ---------------------------------------------------------------------------
# Database failures never become authorization decisions
# ---------------------------------------------------------------------------

def test_a_failing_session_lookup_is_500_never_401(a, worker, monkeypatch):
    a_client, customer_a = a
    request = _new_request(a_client, customer_a)

    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(auth, "resolve_session", broken)
    for name, method, path, kwargs in _customer_routes(customer_a["id"], request["id"], str(uuid.uuid4()), worker["id"]):
        response = _send(a_client, method, path, kwargs)
        assert (response.status_code, response.get_json()) == (500, INTERNAL_ERROR), name


@pytest.mark.parametrize("failing", ["get_service_request_for_customer", "get_service_request_by_idempotency_key_for_customer"])
def test_a_failing_ownership_query_is_500_never_404(a, worker, monkeypatch, db_path, failing):
    a_client, customer_a = a
    key = str(uuid.uuid4())
    request = _new_request(a_client, customer_a, key)
    before = _snapshot(db_path)

    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(db, failing, broken)
    checked = 0
    for name, method, path, kwargs in _customer_routes(customer_a["id"], request["id"], key, worker["id"]):
        if name in ("get_customer", "list_customer_service_requests"):
            continue
        if name == "create_service_request":
            kwargs = {"json": _body(customer_a), "headers": {"Idempotency-Key": key}}  # a replay: checks the owner
        uses_failing = (name == "get_service_request_by_key") == (failing == "get_service_request_by_idempotency_key_for_customer")
        if not uses_failing:
            continue
        response = _send(a_client, method, path, kwargs)
        assert (response.status_code, response.get_json()) == (500, INTERNAL_ERROR), name
        checked += 1
    assert checked == (1 if failing.endswith("key_for_customer") else 10)
    monkeypatch.undo()
    assert _snapshot(db_path) == before


# ---------------------------------------------------------------------------
# Legitimate same-customer flows
# ---------------------------------------------------------------------------

def test_the_whole_customer_flow_works_for_the_owner(a, worker, db_path):
    a_client, customer_a = a
    key = str(uuid.uuid4())
    created = a_client.post(REQUESTS, json=_body(customer_a), headers={"Idempotency-Key": key})
    assert created.status_code == 201 and created.headers["Cache-Control"] == "no-store"
    request = created.get_json()
    assert request["customer_id"] == customer_a["id"]
    path = f"{REQUESTS}/{request['id']}"

    replay = a_client.post(REQUESTS, json=_body(customer_a), headers={"Idempotency-Key": key})
    assert replay.status_code == 200 and replay.get_json() == request
    assert a_client.get(BY_KEY, headers={"Idempotency-Key": key}).get_json() == request
    assert a_client.get(path).get_json() == request
    assert a_client.get(f"{CUSTOMERS}/{customer_a['id']}").get_json() == customer_a
    listed = a_client.get(f"{CUSTOMERS}/{customer_a['id']}/service-requests").get_json()
    assert listed == {"customer_id": customer_a["id"], "count": 1, "service_requests": [request]}

    patched = a_client.patch(path, json={"budget": 900})
    assert patched.status_code == 200 and patched.get_json()["budget"] == 900
    generated = a_client.post(f"{path}/recommendations")
    assert generated.status_code == 201 and [w["worker"]["id"] for w in generated.get_json()["workers"]] == [worker["id"]]
    assert "phone" not in generated.get_json()["workers"][0]["worker"]
    stored = a_client.get(f"{path}/recommendations")
    assert stored.status_code == 200 and stored.get_json() == generated.get_json()
    hired = a_client.post(f"{path}/request-worker", json={"worker_id": worker["id"]})
    assert hired.status_code == 200 and hired.get_json()["status"] == "REQUESTED"

    other = _new_request(a_client, customer_a, description="second job")
    cancelled = a_client.post(f"{REQUESTS}/{other['id']}/cancel")
    assert cancelled.status_code == 200 and cancelled.get_json()["status"] == "CANCELLED"

    for response in (replay, patched, generated, stored, hired, cancelled, a_client.get(path)):
        assert response.headers["Cache-Control"] == "no-store"


def test_unkeyed_creation_still_works_and_is_owned_by_the_session(a, anonymous, db_path):
    a_client, customer_a = a
    first = a_client.post(REQUESTS, json=_body(customer_a))
    second = a_client.post(REQUESTS, json=_body(customer_a))
    assert first.status_code == second.status_code == 201
    assert first.get_json()["id"] != second.get_json()["id"]
    assert {first.get_json()["customer_id"], second.get_json()["customer_id"]} == {customer_a["id"]}
    assert _counts(db_path) == (2, 0)
    assert anonymous.post(REQUESTS, json=_body(customer_a)).get_json() == NOT_AUTHENTICATED
    assert _counts(db_path) == (2, 0)


def test_a_customer_signed_in_again_keeps_their_requests_and_keys(app, a, customer_accounts):
    a_client, customer_a = a
    key = str(uuid.uuid4())
    created = _new_request(a_client, customer_a, key)
    fresh = customer_accounts.act_as(app.test_client(), customer_a)  # the same session, another browser tab
    assert fresh.get(f"{REQUESTS}/{created['id']}").get_json() == created
    assert fresh.post(REQUESTS, json=_body(customer_a), headers={"Idempotency-Key": key}).status_code == 200


# ---------------------------------------------------------------------------
# Everything else is unchanged
# ---------------------------------------------------------------------------

def test_public_auth_health_dev_and_research_routes_are_unchanged(anonymous, monkeypatch):
    assert anonymous.get(f"{MARKETPLACE}/health").get_json() == {"status": "ok", "service": "marketplace"}
    assert anonymous.get("/health").status_code == 200  # the research app's own health
    assert anonymous.get(f"{MARKETPLACE}/auth/me").get_json() == NOT_AUTHENTICATED
    monkeypatch.delenv(routes.DEV_ENDPOINTS_ENV, raising=False)
    assert anonymous.get(f"{MARKETPLACE}/dev/demo-workers").status_code == 404
    monkeypatch.setenv(routes.DEV_ENDPOINTS_ENV, "1")
    assert anonymous.get(f"{MARKETPLACE}/dev/demo-workers").status_code == 200


@pytest.mark.parametrize(("method", "path"), [
    ("DELETE", f"{CUSTOMERS}/x"), ("POST", f"{CUSTOMERS}/x/service-requests"), ("GET", REQUESTS),
    ("POST", BY_KEY), ("DELETE", f"{REQUESTS}/x"), ("GET", f"{REQUESTS}/x/cancel"),
    ("DELETE", f"{REQUESTS}/x/recommendations"), ("GET", f"{REQUESTS}/x/request-worker"),
])
def test_unsupported_methods_are_still_405_for_anyone(anonymous, method, path):
    response = anonymous.open(path, method=method)
    assert (response.status_code, response.get_json()["error"]) == (405, "method_not_allowed")


def test_a_worker_id_from_a_recommendation_no_longer_opens_the_worker_routes(anonymous, a, worker, worker_client):
    """Inverted at M4: a worker id -- public in every recommendation -- is no
    longer enough to read that worker's profile or inbox, or to act as the
    assigned worker. Only the worker's own session is."""
    a_client, customer_a = a
    request = _new_request(a_client, customer_a)
    requested = a_client.post(f"{REQUESTS}/{request['id']}/request-worker", json={"worker_id": worker["id"]})
    assert requested.status_code == 200
    for client, expected in ((anonymous, NOT_AUTHENTICATED), (a_client, WRONG_ROLE | {"message": "this needs a worker account"})):
        assert client.get(f"{WORKERS}/{worker['id']}").get_json() == expected
        assert client.get(f"{WORKERS}/{worker['id']}/service-requests").get_json() == expected
        assert client.post(f"{REQUESTS}/{request['id']}/decline", json={"worker_id": worker["id"]}).get_json() == expected
    assert a_client.get(f"{REQUESTS}/{request['id']}").get_json() == requested.get_json()  # still REQUESTED
    inbox = worker_client.get(f"{WORKERS}/{worker['id']}/service-requests").get_json()
    assert [r["id"] for r in inbox["service_requests"]] == [request["id"]]
