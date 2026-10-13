"""
Request / hire workflow: request-worker, the worker inbox, accept, decline,
complete -- plus cancellation, lifecycle timestamps and the phone-number
privacy boundary. Against a temporary marketplace database, with a stub
ranker installed through the same hook demo/app.py uses.

The customer acts through `client`; each worker that acts (worker_a,
worker_b) is a real account, and _action sends accept/decline/complete
from a client signed in as that worker. Workers that only have to exist
(the recommendation pool) are account-less profiles. Cross-worker
authorization: test_marketplace_worker_authorization.py.
"""

import json
import sqlite3
import uuid
from datetime import datetime, timedelta

import numpy as np
import pytest
import yaml

from marketplace import db, lifecycle
from marketplace.routes import RECOMMENDER_CONFIG_KEY, install_recommender
from marketplace.validation import TAXONOMY_PATH, ZONES_PATH

CUSTOMERS = "/api/marketplace/customers"
WORKERS = "/api/marketplace/workers"
REQUESTS = "/api/marketplace/service-requests"
TIMESTAMPS = ("requested_at", "accepted_at", "completed_at", "cancelled_at")
WORKER_ACTIONS = ("accept", "decline", "complete")

# This test's account fixtures, for the module-level helpers below.
_ACCOUNTS: dict = {}


class StubRanker:
    def __init__(self):
        self.calls = 0

    def score(self, frame):
        self.calls += 1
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
    yield flask_app
    if saved is None:
        flask_app.config.pop(RECOMMENDER_CONFIG_KEY, None)
    else:
        flask_app.config[RECOMMENDER_CONFIG_KEY] = saved


@pytest.fixture
def ranker(app):
    stub = StubRanker()
    install_recommender(
        app, ranker=stub, fitted_price_state={"category_medians": {}, "global_median": 500.0}, detour_factor=1.3,
        taxonomy=yaml.safe_load(TAXONOMY_PATH.read_text()), zones=yaml.safe_load(ZONES_PATH.read_text()),
        model_version="stub-ranker/test",
    )
    return stub


@pytest.fixture
def client(app, db_path, ranker):
    return app.test_client()


@pytest.fixture(autouse=True)
def _accounts(customer_accounts, worker_accounts):
    _ACCOUNTS.update(customers=customer_accounts, workers=worker_accounts)
    yield
    _ACCOUNTS.clear()


def _worker_client(client, worker_id):
    """A fresh client of the same app, signed in as that worker's account."""
    return _ACCOUNTS["workers"].act_as(client.application.test_client(), {"id": worker_id})


def _post(client, path, body=None):
    response = client.post(path, json=body)
    assert response.status_code in (200, 201), response.get_json()
    return response.get_json()


def _worker(client, **overrides):
    """A pool worker: an account-less profile written straight to the test
    database (POST /workers is development-only). It is recommended like any
    other worker, but requesting it is refused (worker_not_requestable): no
    one could ever answer."""
    body = {
        "name": "Ravi", "phone": "9811111111", "zone_id": "koramangala", "service_radius_km": 8,
        "category_id": "electrical", "years_experience": 5, "price": 400,
    } | overrides
    with db.transaction() as conn:
        return db.create_worker(conn, **body)


def _worker_account(client, **profile):
    """A worker with an account (signed up on a client of its own)."""
    return _ACCOUNTS["workers"].sign_up(client.application.test_client(), **profile)


@pytest.fixture
def customer(client, customer_accounts):
    """A signed-in customer: `client` acts as it."""
    return customer_accounts.sign_up(client)


def _new_request(client, customer, **overrides):
    return _post(client, REQUESTS, {
        "customer_id": customer["id"], "description": "Ceiling fan sparks", "zone_id": "koramangala",
        "category_id": "electrical", "budget": 500,
    } | overrides)


@pytest.fixture
def open_request(client, customer):
    return _new_request(client, customer)


@pytest.fixture
def worker_a(client):
    return _worker_account(client, name="Worker A", years_experience=12)


@pytest.fixture
def worker_b(client):
    return _worker_account(client, name="Worker B", years_experience=3)


def _action(client, request_id, action, worker_id=None, body=..., as_worker=None):
    """request-worker from the customer's `client`; accept/decline/complete
    from a client signed in as `as_worker` (default: the body's worker)."""
    if action in WORKER_ACTIONS:
        client = _worker_client(client, as_worker or worker_id)
    if body is ...:
        body = {"worker_id": worker_id}
        if action == "accept":  # M8: consent to share the signed-in worker's own profile phone
            phone = client.get(f"/api/marketplace/workers/{as_worker or worker_id}").get_json().get("phone")
            body |= {"share_contact": True, "contact_phone": phone}
    return client.post(f"{REQUESTS}/{request_id}/{action}", json=body)


def _get(client, request_id):
    return client.get(f"{REQUESTS}/{request_id}").get_json()


def _assert_error(response, status, error):
    assert response.status_code == status, response.get_json()
    body = response.get_json()
    assert body["error"] == error and body["message"]
    return body


def _requested(client, request_id, worker):
    response = _action(client, request_id, "request-worker", worker["id"])
    assert response.status_code == 200, response.get_json()
    return response.get_json()


def _accepted(client, request_id, worker):
    _requested(client, request_id, worker)
    response = _action(client, request_id, "accept", worker["id"])
    assert response.status_code == 200, response.get_json()
    return response.get_json()


@pytest.fixture
def lifecycle_calls(monkeypatch):
    calls = []
    real = lifecycle.transition_request

    def spy(current, next_status):
        calls.append((current, next_status))
        return real(current, next_status)

    monkeypatch.setattr(lifecycle, "transition_request", spy)
    return calls


def _fail_after_write(monkeypatch):
    """Make the read that follows a status UPDATE fail, so the UPDATE has
    already run inside the transaction when the error is raised."""
    real = db.get_service_request
    calls = {"n": 0}

    def flaky(conn, request_id):
        calls["n"] += 1
        if calls["n"] == 3:  # 1: precondition load, 2: transition's load, 3: re-read after UPDATE
            raise sqlite3.OperationalError("disk I/O error on service_request")
        return real(conn, request_id)

    monkeypatch.setattr(db, "get_service_request", flaky)


def _assert_utc(timestamp: str):
    parsed = datetime.fromisoformat(timestamp)
    assert parsed.utcoffset() == timedelta(0)


def _assert_state(request, status, worker_id=None):
    assert request["status"] == status
    expected_present = {
        "OPEN": set(), "REQUESTED": {"requested_at"}, "ACCEPTED": {"requested_at", "accepted_at"},
        "COMPLETED": {"requested_at", "accepted_at", "completed_at"}, "CANCELLED": {"cancelled_at"},
    }[status]
    for field in TIMESTAMPS:
        if field in expected_present:
            assert request[field] is not None, field
            _assert_utc(request[field])
        else:
            assert request[field] is None, field
    if status in ("REQUESTED", "ACCEPTED", "COMPLETED"):
        assert request["requested_worker_id"] == worker_id
    elif status == "OPEN":
        assert request["requested_worker_id"] is None


# ---------------------------------------------------------------------------
# REQUEST WORKER
# ---------------------------------------------------------------------------

def test_open_request_can_request_an_eligible_worker(client, open_request, worker_a, lifecycle_calls, ranker):
    response = _action(client, open_request["id"], "request-worker", worker_a["id"])
    assert response.status_code == 200
    updated = response.get_json()
    _assert_state(updated, "REQUESTED", worker_a["id"])
    assert {k: updated[k] for k in ("description", "category_id", "budget", "zone_id", "customer_id")} == {
        k: open_request[k] for k in ("description", "category_id", "budget", "zone_id", "customer_id")
    }
    assert updated == _get(client, open_request["id"])
    assert lifecycle_calls == [("OPEN", "REQUESTED")]
    assert ranker.calls == 0, "authorizing a worker must not run the ranker"


def test_customer_may_choose_an_eligible_worker_who_was_not_recommended(client, open_request, worker_a, worker_b):
    recs = _post(client, f"{REQUESTS}/{open_request['id']}/recommendations")
    assert recs["workers"][0]["worker"]["id"] == worker_a["id"]
    _assert_state(_requested(client, open_request["id"], worker_b), "REQUESTED", worker_b["id"])


def test_worker_never_in_any_recommendation_set_can_be_requested(client, open_request):
    _post(client, f"{REQUESTS}/{open_request['id']}/recommendations")
    newcomer = _worker_account(client, name="Newcomer")  # joined after the only set was generated
    _assert_state(_requested(client, open_request["id"], newcomer), "REQUESTED", newcomer["id"])


def test_worker_who_joined_after_the_request_was_made_is_eligible(client, open_request):
    joined_later = _worker_account(client, name="Joined later")
    assert joined_later["created_at"] > open_request["created_at"]
    _requested(client, open_request["id"], joined_later)


def test_bridge_skilled_worker_can_be_requested(client, open_request):
    bridge = _worker_account(client, category_id="appliance_repair", skills=["bridge_basic_electrical_fault_finding"])
    _assert_state(_requested(client, open_request["id"], bridge), "REQUESTED", bridge["id"])


def test_unavailable_worker_rejected(client, open_request):
    away = _worker(client, availability="unavailable")
    _assert_error(_action(client, open_request["id"], "request-worker", away["id"]), 409, "worker_not_available")
    _assert_state(_get(client, open_request["id"]), "OPEN")


@pytest.mark.parametrize("overrides", [
    {"category_id": "plumbing"},
    {"category_id": "appliance_repair", "skills": ["bridge_basic_plumbing_fixture_work"]},
    {"zone_id": "yelahanka", "service_radius_km": 5},
    {"zone_id": "whitefield", "service_radius_km": 3},
], ids=["wrong-category", "bridge-to-other-category", "far-zone", "radius-too-small"])
def test_ineligible_worker_rejected(client, open_request, overrides):
    worker = _worker(client, **overrides)
    _assert_error(_action(client, open_request["id"], "request-worker", worker["id"]), 409, "worker_not_eligible")
    _assert_state(_get(client, open_request["id"]), "OPEN")


def test_worker_who_became_ineligible_is_rejected(client, open_request, worker_a):
    assert _worker_client(client, worker_a["id"]).patch(
        f"{WORKERS}/{worker_a['id']}", json={"category_id": "painting"},
    ).status_code == 200
    _assert_error(_action(client, open_request["id"], "request-worker", worker_a["id"]), 409, "worker_not_eligible")


def test_request_without_category_admits_any_nearby_worker(client, customer):
    request = _new_request(client, customer, category_id=None)
    plumber = _worker_account(client, category_id="plumbing")
    _requested(client, request["id"], plumber)


@pytest.mark.parametrize("worker_id", [str(uuid.uuid4()), "worker_000017", "worker_1"])
def test_unknown_or_simulated_worker_id(client, open_request, worker_id):
    _assert_error(_action(client, open_request["id"], "request-worker", worker_id), 404, "worker_not_found")
    _assert_state(_get(client, open_request["id"]), "OPEN")


def test_unknown_request(client, customer, worker_a):
    _assert_error(_action(client, str(uuid.uuid4()), "request-worker", worker_a["id"]), 404, "service_request_not_found")


def test_repeated_request_is_rejected(client, open_request, worker_a, worker_b):
    first = _requested(client, open_request["id"], worker_a)
    _assert_error(_action(client, open_request["id"], "request-worker", worker_b["id"]), 409, "request_not_open")
    _assert_error(_action(client, open_request["id"], "request-worker", worker_a["id"]), 409, "request_not_open")
    assert _get(client, open_request["id"]) == first


@pytest.mark.parametrize("final_status", ["ACCEPTED", "COMPLETED", "CANCELLED"])
def test_non_open_request_rejected(client, open_request, worker_a, worker_b, final_status):
    if final_status == "CANCELLED":
        _post(client, f"{REQUESTS}/{open_request['id']}/cancel")
    else:
        _accepted(client, open_request["id"], worker_a)
        if final_status == "COMPLETED":
            _action(client, open_request["id"], "complete", worker_a["id"])
    _assert_error(_action(client, open_request["id"], "request-worker", worker_b["id"]), 409, "request_not_open")


def test_request_worker_atomicity(client, open_request, worker_a, monkeypatch):
    with monkeypatch.context() as patch:
        _fail_after_write(patch)
        _assert_error(_action(client, open_request["id"], "request-worker", worker_a["id"]), 500, "internal_error")
    assert _get(client, open_request["id"]) == open_request


def test_request_worker_does_not_touch_recommendation_sets(client, open_request, worker_a, worker_b, db_path):
    _post(client, f"{REQUESTS}/{open_request['id']}/recommendations")
    with db.transaction(db_path) as conn:
        before = [dict(r) for r in conn.execute("SELECT * FROM recommendation_set")], \
                 [dict(r) for r in conn.execute("SELECT * FROM recommendation ORDER BY set_id, rank")]
    _requested(client, open_request["id"], worker_b)
    with db.transaction(db_path) as conn:
        after = [dict(r) for r in conn.execute("SELECT * FROM recommendation_set")], \
                [dict(r) for r in conn.execute("SELECT * FROM recommendation ORDER BY set_id, rank")]
    assert after == before
    recs = client.get(f"{REQUESTS}/{open_request['id']}/recommendations").get_json()
    assert [w["worker"]["id"] for w in recs["workers"]] == [worker_a["id"], worker_b["id"]]


def test_request_worker_needs_the_recommender_for_eligibility(client, app, open_request, worker_a):
    install_recommender(app)
    _assert_error(_action(client, open_request["id"], "request-worker", worker_a["id"]), 503, "recommender_unavailable")
    _assert_state(_get(client, open_request["id"]), "OPEN")
    # Not-found and wrong-state are still reported first.
    _assert_error(_action(client, str(uuid.uuid4()), "request-worker", worker_a["id"]), 404, "service_request_not_found")


def test_patch_still_cannot_set_the_requested_worker(client, open_request, worker_a):
    for field, value in (("status", "REQUESTED"), ("requested_worker_id", worker_a["id"]), ("requested_at", "2026-01-01T00:00:00+00:00")):
        _assert_error(client.patch(f"{REQUESTS}/{open_request['id']}", json={field: value}), 400, "read_only_field")
    requested = _requested(client, open_request["id"], worker_a)
    _assert_error(client.patch(f"{REQUESTS}/{open_request['id']}", json={"requested_worker_id": None}), 400, "read_only_field")
    _assert_error(client.patch(f"{REQUESTS}/{open_request['id']}", json={"budget": 1}), 409, "request_not_open")
    assert _get(client, open_request["id"]) == requested


# ---------------------------------------------------------------------------
# WORKER INBOX
# ---------------------------------------------------------------------------

def _inbox(client, worker):
    """`worker`'s own inbox, read as that worker."""
    response = _worker_client(client, worker["id"]).get(f"{WORKERS}/{worker['id']}/service-requests")
    assert response.status_code == 200
    return response.get_json()


def test_inbox_shows_requests_addressed_to_the_worker(client, customer, worker_a, worker_b):
    first = _new_request(client, customer, description="first")
    second = _new_request(client, customer, description="second")
    for_b = _new_request(client, customer, description="for B")
    _accepted(client, first["id"], worker_a)
    _requested(client, second["id"], worker_a)
    _requested(client, for_b["id"], worker_b)

    inbox = _inbox(client, worker_a)
    assert inbox["worker_id"] == worker_a["id"]
    assert inbox["count"] == 2
    assert [r["id"] for r in inbox["service_requests"]] == [second["id"], first["id"]]
    assert [r["status"] for r in inbox["service_requests"]] == ["REQUESTED", "ACCEPTED"]
    assert [r["id"] for r in _inbox(client, worker_b)["service_requests"]] == [for_b["id"]]


def test_unrelated_worker_sees_nothing(client, open_request, worker_a, worker_b):
    _requested(client, open_request["id"], worker_a)
    assert _inbox(client, worker_b) == {"worker_id": worker_b["id"], "count": 0, "service_requests": []}


def test_inbox_excludes_completed_declined_and_open_requests(client, customer, worker_a):
    completed = _new_request(client, customer, description="done")
    declined = _new_request(client, customer, description="declined")
    _new_request(client, customer, description="open")
    _accepted(client, completed["id"], worker_a)
    _action(client, completed["id"], "complete", worker_a["id"])
    _requested(client, declined["id"], worker_a)
    _action(client, declined["id"], "decline", worker_a["id"])
    assert _inbox(client, worker_a)["service_requests"] == []


def test_inbox_unknown_worker(client, worker_a):
    worker_client = _worker_client(client, worker_a["id"])
    _assert_error(worker_client.get(f"{WORKERS}/{uuid.uuid4()}/service-requests"), 404, "worker_not_found")


# ---------------------------------------------------------------------------
# ACCEPT
# ---------------------------------------------------------------------------

def test_assigned_worker_can_accept(client, open_request, worker_a, lifecycle_calls):
    requested = _requested(client, open_request["id"], worker_a)
    response = _action(client, open_request["id"], "accept", worker_a["id"])
    assert response.status_code == 200
    accepted = response.get_json()
    _assert_state(accepted, "ACCEPTED", worker_a["id"])
    assert accepted["requested_at"] == requested["requested_at"]
    assert lifecycle_calls == [("OPEN", "REQUESTED"), ("REQUESTED", "ACCEPTED")]


def test_wrong_worker_cannot_accept(client, open_request, worker_a, worker_b):
    """Another worker's request is not found -- never worker_not_assigned."""
    requested = _requested(client, open_request["id"], worker_a)
    _assert_error(_action(client, open_request["id"], "accept", worker_b["id"]), 404, "service_request_not_found")
    assert _get(client, open_request["id"]) == requested


@pytest.mark.parametrize("worker_id", [str(uuid.uuid4()), "worker_000017"])
def test_unknown_worker_cannot_accept(client, open_request, worker_a, worker_id):
    """The body names someone other than the signed-in worker."""
    requested = _requested(client, open_request["id"], worker_a)
    _assert_error(_action(client, open_request["id"], "accept", worker_id, as_worker=worker_a["id"]), 403, "worker_mismatch")
    assert _get(client, open_request["id"]) == requested


@pytest.mark.parametrize(("state", "status", "error"), [
    ("OPEN", 404, "service_request_not_found"),  # not assigned to anyone: assignment is checked first
    ("CANCELLED", 404, "service_request_not_found"),
    ("ACCEPTED", 409, "invalid_request_state"),  # still assigned to worker_a
    ("COMPLETED", 409, "invalid_request_state"),
])
def test_accept_in_wrong_state_rejected(client, open_request, worker_a, state, status, error):
    if state == "CANCELLED":
        _post(client, f"{REQUESTS}/{open_request['id']}/cancel")
    elif state in ("ACCEPTED", "COMPLETED"):
        _accepted(client, open_request["id"], worker_a)
        if state == "COMPLETED":
            _action(client, open_request["id"], "complete", worker_a["id"])
    before = _get(client, open_request["id"])
    _assert_error(_action(client, open_request["id"], "accept", worker_a["id"]), status, error)
    assert _get(client, open_request["id"]) == before


def test_accept_atomicity(client, open_request, worker_a, monkeypatch):
    requested = _requested(client, open_request["id"], worker_a)
    with monkeypatch.context() as patch:
        _fail_after_write(patch)
        _assert_error(_action(client, open_request["id"], "accept", worker_a["id"]), 500, "internal_error")
    assert _get(client, open_request["id"]) == requested


# ---------------------------------------------------------------------------
# DECLINE
# ---------------------------------------------------------------------------

def test_assigned_worker_can_decline_and_customer_can_choose_again(client, open_request, worker_a, worker_b, lifecycle_calls):
    _requested(client, open_request["id"], worker_a)
    response = _action(client, open_request["id"], "decline", worker_a["id"])
    assert response.status_code == 200
    reopened = response.get_json()
    _assert_state(reopened, "OPEN")
    assert reopened == open_request  # description, category, budget, ... untouched; worker + requested_at cleared
    assert lifecycle_calls == [("OPEN", "REQUESTED"), ("REQUESTED", "OPEN")]

    _assert_state(_requested(client, open_request["id"], worker_b), "REQUESTED", worker_b["id"])


def test_declined_request_is_editable_and_cancellable_again(client, open_request, worker_a):
    _requested(client, open_request["id"], worker_a)
    _action(client, open_request["id"], "decline", worker_a["id"])
    assert client.patch(f"{REQUESTS}/{open_request['id']}", json={"budget": 650}).status_code == 200
    _assert_state(_post(client, f"{REQUESTS}/{open_request['id']}/cancel"), "CANCELLED")


def test_wrong_worker_cannot_decline(client, open_request, worker_a, worker_b):
    requested = _requested(client, open_request["id"], worker_a)
    _assert_error(_action(client, open_request["id"], "decline", worker_b["id"]), 404, "service_request_not_found")
    assert _get(client, open_request["id"]) == requested


@pytest.mark.parametrize(("state", "status", "error"), [
    ("OPEN", 404, "service_request_not_found"),
    ("ACCEPTED", 409, "invalid_request_state"),
])
def test_decline_in_wrong_state_rejected(client, open_request, worker_a, state, status, error):
    if state == "ACCEPTED":
        _accepted(client, open_request["id"], worker_a)
    _assert_error(_action(client, open_request["id"], "decline", worker_a["id"]), status, error)


def test_a_second_decline_is_not_found(client, open_request, worker_a):
    """A decline unassigns the worker, so the request is no longer theirs."""
    _requested(client, open_request["id"], worker_a)
    assert _action(client, open_request["id"], "decline", worker_a["id"]).status_code == 200
    _assert_error(_action(client, open_request["id"], "decline", worker_a["id"]), 404, "service_request_not_found")


def test_decline_atomicity(client, open_request, worker_a, monkeypatch):
    requested = _requested(client, open_request["id"], worker_a)
    with monkeypatch.context() as patch:
        _fail_after_write(patch)
        _assert_error(_action(client, open_request["id"], "decline", worker_a["id"]), 500, "internal_error")
    assert _get(client, open_request["id"]) == requested


# ---------------------------------------------------------------------------
# COMPLETE
# ---------------------------------------------------------------------------

def test_assigned_accepted_worker_can_complete(client, open_request, worker_a, lifecycle_calls):
    accepted = _accepted(client, open_request["id"], worker_a)
    response = _action(client, open_request["id"], "complete", worker_a["id"])
    assert response.status_code == 200
    completed = response.get_json()
    _assert_state(completed, "COMPLETED", worker_a["id"])
    assert (completed["requested_at"], completed["accepted_at"]) == (accepted["requested_at"], accepted["accepted_at"])
    assert lifecycle_calls[-1] == ("ACCEPTED", "COMPLETED")


def test_wrong_worker_cannot_complete(client, open_request, worker_a, worker_b):
    accepted = _accepted(client, open_request["id"], worker_a)
    _assert_error(_action(client, open_request["id"], "complete", worker_b["id"]), 404, "service_request_not_found")
    assert _get(client, open_request["id"]) == accepted


@pytest.mark.parametrize(("state", "status", "error"), [
    ("OPEN", 404, "service_request_not_found"),
    ("REQUESTED", 409, "invalid_request_state"),
    ("COMPLETED", 409, "invalid_request_state"),
    ("CANCELLED", 404, "service_request_not_found"),
])
def test_complete_in_wrong_state_rejected(client, open_request, worker_a, state, status, error):
    if state == "CANCELLED":
        _post(client, f"{REQUESTS}/{open_request['id']}/cancel")
    elif state == "REQUESTED":
        _requested(client, open_request["id"], worker_a)
    elif state == "COMPLETED":
        _accepted(client, open_request["id"], worker_a)
        _action(client, open_request["id"], "complete", worker_a["id"])
    _assert_error(_action(client, open_request["id"], "complete", worker_a["id"]), status, error)


def test_complete_atomicity(client, open_request, worker_a, monkeypatch):
    accepted = _accepted(client, open_request["id"], worker_a)
    with monkeypatch.context() as patch:
        _fail_after_write(patch)
        _assert_error(_action(client, open_request["id"], "complete", worker_a["id"]), 500, "internal_error")
    assert _get(client, open_request["id"]) == accepted


def test_unavailable_assigned_worker_can_still_accept_and_complete(client, open_request, worker_a):
    """Availability gates being requested, not finishing work already taken."""
    _requested(client, open_request["id"], worker_a)
    worker_client = _worker_client(client, worker_a["id"])
    assert worker_client.patch(f"{WORKERS}/{worker_a['id']}", json={"availability": "unavailable"}).status_code == 200
    assert _action(client, open_request["id"], "accept", worker_a["id"]).status_code == 200
    assert _action(client, open_request["id"], "complete", worker_a["id"]).status_code == 200


# ---------------------------------------------------------------------------
# CANCEL
# ---------------------------------------------------------------------------

def test_open_cancellation_unchanged(client, open_request, lifecycle_calls):
    cancelled = _post(client, f"{REQUESTS}/{open_request['id']}/cancel")
    _assert_state(cancelled, "CANCELLED")
    assert lifecycle_calls == [("OPEN", "CANCELLED")]


@pytest.mark.parametrize("state", ["REQUESTED", "ACCEPTED"])
def test_customer_can_cancel_after_a_worker_is_involved(client, open_request, worker_a, state, lifecycle_calls):
    """A worker who never answers, or never finishes, cannot strand the
    request: the customer cancels it through the lifecycle, and the worker
    can no longer act on it."""
    before = _accepted(client, open_request["id"], worker_a) if state == "ACCEPTED" else _requested(client, open_request["id"], worker_a)
    del lifecycle_calls[:]
    cancelled = _post(client, f"{REQUESTS}/{open_request['id']}/cancel")
    assert lifecycle_calls == [(state, "CANCELLED")]
    assert cancelled["status"] == "CANCELLED" and cancelled["cancelled_at"]
    assert cancelled["requested_worker_id"] == worker_a["id"] and cancelled["requested_at"] == before["requested_at"]
    assert cancelled["accepted_at"] == before["accepted_at"]
    inbox = _worker_client(client, worker_a["id"]).get(f"{WORKERS}/{worker_a['id']}/service-requests").get_json()
    assert inbox["service_requests"] == []
    for action in ("accept", "decline", "complete"):
        _assert_error(_action(client, open_request["id"], action, worker_a["id"]), 409, "invalid_request_state")
    assert _get(client, open_request["id"]) == cancelled


@pytest.mark.parametrize("state", ["COMPLETED", "CANCELLED"])
def test_a_finished_request_cannot_be_cancelled(client, open_request, worker_a, state):
    if state == "COMPLETED":
        _accepted(client, open_request["id"], worker_a)
        _action(client, open_request["id"], "complete", worker_a["id"])
    else:
        _post(client, f"{REQUESTS}/{open_request['id']}/cancel")
    before = _get(client, open_request["id"])
    assert before["status"] == state
    _assert_error(client.post(f"{REQUESTS}/{open_request['id']}/cancel"), 409, "request_not_cancellable")
    assert _get(client, open_request["id"]) == before


# ---------------------------------------------------------------------------
# TIMESTAMPS
# ---------------------------------------------------------------------------

def test_timestamp_combinations_through_the_whole_flow(client, open_request, worker_a, worker_b):
    _assert_state(open_request, "OPEN")
    _assert_state(_requested(client, open_request["id"], worker_a), "REQUESTED", worker_a["id"])
    _assert_state(_action(client, open_request["id"], "decline", worker_a["id"]).get_json(), "OPEN")
    _assert_state(_requested(client, open_request["id"], worker_b), "REQUESTED", worker_b["id"])
    _assert_state(_action(client, open_request["id"], "accept", worker_b["id"]).get_json(), "ACCEPTED", worker_b["id"])
    _assert_state(_action(client, open_request["id"], "complete", worker_b["id"]).get_json(), "COMPLETED", worker_b["id"])


@pytest.mark.parametrize(("status", "sets"), [
    ("REQUESTED", "requested_at = :now"),  # no worker
    ("ACCEPTED", "requested_worker_id = :worker, requested_at = :now"),  # no accepted_at
    ("COMPLETED", "requested_worker_id = :worker, requested_at = :now, accepted_at = :now"),  # no completed_at
    ("CANCELLED", "requested_worker_id = NULL"),  # no cancelled_at
    ("OPEN", "accepted_at = :now"),  # stray timestamp
])
def test_schema_rejects_inconsistent_status_and_timestamps(client, open_request, worker_a, db_path, status, sets):
    with db.transaction(db_path) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                f"UPDATE service_request SET status = :status, {sets} WHERE id = :id",
                {"status": status, "now": "2026-10-08T00:00:00+00:00", "worker": worker_a["id"], "id": open_request["id"]},
            )


# ---------------------------------------------------------------------------
# PRIVACY
# ---------------------------------------------------------------------------

def _keys(value) -> set:
    if isinstance(value, dict):
        return set(value) | set().union(*(_keys(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(_keys(v) for v in value)) if value else set()
    return set()


def test_recommendation_responses_never_contain_worker_phones(client, open_request):
    workers = [_worker(client, phone=f"98765{i:05d}", years_experience=i + 1) for i in range(3)]
    posted = client.post(f"{REQUESTS}/{open_request['id']}/recommendations")
    fetched = client.get(f"{REQUESTS}/{open_request['id']}/recommendations")
    for response in (posted, fetched):
        body = response.get_json()
        assert len(body["workers"]) == 3
        assert "phone" not in _keys(body)
        text = response.get_data(as_text=True)
        assert not any(w["phone"] in text for w in workers)
        assert not _keys(body) & {"score", "features", "request_snapshot", "price_fit", "distance_ratio"}
        for entry in body["workers"]:
            assert set(entry["worker"]) == {
                "id", "name", "zone_id", "service_radius_km", "category_id", "years_experience", "price", "bio",
                "verification_status", "availability", "skills",
            }


def test_phone_stays_in_the_database_and_the_owners_profile(client, customer, worker_a, db_path):
    with db.transaction(db_path) as conn:
        phone = db.get_worker(conn, worker_a["id"])["phone"]
    assert _worker_client(client, worker_a["id"]).get(f"{WORKERS}/{worker_a['id']}").get_json()["phone"] == phone
    _assert_error(client.get(f"{WORKERS}/{worker_a['id']}"), 403, "wrong_role")  # the customer sees no profile


def test_hiring_responses_carry_no_scores(client, open_request, worker_a):
    _post(client, f"{REQUESTS}/{open_request['id']}/recommendations")
    for response in (
        _action(client, open_request["id"], "request-worker", worker_a["id"]),
        _action(client, open_request["id"], "accept", worker_a["id"]),
        _worker_client(client, worker_a["id"]).get(f"{WORKERS}/{worker_a['id']}/service-requests"),
    ):
        assert not _keys(response.get_json()) & {"score", "rank", "features", "phone"}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("action", ["request-worker", "accept", "decline", "complete"])
def test_action_bodies(client, open_request, worker_a, action):
    path = f"{REQUESTS}/{open_request['id']}/{action}"
    if action in WORKER_ACTIONS:
        client = _worker_client(client, worker_a["id"])
    _assert_error(client.post(path), 400, "malformed_request")
    _assert_error(client.post(path, data="{bad", content_type="application/json"), 400, "malformed_request")
    _assert_error(client.post(path, json={}), 400, "missing_fields")
    _assert_error(client.post(path, json={"worker_id": "x", "note": "hi"}), 400, "unknown_field")
    _assert_error(client.post(path, json={"worker_id": "x", "status": "ACCEPTED"}), 400, "read_only_field")
    # A worker action's worker_id is only compared with the session's.
    error = (403, "worker_mismatch") if action in WORKER_ACTIONS else (400, "invalid_field")
    _assert_error(client.post(path, json={"worker_id": 42}), *error)
    _assert_error(client.post(path, json={"worker_id": None}), *error)


@pytest.mark.parametrize("path_kind", ["request-worker", "accept", "decline", "complete", "inbox"])
@pytest.mark.parametrize("method", ["GET", "PUT", "PATCH", "DELETE"])
def test_unsupported_methods_return_405(client, open_request, worker_a, path_kind, method):
    if path_kind == "inbox":
        path, allowed = f"{WORKERS}/{worker_a['id']}/service-requests", "GET"
        if method == "GET":
            method = "POST"
    else:
        path, allowed = f"{REQUESTS}/{open_request['id']}/{path_kind}", "POST"
    response = client.open(path, method=method)
    _assert_error(response, 405, "method_not_allowed")
    assert response.headers["Allow"] == allowed


def test_routes_never_call_the_generic_status_primitive():
    from pathlib import Path
    source = (Path(__file__).resolve().parent.parent / "marketplace" / "routes.py").read_text()
    assert "transition_service_request" not in source


# ---------------------------------------------------------------------------
# ISOLATION
# ---------------------------------------------------------------------------

def test_whole_hiring_flow_touches_only_the_marketplace_database(app, tmp_path, monkeypatch, customer_accounts, worker_accounts):
    """With the REAL research context: every lifecycle action writes only
    marketplace.db."""
    import demo.app as demo
    from tests.test_marketplace_isolation import _snapshot

    context = demo.get_context()
    demo.install_recommender(
        app, ranker=context.ranker, fitted_price_state=context.fitted_price_state, detour_factor=context.detour_factor,
        taxonomy=context.taxonomy, zones=context.zones, model_version=demo.marketplace_model_version(context),
    )
    db_file = tmp_path / "flow.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(db_file))
    client = app.test_client()
    before = _snapshot()

    customer = customer_accounts.sign_up(client, "Asha", "jayanagar")
    a = worker_accounts.sign_up(app.test_client(), zone_id="jayanagar", category_id="plumbing", years_experience=9)
    b = worker_accounts.sign_up(app.test_client(), zone_id="jayanagar", category_id="plumbing", years_experience=2)
    request = _new_request(client, customer, zone_id="jayanagar", category_id="plumbing")
    _post(client, f"{REQUESTS}/{request['id']}/recommendations")
    _requested(client, request["id"], a)
    _action(client, request["id"], "decline", a["id"])
    _requested(client, request["id"], b)
    _action(client, request["id"], "accept", b["id"])
    final = _action(client, request["id"], "complete", b["id"]).get_json()
    _assert_state(final, "COMPLETED", b["id"])

    assert _snapshot() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["flow.db"]
    stored = json.loads(json.dumps(final))
    assert stored["status"] == "COMPLETED"
