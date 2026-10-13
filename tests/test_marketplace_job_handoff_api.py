"""
Marketplace M8, Phase 2: the accepted-job handoff's HTTP API.

    GET  /service-requests/<id>/assignment                    (customer)
    GET  /workers/<id>/service-requests/<request_id>/customer (worker)
    GET  /workers/<id>/jobs                                   (worker)
    POST /service-requests/<id>/accept  {"worker_id", "share_contact"}

Against a temporary marketplace database with a stub ranker -- never
instance/marketplace.db. Anonymous and wrong-role access, and foreign-id
404 parity, for every new endpoint are also covered by the route lists in
test_marketplace_customer_authorization.py and
test_marketplace_worker_authorization.py.
"""

import sqlite3
import uuid
from contextlib import closing

import numpy as np
import pytest
import yaml

from marketplace import db
from marketplace.routes import PUBLIC_WORKER_FIELDS, RECOMMENDER_CONFIG_KEY, install_recommender
from marketplace.validation import TAXONOMY_PATH, ZONES_PATH

REQUESTS = "/api/marketplace/service-requests"
WORKERS = "/api/marketplace/workers"
NOT_AUTHENTICATED = {"error": "not_authenticated", "message": "sign in to continue"}
ASSIGNMENT_KEYS = {"request_id", "status", "worker", "contact_phone", "contact_unavailable_reason"}


class StubRanker:
    def score(self, frame):
        return np.asarray(frame["years_experience"], dtype=float)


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


def _signed_in(app, accounts, **profile):
    client = app.test_client()
    return client, accounts.sign_up(client, **profile)


@pytest.fixture
def customer(app, customer_accounts):
    return _signed_in(app, customer_accounts, name="Asha")


@pytest.fixture
def other_customer(app, customer_accounts):
    return _signed_in(app, customer_accounts, name="Meera")


@pytest.fixture
def worker(app, worker_accounts):
    return _signed_in(app, worker_accounts, name="Ravi")


@pytest.fixture
def other_worker(app, worker_accounts):
    return _signed_in(app, worker_accounts, name="Kiran")


def _ok(response, status=(200, 201)):
    assert response.status_code in status, response.get_json()
    return response.get_json()


def _error(response, status, code):
    assert (response.status_code, response.get_json()["error"]) == (status, code), response.get_json()
    assert set(response.get_json()) == {"error", "message"}
    assert response.headers["Cache-Control"] == "no-store"


def _new_request(customer):
    client, profile = customer
    return _ok(client.post(REQUESTS, json={
        "customer_id": profile["id"], "description": "Ceiling fan sparks", "zone_id": "koramangala",
        "category_id": "electrical",
    }))


def _request_worker(customer, request, worker):
    return _ok(customer[0].post(f"{REQUESTS}/{request['id']}/request-worker", json={"worker_id": worker[1]["id"]}))


def _accept(worker, request, **body):
    """Accept as the product does: a "share" answer names the profile phone
    the worker was shown (here, their own current one) unless the test
    gives contact_phone itself."""
    client, profile = worker
    if body.get("share_contact") is True and "contact_phone" not in body:
        body["contact_phone"] = profile["phone"]
    return client.post(f"{REQUESTS}/{request['id']}/accept", json={"worker_id": profile["id"]} | body)


def _act(worker, request, action):
    client, profile = worker
    return _ok(client.post(f"{REQUESTS}/{request['id']}/{action}", json={"worker_id": profile["id"]}))


def _accepted(customer, worker):
    request = _new_request(customer)
    _request_worker(customer, request, worker)
    _ok(_accept(worker, request, share_contact=True))
    return request


def _assignment(customer, request_id):
    response = customer[0].get(f"{REQUESTS}/{request_id}/assignment")
    assert response.headers["Cache-Control"] == "no-store"
    return response


def _assignment_ok(customer, request):
    body = _ok(_assignment(customer, request["id"]))
    assert set(body) == ASSIGNMENT_KEYS
    return body


def _customer_details(worker, request_id, worker_id=None):
    client, profile = worker
    response = client.get(f"{WORKERS}/{worker_id or profile['id']}/service-requests/{request_id}/customer")
    assert response.headers["Cache-Control"] == "no-store"
    return response


def _jobs(worker, worker_id=None):
    client, profile = worker
    response = client.get(f"{WORKERS}/{worker_id or profile['id']}/jobs")
    assert response.headers["Cache-Control"] == "no-store"
    return response


def _state(db_path):
    with closing(sqlite3.connect(db_path)) as conn:
        tables = [row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        return {table: sorted(conn.execute(f"SELECT * FROM {table}").fetchall()) for table in tables}


def _shares(db_path):
    with closing(sqlite3.connect(db_path)) as conn:
        return conn.execute("SELECT request_id, worker_id FROM assignment_contact_share").fetchall()


def _legacy_request(db_path, customer, worker, status="REQUESTED"):
    """A request assigned to `worker` before the M6 ledger existed: a row
    with no events, so its attempt cannot carry consent."""
    request_id = str(uuid.uuid4())
    t = "2026-09-01T10:00:00+00:00"
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            "INSERT INTO service_request (id, customer_id, description, category_id, zone_id, status,"
            " requested_worker_id, created_at, requested_at, accepted_at) VALUES (?, ?, 'Old job', 'electrical',"
            " 'koramangala', ?, ?, ?, ?, ?)",
            (request_id, customer[1]["id"], status, worker[1]["id"], t, t, t if status == "ACCEPTED" else None),
        )
        conn.commit()
    return {"id": request_id}


def _disable(db_path, worker):
    with db.transaction(db_path) as conn:
        db.disable_account(conn, db.get_account_for_profile(conn, "worker", worker[1]["id"])["id"])


# ---------------------------------------------------------------------------
# Accept: consent
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("body", [{}, {"share_contact": False}])
def test_accepting_a_new_attempt_without_consent_is_refused_and_changes_nothing(customer, worker, db_path, body):
    request = _new_request(customer)
    _request_worker(customer, request, worker)
    before = _state(db_path)

    _error(_accept(worker, request, **body), 409, "contact_share_required")

    assert _state(db_path) == before
    assert _ok(customer[0].get(f"{REQUESTS}/{request['id']}"))["status"] == "REQUESTED"


def test_accepting_with_consent_records_it_with_the_acceptance(customer, worker, db_path):
    request = _new_request(customer)
    _request_worker(customer, request, worker)

    accepted = _ok(_accept(worker, request, share_contact=True))

    assert accepted["status"] == "ACCEPTED" and accepted["requested_worker_id"] == worker[1]["id"]
    assert set(accepted) == set(_ok(customer[0].get(f"{REQUESTS}/{request['id']}")))  # response shape unchanged
    assert _shares(db_path) == [(request["id"], worker[1]["id"])]
    with db.transaction(db_path) as conn:
        events = db.list_service_request_events(conn, request["id"])
        (share,) = conn.execute("SELECT * FROM assignment_contact_share").fetchall()
    assert [event["event_type"] for event in events] == ["created", "worker_requested", "accepted"]
    assert share["worker_request_event_id"] == events[1]["id"] and share["accepted_event_id"] == events[2]["id"]


def test_a_failure_after_consent_rolls_back_acceptance_and_consent(customer, worker, db_path, monkeypatch):
    request = _new_request(customer)
    _request_worker(customer, request, worker)
    before = _state(db_path)
    real = db._record_contact_share

    def then_fail(*args, **kwargs):
        real(*args, **kwargs)
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(db, "_record_contact_share", then_fail)
    _error(_accept(worker, request, share_contact=True), 500, "internal_error")
    monkeypatch.undo()

    assert _state(db_path) == before


@pytest.mark.parametrize("value", [1, 0, "true", None, [], {}])
def test_share_contact_must_be_a_boolean(customer, worker, db_path, value):
    request = _new_request(customer)
    _request_worker(customer, request, worker)
    before = _state(db_path)
    _error(_accept(worker, request, share_contact=value), 400, "invalid_field")
    assert _state(db_path) == before


def test_accept_still_refuses_unknown_and_read_only_fields(customer, worker, db_path):
    request = _new_request(customer)
    _request_worker(customer, request, worker)
    before = _state(db_path)
    _error(_accept(worker, request, share_contact=True, attempt_id="x"), 400, "unknown_field")
    _error(_accept(worker, request, share_contact=True, shared_at="2026-01-01"), 400, "unknown_field")
    _error(_accept(worker, request, share_contact=True, status="ACCEPTED"), 400, "read_only_field")
    _error(worker[0].post(f"{REQUESTS}/{request['id']}/accept", json={"share_contact": True}), 400, "missing_fields")
    assert _state(db_path) == before


def test_decline_and_complete_do_not_take_share_contact(customer, worker):
    request = _new_request(customer)
    _request_worker(customer, request, worker)
    client, profile = worker
    _error(client.post(f"{REQUESTS}/{request['id']}/decline", json={"worker_id": profile["id"], "share_contact": True}),
           400, "unknown_field")


def test_consent_checks_come_after_assignment_and_status_checks(customer, worker, other_worker):
    request = _new_request(customer)
    _error(_accept(worker, request), 404, "service_request_not_found")  # not assigned (OPEN)
    _request_worker(customer, request, worker)
    _error(_accept(other_worker, request), 404, "service_request_not_found")  # someone else's
    _error(worker[0].post(f"{REQUESTS}/{request['id']}/accept", json={"worker_id": other_worker[1]["id"],
                                                                      "share_contact": True,
                                                                      "contact_phone": worker[1]["phone"]}), 403, "worker_mismatch")
    _ok(_accept(worker, request, share_contact=True))
    _error(_accept(worker, request), 409, "invalid_request_state")  # already accepted, consent or not
    _error(_accept(worker, request, share_contact=True), 409, "invalid_request_state")


def test_accepting_with_the_phone_that_was_shown_succeeds(customer, worker, db_path):
    request = _new_request(customer)
    _request_worker(customer, request, worker)
    shown = _ok(worker[0].get(f"{WORKERS}/{worker[1]['id']}"))["phone"]
    accepted = _ok(_accept(worker, request, share_contact=True, contact_phone=shown))
    assert accepted["status"] == "ACCEPTED"
    assert _assignment_ok(customer, request)["contact_phone"] == shown


def test_a_phone_changed_before_confirming_is_refused_and_changes_nothing(customer, worker, db_path):
    request = _new_request(customer)
    _request_worker(customer, request, worker)
    client, profile = worker
    shown = _ok(client.get(f"{WORKERS}/{profile['id']}"))["phone"]
    _ok(client.patch(f"{WORKERS}/{profile['id']}", json={"phone": "9855555555"}))  # another tab
    before = _state(db_path)

    _error(_accept(worker, request, share_contact=True, contact_phone=shown), 409, "contact_phone_changed")

    assert _state(db_path) == before
    current = _ok(customer[0].get(f"{REQUESTS}/{request['id']}"))
    assert (current["status"], current["requested_worker_id"], current["accepted_at"]) == ("REQUESTED", profile["id"], None)
    assert _shares(db_path) == []
    body = _assignment_ok(customer, request)
    assert (body["contact_phone"], body["contact_unavailable_reason"]) == (None, "not_accepted")
    # A fresh consent to the number now shown goes through, and that is the number disclosed.
    _ok(_accept(worker, request, share_contact=True, contact_phone="9855555555"))
    assert _assignment_ok(customer, request)["contact_phone"] == "9855555555"


@pytest.mark.parametrize("phone", [None, "", 9811111111, ["x"], {"phone": "x"}])
def test_a_share_answer_needs_the_shown_phone_as_a_string(customer, worker, db_path, phone):
    request = _new_request(customer)
    _request_worker(customer, request, worker)
    before = _state(db_path)
    _error(_accept(worker, request, share_contact=True, contact_phone=phone), 400, "invalid_field")
    _error(worker[0].post(f"{REQUESTS}/{request['id']}/accept", json={"worker_id": worker[1]["id"], "share_contact": True}),
           400, "missing_fields")
    assert _state(db_path) == before


@pytest.mark.parametrize("body", [{"share_contact": False, "contact_phone": "9811111111"}, {"contact_phone": "9811111111"}])
def test_a_phone_is_refused_without_a_share_answer(customer, worker, db_path, body):
    request = _new_request(customer)
    _request_worker(customer, request, worker)
    before = _state(db_path)
    _error(_accept(worker, request, **body), 400, "invalid_field")
    assert _state(db_path) == before


def test_a_legacy_assignment_is_accepted_without_consent_and_never_discloses(customer, worker, db_path):
    request = _legacy_request(db_path, customer, worker)
    before = _state(db_path)

    _error(_accept(worker, request, share_contact=True), 409, "contact_share_unavailable")
    assert _state(db_path) == before

    assert _ok(_accept(worker, request))["status"] == "ACCEPTED"
    assert _shares(db_path) == []
    body = _assignment_ok(customer, request)
    assert (body["contact_phone"], body["contact_unavailable_reason"]) == (None, "contact_not_shared")
    _error(_customer_details(worker, request["id"]), 409, "customer_details_unavailable")
    _act(worker, request, "complete")
    assert [job["id"] for job in _ok(_jobs(worker))["jobs"]] == [request["id"]]


def test_a_legacy_assignment_can_still_be_declined_with_the_old_body(customer, worker, db_path):
    request = _legacy_request(db_path, customer, worker)
    assert _act(worker, request, "decline")["status"] == "OPEN"


# ---------------------------------------------------------------------------
# Customer: GET /service-requests/<id>/assignment
# ---------------------------------------------------------------------------

def test_an_accepted_consented_job_shows_the_worker_and_contact_phone(customer, worker, db_path):
    request = _accepted(customer, worker)

    body = _assignment_ok(customer, request)

    assert body == {
        "request_id": request["id"], "status": "ACCEPTED",
        "worker": {field: worker[1][field] for field in PUBLIC_WORKER_FIELDS},
        "contact_phone": worker[1]["phone"], "contact_unavailable_reason": None,
    }
    assert set(body["worker"]) == set(PUBLIC_WORKER_FIELDS)  # no phone, created_at or account data in the profile


def test_the_contact_phone_is_the_current_profile_phone_not_the_login_phone(customer, worker, db_path):
    request = _accepted(customer, worker)
    client, profile = worker
    _ok(client.patch(f"{WORKERS}/{profile['id']}", json={"phone": "+91 98333 33333"}))
    body = _assignment_ok(customer, request)
    assert body["contact_phone"] == "+91 98333 33333"
    with db.transaction(db_path) as conn:
        assert db.get_account_for_profile(conn, "worker", profile["id"])["login_phone"] == profile["phone"]


def test_no_contact_before_a_worker_is_requested_or_accepted(customer, worker):
    request = _new_request(customer)
    body = _assignment_ok(customer, request)
    assert body == {
        "request_id": request["id"], "status": "OPEN", "worker": None, "contact_phone": None,
        "contact_unavailable_reason": "no_worker_assigned",
    }
    _request_worker(customer, request, worker)
    body = _assignment_ok(customer, request)
    assert body["status"] == "REQUESTED" and body["worker"]["id"] == worker[1]["id"]
    assert (body["contact_phone"], body["contact_unavailable_reason"]) == (None, "not_accepted")


@pytest.mark.parametrize("finish", ["complete", "cancel"])
def test_no_contact_after_completion_or_cancellation(customer, worker, finish):
    request = _accepted(customer, worker)
    if finish == "complete":
        _act(worker, request, "complete")
    else:
        _ok(customer[0].post(f"{REQUESTS}/{request['id']}/cancel"))
    body = _assignment_ok(customer, request)
    assert body["worker"]["id"] == worker[1]["id"]
    assert (body["contact_phone"], body["contact_unavailable_reason"]) == (None, "job_closed")


def test_cancelled_while_open_has_no_worker(customer):
    request = _new_request(customer)
    _ok(customer[0].post(f"{REQUESTS}/{request['id']}/cancel"))
    body = _assignment_ok(customer, request)
    assert (body["status"], body["worker"], body["contact_unavailable_reason"]) == ("CANCELLED", None, "no_worker_assigned")


def test_no_contact_for_an_acceptance_without_consent(customer, worker, db_path):
    """An attempt accepted before M8: the pre-M8 accept wrote exactly this
    transition and its event, and no consent (M8's accept cannot)."""
    request = _new_request(customer)
    _request_worker(customer, request, worker)
    with db.transaction(db_path, immediate=True) as conn:
        db.transition_service_request(conn, request["id"], "ACCEPTED", actor_role=db.ACTOR_WORKER)
    body = _assignment_ok(customer, request)
    assert body["status"] == "ACCEPTED" and body["worker"]["id"] == worker[1]["id"]
    assert (body["contact_phone"], body["contact_unavailable_reason"]) == (None, "contact_not_shared")


def test_no_contact_for_a_pre_ledger_acceptance(customer, worker, db_path):
    request = _legacy_request(db_path, customer, worker, status="ACCEPTED")
    body = _assignment_ok(customer, request)
    assert (body["contact_phone"], body["contact_unavailable_reason"]) == (None, "contact_not_shared")


def test_no_contact_once_the_worker_account_is_disabled(customer, worker, db_path):
    request = _accepted(customer, worker)
    _disable(db_path, worker)
    body = _assignment_ok(customer, request)
    assert body["status"] == "ACCEPTED"
    assert (body["contact_phone"], body["contact_unavailable_reason"]) == (None, "contact_not_shared")


def test_decline_and_reassignment_never_expose_the_previous_workers_consent(customer, worker, other_worker, db_path):
    request = _new_request(customer)
    _request_worker(customer, request, worker)
    _act(worker, request, "decline")
    _request_worker(customer, request, other_worker)
    body = _assignment_ok(customer, request)
    assert body["worker"]["id"] == other_worker[1]["id"] and body["contact_phone"] is None

    _ok(_accept(other_worker, request, share_contact=True))

    body = _assignment_ok(customer, request)
    assert body["worker"]["id"] == other_worker[1]["id"]
    assert body["contact_phone"] == other_worker[1]["phone"] != worker[1]["phone"]
    _error(_customer_details(worker, request["id"]), 404, "service_request_not_found")
    assert _ok(_customer_details(other_worker, request["id"]))["customer_name"] == "Asha"


def test_another_customers_request_is_the_404_a_missing_one_gets(customer, other_customer, worker):
    request = _accepted(customer, worker)
    unknown = str(uuid.uuid4())
    foreign, missing = _assignment(other_customer, request["id"]), _assignment(other_customer, unknown)
    _error(foreign, 404, "service_request_not_found")
    _error(missing, 404, "service_request_not_found")
    assert foreign.get_json()["message"].replace(request["id"], "<id>") == missing.get_json()["message"].replace(unknown, "<id>")


def test_assignment_needs_a_signed_in_customer(app, customer, worker, customer_accounts):
    request = _accepted(customer, worker)
    anonymous = _assignment((app.test_client(), None), request["id"])
    assert (anonymous.status_code, anonymous.get_json()) == (401, NOT_AUTHENTICATED)
    _error(_assignment(worker, request["id"]), 403, "wrong_role")


def test_assignment_writes_nothing(customer, worker, db_path):
    request = _accepted(customer, worker)
    before = _state(db_path)
    _assignment_ok(customer, request)
    assert _state(db_path) == before


# ---------------------------------------------------------------------------
# Worker: GET /workers/<id>/service-requests/<request_id>/customer
# ---------------------------------------------------------------------------

def test_the_accepted_worker_sees_the_customers_name_only(customer, worker):
    request = _accepted(customer, worker)
    assert _ok(_customer_details(worker, request["id"])) == {"request_id": request["id"], "customer_name": "Asha"}


def test_no_customer_details_before_acceptance_or_after_the_job_ends(customer, worker):
    request = _new_request(customer)
    _request_worker(customer, request, worker)
    _error(_customer_details(worker, request["id"]), 409, "customer_details_unavailable")
    _ok(_accept(worker, request, share_contact=True))
    _act(worker, request, "complete")
    _error(_customer_details(worker, request["id"]), 409, "customer_details_unavailable")

    cancelled = _accepted(customer, worker)
    _ok(customer[0].post(f"{REQUESTS}/{cancelled['id']}/cancel"))
    _error(_customer_details(worker, cancelled["id"]), 409, "customer_details_unavailable")


def test_a_request_not_assigned_to_the_worker_is_the_404_a_missing_one_gets(customer, worker, other_worker):
    request = _accepted(customer, worker)
    unknown = str(uuid.uuid4())
    foreign, missing = _customer_details(other_worker, request["id"]), _customer_details(other_worker, unknown)
    _error(foreign, 404, "service_request_not_found")
    _error(missing, 404, "service_request_not_found")
    assert foreign.get_json()["message"].replace(request["id"], "<id>") == missing.get_json()["message"].replace(unknown, "<id>")


def test_another_workers_id_is_the_404_an_unknown_one_gets(customer, worker, other_worker):
    request = _accepted(customer, worker)
    unknown = str(uuid.uuid4())
    foreign = _customer_details(other_worker, request["id"], worker_id=worker[1]["id"])
    missing = _customer_details(other_worker, request["id"], worker_id=unknown)
    _error(foreign, 404, "worker_not_found")
    _error(missing, 404, "worker_not_found")


def test_customer_details_need_a_signed_in_worker(app, customer, worker):
    request = _accepted(customer, worker)
    path = f"{WORKERS}/{worker[1]['id']}/service-requests/{request['id']}/customer"
    anonymous = app.test_client().get(path)
    assert (anonymous.status_code, anonymous.get_json()) == (401, NOT_AUTHENTICATED)
    _error(customer[0].get(path), 403, "wrong_role")


# ---------------------------------------------------------------------------
# Worker: GET /workers/<id>/jobs
# ---------------------------------------------------------------------------

def test_job_history_lists_completed_and_assigned_then_cancelled_jobs_newest_first(
    customer, other_customer, worker, other_worker,
):
    completed = _accepted(customer, worker)
    _act(worker, completed, "complete")

    cancelled_after_acceptance = _accepted(other_customer, worker)
    _ok(other_customer[0].post(f"{REQUESTS}/{cancelled_after_acceptance['id']}/cancel"))

    cancelled_while_requested = _new_request(customer)
    _request_worker(customer, cancelled_while_requested, worker)
    _ok(customer[0].post(f"{REQUESTS}/{cancelled_while_requested['id']}/cancel"))

    declined = _new_request(customer)
    _request_worker(customer, declined, worker)
    _act(worker, declined, "decline")
    _request_worker(customer, declined, other_worker)
    _ok(_accept(other_worker, declined, share_contact=True))
    _act(other_worker, declined, "complete")

    _accepted(customer, worker)  # still in progress: inbox, not history

    body = _ok(_jobs(worker))
    assert set(body) == {"worker_id", "count", "jobs"}
    assert body["worker_id"] == worker[1]["id"] and body["count"] == len(body["jobs"]) == 3
    assert [job["id"] for job in body["jobs"]] == [
        cancelled_while_requested["id"], cancelled_after_acceptance["id"], completed["id"],
    ]
    assert [job["id"] for job in _ok(_jobs(other_worker))["jobs"]] == [declined["id"]]


def test_job_history_has_no_customer_identifying_fields(customer, worker):
    request = _accepted(customer, worker)
    _act(worker, request, "complete")
    (job,) = _ok(_jobs(worker))["jobs"]
    assert set(job) == set(db.WORKER_JOB_HISTORY_FIELDS) | {"rating"}  # Marketplace M9's rating, null until rated
    assert job["rating"] is None
    assert job["description"] == "Ceiling fan sparks" and job["status"] == "COMPLETED"
    assert customer[1]["id"] not in job.values()
    assert customer[1]["name"] not in job.values() and customer[1]["phone"] not in job.values()


def test_job_history_of_another_worker_is_the_404_an_unknown_one_gets(worker, other_worker):
    _error(_jobs(other_worker, worker_id=worker[1]["id"]), 404, "worker_not_found")
    _error(_jobs(other_worker, worker_id=str(uuid.uuid4())), 404, "worker_not_found")


def test_job_history_needs_a_signed_in_worker(app, customer, worker):
    anonymous = app.test_client().get(f"{WORKERS}/{worker[1]['id']}/jobs")
    assert (anonymous.status_code, anonymous.get_json()) == (401, NOT_AUTHENTICATED)
    _error(customer[0].get(f"{WORKERS}/{worker[1]['id']}/jobs"), 403, "wrong_role")


def test_an_empty_history(worker):
    assert _ok(_jobs(worker)) == {"worker_id": worker[1]["id"], "count": 0, "jobs": []}


# ---------------------------------------------------------------------------
# Methods, and the existing APIs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
def test_the_new_endpoints_are_get_only(customer, worker, method):
    request = _accepted(customer, worker)
    for client, path in (
        (customer[0], f"{REQUESTS}/{request['id']}/assignment"),
        (worker[0], f"{WORKERS}/{worker[1]['id']}/service-requests/{request['id']}/customer"),
        (worker[0], f"{WORKERS}/{worker[1]['id']}/jobs"),
    ):
        response = client.open(path, method=method, json={})
        assert response.status_code == 405 and response.headers["Allow"] == "GET", path


def test_the_inbox_and_request_responses_are_unchanged(customer, worker):
    request = _accepted(customer, worker)
    inbox = _ok(worker[0].get(f"{WORKERS}/{worker[1]['id']}/service-requests"))
    assert set(inbox) == {"worker_id", "count", "service_requests"}
    (item,) = inbox["service_requests"]
    own = _ok(customer[0].get(f"{REQUESTS}/{request['id']}"))
    assert item == own
    assert "contact_phone" not in own and "customer_name" not in item
