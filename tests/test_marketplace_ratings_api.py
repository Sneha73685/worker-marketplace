"""
Marketplace M9, Phase 2: the customer rating API.

    POST /service-requests/<id>/rating  {"score": 1-5, "comment"?: string | null}
    GET  /service-requests/<id>/rating

Against a temporary marketplace database with a stub ranker -- never
instance/marketplace.db. Anonymous and wrong-role access, foreign-id 404
parity and failing ownership queries for both endpoints are also covered by
the route list in test_marketplace_customer_authorization.py.
"""

import json
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone

import numpy as np
import pytest
import yaml

from marketplace import db, outcomes, routes
from marketplace.routes import RECOMMENDER_CONFIG_KEY, install_recommender
from marketplace.validation import TAXONOMY_PATH, ZONES_PATH

REQUESTS = "/api/marketplace/service-requests"
WORKERS = "/api/marketplace/workers"
NOT_AUTHENTICATED = {"error": "not_authenticated", "message": "sign in to continue"}
WRONG_ROLE = {"error": "wrong_role", "message": "this needs a customer account"}
CROSS_ORIGIN = {"error": "cross_origin_request", "message": "this request must come from the marketplace's own pages"}
RATING_KEYS = {"request_id", "status", "rating", "can_rate"}
REPORT_TIME = datetime(2026, 10, 13, 12, 0, tzinfo=timezone.utc)
SECRET_COMMENT = "Quiet-zebra-7731 fixed it"  # must never reach a log or an error message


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


def _act(worker, request, action, **body):
    client, profile = worker
    return _ok(client.post(f"{REQUESTS}/{request['id']}/{action}", json={"worker_id": profile["id"]} | body))


def _in_status(customer, worker, status):
    """A request of `customer`'s brought to `status` through the API
    ("CANCELLED" is cancelled after acceptance)."""
    request = _new_request(customer)
    if status == "OPEN":
        return request
    _ok(customer[0].post(f"{REQUESTS}/{request['id']}/request-worker", json={"worker_id": worker[1]["id"]}))
    if status == "REQUESTED":
        return request
    _act(worker, request, "accept", share_contact=True, contact_phone=worker[1]["phone"])
    if status == "ACCEPTED":
        return request
    if status == "CANCELLED":
        return _ok(customer[0].post(f"{REQUESTS}/{request['id']}/cancel"))
    return _act(worker, request, "complete")


@pytest.fixture
def completed(customer, worker):
    return _in_status(customer, worker, "COMPLETED")


def _rate(client, request_id, body=None, **kwargs):
    if body is not None:
        kwargs["json"] = body
    return client.post(f"{REQUESTS}/{request_id}/rating", **kwargs)


def _read(client, request_id):
    response = client.get(f"{REQUESTS}/{request_id}/rating")
    assert response.headers["Cache-Control"] == "no-store"
    return response


def _snapshot(db_path) -> str:
    """Every row of every table: a refused request must change nothing."""
    with db.transaction(db_path) as conn:
        tables = [row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        return repr([(table, sorted(map(tuple, conn.execute(f"SELECT * FROM {table}")))) for table in tables])


def _ratings(db_path):
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute("SELECT * FROM service_request_rating")]


# ---------------------------------------------------------------------------
# Submitting
# ---------------------------------------------------------------------------

def test_a_bom_wrapped_comment_is_stored_trimmed_and_both_sides_still_read_it(customer, worker, completed, db_path):
    rating = _ok(_rate(customer[0], completed["id"], {"score": 4, "comment": "﻿Tidy work﻿"}), status=(201,))["rating"]
    assert rating["comment"] == "Tidy work"
    assert _ratings(db_path)[0]["comment"] == "Tidy work"
    assert _ok(_read(customer[0], completed["id"]))["rating"]["comment"] == "Tidy work"
    jobs = _ok(worker[0].get(f"{WORKERS}/{worker[1]['id']}/jobs"))["jobs"]
    assert [job["rating"]["comment"] for job in jobs] == ["Tidy work"]


def test_a_customer_rates_their_completed_job(customer, worker, completed, db_path):
    client, profile = customer
    response = _rate(client, completed["id"], {"score": 5, "comment": "  Fixed the fan quickly.\n"})

    assert response.status_code == 201
    assert response.headers["Cache-Control"] == "no-store"
    assert response.headers["Location"].endswith(f"{REQUESTS}/{completed['id']}/rating")
    body = response.get_json()
    assert set(body) == RATING_KEYS
    assert body["request_id"] == completed["id"]
    assert body["status"] == "COMPLETED"
    assert body["can_rate"] is False
    assert set(body["rating"]) == {"score", "comment", "created_at"}
    assert body["rating"]["score"] == 5
    assert body["rating"]["comment"] == "Fixed the fan quickly."
    # Stored for the request's own customer and worker.
    [stored] = _ratings(db_path)
    assert (stored["customer_id"], stored["worker_id"]) == (profile["id"], worker[1]["id"])
    assert stored["created_at"] == body["rating"]["created_at"]


@pytest.mark.parametrize("body", [{"score": 3}, {"score": 3, "comment": None}])
def test_the_comment_may_be_omitted_or_null(customer, completed, db_path, body):
    rating = _ok(_rate(customer[0], completed["id"], body), status=(201,))["rating"]
    assert rating["comment"] is None
    assert _ratings(db_path)[0]["comment"] is None


def test_a_500_character_comment_is_accepted_after_trimming(customer, completed):
    rating = _ok(_rate(customer[0], completed["id"], {"score": 4, "comment": " " + "x" * 500 + " "}), status=(201,))["rating"]
    assert rating["comment"] == "x" * 500


def test_responses_carry_no_customer_or_worker_identity(customer, worker, completed):
    client, profile = customer
    posted = _rate(client, completed["id"], {"score": 4, "comment": "Good"})
    read = _read(client, completed["id"])
    for response in (posted, read):
        text = response.get_data(as_text=True)
        for secret in (profile["id"], profile["phone"], profile["name"], worker[1]["id"], worker[1]["phone"],
                       worker[1]["name"], "customer_id", "worker_id"):
            assert secret not in text, secret


@pytest.mark.parametrize("status", ["OPEN", "REQUESTED", "ACCEPTED", "CANCELLED"])
def test_only_a_completed_request_can_be_rated(customer, worker, db_path, status):
    request = _in_status(customer, worker, status)
    before = _snapshot(db_path)
    _error(_rate(customer[0], request["id"], {"score": 5}), 409, "request_not_completed")
    assert _snapshot(db_path) == before


def test_a_request_cancelled_while_open_cannot_be_rated(customer, db_path):
    request = _new_request(customer)
    _ok(customer[0].post(f"{REQUESTS}/{request['id']}/cancel"))
    _error(_rate(customer[0], request["id"], {"score": 5}), 409, "request_not_completed")
    assert _ratings(db_path) == []


# ---------------------------------------------------------------------------
# Repeat submissions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("first, retry", [
    ({"score": 5, "comment": "Great work"}, {"score": 5, "comment": "Great work"}),
    ({"score": 5, "comment": "Great work"}, {"score": 5, "comment": "\tGreat work  "}),
    ({"score": 2}, {"score": 2, "comment": None}),
])
def test_an_identical_retry_is_200_with_the_original_rating(customer, completed, db_path, first, retry):
    created = _ok(_rate(customer[0], completed["id"], first), status=(201,))
    before = _snapshot(db_path)

    again = _rate(customer[0], completed["id"], retry)

    assert again.status_code == 200
    assert "Location" not in again.headers
    assert again.headers["Cache-Control"] == "no-store"
    assert again.get_json() == created  # the original created_at included
    assert _snapshot(db_path) == before


@pytest.mark.parametrize("second", [
    {"score": 4, "comment": "Great work"},
    {"score": 5, "comment": "Great work!"},
    {"score": 5},
])
def test_a_different_second_rating_is_409_and_changes_nothing(customer, completed, db_path, second):
    first = _ok(_rate(customer[0], completed["id"], {"score": 5, "comment": "Great work"}), status=(201,))
    before = _snapshot(db_path)

    _error(_rate(customer[0], completed["id"], second), 409, "rating_already_submitted")

    assert _snapshot(db_path) == before
    assert _ok(_read(customer[0], completed["id"]))["rating"] == first["rating"]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

MALFORMED = [
    # (raw JSON body, error code)
    ('{"score": true}', "invalid_field"),
    ('{"score": false}', "invalid_field"),
    ('{"score": 4.0}', "invalid_field"),
    ('{"score": 4.5}', "invalid_field"),
    ('{"score": 1e0}', "invalid_field"),
    ('{"score": "4"}', "invalid_field"),
    ('{"score": null}', "invalid_field"),
    ('{"score": 0}', "invalid_field"),
    ('{"score": 6}', "invalid_field"),
    ('{"score": -1}', "invalid_field"),
    ('{"score": [5]}', "invalid_field"),
    ('{"score": {"value": 5}}', "invalid_field"),
    ('{"score": 5, "comment": ""}', "invalid_field"),
    ('{"score": 5, "comment": "   "}', "invalid_field"),
    ('{"score": 5, "comment": "\\n\\t"}', "invalid_field"),
    ('{"score": 5, "comment": 5}', "invalid_field"),
    ('{"score": 5, "comment": false}', "invalid_field"),
    ('{"score": 5, "comment": ["x"]}', "invalid_field"),
    ('{"score": 5, "comment": {"text": "x"}}', "invalid_field"),
    ('{"score": 5, "comment": "\\ud800"}', "invalid_field"),
    ('{"score": 5, "comment": "\\ufeff"}', "invalid_field"),
    ('{"score": 5, "comment": " \\ufeff\\n\\ufeff"}', "invalid_field"),
    (json.dumps({"score": 5, "comment": "x" * 501}), "invalid_field"),
    ('{}', "missing_fields"),
    ('{"comment": "Great"}', "missing_fields"),
    ('{"score": 5, "stars": 5}', "unknown_field"),
    ('{"score": 5, "customer_id": "c"}', "read_only_field"),
    ('{"score": 5, "worker_id": "w"}', "read_only_field"),
    ('{"score": 5, "request_id": "r"}', "read_only_field"),
    ('{"score": 5, "created_at": "2026-01-01T00:00:00+00:00"}', "read_only_field"),
    ('{"score": 5, "status": "COMPLETED"}', "read_only_field"),
    ('[5]', "malformed_request"),
    ('5', "malformed_request"),
    ('"score"', "malformed_request"),
    ('{"score": 5', "malformed_request"),
    ('', "malformed_request"),
]


@pytest.mark.parametrize("raw, code", MALFORMED)
def test_malformed_bodies_are_400_and_change_nothing(customer, completed, db_path, raw, code):
    before = _snapshot(db_path)
    _error(_rate(customer[0], completed["id"], data=raw, content_type="application/json"), 400, code)
    assert _snapshot(db_path) == before


@pytest.mark.parametrize("raw, code", [
    ('{"score": true}', "invalid_field"), ('{"score": 5, "comment": "  "}', "invalid_field"),
    ('{"score": 5, "worker_id": "w"}', "read_only_field"), ('{}', "missing_fields"), ('[]', "malformed_request"),
])
def test_validation_comes_before_ownership_and_status(customer, other_customer, worker, completed, db_path, raw, code):
    """A malformed body is the same 400 for an own completed request, an own
    open one, another customer's, and a missing one: it reveals nothing."""
    open_request = _in_status(customer, worker, "OPEN")
    before = _snapshot(db_path)
    answers = [
        _rate(client, request_id, data=raw, content_type="application/json")
        for client, request_id in (
            (customer[0], completed["id"]), (customer[0], open_request["id"]),
            (other_customer[0], completed["id"]), (customer[0], str(uuid.uuid4())),
        )
    ]
    for response in answers:
        _error(response, 400, code)
    assert len({response.get_json()["message"] for response in answers}) == 1
    assert _snapshot(db_path) == before


def test_error_messages_never_echo_the_comment(customer, worker, completed):
    client = customer[0]
    open_request = _in_status(customer, worker, "OPEN")
    long_secret = SECRET_COMMENT + "x" * 500
    _ok(_rate(client, completed["id"], {"score": 5, "comment": "Fine"}))
    responses = [
        _rate(client, completed["id"], {"score": 5, "comment": long_secret}),  # too long
        _rate(client, completed["id"], {"score": 9, "comment": SECRET_COMMENT}),  # bad score
        _rate(client, completed["id"], {"score": 4, "comment": SECRET_COMMENT}),  # already rated
        _rate(client, open_request["id"], {"score": 4, "comment": SECRET_COMMENT}),  # not completed
        _rate(client, str(uuid.uuid4()), {"score": 4, "comment": SECRET_COMMENT}),  # missing
    ]
    assert [response.status_code for response in responses] == [400, 400, 409, 409, 404]
    for response in responses:
        assert SECRET_COMMENT not in response.get_data(as_text=True)


def test_comments_are_never_logged(customer, worker, completed, caplog):
    client = customer[0]
    open_request = _in_status(customer, worker, "OPEN")
    with caplog.at_level("DEBUG"):
        _rate(client, completed["id"], {"score": 5, "comment": SECRET_COMMENT})
        _rate(client, completed["id"], {"score": 5, "comment": SECRET_COMMENT})
        _rate(client, completed["id"], {"score": 1, "comment": SECRET_COMMENT})
        _rate(client, completed["id"], {"score": 5, "comment": SECRET_COMMENT + "x" * 500})
        _rate(client, open_request["id"], {"score": 5, "comment": SECRET_COMMENT})
        _read(client, completed["id"])
    assert SECRET_COMMENT not in caplog.text


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def test_reading_an_unrated_and_then_rated_completed_job(customer, completed):
    client = customer[0]
    before = _ok(_read(client, completed["id"]))
    assert before == {"request_id": completed["id"], "status": "COMPLETED", "rating": None, "can_rate": True}

    posted = _ok(_rate(client, completed["id"], {"score": 4, "comment": "Good"}), status=(201,))

    after = _ok(_read(client, completed["id"]))
    assert after == posted
    assert after["can_rate"] is False
    assert set(after["rating"]) == {"score", "comment", "created_at"}


@pytest.mark.parametrize("status", ["OPEN", "REQUESTED", "ACCEPTED", "CANCELLED"])
def test_a_request_that_is_not_completed_cannot_be_rated_yet(customer, worker, status):
    request = _in_status(customer, worker, status)
    assert _ok(_read(customer[0], request["id"])) == {
        "request_id": request["id"], "status": status, "rating": None, "can_rate": False,
    }


def test_reading_writes_nothing(customer, completed, db_path):
    _rate(customer[0], completed["id"], {"score": 4})
    before = _snapshot(db_path)
    _read(customer[0], completed["id"])
    _read(customer[0], str(uuid.uuid4()))
    assert _snapshot(db_path) == before


# ---------------------------------------------------------------------------
# Authentication, roles and ownership
# ---------------------------------------------------------------------------

def test_anonymous_callers_get_401_on_both_endpoints(app, customer, completed, db_path):
    anonymous = app.test_client()
    before = _snapshot(db_path)
    for response in (_rate(anonymous, completed["id"], {"score": 5}), anonymous.get(f"{REQUESTS}/{completed['id']}/rating")):
        assert (response.status_code, response.get_json()) == (401, NOT_AUTHENTICATED)
        assert response.headers["Cache-Control"] == "no-store"
    assert _snapshot(db_path) == before


def test_the_assigned_worker_cannot_rate_or_read_the_rating(worker, customer, completed, db_path):
    _rate(customer[0], completed["id"], {"score": 5, "comment": SECRET_COMMENT})
    before = _snapshot(db_path)
    client = worker[0]
    for response in (_rate(client, completed["id"], {"score": 1}), client.get(f"{REQUESTS}/{completed['id']}/rating")):
        assert (response.status_code, response.get_json()) == (403, WRONG_ROLE)
        assert response.headers["Cache-Control"] == "no-store"
        assert SECRET_COMMENT not in response.get_data(as_text=True)
    assert _snapshot(db_path) == before


def test_another_customers_request_reads_exactly_like_a_missing_one(customer, other_customer, completed, db_path):
    _rate(customer[0], completed["id"], {"score": 5, "comment": SECRET_COMMENT})
    before = _snapshot(db_path)
    unknown_id = str(uuid.uuid4())
    other = other_customer[0]
    for method in ("rate identical", "rate different", "read"):
        if method == "read":
            foreign, unknown = other.get(f"{REQUESTS}/{completed['id']}/rating"), other.get(f"{REQUESTS}/{unknown_id}/rating")
        else:
            body = {"score": 5, "comment": SECRET_COMMENT} if method == "rate identical" else {"score": 1}
            foreign, unknown = _rate(other, completed["id"], body), _rate(other, unknown_id, body)
        _error(foreign, 404, "service_request_not_found")
        _error(unknown, 404, "service_request_not_found")
        assert foreign.get_json()["message"].replace(completed["id"], "<id>") == unknown.get_json()["message"].replace(unknown_id, "<id>")
        assert SECRET_COMMENT not in foreign.get_data(as_text=True)
    assert _snapshot(db_path) == before


@pytest.mark.parametrize("method", ["put", "patch", "delete"])
def test_other_methods_are_405(customer, completed, method):
    response = getattr(customer[0], method)(f"{REQUESTS}/{completed['id']}/rating", json={"score": 5})
    assert response.status_code == 405
    assert response.get_json()["error"] == "method_not_allowed"
    assert response.headers["Allow"] == "GET, POST"


# ---------------------------------------------------------------------------
# CSRF: Fetch Metadata
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("headers", [
    {"Sec-Fetch-Site": "cross-site"},
    {"Sec-Fetch-Site": "same-site"},
    {"Sec-Fetch-Site": "SAME-ORIGIN"},
    {"Origin": "http://evil.example"},
])
def test_cross_site_and_unverifiable_browser_ratings_are_refused(customer, completed, db_path, headers):
    before = _snapshot(db_path)
    response = _rate(customer[0], completed["id"], {"score": 1}, headers=headers)
    assert (response.status_code, response.get_json()) == (403, CROSS_ORIGIN)
    assert _snapshot(db_path) == before


@pytest.mark.parametrize("headers", [{"Sec-Fetch-Site": "same-origin"}, {"Sec-Fetch-Site": "none"}])
def test_same_origin_ratings_are_accepted(customer, completed, headers):
    assert _rate(customer[0], completed["id"], {"score": 5}, headers=headers).status_code == 201


def test_a_cross_site_read_is_still_answered(customer, completed):
    """GET is safe: Fetch Metadata guards only unsafe methods."""
    response = customer[0].get(f"{REQUESTS}/{completed['id']}/rating", headers={"Sec-Fetch-Site": "cross-site"})
    assert response.status_code == 200


# ---------------------------------------------------------------------------
# Concurrency and ambiguous outcomes
# ---------------------------------------------------------------------------

def _concurrently(app, customer_accounts, profile, request_id, bodies, monkeypatch):
    """POST `bodies` at once from two clients of the same customer, the
    first holding the write lock a moment so the second waits for it."""
    original = db.submit_rating
    calls = []

    def slow_submit(conn, *args, **kwargs):
        calls.append(kwargs)
        time.sleep(0.3)  # hold the write lock while the other POST arrives
        return original(conn, *args, **kwargs)

    barrier = threading.Barrier(len(bodies))
    responses = [None] * len(bodies)

    def submit(index):
        client = customer_accounts.act_as(app.test_client(), profile)
        barrier.wait()
        responses[index] = _rate(client, request_id, bodies[index])

    with monkeypatch.context() as patch:
        patch.setattr(db, "submit_rating", slow_submit)
        threads = [threading.Thread(target=submit, args=(index,)) for index in range(len(bodies))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
    return responses, calls


def test_simultaneous_identical_submissions_store_one_rating(app, customer_accounts, customer, completed, db_path, monkeypatch):
    body = {"score": 5, "comment": "Great work"}
    responses, calls = _concurrently(app, customer_accounts, customer[1], completed["id"], [body, body], monkeypatch)

    assert sorted(response.status_code for response in responses) == [200, 201]
    assert responses[0].get_json() == responses[1].get_json()
    assert len(calls) == 2  # each POST ran once: nothing was retried
    assert len(_ratings(db_path)) == 1


def test_simultaneous_different_submissions_keep_the_first(app, customer_accounts, customer, completed, db_path, monkeypatch):
    bodies = [{"score": 5}, {"score": 1}]
    responses, _ = _concurrently(app, customer_accounts, customer[1], completed["id"], bodies, monkeypatch)

    assert sorted(response.status_code for response in responses) == [201, 409]
    [winner] = [response.get_json() for response in responses if response.status_code == 201]
    [loser] = [response.get_json() for response in responses if response.status_code == 409]
    assert loser["error"] == "rating_already_submitted"
    [stored] = _ratings(db_path)
    assert stored["score"] == winner["rating"]["score"]


def test_a_lost_response_is_recovered_by_reading_and_an_identical_resend(customer, completed, db_path, monkeypatch, caplog):
    client = customer[0]
    body = {"score": 4, "comment": SECRET_COMMENT}
    with monkeypatch.context() as patch, caplog.at_level("DEBUG"):
        # The rating commits; building the response then fails.
        patch.setattr(routes, "_rating_json", lambda *args: (_ for _ in ()).throw(RuntimeError("lost")))
        lost = _rate(client, completed["id"], body)
    assert lost.status_code == 500
    assert SECRET_COMMENT not in lost.get_data(as_text=True) and SECRET_COMMENT not in caplog.text
    assert len(_ratings(db_path)) == 1

    recovered = _ok(_read(client, completed["id"]))
    assert recovered["rating"]["score"] == 4 and recovered["can_rate"] is False
    resent = _rate(client, completed["id"], body)
    assert resent.status_code == 200 and resent.get_json() == recovered
    assert len(_ratings(db_path)) == 1


def test_a_database_failure_is_500_and_stores_nothing(customer, completed, db_path, monkeypatch):
    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(db, "submit_rating", broken)
    response = _rate(customer[0], completed["id"], {"score": 5})
    assert response.status_code == 500 and response.get_json()["error"] == "internal_error"
    assert _ratings(db_path) == []


# ---------------------------------------------------------------------------
# Nothing else changes
# ---------------------------------------------------------------------------

def _report(db_path):
    with closing(outcomes.open_read_only(db_path)) as conn:
        return outcomes.build_report(conn, now=REPORT_TIME)


def test_a_rating_changes_no_request_handoff_or_outcome_and_only_the_job_historys_rating(customer, worker, completed, db_path):
    client, worker_client, worker_id = customer[0], worker[0], worker[1]["id"]
    request_path = f"{REQUESTS}/{completed['id']}"
    with db.transaction(db_path) as conn:
        events_before = db.list_service_request_events(conn, completed["id"])
    request_before = _ok(client.get(request_path))
    assignment_before = _ok(client.get(f"{request_path}/assignment"))
    jobs_before = _ok(worker_client.get(f"{WORKERS}/{worker_id}/jobs"))
    report_before = _report(db_path)

    _ok(_rate(client, completed["id"], {"score": 5, "comment": "Great work"}), status=(201,))

    with db.transaction(db_path) as conn:
        assert db.list_service_request_events(conn, completed["id"]) == events_before
    assert _ok(client.get(request_path)) == request_before
    assert _ok(client.get(f"{request_path}/assignment")) == assignment_before
    assert assignment_before["contact_phone"] is None and assignment_before["contact_unavailable_reason"] == "job_closed"
    # Job history gains the rating and nothing else.
    jobs_after = _ok(worker_client.get(f"{WORKERS}/{worker_id}/jobs"))
    assert [job.pop("rating") for job in jobs_after["jobs"]] == [
        {"score": 5, "comment": "Great work", "created_at": _ratings(db_path)[0]["created_at"]},
    ]
    assert [job.pop("rating") for job in jobs_before["jobs"]] == [None]
    assert jobs_after == jobs_before
    assert _report(db_path) == report_before
