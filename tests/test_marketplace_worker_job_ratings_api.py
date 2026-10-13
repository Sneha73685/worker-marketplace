"""
Marketplace M9, Phase 3: customer ratings in the worker's job history.

    GET /workers/<id>/jobs  -- each job gains "rating": {score, comment, created_at} | null

A rating is shown only on a COMPLETED job in the signed-in worker's own
history, never with anything identifying the customer who gave it. Ratings
are product feedback only: they change no lifecycle state, event, outcome
report, M8 disclosure or recommendation.

Against a temporary marketplace database with a recording stub ranker --
never instance/marketplace.db. The worker route list in
test_marketplace_worker_authorization.py also covers this endpoint.
"""

import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
import yaml

from marketplace import db, outcomes, recommender
from marketplace.routes import RECOMMENDER_CONFIG_KEY, install_recommender
from marketplace.validation import TAXONOMY_PATH, ZONES_PATH
from conftest import age_recommendation_sets

REQUESTS = "/api/marketplace/service-requests"
WORKERS = "/api/marketplace/workers"
NOT_AUTHENTICATED = {"error": "not_authenticated", "message": "sign in to continue"}
JOB_FIELDS = set(db.WORKER_JOB_HISTORY_FIELDS) | {"rating"}
RATING_FIELDS = {"score", "comment", "created_at"}
REPORT_TIME = datetime(2026, 10, 13, 12, 0, tzinfo=timezone.utc)


class RecordingRanker:
    """Scores by years of experience and keeps every feature frame it saw."""

    def __init__(self):
        self.frames = []

    def score(self, frame):
        self.frames.append(frame.copy())
        return np.asarray(frame["years_experience"], dtype=float)


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "marketplace.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(path))
    return path


@pytest.fixture
def ranker():
    return RecordingRanker()


@pytest.fixture
def app(db_path, ranker):
    from demo.app import app as flask_app
    saved = flask_app.config.get(RECOMMENDER_CONFIG_KEY)
    install_recommender(
        flask_app, ranker=ranker, fitted_price_state={"category_medians": {}, "global_median": 500.0},
        detour_factor=1.3, taxonomy=yaml.safe_load(TAXONOMY_PATH.read_text()),
        zones=yaml.safe_load(ZONES_PATH.read_text()), model_version="recording-stub/test",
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
    return _signed_in(app, worker_accounts, name="Ravi", years_experience=9)


@pytest.fixture
def other_worker(app, worker_accounts):
    return _signed_in(app, worker_accounts, name="Kiran", years_experience=3)


def _ok(response, status=(200, 201)):
    assert response.status_code in status, response.get_json()
    return response.get_json()


def _error(response, status, code):
    assert (response.status_code, response.get_json()["error"]) == (status, code), response.get_json()
    assert set(response.get_json()) == {"error", "message"}
    assert response.headers["Cache-Control"] == "no-store"


def _new_request(customer, description="Ceiling fan sparks"):
    client, profile = customer
    return _ok(client.post(REQUESTS, json={
        "customer_id": profile["id"], "description": description, "zone_id": "koramangala",
        "category_id": "electrical",
    }))


def _act(worker, request, action, **body):
    client, profile = worker
    return _ok(client.post(f"{REQUESTS}/{request['id']}/{action}", json={"worker_id": profile["id"]} | body))


def _request_worker(customer, request, worker):
    _ok(customer[0].post(f"{REQUESTS}/{request['id']}/request-worker", json={"worker_id": worker[1]["id"]}))


def _accepted(customer, worker, description="Ceiling fan sparks"):
    request = _new_request(customer, description)
    _request_worker(customer, request, worker)
    _act(worker, request, "accept", share_contact=True, contact_phone=worker[1]["phone"])
    return request


def _completed(customer, worker, description="Ceiling fan sparks"):
    request = _accepted(customer, worker, description)
    _act(worker, request, "complete")
    return request


def _rate(customer, request, score, comment=None):
    body = {"score": score} if comment is None else {"score": score, "comment": comment}
    return _ok(customer[0].post(f"{REQUESTS}/{request['id']}/rating", json=body), status=(201,))["rating"]


def _jobs(worker, worker_id=None):
    client, profile = worker
    response = client.get(f"{WORKERS}/{worker_id or profile['id']}/jobs")
    assert response.headers["Cache-Control"] == "no-store"
    return response


def _by_id(worker):
    return {job["id"]: job for job in _ok(_jobs(worker))["jobs"]}


def _snapshot(db_path) -> str:
    with db.transaction(db_path) as conn:
        tables = [row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        return repr([(table, sorted(map(tuple, conn.execute(f"SELECT * FROM {table}")))) for table in tables])


# ---------------------------------------------------------------------------
# Ratings in the job history
# ---------------------------------------------------------------------------

def test_ratings_are_matched_to_their_own_jobs(customer, other_customer, worker):
    first = _completed(customer, worker, "Fan sparks")
    second = _completed(other_customer, worker, "Socket loose")
    unrated = _completed(customer, worker, "Light flickers")
    cancelled = _accepted(customer, worker, "Doorbell dead")
    _ok(customer[0].post(f"{REQUESTS}/{cancelled['id']}/cancel"))
    first_rating = _rate(customer, first, 5, "  Tidy and quick ")
    second_rating = _rate(other_customer, second, 2)

    jobs = _by_id(worker)

    assert set(jobs) == {first["id"], second["id"], unrated["id"], cancelled["id"]}
    assert jobs[first["id"]]["rating"] == first_rating == {
        "score": 5, "comment": "Tidy and quick", "created_at": first_rating["created_at"],
    }
    assert jobs[second["id"]]["rating"] == second_rating and second_rating["comment"] is None
    assert jobs[unrated["id"]]["rating"] is None
    assert jobs[cancelled["id"]]["rating"] is None
    assert {job["description"]: job["id"] for job in jobs.values()}["Fan sparks"] == first["id"]


def test_every_job_has_exactly_the_approved_fields(customer, other_customer, worker):
    rated = _completed(customer, worker)
    _completed(other_customer, worker)
    cancelled = _accepted(customer, worker)
    _ok(customer[0].post(f"{REQUESTS}/{cancelled['id']}/cancel"))
    _rate(customer, rated, 4, "Good")

    body = _ok(_jobs(worker))

    assert set(body) == {"worker_id", "count", "jobs"} and body["count"] == 3
    for job in body["jobs"]:
        assert set(job) == JOB_FIELDS
        assert job["rating"] is None or set(job["rating"]) == RATING_FIELDS


def test_ratings_carry_no_customer_identity_or_contact(customer, other_customer, worker):
    for who in (customer, other_customer):
        _rate(who, _completed(who, worker), 5, "Great work")

    response = _jobs(worker)

    text = response.get_data(as_text=True)
    for who in (customer, other_customer):
        for secret in (who[1]["id"], who[1]["name"], who[1]["phone"]):
            assert secret not in text, secret
    for field in ("customer_id", "customer_name", "contact_phone", "phone", "login_phone", "account_id"):
        assert f'"{field}"' not in text, field


def test_a_job_that_is_not_completed_never_shows_a_rating(customer, worker, monkeypatch):
    """Even if the rating lookup returned one for it (it cannot: the
    database only stores ratings of COMPLETED requests), a cancelled job's
    rating stays null."""
    cancelled = _accepted(customer, worker)
    _ok(customer[0].post(f"{REQUESTS}/{cancelled['id']}/cancel"))
    planted = {cancelled["id"]: {"request_id": cancelled["id"], "score": 1, "comment": "x", "created_at": "t"}}
    monkeypatch.setattr(db, "list_worker_job_ratings", lambda conn, worker_id: planted)

    (job,) = _ok(_jobs(worker))["jobs"]

    assert job["status"] == "CANCELLED" and job["rating"] is None


def test_in_progress_jobs_are_not_in_the_history_and_cannot_be_rated(customer, worker):
    in_progress = _accepted(customer, worker)
    _error(customer[0].post(f"{REQUESTS}/{in_progress['id']}/rating", json={"score": 5}), 409, "request_not_completed")
    assert _ok(_jobs(worker))["jobs"] == []


def test_the_worker_who_declined_never_sees_the_rating_of_the_job(customer, worker, other_worker):
    request = _new_request(customer)
    _request_worker(customer, request, worker)
    _act(worker, request, "decline")
    _request_worker(customer, request, other_worker)
    _act(other_worker, request, "accept", share_contact=True, contact_phone=other_worker[1]["phone"])
    _act(other_worker, request, "complete")
    rating = _rate(customer, request, 3, "Late but fine")

    assert _ok(_jobs(worker))["jobs"] == []
    assert _by_id(other_worker)[request["id"]]["rating"] == rating


def test_each_worker_sees_only_their_own_ratings(customer, worker, other_worker):
    mine = _completed(customer, worker)
    theirs = _completed(customer, other_worker)
    my_rating = _rate(customer, mine, 5, "Mine")
    their_rating = _rate(customer, theirs, 1, "Theirs")

    mine_jobs, their_jobs = _ok(_jobs(worker)), _ok(_jobs(other_worker))

    assert [job["rating"] for job in mine_jobs["jobs"]] == [my_rating]
    assert [job["rating"] for job in their_jobs["jobs"]] == [their_rating]
    assert "Theirs" not in _jobs(worker).get_data(as_text=True)


# ---------------------------------------------------------------------------
# Authorization
# ---------------------------------------------------------------------------

def test_job_history_needs_a_signed_in_worker(app, customer, worker):
    _rate(customer, _completed(customer, worker), 5, "Great work")
    anonymous = app.test_client().get(f"{WORKERS}/{worker[1]['id']}/jobs")
    assert (anonymous.status_code, anonymous.get_json()) == (401, NOT_AUTHENTICATED)
    assert anonymous.headers["Cache-Control"] == "no-store"
    # The customer who gave the rating cannot read it through the worker's history.
    wrong_role = customer[0].get(f"{WORKERS}/{worker[1]['id']}/jobs")
    _error(wrong_role, 403, "wrong_role")
    assert "Great work" not in wrong_role.get_data(as_text=True)


def test_another_workers_history_is_the_404_an_unknown_one_gets(customer, worker, other_worker):
    _rate(customer, _completed(customer, worker), 5, "Great work")
    foreign = _jobs(other_worker, worker_id=worker[1]["id"])
    unknown_id = str(uuid.uuid4())
    unknown = _jobs(other_worker, worker_id=unknown_id)
    _error(foreign, 404, "worker_not_found")
    _error(unknown, 404, "worker_not_found")
    assert foreign.get_json()["message"].replace(worker[1]["id"], "<id>") == unknown.get_json()["message"].replace(unknown_id, "<id>")
    assert "Great work" not in foreign.get_data(as_text=True)


def test_reading_the_history_writes_nothing(customer, worker, db_path):
    _rate(customer, _completed(customer, worker), 4)
    before = _snapshot(db_path)
    _jobs(worker)
    assert _snapshot(db_path) == before


# ---------------------------------------------------------------------------
# Nothing else changes: lifecycle, ledger, M6 report, M8 disclosure
# ---------------------------------------------------------------------------

def _report(db_path):
    with closing(outcomes.open_read_only(db_path)) as conn:
        return outcomes.build_report(conn, now=REPORT_TIME)


def test_a_rating_changes_no_worker_facing_state_but_the_history_rating(customer, worker, db_path):
    client, worker_client, worker_id = customer[0], worker[0], worker[1]["id"]
    completed = _completed(customer, worker)
    in_progress = _accepted(customer, worker)
    paths = {
        "request": f"{REQUESTS}/{completed['id']}",
        "assignment": f"{REQUESTS}/{completed['id']}/assignment",
        "in_progress_assignment": f"{REQUESTS}/{in_progress['id']}/assignment",
    }
    worker_paths = {
        "inbox": f"{WORKERS}/{worker_id}/service-requests",
        "completed_customer": f"{WORKERS}/{worker_id}/service-requests/{completed['id']}/customer",
        "in_progress_customer": f"{WORKERS}/{worker_id}/service-requests/{in_progress['id']}/customer",
    }

    def observe():
        with db.transaction(db_path) as conn:
            events = [db.list_service_request_events(conn, r["id"]) for r in (completed, in_progress)]
        return {
            "events": events, "report": _report(db_path),
            **{name: (r.status_code, r.get_json()) for name, r in ((n, client.get(p)) for n, p in paths.items())},
            **{name: (r.status_code, r.get_json()) for name, r in ((n, worker_client.get(p)) for n, p in worker_paths.items())},
        }

    before = observe()
    _rate(customer, completed, 5, "Great work")
    after = observe()

    assert after == before
    assert before["request"][1]["status"] == "COMPLETED"
    # M8: a completed job discloses nothing either way; the job in progress still does.
    assert before["assignment"][1]["contact_unavailable_reason"] == "job_closed"
    assert before["completed_customer"][0] == 409
    assert before["in_progress_assignment"][1]["contact_phone"] == worker[1]["phone"]
    assert before["in_progress_customer"][1]["customer_name"] == customer[1]["name"]


# ---------------------------------------------------------------------------
# Recommendations ignore ratings
# ---------------------------------------------------------------------------

def _recommend(customer, request, db_path):
    age_recommendation_sets(db_path, request["id"])
    body = _ok(customer[0].post(f"{REQUESTS}/{request['id']}/recommendations"), status=(201,))
    with db.transaction(db_path) as conn:
        rows = db.get_recommendation_rows(conn, body["recommendation_set"]["id"])
    return [(row["worker_id"], row["rank"], row["score"]) for row in rows]


def test_ratings_change_no_recommendation_or_feature(customer, other_customer, worker, other_worker, ranker, db_path, monkeypatch):
    """Both workers have completed jobs; rating them -- the best worker
    badly, the other well -- changes neither the ranking nor a single
    feature value, and the feature pipeline still gets an empty history."""
    seen_histories = []
    build = recommender.build_candidate_feature_frame

    def recording_build(feature_set, context):
        seen_histories.append(context.interactions.copy())
        return build(feature_set, context)

    monkeypatch.setattr(recommender, "build_candidate_feature_frame", recording_build)
    rated_jobs = [_completed(customer, worker), _completed(other_customer, other_worker)]
    open_request = _new_request(customer, "Fan needs replacing")

    before = _recommend(customer, open_request, db_path)
    _rate(customer, rated_jobs[0], 1, "Poor")
    _rate(other_customer, rated_jobs[1], 5, "Excellent")
    after = _recommend(customer, open_request, db_path)

    assert {worker_id for worker_id, *_ in before} >= {worker[1]["id"], other_worker[1]["id"]}
    assert after == before
    assert len(ranker.frames) == 2
    pd.testing.assert_frame_equal(ranker.frames[1], ranker.frames[0])
    assert len(seen_histories) == 2
    for history in seen_histories:
        assert history.empty
        pd.testing.assert_frame_equal(history, recommender.empty_history())
