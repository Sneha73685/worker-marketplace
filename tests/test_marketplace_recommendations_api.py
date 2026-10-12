"""
Recommendation API (/api/marketplace/service-requests/<id>/recommendations),
against a temporary marketplace database. Most tests install a stub ranker
through the same `install_recommender` hook demo/app.py uses; one test uses
the research context's real M10.
"""

import json
import math
import re
import sqlite3
import uuid
from pathlib import Path

import numpy as np
import pytest

from conftest import age_recommendation_sets
from marketplace import db, lifecycle
from marketplace.recommender import request_snapshot
from marketplace.routes import RECOMMENDER_CONFIG_KEY, install_recommender

REPO_ROOT = Path(__file__).resolve().parent.parent
CUSTOMERS = "/api/marketplace/customers"
REQUESTS = "/api/marketplace/service-requests"
PRICE_STATE = {"category_medians": {"electrical": 500.0}, "global_median": 550.0}
STUB_MODEL_VERSION = "stub-ranker/test"

# Nothing model-side may reach a customer: scores, any of the nine M10
# features, the fitted price fallback, or the raw request snapshot.
FORBIDDEN_RESPONSE_KEYS = {
    "score", "scores", "features", "fitted_price_state", "request_snapshot", "distance_ratio", "category_match",
    "lexical_overlap", "price_fit", "verification_flag", "smoothed_reputation", "completion_rate",
    "contact_booking_conversion", "probability", "booking_probability",
}


class StubRanker:
    """Score = the years_experience feature (log1p(years)), unless overridden
    per worker id."""

    def __init__(self):
        self.calls = 0
        self.overrides = {}

    def score(self, frame):
        self.calls += 1
        return np.array([self.overrides.get(w, float(y)) for w, y in zip(frame["worker_id"], frame["years_experience"])])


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
def client(app, db_path):
    return app.test_client()


@pytest.fixture
def ranker(app):
    from marketplace.validation import TAXONOMY_PATH, ZONES_PATH
    import yaml

    stub = StubRanker()
    install_recommender(
        app, ranker=stub, fitted_price_state=PRICE_STATE, detour_factor=1.3,
        taxonomy=yaml.safe_load(TAXONOMY_PATH.read_text()), zones=yaml.safe_load(ZONES_PATH.read_text()),
        model_version=STUB_MODEL_VERSION,
    )
    return stub


@pytest.fixture
def no_recommender(app):
    install_recommender(app)


def _post(client, path, body):
    response = client.post(path, json=body)
    assert response.status_code == 201, response.get_json()
    return response.get_json()


def _worker(client, **overrides):
    """A pool worker: an account-less profile written straight to the test
    database (POST /workers is development-only; these workers never act)."""
    body = {
        "name": "Ravi", "phone": "9800000001", "zone_id": "koramangala", "service_radius_km": 8,
        "category_id": "electrical", "years_experience": 5, "price": 400,
    } | overrides
    with db.transaction() as conn:
        return db.create_worker(conn, **body)


def _edit_worker(worker_id, **changes):
    """A worker's own profile edit, made directly (worker authorization is
    tested in test_marketplace_worker_authorization.py)."""
    with db.transaction() as conn:
        return db.update_worker(conn, worker_id, **changes)


@pytest.fixture
def customer(client, customer_accounts):
    """A signed-in customer: `client` acts as it."""
    return customer_accounts.sign_up(client)


@pytest.fixture
def open_request(client, customer):
    return _post(client, REQUESTS, {
        "customer_id": customer["id"], "description": "Ceiling fan sparks", "zone_id": "koramangala",
        "category_id": "electrical", "budget": 500,
    })


def _recs(request_id):
    return f"{REQUESTS}/{request_id}/recommendations"


def _assert_error(response, status, error):
    assert response.status_code == status, response.get_json()
    body = response.get_json()
    assert body["error"] == error and body["message"]
    return body


def _all_keys(value) -> set:
    if isinstance(value, dict):
        return set(value) | set().union(*(_all_keys(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(_all_keys(v) for v in value)) if value else set()
    return set()


def _sets(db_path, request_id):
    with db.transaction(db_path) as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM recommendation_set WHERE request_id = ? ORDER BY rowid", (request_id,))]


def _rows(db_path, set_id):
    with db.transaction(db_path) as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM recommendation WHERE set_id = ? ORDER BY rank", (set_id,))]


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def test_generate_recommendations(client, ranker, open_request):
    senior = _worker(client, years_experience=12, name="Senior")
    junior = _worker(client, years_experience=2, name="Junior")
    _worker(client, category_id="plumbing")  # filtered out by category

    response = client.post(_recs(open_request["id"]))
    assert response.status_code == 201
    assert response.headers["Location"] == _recs(open_request["id"])
    body = response.get_json()

    assert set(body) == {"request", "recommendation_set", "workers"}
    assert body["request"] == client.get(f"{REQUESTS}/{open_request['id']}").get_json()
    assert set(body["recommendation_set"]) == {"id", "model_version", "generated_at", "candidate_count"}
    assert body["recommendation_set"]["model_version"] == STUB_MODEL_VERSION
    assert body["recommendation_set"]["candidate_count"] == 2
    assert uuid.UUID(body["recommendation_set"]["id"])
    assert body["recommendation_set"]["generated_at"].endswith("+00:00")
    assert [(w["rank"], w["worker"]["id"]) for w in body["workers"]] == [(1, senior["id"]), (2, junior["id"])]
    assert ranker.calls == 1


def test_worker_profiles_come_from_the_marketplace(client, ranker, open_request):
    worker = _worker(client, bio="Wiring", skills=["electrical_wiring"])
    body = client.post(_recs(open_request["id"])).get_json()
    with db.transaction() as conn:
        profile = db.get_worker(conn, worker["id"])
    public = {
        "id", "name", "zone_id", "service_radius_km", "category_id", "years_experience", "price", "bio",
        "verification_status", "availability", "skills",
    }
    assert body["workers"] == [{"rank": 1, "worker": {k: v for k, v in profile.items() if k in public}}]


def test_no_scores_or_model_internals_reach_the_customer(client, ranker, open_request):
    _worker(client)
    _worker(client, zone_id="hsr_layout")
    body = client.post(_recs(open_request["id"])).get_json()
    assert not _all_keys(body) & FORBIDDEN_RESPONSE_KEYS
    assert not _all_keys(client.get(_recs(open_request["id"])).get_json()) & FORBIDDEN_RESPONSE_KEYS


def test_set_and_rows_are_persisted(client, ranker, open_request, db_path):
    workers = [_worker(client, years_experience=y) for y in (3, 9, 6)]
    body = client.post(_recs(open_request["id"])).get_json()

    [stored] = _sets(db_path, open_request["id"])
    assert stored["id"] == body["recommendation_set"]["id"]
    assert stored["model_version"] == STUB_MODEL_VERSION
    assert stored["generated_at"] == body["recommendation_set"]["generated_at"]
    assert stored["candidate_count"] == 3

    rows = _rows(db_path, stored["id"])
    by_years = {w["id"]: w["years_experience"] for w in workers}
    # The stub scores the frozen years_experience feature, log1p(years).
    assert [(r["rank"], by_years[r["worker_id"]]) for r in rows] == [(1, 9), (2, 6), (3, 3)]
    assert [r["score"] for r in rows] == pytest.approx([math.log1p(9), math.log1p(6), math.log1p(3)])


def test_request_snapshot_is_what_the_recommender_saw(client, ranker, open_request, db_path):
    _worker(client)
    body = client.post(_recs(open_request["id"])).get_json()
    [stored] = _sets(db_path, open_request["id"])
    snapshot = json.loads(stored["request_snapshot"])
    assert stored["request_snapshot"] == request_snapshot(open_request, body["recommendation_set"]["generated_at"])
    assert set(snapshot) == {"task_id", "customer_id", "zone_id", "declared_category", "free_text", "urgency", "budget", "posted_at"}
    assert snapshot["task_id"] == open_request["id"]
    assert snapshot["posted_at"] == body["recommendation_set"]["generated_at"]
    assert snapshot["budget"] == 500.0


def test_only_available_workers_participate(client, ranker, open_request):
    available = _worker(client, years_experience=1)
    away = _worker(client, years_experience=30)
    _edit_worker(away["id"], availability="unavailable")
    body = client.post(_recs(open_request["id"])).get_json()
    assert [w["worker"]["id"] for w in body["workers"]] == [available["id"]]
    assert body["recommendation_set"]["candidate_count"] == 1


def test_top_eight_maximum(client, ranker, open_request, db_path):
    for years in range(10):
        _worker(client, years_experience=years)
    body = client.post(_recs(open_request["id"])).get_json()
    assert [w["rank"] for w in body["workers"]] == list(range(1, 9))
    assert [w["worker"]["years_experience"] for w in body["workers"]] == list(range(9, 1, -1))
    assert body["recommendation_set"]["candidate_count"] == 10
    assert len(_rows(db_path, body["recommendation_set"]["id"])) == 8


def test_no_candidates_is_a_successful_empty_result(client, ranker, open_request, db_path):
    _worker(client, category_id="painting")
    response = client.post(_recs(open_request["id"]))
    assert response.status_code == 201
    body = response.get_json()
    assert body["workers"] == []
    assert body["recommendation_set"]["candidate_count"] == 0
    assert ranker.calls == 0
    [stored] = _sets(db_path, open_request["id"])
    assert _rows(db_path, stored["id"]) == []
    assert client.get(_recs(open_request["id"])).get_json() == body


def test_repeated_post_creates_a_new_set(client, ranker, open_request, db_path):
    first_worker = _worker(client, years_experience=4)
    first = client.post(_recs(open_request["id"])).get_json()
    newcomer = _worker(client, years_experience=8)
    age_recommendation_sets(db_path, open_request["id"])  # past the per-request cooldown
    second = client.post(_recs(open_request["id"])).get_json()

    assert first["recommendation_set"]["id"] != second["recommendation_set"]["id"]
    assert [s["id"] for s in _sets(db_path, open_request["id"])] == [first["recommendation_set"]["id"], second["recommendation_set"]["id"]]
    assert [w["worker"]["id"] for w in first["workers"]] == [first_worker["id"]]
    assert [w["worker"]["id"] for w in second["workers"]] == [newcomer["id"], first_worker["id"]]


def test_search_again_after_an_empty_set_appends_a_new_set(client, ranker, open_request, db_path):
    # The frontend's "Search again": POST after an empty result, once a
    # matching worker has joined. The empty set stays stored; GET serves the
    # new one and never re-ranks.
    empty = client.post(_recs(open_request["id"]), json={})
    assert empty.status_code == 201, empty.get_json()
    empty = empty.get_json()
    assert empty["workers"] == []
    joined = _worker(client)
    age_recommendation_sets(db_path, open_request["id"])  # past the per-request cooldown
    again = client.post(_recs(open_request["id"]), json={})
    assert again.status_code == 201
    again = again.get_json()

    assert again["recommendation_set"]["id"] != empty["recommendation_set"]["id"]
    assert [w["worker"]["id"] for w in again["workers"]] == [joined["id"]]
    stored = _sets(db_path, open_request["id"])
    assert [s["id"] for s in stored] == [empty["recommendation_set"]["id"], again["recommendation_set"]["id"]]
    assert _rows(db_path, stored[0]["id"]) == []
    calls = ranker.calls
    assert client.get(_recs(open_request["id"])).get_json() == again
    assert ranker.calls == calls


def test_frontend_style_post_generates_without_cors_headers(client, ranker, open_request):
    # What frontend/src/lib/api/marketplace.ts sends through the Vite proxy:
    # `{}` as application/json, with the browser's Origin and Fetch Metadata
    # (Sec-Fetch-Site: same-origin) headers.
    _worker(client)
    response = client.post(
        _recs(open_request["id"]), json={}, headers={"Origin": "http://localhost:5173", "Sec-Fetch-Site": "same-origin"},
    )
    assert response.status_code == 201, response.get_json()
    assert len(response.get_json()["workers"]) == 1
    assert "Access-Control-Allow-Origin" not in response.headers


def test_edited_request_is_reflected_in_the_next_set(client, ranker, open_request, db_path):
    _worker(client)
    client.post(_recs(open_request["id"]))
    client.patch(f"{REQUESTS}/{open_request['id']}", json={"budget": None, "category_id": None})
    age_recommendation_sets(db_path, open_request["id"])  # past the per-request cooldown
    client.post(_recs(open_request["id"]))
    snapshots = [json.loads(s["request_snapshot"]) for s in _sets(db_path, open_request["id"])]
    assert [(s["budget"], s["declared_category"]) for s in snapshots] == [(500.0, "electrical"), (None, None)]


# ---------------------------------------------------------------------------
# Atomic persistence
# ---------------------------------------------------------------------------

def test_failed_row_write_leaves_no_half_created_set(client, ranker, open_request, db_path, monkeypatch):
    _worker(client)
    _worker(client, zone_id="hsr_layout")

    def write_one_then_fail(conn, set_id, ranked):
        conn.execute(
            "INSERT INTO recommendation (set_id, worker_id, rank, score) VALUES (?, ?, ?, ?)",
            (set_id, ranked[0]["worker_id"], ranked[0]["rank"], ranked[0]["score"]),
        )
        raise sqlite3.OperationalError("disk I/O error in table recommendation")

    with monkeypatch.context() as patch:  # scoped: the temporary DB path must stay set
        patch.setattr(db, "create_recommendation_rows", write_one_then_fail)
        body = _assert_error(client.post(_recs(open_request["id"])), 500, "internal_error")
    assert "recommendation" not in body["message"]

    assert _sets(db_path, open_request["id"]) == []
    with db.transaction(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM recommendation").fetchone()[0] == 0
    _assert_error(client.get(_recs(open_request["id"])), 404, "recommendation_not_found")


def test_db_layer_set_and_rows_are_atomic(db_path, client, open_request):
    worker = _worker(client)
    with db.transaction(db_path) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            db.create_recommendation_set(
                conn, request_id=open_request["id"], model_version="m", generated_at="2026-10-08T00:00:00+00:00",
                candidate_count=2, request_snapshot="{}",
                ranked=[{"worker_id": worker["id"], "rank": 1, "score": 0.5}, {"worker_id": "no-such-worker", "rank": 2, "score": 0.4}],
            )
        assert db.get_latest_recommendation_set(conn, open_request["id"]) is None


# ---------------------------------------------------------------------------
# GET latest
# ---------------------------------------------------------------------------

def test_get_returns_the_latest_set_without_reranking(client, ranker, open_request, db_path):
    _worker(client)
    client.post(_recs(open_request["id"]))
    _worker(client, years_experience=9)
    age_recommendation_sets(db_path, open_request["id"])  # past the per-request cooldown
    latest = client.post(_recs(open_request["id"])).get_json()
    calls = ranker.calls

    response = client.get(_recs(open_request["id"]))
    assert response.status_code == 200
    assert response.get_json() == latest
    assert ranker.calls == calls


def test_get_keeps_stored_ranks_with_current_profiles(client, ranker, open_request):
    top = _worker(client, years_experience=9)
    second = _worker(client, years_experience=2)
    client.post(_recs(open_request["id"]))
    _edit_worker(top["id"], price=999, availability="unavailable")
    _edit_worker(second["id"], years_experience=40)

    body = client.get(_recs(open_request["id"])).get_json()
    assert [(w["rank"], w["worker"]["id"]) for w in body["workers"]] == [(1, top["id"]), (2, second["id"])]
    assert body["workers"][0]["worker"]["price"] == 999
    assert body["workers"][0]["worker"]["availability"] == "unavailable"


def test_get_works_for_a_request_that_is_no_longer_open(client, ranker, open_request):
    _worker(client)
    generated = client.post(_recs(open_request["id"])).get_json()
    client.post(f"{REQUESTS}/{open_request['id']}/cancel")
    body = client.get(_recs(open_request["id"])).get_json()
    assert body["recommendation_set"] == generated["recommendation_set"]
    assert body["request"]["status"] == "CANCELLED"


def test_get_without_any_recommendations_is_404(client, ranker, open_request):
    _assert_error(client.get(_recs(open_request["id"])), 404, "recommendation_not_found")


def test_get_works_even_when_the_recommender_is_unavailable(client, ranker, open_request, app):
    _worker(client)
    generated = client.post(_recs(open_request["id"])).get_json()
    install_recommender(app)
    assert client.get(_recs(open_request["id"])).get_json() == generated


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["post", "get"])
def test_unknown_request_is_404(client, customer, ranker, method):
    _assert_error(getattr(client, method)(_recs(str(uuid.uuid4()))), 404, "service_request_not_found")


@pytest.mark.parametrize("statuses", [
    (lifecycle.CANCELLED,),
    (lifecycle.REQUESTED,),
    (lifecycle.REQUESTED, lifecycle.ACCEPTED),
    (lifecycle.REQUESTED, lifecycle.ACCEPTED, lifecycle.COMPLETED),
], ids=lambda s: s[-1])
def test_non_open_request_is_409(client, ranker, open_request, db_path, statuses):
    worker = _worker(client)
    with db.transaction(db_path) as conn:
        for status in statuses:
            db.transition_service_request(
                conn, open_request["id"], status, worker_id=worker["id"] if status == lifecycle.REQUESTED else None,
            )
    _assert_error(client.post(_recs(open_request["id"])), 409, "request_not_open")
    assert _sets(db_path, open_request["id"]) == []
    assert ranker.calls == 0


def test_unavailable_recommender_is_503(client, no_recommender, open_request, db_path):
    _worker(client)
    response = client.post(_recs(open_request["id"]))
    assert response.status_code == 503
    assert response.get_json() == {"error": "recommender_unavailable", "message": "The recommendation system is not ready."}
    assert _sets(db_path, open_request["id"]) == []


def test_unknown_or_closed_request_is_reported_before_recommender_readiness(client, no_recommender, open_request):
    _assert_error(client.post(_recs(str(uuid.uuid4()))), 404, "service_request_not_found")
    client.post(f"{REQUESTS}/{open_request['id']}/cancel")
    _assert_error(client.post(_recs(open_request["id"])), 409, "request_not_open")


def test_post_takes_no_body_fields(client, ranker, open_request):
    assert client.post(_recs(open_request["id"]), json={}).status_code == 201
    _assert_error(client.post(_recs(open_request["id"]), json={"limit": 20}), 400, "unknown_field")
    _assert_error(client.post(_recs(open_request["id"]), json={"status": "OPEN"}), 400, "read_only_field")
    _assert_error(
        client.post(_recs(open_request["id"]), data="{bad", content_type="application/json"), 400, "malformed_request",
    )


@pytest.mark.parametrize("method", ["PUT", "PATCH", "DELETE"])
def test_unsupported_methods_return_405(client, ranker, open_request, method):
    response = client.open(_recs(open_request["id"]), method=method)
    _assert_error(response, 405, "method_not_allowed")
    assert response.headers["Allow"] == "GET, POST"


# ---------------------------------------------------------------------------
# The real research context
# ---------------------------------------------------------------------------

def test_research_context_installs_the_trained_ranker_with_its_model_version(app, monkeypatch):
    import demo.app as demo

    monkeypatch.delenv(demo.MARKETPLACE_STRATEGY_ENV, raising=False)  # the default, whatever the shell sets
    demo.reset_context()
    assert app.config.get(RECOMMENDER_CONFIG_KEY) is None
    context = demo.get_context()
    installed = app.config[RECOMMENDER_CONFIG_KEY]

    assert installed.ranker is context.ranker
    assert installed.fitted_price_state is context.fitted_price_state
    assert installed.detour_factor == context.detour_factor
    assert installed.taxonomy is context.taxonomy and installed.zones is context.zones

    meta = json.loads((REPO_ROOT / "data" / "cache" / "worlds" / context.world.world_id / "world_meta.json").read_text())
    assert installed.model_version == (
        f"m10_history_lgbm/world={context.world.world_id}/seed=0/commit={meta['generation_code_commit']}"
    )
    assert re.fullmatch(r"m10_history_lgbm/world=[0-9a-f]{16}/seed=0/commit=[0-9a-f]{40}", installed.model_version)

    demo.reset_context()
    assert app.config.get(RECOMMENDER_CONFIG_KEY) is None
    demo.get_context()


def test_real_m10_recommendations_end_to_end(client, app, open_request, db_path):
    import demo.app as demo

    context = demo.get_context()
    demo.install_recommender(
        app, ranker=context.ranker, fitted_price_state=context.fitted_price_state, detour_factor=context.detour_factor,
        taxonomy=context.taxonomy, zones=context.zones, model_version=demo.marketplace_model_version(context),
    )
    near = _worker(client, years_experience=10, skills=["electrical_wiring"])
    bridge = _worker(client, category_id="appliance_repair", skills=["bridge_basic_electrical_fault_finding"])
    _worker(client, category_id="plumbing")

    body = client.post(_recs(open_request["id"])).get_json()
    assert {w["worker"]["id"] for w in body["workers"]} == {near["id"], bridge["id"]}
    assert body["recommendation_set"]["model_version"] == demo.marketplace_model_version(context)
    assert not _all_keys(body) & FORBIDDEN_RESPONSE_KEYS
    [stored] = _sets(db_path, open_request["id"])
    assert all(0.0 <= r["score"] <= 1.0 for r in _rows(db_path, stored["id"]))
