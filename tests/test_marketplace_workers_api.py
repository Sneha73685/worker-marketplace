"""
Worker profile API (/api/marketplace/workers), against a temporary
marketplace database -- never the developer's instance/marketplace.db.

POST /workers is DEVELOPMENT-ONLY (MARKETPLACE_DEV_ENDPOINTS=1, set by the
`client` fixture here): it creates an account-less profile. GET and PATCH
/workers/<id> are the signed-in worker's own profile only -- the `worker`
fixture is a real account and `client` acts as it. Cross-worker
authorization: test_marketplace_worker_authorization.py.
"""

import sqlite3
import uuid

import pytest

from marketplace import db

WORKERS = "/api/marketplace/workers"

PROFILE_FIELDS = {
    "id", "name", "phone", "zone_id", "service_radius_km", "category_id", "years_experience", "price", "bio",
    "verification_status", "availability", "skills", "created_at",
}


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "marketplace.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(path))
    return path


@pytest.fixture
def client(db_path, monkeypatch):
    from demo.app import app
    from marketplace.routes import DEV_ENDPOINTS_ENV
    monkeypatch.setenv(DEV_ENDPOINTS_ENV, "1")  # POST /workers is development-only
    return app.test_client()


def _body(**overrides):
    body = {
        "name": "Ravi Kumar", "phone": "9800000001", "zone_id": "jayanagar", "service_radius_km": 8,
        "category_id": "plumbing", "years_experience": 6, "price": 400,
    }
    for key, value in overrides.items():
        if value is _DROP:
            body.pop(key)
        else:
            body[key] = value
    return body


_DROP = object()


def _signed_up(client, worker_accounts, **overrides):
    """A worker account with _body's profile (its own login phone); `client` acts as it."""
    profile = {k: v for k, v in _body(**overrides).items() if k != "phone"}
    return worker_accounts.sign_up(client, **profile)


@pytest.fixture
def worker(client, worker_accounts):
    """A signed-in worker: `client` acts as it."""
    return _signed_up(client, worker_accounts, bio="Leaks and fittings.", skills=["plumbing_leak_repair"])


def _assert_error(response, status, error):
    assert response.status_code == status, response.get_json()
    body = response.get_json()
    assert body["error"] == error and body["message"]
    return body


# ---------------------------------------------------------------------------
# CREATE
# ---------------------------------------------------------------------------

def test_create_valid_worker(client, db_path):
    response = client.post(WORKERS, json=_body(bio="Twenty years of pipes."))
    assert response.status_code == 201
    worker = response.get_json()
    assert set(worker) == PROFILE_FIELDS
    assert worker | {"id": None, "created_at": None} == {
        "id": None, "name": "Ravi Kumar", "phone": "9800000001", "zone_id": "jayanagar", "service_radius_km": 8.0,
        "category_id": "plumbing", "years_experience": 6, "price": 400, "bio": "Twenty years of pipes.",
        "verification_status": "unverified", "availability": "available", "skills": [], "created_at": None,
    }
    assert response.headers["Location"] == f"{WORKERS}/{worker['id']}"
    assert db_path.exists()


def test_create_generates_uuid_server_side(client):
    first, second = (client.post(WORKERS, json=_body()).get_json() for _ in range(2))
    assert uuid.UUID(first["id"]).version == 4
    assert first["id"] != second["id"]


def test_create_defaults(client):
    worker = client.post(WORKERS, json=_body()).get_json()
    assert worker["availability"] == "available"
    assert worker["verification_status"] == "unverified"
    assert worker["skills"] == []
    assert worker["bio"] is None


def test_create_with_explicit_optional_fields(client):
    worker = client.post(WORKERS, json=_body(availability="unavailable", verification_status="unverified", skills=[])).get_json()
    assert worker["availability"] == "unavailable"
    assert worker["verification_status"] == "unverified"


def test_create_with_multiple_skills_sorted_and_deduplicated(client):
    skills = ["plumbing_water_heater", "plumbing_drainage", "plumbing_drainage"]
    worker = client.post(WORKERS, json=_body(skills=skills)).get_json()
    assert worker["skills"] == ["plumbing_drainage", "plumbing_water_heater"]


def test_create_with_bridge_skills(client):
    skills = ["bridge_basic_plumbing_fixture_work", "plumbing_leak_repair", "bridge_general_handyman"]
    response = client.post(WORKERS, json=_body(skills=skills))
    assert response.status_code == 201
    assert response.get_json()["skills"] == sorted(skills)


@pytest.mark.parametrize("overrides", [
    {"category_id": "astrology"},
    {"category_id": None},
    {"zone_id": "atlantis"},
    {"skills": ["plumbing_teleportation"]},
    {"skills": ["bridge_basic_teleportation"]},
    {"skills": ["crosscutting_safety"]},
    {"skills": ["plumbing"]},
    {"skills": "plumbing_drainage"},
    {"skills": [1, 2]},
    {"skills": None},
    {"years_experience": -1},
    {"years_experience": 2.5},
    {"years_experience": "5"},
    {"price": -100},
    {"price": 0},
    {"price": True},
    {"price": None},
    {"service_radius_km": 0},
    {"service_radius_km": -4},
    {"service_radius_km": "8"},
    {"availability": "busy"},
    {"availability": None},
    {"verification_status": "pending"},
    {"name": ""},
    {"name": "   "},
    {"phone": 9800000001},
    {"bio": 42},
], ids=lambda o: "-".join(f"{k}={v!r}" for k, v in o.items()))
def test_create_rejects_invalid_data(client, overrides):
    _assert_error(client.post(WORKERS, json=_body(**overrides)), 400, "invalid_field")


def test_create_rejects_self_verification(client):
    _assert_error(client.post(WORKERS, json=_body(verification_status="verified")), 400, "read_only_field")


@pytest.mark.parametrize("field", ["id", "created_at"])
def test_create_rejects_client_set_system_fields(client, field):
    _assert_error(client.post(WORKERS, json=_body(**{field: "x"})), 400, "read_only_field")


def test_create_rejects_unknown_fields(client):
    _assert_error(client.post(WORKERS, json=_body(rating=5)), 400, "unknown_field")


@pytest.mark.parametrize("field", ["name", "phone", "zone_id", "service_radius_km", "category_id", "years_experience", "price"])
def test_create_rejects_missing_required_field(client, field):
    body = _assert_error(client.post(WORKERS, json=_body(**{field: _DROP})), 400, "missing_fields")
    assert field in body["message"]


@pytest.mark.parametrize("field", ["name", "bio"])
def test_create_rejects_text_that_is_not_valid_unicode(client, db_path, field):
    # An unpaired UTF-16 surrogate: valid JSON, not storable as UTF-8 text.
    raw = client.application.json.dumps(_body(**{field: "SURROGATE-HERE"})).replace("SURROGATE-HERE", "text \\ud800")
    body = _assert_error(client.post(WORKERS, data=raw, content_type="application/json"), 400, "invalid_field")
    assert field in body["message"]
    if db_path.exists():
        with db.transaction(db_path) as conn:
            assert db.list_workers(conn) == []


def test_create_accepts_non_ascii_text(client):
    response = client.post(WORKERS, json=_body(name="रवि कुमार", bio="Plumber — 20 yrs 🔧"))
    assert response.status_code == 201
    assert (response.get_json()["name"], response.get_json()["bio"]) == ("रवि कुमार", "Plumber — 20 yrs 🔧")


def test_invalid_create_writes_nothing(client, db_path):
    client.post(WORKERS, json=_body(skills=["not_a_skill"]))
    if db_path.exists():
        with db.transaction(db_path) as conn:
            assert db.list_workers(conn) == []


@pytest.mark.parametrize("flag", [None, "0", "true", " 1"])
def test_create_is_development_only(client, db_path, monkeypatch, flag):
    from marketplace.routes import DEV_ENDPOINTS_ENV
    if flag is None:
        monkeypatch.delenv(DEV_ENDPOINTS_ENV)
    else:
        monkeypatch.setenv(DEV_ENDPOINTS_ENV, flag)
    response = client.post(WORKERS, json=_body())
    assert (response.status_code, response.get_json()) == (
        404, {"error": "not_found", "message": f"{WORKERS} is not available"},
    )
    assert response.headers["Cache-Control"] == "no-store"
    assert not db_path.exists()  # refused before the database is opened


# ---------------------------------------------------------------------------
# GET
# ---------------------------------------------------------------------------

def test_get_own_worker(client, worker, db_path):
    response = client.get(f"{WORKERS}/{worker['id']}")
    assert response.status_code == 200
    assert set(response.get_json()) == PROFILE_FIELDS  # the full profile, phone included, to its owner
    with db.transaction(db_path) as conn:
        assert response.get_json() == db.get_worker(conn, worker["id"])


def test_get_returns_sorted_skills(client, worker_accounts):
    created = _signed_up(client, worker_accounts, skills=["plumbing_water_heater", "bridge_general_handyman"])
    assert client.get(f"{WORKERS}/{created['id']}").get_json()["skills"] == ["bridge_general_handyman", "plumbing_water_heater"]


@pytest.mark.parametrize("worker_id", [str(uuid.uuid4()), "worker_000017", "not-a-uuid"])
def test_get_unknown_worker(client, worker, worker_id):
    _assert_error(client.get(f"{WORKERS}/{worker_id}"), 404, "worker_not_found")


# ---------------------------------------------------------------------------
# PATCH
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("field", "value"), [
    ("name", "Ravi K."),
    ("phone", "9811111111"),
    ("zone_id", "whitefield"),
    ("service_radius_km", 12.5),
    ("category_id", "carpentry"),
    ("years_experience", 0),
    ("price", 1),
    ("bio", "Now also does carpentry."),
    ("bio", None),
    ("availability", "unavailable"),
])
def test_patch_each_mutable_field(client, worker, field, value):
    response = client.patch(f"{WORKERS}/{worker['id']}", json={field: value})
    assert response.status_code == 200
    updated = response.get_json()
    assert updated[field] == value
    assert {k: v for k, v in updated.items() if k != field} == {k: v for k, v in worker.items() if k != field}
    assert client.get(f"{WORKERS}/{worker['id']}").get_json() == updated


def test_patch_multiple_fields(client, worker):
    changes = {"price": 650, "availability": "unavailable", "zone_id": "hebbal", "years_experience": 7}
    updated = client.patch(f"{WORKERS}/{worker['id']}", json=changes).get_json()
    assert {k: updated[k] for k in changes} == changes
    assert updated["name"] == worker["name"]


def test_patch_replaces_skills(client, worker):
    updated = client.patch(f"{WORKERS}/{worker['id']}", json={"skills": ["plumbing_drainage", "plumbing_pipe_fitting"]}).get_json()
    assert updated["skills"] == ["plumbing_drainage", "plumbing_pipe_fitting"]


def test_patch_clears_skills(client, worker):
    assert client.patch(f"{WORKERS}/{worker['id']}", json={"skills": []}).get_json()["skills"] == []


def test_patch_bridge_skills(client, worker):
    updated = client.patch(f"{WORKERS}/{worker['id']}", json={"skills": ["bridge_basic_electrical_fault_finding"]}).get_json()
    assert updated["skills"] == ["bridge_basic_electrical_fault_finding"]


def test_patch_without_skills_keeps_them(client, worker):
    assert client.patch(f"{WORKERS}/{worker['id']}", json={"price": 1}).get_json()["skills"] == worker["skills"]


def test_patch_unknown_worker(client, worker):
    _assert_error(client.patch(f"{WORKERS}/{uuid.uuid4()}", json={"price": 1}), 404, "worker_not_found")


def test_patch_empty_body_is_rejected(client, worker):
    _assert_error(client.patch(f"{WORKERS}/{worker['id']}", json={}), 400, "empty_update")


@pytest.mark.parametrize("changes", [
    {"price": -1},
    {"price": 0},
    {"zone_id": "atlantis"},
    {"category_id": "astrology"},
    {"skills": ["not_a_skill"]},
    {"skills": None},
    {"availability": "busy"},
    {"service_radius_km": 0},
    {"name": ""},
    {"price": 500, "skills": ["plumbing_drainage", "not_a_skill"]},
])
def test_invalid_patch_changes_nothing(client, worker, changes):
    _assert_error(client.patch(f"{WORKERS}/{worker['id']}", json=changes), 400, "invalid_field")
    assert client.get(f"{WORKERS}/{worker['id']}").get_json() == worker


@pytest.mark.parametrize("value", ["verified", "unverified"])
def test_patch_cannot_set_verification_status(client, worker, value):
    _assert_error(client.patch(f"{WORKERS}/{worker['id']}", json={"verification_status": value}), 400, "read_only_field")
    _assert_error(
        client.patch(f"{WORKERS}/{worker['id']}", json={"price": 1, "verification_status": value}), 400, "read_only_field",
    )
    assert client.get(f"{WORKERS}/{worker['id']}").get_json() == worker


@pytest.mark.parametrize("field", ["id", "created_at"])
def test_patch_cannot_set_system_fields(client, worker, field):
    _assert_error(client.patch(f"{WORKERS}/{worker['id']}", json={field: "x"}), 400, "read_only_field")


def test_patch_rejects_unknown_fields(client, worker):
    _assert_error(client.patch(f"{WORKERS}/{worker['id']}", json={"rating": 5}), 400, "unknown_field")


def test_failed_skill_replacement_rolls_back_whole_update(client, worker, monkeypatch):
    def fail_after_delete(connection, worker_id, skills):
        connection.execute("DELETE FROM worker_skill WHERE worker_id = ?", (worker_id,))
        raise sqlite3.OperationalError("database disk image is malformed: table worker_skill")

    with monkeypatch.context() as patch:  # scoped: the temporary DB path must stay set
        patch.setattr(db, "_replace_worker_skills", fail_after_delete)
        response = client.patch(f"{WORKERS}/{worker['id']}", json={"price": 999, "skills": ["plumbing_drainage"]})
    body = _assert_error(response, 500, "internal_error")
    assert "worker_skill" not in body["message"] and "malformed" not in body["message"]

    assert client.get(f"{WORKERS}/{worker['id']}").get_json() == worker


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("method", "path_kind", "allowed"), [
    ("GET", "collection", "POST"),
    ("PUT", "collection", "POST"),
    ("PATCH", "collection", "POST"),
    ("DELETE", "collection", "POST"),
    ("POST", "item", "GET, PATCH"),
    ("PUT", "item", "GET, PATCH"),
    ("DELETE", "item", "GET, PATCH"),
    ("POST", "health", "GET"),
    ("DELETE", "health", "GET"),
])
def test_unsupported_methods_return_405(client, worker, method, path_kind, allowed):
    path = {"collection": WORKERS, "item": f"{WORKERS}/{worker['id']}", "health": "/api/marketplace/health"}[path_kind]
    response = client.open(path, method=method)
    _assert_error(response, 405, "method_not_allowed")
    assert response.headers["Allow"] == allowed


@pytest.mark.parametrize("data", ["{not json", "", "[1, 2]", '"a string"', "null"])
def test_malformed_json_returns_400(client, worker, data):
    _assert_error(client.post(WORKERS, data=data, content_type="application/json"), 400, "malformed_request")
    _assert_error(
        client.patch(f"{WORKERS}/{worker['id']}", data=data, content_type="application/json"), 400, "malformed_request",
    )


def test_non_json_content_type_returns_400(client):
    _assert_error(client.post(WORKERS, data="name=Ravi", content_type="application/x-www-form-urlencoded"), 400, "malformed_request")


def test_unknown_marketplace_route_returns_404(client):
    assert client.get("/api/marketplace/payments").status_code == 404
    assert client.get(f"{WORKERS}/x/history").status_code == 404
