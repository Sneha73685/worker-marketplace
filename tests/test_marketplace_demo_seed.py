"""
Development demo workers (marketplace/demo_seed.py) and the development-only
GET /api/marketplace/dev/demo-workers, against temporary marketplace
databases. The real-M10 test ranks the seeded workers through the research
context's own trained ranker, exactly as demo/app.py installs it.
"""

import re
import sqlite3
import uuid
from datetime import datetime, timezone

import pytest
import yaml

from marketplace import db, demo_seed
from marketplace.recommender import eligible_worker_ids
from marketplace.routes import DEV_ENDPOINTS_ENV, RECOMMENDER_CONFIG_KEY, PUBLIC_WORKER_FIELDS, install_recommender
from marketplace.validation import TAXONOMY_PATH, ZONES_PATH

TAXONOMY = yaml.safe_load(TAXONOMY_PATH.read_text())
ZONES = yaml.safe_load(ZONES_PATH.read_text())
DETOUR_FACTOR = 1.3  # the demo world's (experiments/m15_capacity_evaluation.py control_world_config)
DEMO_WORKERS_URL = "/api/marketplace/dev/demo-workers"
TABLES = ("customer", "worker", "worker_skill", "service_request", "service_request_idempotency",
          "recommendation_set", "recommendation")

FORBIDDEN_RESPONSE_KEYS = {"phone", "score", "scores", "features", "request_snapshot", "fitted_price_state"}


@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "marketplace.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(path))
    db.init_db()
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
def dev_endpoints(monkeypatch):
    """Opt in to the development endpoints for one test (monkeypatch restores it)."""
    monkeypatch.setenv(DEV_ENDPOINTS_ENV, "1")


def _seed(path=None) -> dict:
    with db.transaction(path, immediate=True) as conn:
        return demo_seed.seed_demo_workers(conn)


def _dump(path) -> dict:
    conn = sqlite3.connect(path)
    try:
        return {table: sorted(conn.execute(f"SELECT * FROM {table}").fetchall()) for table in TABLES}
    finally:
        conn.close()


def _all_keys(value) -> set:
    if isinstance(value, dict):
        return set(value) | set().union(*(_all_keys(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(_all_keys(v) for v in value)) if value else set()
    return set()


def _request(**overrides) -> dict:
    return {
        "id": str(uuid.uuid4()), "customer_id": "c", "description": "Needs doing", "category_id": None,
        "zone_id": "koramangala", "budget": None, "urgency": None,
    } | overrides


def _eligible(request: dict, workers: list) -> set:
    return set(eligible_worker_ids(
        request, workers, detour_factor=DETOUR_FACTOR, taxonomy=TAXONOMY, zones=ZONES, as_of=datetime.now(timezone.utc),
    ))


# ---------------------------------------------------------------------------
# The dataset itself
# ---------------------------------------------------------------------------

def test_demo_profiles_are_fictional_marked_and_valid():
    sub_skills = {s["skill_id"]: s["category_id"] for s in TAXONOMY["sub_skills"]}
    bridges = {b["skill_id"] for b in TAXONOMY["bridge_skills"]}
    zones = {z["zone_id"] for z in ZONES["zones"]}
    categories = {c["category_id"] for c in TAXONOMY["categories"]}

    assert len(demo_seed.DEMO_WORKERS) == len(set(demo_seed.DEMO_WORKER_IDS))
    assert {w["category_id"] for w in demo_seed.DEMO_WORKERS} == categories  # every taxonomy category covered
    for worker in demo_seed.DEMO_WORKERS:
        assert worker["zone_id"] in zones
        assert worker["bio"].startswith(demo_seed.DEMO_BIO_PREFIX)
        assert re.fullmatch(r"000000\d{4}", worker["phone"])
        assert isinstance(worker["service_radius_km"], int) and worker["price"] >= 1
        for skill in worker["skills"]:
            assert skill in bridges or sub_skills[skill] == worker["category_id"]


def test_demo_ids_are_deterministic_uuid5s():
    assert demo_seed.DEMO_WORKER_IDS[0] == demo_seed.demo_worker_id("electrician-koramangala")
    for worker_id in demo_seed.DEMO_WORKER_IDS:
        assert uuid.UUID(worker_id).version == 5


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------

def test_seeding_twice_creates_each_demo_worker_once(db_path):
    first = _seed()
    after_first = _dump(db_path)
    second = _seed()

    assert first == {"created": list(demo_seed.DEMO_WORKER_IDS), "existing": []}
    assert second == {"created": [], "existing": list(demo_seed.DEMO_WORKER_IDS)}
    assert _dump(db_path) == after_first
    assert len(after_first["worker"]) == len(demo_seed.DEMO_WORKERS)


def test_seeded_rows_match_the_dataset_in_any_database(tmp_path):
    paths = [tmp_path / "a.db", tmp_path / "b.db"]
    for path in paths:
        db.init_db(path)
        _seed(path)
    a, b = (_dump(path) for path in paths)
    # Identical except created_at (column 11).
    assert [row[:11] for row in a["worker"]] == [row[:11] for row in b["worker"]]
    assert a["worker_skill"] == b["worker_skill"]

    with db.transaction(paths[0]) as conn:
        for profile in demo_seed.DEMO_WORKERS:
            stored = db.get_worker(conn, profile["id"])
            assert {k: stored[k] for k in profile} == profile | {"skills": sorted(profile["skills"])}


def test_seeding_leaves_existing_records_untouched(db_path):
    with db.transaction() as conn:
        customer = db.create_customer(conn, name="Asha", phone="9800000000", zone_id="koramangala")
        worker = db.create_worker(
            conn, name="Ravi", phone="9800000001", zone_id="koramangala", service_radius_km=8,
            category_id="electrical", years_experience=5, price=400, skills=["electrical_wiring"],
        )
        request = db.create_service_request(conn, customer_id=customer["id"], description="Fan", zone_id="koramangala")
        db.create_recommendation_set(
            conn, request_id=request["id"], model_version="m", generated_at="2026-01-01T00:00:00+00:00",
            candidate_count=1, request_snapshot="{}", ranked=[{"worker_id": worker["id"], "rank": 1, "score": 0.5}],
        )
    before = _dump(db_path)

    _seed()
    after = _dump(db_path)

    for table in TABLES:
        if table in ("worker", "worker_skill"):
            assert set(before[table]) <= set(after[table])
        else:
            assert after[table] == before[table]


def test_seeding_never_overwrites_an_edited_demo_worker(db_path):
    _seed()
    worker_id = demo_seed.DEMO_WORKER_IDS[0]
    with db.transaction() as conn:
        db.update_worker(conn, worker_id, price=999, availability="unavailable")
    edited = _dump(db_path)

    assert _seed()["created"] == []
    assert _dump(db_path) == edited


def test_seed_cli_is_idempotent_and_writes_no_research_data(tmp_path, capsys):
    from tests.test_marketplace_isolation import _snapshot

    before = _snapshot()
    path = tmp_path / "cli.db"
    demo_seed.main(["--allow-demo-data", "--db-path", str(path)])
    demo_seed.main(["--db-path", str(path), "--allow-demo-data"])  # flag order does not matter

    out = capsys.readouterr().out
    assert f"{len(demo_seed.DEMO_WORKERS)} demo workers created, 0 already present" in out
    assert f"0 demo workers created, {len(demo_seed.DEMO_WORKERS)} already present" in out
    assert len(_dump(path)["worker"]) == len(demo_seed.DEMO_WORKERS)
    assert _snapshot() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cli.db"]


def test_seed_refuses_research_data_directories():
    from tests.test_marketplace_isolation import REPO_ROOT

    with pytest.raises(ValueError, match="research data directory"):
        demo_seed.main(["--allow-demo-data", "--db-path", str(REPO_ROOT / "data" / "marketplace.db")])


def _refused(argv, capsys) -> str:
    with pytest.raises(SystemExit) as exit_info:
        demo_seed.main(argv)
    assert exit_info.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    return captured.err


def test_seed_cli_without_the_flag_refuses_and_creates_no_database(tmp_path, capsys):
    path = tmp_path / "cli.db"
    err = _refused(["--db-path", str(path)], capsys)
    assert "--allow-demo-data" in err and "opt-in" in err
    assert list(tmp_path.iterdir()) == []


def test_seed_cli_without_the_flag_leaves_an_existing_database_byte_identical(tmp_path, capsys):
    path = tmp_path / "cli.db"
    db.init_db(path)
    before = path.read_bytes()
    _refused(["--db-path", str(path)], capsys)
    assert path.read_bytes() == before
    assert _dump(path)["worker"] == []


def test_seed_cli_without_the_flag_ignores_marketplace_db_path_too(tmp_path, monkeypatch, capsys):
    path = tmp_path / "env.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(path))
    _refused([], capsys)
    assert not path.exists()


def test_seed_cli_without_the_flag_refuses_before_resolving_the_path(capsys):
    from tests.test_marketplace_isolation import REPO_ROOT

    # The guard comes first: no ValueError from the research-directory check.
    _refused(["--db-path", str(REPO_ROOT / "data" / "marketplace.db")], capsys)


def test_seed_cli_with_the_flag_uses_marketplace_db_path(tmp_path, monkeypatch, capsys):
    path = tmp_path / "env.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(path))
    demo_seed.main(["--allow-demo-data"])
    assert f"{path.resolve()}: {len(demo_seed.DEMO_WORKERS)} demo workers created" in capsys.readouterr().out
    assert sorted(row[0] for row in _dump(path)["worker"]) == sorted(demo_seed.DEMO_WORKER_IDS)


def test_seed_cli_ids_are_the_deterministic_demo_ids_in_every_database(tmp_path):
    first, second = tmp_path / "a.db", tmp_path / "b.db"
    for path in (first, second):
        demo_seed.main(["--allow-demo-data", "--db-path", str(path)])
    ids = [sorted(row[0] for row in _dump(path)["worker"]) for path in (first, second)]
    assert ids[0] == ids[1] == sorted(demo_seed.DEMO_WORKER_IDS)


@pytest.mark.parametrize("argv", [
    ["--allow-demo-data=yes"],          # a switch, not an option with a value
    ["--allow-demo-data", "--unknown"],
    ["--allow-demo-data", "extra"],
    ["--allow-demo-data", "--db-path"],  # --db-path needs a value
])
def test_seed_cli_rejects_malformed_arguments_without_seeding(tmp_path, monkeypatch, capsys, argv):
    path = tmp_path / "env.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(path))
    _refused(argv, capsys)
    assert not path.exists()


def test_seed_cli_help_documents_the_flag(capsys):
    with pytest.raises(SystemExit) as exit_info:
        demo_seed.main(["--help"])
    assert exit_info.value.code == 0
    assert "--allow-demo-data" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Eligibility under the frozen candidate filter
# ---------------------------------------------------------------------------

REPRESENTATIVE_REQUESTS = (
    # (zone, category, at least this many eligible demo workers)
    ("koramangala", "electrical", 2),
    ("malleswaram", "electrical", 1),
    ("marathahalli", "plumbing", 2),
    ("hsr_layout", "plumbing", 1),
    ("jayanagar", "carpentry", 2),
    ("rajajinagar", "carpentry", 1),
    ("indiranagar", "painting", 1),
    ("jayanagar", "painting", 1),
    ("hsr_layout", "cleaning", 2),
    ("koramangala", "appliance_repair", 1),
    ("malleswaram", "appliance_repair", 1),
    ("rajajinagar", None, 3),
)


@pytest.mark.parametrize(("zone_id", "category_id", "minimum"), REPRESENTATIVE_REQUESTS)
def test_representative_requests_have_eligible_demo_workers(db_path, zone_id, category_id, minimum):
    _seed()
    with db.transaction() as conn:
        workers = db.list_workers(conn)
    eligible = _eligible(_request(zone_id=zone_id, category_id=category_id), workers)
    by_id = {w["id"]: w for w in workers}

    assert len(eligible) >= minimum
    assert all(by_id[w]["availability"] == "available" for w in eligible)


def test_bridge_skills_and_unavailability_follow_the_candidate_filter(db_path):
    _seed()
    with db.transaction() as conn:
        workers = db.list_workers(conn)
    unavailable = {w["id"] for w in workers if w["availability"] == "unavailable"}
    assert unavailable  # the dataset keeps one to show the filter

    electrical = _eligible(_request(zone_id="koramangala", category_id="electrical"), workers)
    assert demo_seed.demo_worker_id("appliance-koramangala") in electrical  # bridge_basic_electrical_fault_finding
    carpentry = _eligible(_request(zone_id="jayanagar", category_id="carpentry"), workers)
    assert demo_seed.demo_worker_id("painter-basavanagudi") in carpentry  # bridge_general_handyman
    for zone in ("indiranagar", "koramangala"):
        assert not _eligible(_request(zone_id=zone, category_id="electrical"), workers) & unavailable


# ---------------------------------------------------------------------------
# The real ranking pipeline
# ---------------------------------------------------------------------------

def test_seeded_workers_are_ranked_by_the_real_m10_pipeline(client, app, db_path, customer_accounts):
    import demo.app as demo

    context = demo.get_context()
    install_recommender(
        app, ranker=context.ranker, fitted_price_state=context.fitted_price_state, detour_factor=context.detour_factor,
        taxonomy=context.taxonomy, zones=context.zones, model_version=demo.marketplace_model_version(context),
    )
    _seed()
    customer = customer_accounts.sign_up(client, "Asha", "koramangala")
    request = client.post("/api/marketplace/service-requests", json={
        "customer_id": customer["id"], "description": "Switchboard sparks when the fan is turned on",
        "zone_id": "koramangala", "category_id": "electrical", "budget": 500,
    }).get_json()

    response = client.post(f"/api/marketplace/service-requests/{request['id']}/recommendations")
    body = response.get_json()
    assert response.status_code == 201

    with db.transaction() as conn:
        expected = set(eligible_worker_ids(
            request, db.list_workers(conn), detour_factor=context.detour_factor, taxonomy=context.taxonomy,
            zones=context.zones, as_of=datetime.now(timezone.utc),
        ))
        stored = db.get_latest_recommendation_set(conn, request["id"])
    shown = [entry["worker"]["id"] for entry in body["workers"]]
    assert body["recommendation_set"]["model_version"] == demo.marketplace_model_version(context)
    assert body["recommendation_set"]["candidate_count"] == len(expected) == stored["candidate_count"]
    assert set(shown) == expected and len(shown) >= 2
    # The order is the ranker's own: stored scores descending, ties by worker id.
    assert [r["worker_id"] for r in stored["recommendations"]] == shown
    scores = [r["score"] for r in stored["recommendations"]]
    assert scores == sorted(scores, reverse=True) and all(0.0 <= s <= 1.0 for s in scores)
    assert not _all_keys(body) & FORBIDDEN_RESPONSE_KEYS


# ---------------------------------------------------------------------------
# GET /api/marketplace/dev/demo-workers
# ---------------------------------------------------------------------------

def test_demo_workers_endpoint_is_empty_before_seeding(client, dev_endpoints):
    response = client.get(DEMO_WORKERS_URL)
    assert response.status_code == 200
    assert response.get_json() == {"count": 0, "workers": []}


def test_demo_workers_endpoint_lists_only_seeded_profiles_without_private_fields(client, dev_endpoints):
    real = client.post("/api/marketplace/workers", json={
        "name": "Ravi", "phone": "9800000001", "zone_id": "koramangala", "service_radius_km": 8,
        "category_id": "electrical", "years_experience": 5, "price": 400,
    }).get_json()
    _seed()

    body = client.get(DEMO_WORKERS_URL).get_json()
    assert body["count"] == len(demo_seed.DEMO_WORKERS)
    assert [w["id"] for w in body["workers"]] == list(demo_seed.DEMO_WORKER_IDS)
    assert real["id"] not in {w["id"] for w in body["workers"]}
    for worker in body["workers"]:
        assert set(worker) == set(PUBLIC_WORKER_FIELDS)
    assert not _all_keys(body) & FORBIDDEN_RESPONSE_KEYS


@pytest.mark.parametrize("value", [None, "", "0", "true", "yes", "TRUE", " 1", "1 ", "01"])
def test_demo_workers_endpoint_is_404_unless_explicitly_enabled(app, tmp_path, monkeypatch, value):
    db_file = tmp_path / "marketplace.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(db_file))
    if value is None:
        monkeypatch.delenv(DEV_ENDPOINTS_ENV, raising=False)
    else:
        monkeypatch.setenv(DEV_ENDPOINTS_ENV, value)

    response = app.test_client().get(DEMO_WORKERS_URL)
    assert response.status_code == 404
    body = response.get_json()
    assert body["error"] == "not_found" and "workers" not in body
    assert not db_file.exists(), "a disabled development endpoint must not open the marketplace database"


def test_demo_workers_endpoint_is_404_when_disabled_even_after_seeding(client, monkeypatch):
    _seed()
    monkeypatch.setenv(DEV_ENDPOINTS_ENV, "0")
    response = client.get(DEMO_WORKERS_URL)
    assert response.status_code == 404
    assert not {w for w in demo_seed.DEMO_WORKER_IDS if w in response.get_data(as_text=True)}


def _sign_in_demo_worker(client, worker_id) -> None:
    """Seed the demo accounts and sign `client` in as one, as a developer
    would with the printed credentials."""
    [credential] = [c for c in demo_seed.seed_demo_accounts()["created"] if c["worker_id"] == worker_id]
    response = client.post("/api/marketplace/auth/login", json={"phone": credential["phone"], "password": credential["password"]})
    assert response.status_code == 200, response.get_json()


def test_the_dev_flag_gates_only_the_development_routes(client, monkeypatch, customer_accounts):
    monkeypatch.delenv(DEV_ENDPOINTS_ENV, raising=False)
    assert client.get("/api/marketplace/health").status_code == 200
    _seed()
    _sign_in_demo_worker(client, demo_seed.DEMO_WORKER_IDS[0])  # (customer_accounts: cheap password hashing)
    assert client.get(f"/api/marketplace/workers/{demo_seed.DEMO_WORKER_IDS[0]}").status_code == 200  # its own profile
    # The two development routes are what the flag gates.
    assert client.get(DEMO_WORKERS_URL).status_code == 404
    assert client.post("/api/marketplace/workers", json={}).status_code == 404


def test_demo_workers_endpoint_is_read_only(client):
    for method in ("post", "put", "patch", "delete"):
        response = getattr(client, method)(DEMO_WORKERS_URL)
        assert response.status_code == 405
        assert response.headers["Allow"] == "GET"


def test_post_workers_cannot_choose_an_id(client, dev_endpoints):
    for field in ("id", "worker_id"):
        response = client.post("/api/marketplace/workers", json={
            "name": "Ravi", "phone": "9800000001", "zone_id": "koramangala", "service_radius_km": 8,
            "category_id": "electrical", "years_experience": 5, "price": 400, field: demo_seed.DEMO_WORKER_IDS[0],
        })
        assert response.status_code == 400


def test_a_selected_demo_worker_sees_requests_sent_to_them(client, app, dev_endpoints, customer_accounts):
    import demo.app as demo

    context = demo.get_context()
    install_recommender(
        app, ranker=context.ranker, fitted_price_state=context.fitted_price_state, detour_factor=context.detour_factor,
        taxonomy=context.taxonomy, zones=context.zones, model_version=demo.marketplace_model_version(context),
    )
    _seed()
    # As `python -m marketplace.demo_seed` does: every demo profile gets its
    # account -- without one, a worker could not be requested at all.
    credentials = {c["worker_id"]: c for c in demo_seed.seed_demo_accounts()["created"]}
    customer = customer_accounts.sign_up(client, "Asha", "hsr_layout")
    request = client.post("/api/marketplace/service-requests", json={
        "customer_id": customer["id"], "description": "Kitchen and bathroom deep clean", "zone_id": "hsr_layout",
        "category_id": "cleaning",
    }).get_json()
    top = client.post(f"/api/marketplace/service-requests/{request['id']}/recommendations").get_json()["workers"][0]["worker"]

    listed = {w["id"] for w in client.get(DEMO_WORKERS_URL).get_json()["workers"]}
    assert top["id"] in listed
    assert client.post(f"/api/marketplace/service-requests/{request['id']}/request-worker", json={"worker_id": top["id"]}).status_code == 200

    # The demo worker signs in with its seeded credentials and works its own inbox.
    worker_client = app.test_client()
    signed_in = worker_client.post("/api/marketplace/auth/login", json={
        "phone": credentials[top["id"]]["phone"], "password": credentials[top["id"]]["password"],
    })
    assert signed_in.status_code == 200, signed_in.get_json()
    inbox = worker_client.get(f"/api/marketplace/workers/{top['id']}/service-requests").get_json()
    assert [r["id"] for r in inbox["service_requests"]] == [request["id"]]
    assert inbox["service_requests"][0]["status"] == "REQUESTED"
    accepted = worker_client.post(f"/api/marketplace/service-requests/{request['id']}/accept", json={"worker_id": top["id"], "share_contact": True, "contact_phone": credentials[top["id"]]["phone"]})
    assert accepted.status_code == 200 and accepted.get_json()["status"] == "ACCEPTED"
    completed = worker_client.post(f"/api/marketplace/service-requests/{request['id']}/complete", json={"worker_id": top["id"]})
    assert completed.status_code == 200 and completed.get_json()["status"] == "COMPLETED"
    assert client.get(f"/api/marketplace/workers/{top['id']}/service-requests").status_code == 403  # the customer: wrong role
