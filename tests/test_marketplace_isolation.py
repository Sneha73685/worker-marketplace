"""
The marketplace product layer stays separate from the research system
(docs/marketplace.md): marketplace writes never touch research data or
code, the marketplace imports no research module, no research module
imports the marketplace, and research routes stay GET-only.
"""

import ast
from pathlib import Path

import pytest

from conftest import age_recommendation_sets
from marketplace import db, lifecycle

REPO_ROOT = Path(__file__).resolve().parent.parent

RESEARCH_PACKAGES = ("simulator", "features", "models", "evaluation", "experiments")
# Everything a marketplace write must leave byte-for-byte alone.
WATCHED_PATHS = ("data", "runs", "config", *RESEARCH_PACKAGES, "canonical-architecture.md")


def _snapshot() -> dict:
    """relative path -> (size, mtime_ns) for every file under WATCHED_PATHS."""
    files = {}
    for name in WATCHED_PATHS:
        root = REPO_ROOT / name
        candidates = [root] if root.is_file() else root.rglob("*")
        for path in candidates:
            if path.is_file() and "__pycache__" not in path.parts:
                stat = path.stat()
                files[str(path.relative_to(REPO_ROOT))] = (stat.st_size, stat.st_mtime_ns)
    return files


def _imported_modules(py_file: Path) -> set:
    tree = ast.parse(py_file.read_text(), filename=str(py_file))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def _imported_names(py_file: Path) -> set:
    """Like _imported_modules, but `from X import Y` also yields "X.Y", so
    `from simulator import candidate_filter` reads as simulator.candidate_filter."""
    tree = ast.parse(py_file.read_text(), filename=str(py_file))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.update(f"{node.module}.{alias.name}" for alias in node.names)
    return names


def _top_level(module: str) -> str:
    return module.split(".")[0]


# ---------------------------------------------------------------------------
# Writes stay inside the marketplace database
# ---------------------------------------------------------------------------

def test_marketplace_writes_touch_no_research_data_or_code(tmp_path, monkeypatch):
    db_path = tmp_path / "instance" / "marketplace.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(db_path))
    before = _snapshot()

    db.init_db()
    with db.transaction() as conn:
        customer = db.create_customer(conn, name="Asha", phone="9800000000", zone_id="jayanagar")
        worker = db.create_worker(
            conn, name="Ravi", phone="9800000001", zone_id="jayanagar", service_radius_km=6.0,
            category_id="electrical", years_experience=4, price=350, skills=["electrical_wiring"],
        )
        db.update_worker(conn, worker["id"], availability="unavailable")
        request = db.create_service_request(conn, customer_id=customer["id"], description="Fan not working", zone_id="jayanagar")
        for next_status in (lifecycle.REQUESTED, lifecycle.ACCEPTED, lifecycle.COMPLETED):
            db.transition_service_request(
                conn, request["id"], next_status, worker_id=worker["id"] if next_status == lifecycle.REQUESTED else None,
            )

    assert db_path.exists()
    assert _snapshot() == before


def test_worker_api_writes_only_the_marketplace_database(tmp_path, monkeypatch, worker_accounts):
    from demo.app import app
    from marketplace.routes import DEV_ENDPOINTS_ENV

    db_path = tmp_path / "marketplace.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(db_path))
    monkeypatch.setenv(DEV_ENDPOINTS_ENV, "1")  # POST /workers is development-only
    before_repo = _snapshot()
    client = app.test_client()

    created = client.post("/api/marketplace/workers", json={
        "name": "Ravi", "phone": "9800000001", "zone_id": "jayanagar", "service_radius_km": 6,
        "category_id": "electrical", "years_experience": 4, "price": 350,
        "skills": ["electrical_wiring", "bridge_basic_electrical_fault_finding"],
    })
    assert created.status_code == 201
    worker_id = worker_accounts.sign_up(
        client, zone_id="jayanagar", skills=["electrical_wiring", "bridge_basic_electrical_fault_finding"],
    )["id"]  # `client` now acts as this worker
    assert client.patch(f"/api/marketplace/workers/{worker_id}", json={"availability": "unavailable", "skills": []}).status_code == 200
    assert client.get(f"/api/marketplace/workers/{worker_id}").status_code == 200

    assert _snapshot() == before_repo
    assert sorted(p.name for p in tmp_path.iterdir()) == ["marketplace.db"]
    with db.transaction(db_path) as conn:
        tables = {row["name"] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert tables == {
            "customer", "worker", "worker_skill", "service_request", "service_request_idempotency", "recommendation_set",
            "recommendation", "account", "auth_session", "service_request_event", "assignment_contact_share",
            "service_request_rating",
        }
        assert conn.execute("SELECT COUNT(*) FROM service_request").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM service_request_event").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM service_request_idempotency").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM customer").fetchone()[0] == 0


def test_customer_and_request_api_writes_only_the_marketplace_database(tmp_path, monkeypatch, customer_accounts):
    from demo.app import app

    db_path = tmp_path / "marketplace.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(db_path))
    before_repo = _snapshot()
    client = app.test_client()

    customer_id = customer_accounts.sign_up(client, "Asha", "jayanagar")["id"]
    created = client.post("/api/marketplace/service-requests", json={
        "customer_id": customer_id, "description": "Fan not working", "zone_id": "jayanagar",
        "category_id": "electrical", "budget": 400, "urgency": "soon",
    })
    assert created.status_code == 201
    request_id = created.get_json()["id"]
    assert client.patch(f"/api/marketplace/service-requests/{request_id}", json={"budget": 500}).status_code == 200
    assert client.get(f"/api/marketplace/customers/{customer_id}/service-requests").status_code == 200
    assert client.post(f"/api/marketplace/service-requests/{request_id}/cancel").status_code == 200

    assert _snapshot() == before_repo
    assert sorted(p.name for p in tmp_path.iterdir()) == ["marketplace.db"]
    with db.transaction(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM customer").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM service_request").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM worker").fetchone()[0] == 0
        events = conn.execute("SELECT event_type FROM service_request_event ORDER BY sequence").fetchall()
        assert [row[0] for row in events] == ["created", "cancelled"]  # the edit is not a lifecycle event


def test_recommendation_api_writes_only_the_marketplace_database(tmp_path, monkeypatch, customer_accounts):
    """With the REAL research context's M10: generating and reading
    recommendations changes no research data, code or config."""
    import demo.app as demo
    from marketplace.routes import DEV_ENDPOINTS_ENV

    context = demo.get_context()  # built (or cache-hit) before the snapshot
    demo.install_recommender(
        demo.app, ranker=context.ranker, fitted_price_state=context.fitted_price_state,
        detour_factor=context.detour_factor, taxonomy=context.taxonomy, zones=context.zones,
        model_version=demo.marketplace_model_version(context),
    )
    db_path = tmp_path / "marketplace.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(db_path))
    monkeypatch.setenv(DEV_ENDPOINTS_ENV, "1")  # the pool workers come from the development-only POST /workers
    client = demo.app.test_client()
    before_repo = _snapshot()

    customer_id = customer_accounts.sign_up(client, "Asha", "jayanagar")["id"]
    for years in (2, 8):
        assert client.post("/api/marketplace/workers", json={
            "name": "Ravi", "phone": "9800000001", "zone_id": "jayanagar", "service_radius_km": 6,
            "category_id": "plumbing", "years_experience": years, "price": 450,
        }).status_code == 201
    request_id = client.post("/api/marketplace/service-requests", json={
        "customer_id": customer_id, "description": "Leaking tap", "zone_id": "jayanagar", "category_id": "plumbing",
    }).get_json()["id"]
    for _ in range(2):
        assert client.post(f"/api/marketplace/service-requests/{request_id}/recommendations").status_code == 201
        age_recommendation_sets(db_path, request_id)  # past the per-request cooldown
    assert client.get(f"/api/marketplace/service-requests/{request_id}/recommendations").status_code == 200

    assert _snapshot() == before_repo
    assert sorted(p.name for p in tmp_path.iterdir()) == ["marketplace.db"]
    with db.transaction(db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM recommendation_set").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM recommendation").fetchone()[0] == 4


def test_marketplace_database_files_are_gitignored():
    assert "instance/" in (REPO_ROOT / ".gitignore").read_text().splitlines()


# ---------------------------------------------------------------------------
# Import direction
# ---------------------------------------------------------------------------

# The only research code the marketplace may use: the recommender adapter's
# three audited, observable-only components.
RECOMMENDER_RESEARCH_IMPORTS = {"simulator.candidate_filter", "features.feature_sets", "evaluation.harness"}


def test_marketplace_imports_research_only_in_the_recommender_adapter():
    forbidden = set(RESEARCH_PACKAGES) | {"demo"}
    violations = []
    for py_file in sorted((REPO_ROOT / "marketplace").rglob("*.py")):
        allowed = RECOMMENDER_RESEARCH_IMPORTS if py_file.name == "recommender.py" else set()
        research = {
            m for m in _imported_names(py_file)
            if _top_level(m) in forbidden and not any(m == a or m.startswith(f"{a}.") for a in allowed)
        }
        if research:
            violations.append(f"{py_file.relative_to(REPO_ROOT)} imports {sorted(research)}")
    assert violations == []


def test_recommender_adapter_uses_exactly_the_audited_components():
    imported = _imported_names(REPO_ROOT / "marketplace" / "recommender.py")
    research = {m for m in imported if _top_level(m) in set(RESEARCH_PACKAGES) | {"demo"}}
    # Each import names an audited module, or a name inside one.
    used = {a for a in RECOMMENDER_RESEARCH_IMPORTS for m in research if m == a or m.startswith(f"{a}.")}
    assert used == RECOMMENDER_RESEARCH_IMPORTS
    assert all(any(m == a or m.startswith(f"{a}.") for a in RECOMMENDER_RESEARCH_IMPORTS) for m in research), research


def test_marketplace_core_modules_load_no_research_code():
    """db/validation/lifecycle, and the Marketplace M6 outcome report, stay
    research-free even at runtime."""
    import subprocess
    import sys

    code = (
        "import sys; import marketplace.db, marketplace.validation, marketplace.lifecycle, marketplace.outcomes; "
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] in "
        f"{sorted(set(RESEARCH_PACKAGES) | {'demo'})!r}); print(loaded); sys.exit(1 if loaded else 0)"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("package", RESEARCH_PACKAGES)
def test_research_packages_never_import_marketplace(package):
    violations = [
        str(py_file.relative_to(REPO_ROOT))
        for py_file in sorted((REPO_ROOT / package).rglob("*.py"))
        if any(_top_level(m) == "marketplace" for m in _imported_modules(py_file))
    ]
    assert violations == []


def test_demo_imports_only_the_marketplace_routes_and_security():
    """The routes, plus the app-wide Host/loopback checks and safe logging
    (marketplace/security.py) -- never the database or the recommender."""
    imported = _imported_modules(REPO_ROOT / "demo" / "app.py")
    assert {m for m in imported if _top_level(m) == "marketplace"} == {"marketplace.routes", "marketplace.security"}


# ---------------------------------------------------------------------------
# Flask routes
# ---------------------------------------------------------------------------

@pytest.fixture
def app():
    from demo.app import app as flask_app
    return flask_app


RESEARCH_ROUTES = {
    "/health", "/api/world", "/api/tasks", "/api/workers", "/api/ranking/<task_id>", "/api/exposure/<task_id>",
    "/api/evaluation", "/api/inference",
}


def test_research_route_set_is_unchanged(app):
    rules = {rule.rule for rule in app.url_map.iter_rules() if rule.endpoint != "static" and not rule.endpoint.startswith("marketplace.")}
    assert rules == RESEARCH_ROUTES


def test_research_routes_remain_get_only(app):
    research_rules = [
        rule for rule in app.url_map.iter_rules()
        if rule.endpoint != "static" and not rule.rule.startswith("/api/marketplace")
    ]
    assert {rule.rule for rule in research_rules} >= {"/health", "/api/world", "/api/tasks", "/api/ranking/<task_id>"}
    for rule in research_rules:
        assert rule.methods - {"HEAD", "OPTIONS"} == {"GET"}, f"{rule.rule} accepts {sorted(rule.methods)}"


def test_marketplace_routes_live_under_their_own_namespace(app):
    marketplace_rules = {rule.rule for rule in app.url_map.iter_rules() if rule.endpoint.startswith("marketplace.")}
    assert marketplace_rules == {
        "/api/marketplace/health",
        "/api/marketplace/workers",
        "/api/marketplace/workers/<worker_id>",
        "/api/marketplace/customers",
        "/api/marketplace/customers/<customer_id>",
        "/api/marketplace/customers/<customer_id>/service-requests",
        "/api/marketplace/service-requests",
        "/api/marketplace/service-request-by-key",
        "/api/marketplace/service-requests/<request_id>",
        "/api/marketplace/service-requests/<request_id>/cancel",
        "/api/marketplace/service-requests/<request_id>/recommendations",
        "/api/marketplace/service-requests/<request_id>/request-worker",
        "/api/marketplace/service-requests/<request_id>/accept",
        "/api/marketplace/service-requests/<request_id>/decline",
        "/api/marketplace/service-requests/<request_id>/complete",
        "/api/marketplace/workers/<worker_id>/service-requests",
        "/api/marketplace/service-requests/<request_id>/assignment",
        "/api/marketplace/workers/<worker_id>/service-requests/<request_id>/customer",
        "/api/marketplace/workers/<worker_id>/jobs",
        "/api/marketplace/service-requests/<request_id>/rating",
        "/api/marketplace/dev/demo-workers",
        "/api/marketplace/auth/signup",
        "/api/marketplace/auth/login",
        "/api/marketplace/auth/logout",
        "/api/marketplace/auth/me",
    }
    assert all(rule.rule.startswith("/api/marketplace/") for rule in app.url_map.iter_rules() if rule.endpoint.startswith("marketplace."))


def test_marketplace_health_endpoint(app, tmp_path, monkeypatch):
    db_path = tmp_path / "marketplace.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(db_path))
    response = app.test_client().get("/api/marketplace/health")
    assert response.status_code == 200
    assert response.get_json() == {"status": "ok", "service": "marketplace"}
    assert not db_path.exists(), "health must not open the marketplace database"


def test_research_health_is_unchanged(app):
    response = app.test_client().get("/health")
    assert response.get_json() == {"status": "ok", "service": "worker-marketplace-demo"}


def test_research_routes_reject_writes(app):
    client = app.test_client()
    for path in ("/api/world", "/api/tasks", "/api/workers"):
        assert client.post(path).status_code >= 400
