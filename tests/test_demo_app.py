"""
Tests for demo/app.py -- the thin, read-only M11 demo backend (see that
module's own docstring for the full design rationale).

Style follows the existing suite's own precedent for "guard the frozen
architecture" checks (tests/test_m18_capacity_pressure_recon.py's
`test_frozen_files_are_not_modified_in_the_working_tree`, tests/
test_no_leakage_imports.py's AST-based import scan): a `git diff` check that
the recommender/simulator/evaluation chain is untouched, plus a source-text
scan for forbidden imports/patterns, alongside ordinary behavioral tests
against Flask's own `test_client()`.

World load + model fit happens once per test session (`_context` fixture,
session-scoped) -- `demo.app.get_context()`'s own module-level singleton
already makes this cheap after the first call; the fixture just makes that
single build explicit and shared, rather than every test triggering its own
lazy rebuild via a fresh Flask request.
"""

import subprocess
from pathlib import Path

import pytest

import demo.app as appmod
from models.m10_history_lgbm_ranker import M10HistoryLGBMRanker

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_APP_SOURCE = (REPO_ROOT / "demo" / "app.py").read_text()

# The already-finished, frozen recommender/simulator/evaluation chain this
# milestone must not touch (completion-audit instruction: "do not modify
# frozen recommender components"). Directory-level, mirroring test_m18's own
# file-level FROZEN_FILES precedent.
FROZEN_CHAIN_DIRS = ("simulator", "features", "models", "evaluation", "experiments", "canonical-architecture.md")

# Ground-truth/hidden-state vocabulary that must never appear anywhere in a
# demo response -- canonical-architecture.md Section 5's hidden-field naming
# convention (`true_*`) plus the specific hidden tables/columns this project
# defines (features/boundary.py's own FORBIDDEN_FIELD_NAMES is the same
# vocabulary, reused here as the check's source of truth rather than a
# second hand-typed list).
from features.boundary import FORBIDDEN_FIELD_NAMES  # noqa: E402

# worker_id/task_id/customer_id are legitimate METADATA keys in a read-only
# demo response (features/boundary.py's own module docstring: "worker_id/
# task_id are legitimate METADATA columns ... but still forbidden as
# ordinary FEATURE columns" -- a distinction this API response layer, not a
# feature frame, is exempt from). Every OTHER name in FORBIDDEN_FIELD_NAMES
# (suitability/oracle terms, hidden worker/customer/task state, raw
# interaction outcomes, behavior-draw fields) has no legitimate reason to
# appear in any demo response at all.
_LEGITIMATE_METADATA_KEYS = {"worker_id", "task_id", "customer_id"}
HIDDEN_MARKERS = FORBIDDEN_FIELD_NAMES - _LEGITIMATE_METADATA_KEYS


@pytest.fixture(scope="session")
def _context():
    appmod.reset_context()
    return appmod.get_context()


@pytest.fixture(scope="session")
def client(_context):
    return appmod.app.test_client()


@pytest.fixture(scope="session")
def a_task_with_candidates(client):
    """A real demo-world task_id known to have a non-empty candidate pool --
    picked once, from the live /api/tasks listing, never hand-typed (so this
    test file makes no assumption about which task_ids exist)."""
    data = client.get("/api/tasks").get_json()
    best = max(data["tasks"], key=lambda t: t["candidate_pool_size"])
    assert best["candidate_pool_size"] > 0, "demo world must contain at least one task with candidates"
    return best["task_id"]


# ---------------------------------------------------------------------------
# 1. Import
# ---------------------------------------------------------------------------

def test_app_imports_successfully():
    import importlib
    import demo.app as reimported
    importlib.reload(reimported)
    assert reimported.app is not None


# ---------------------------------------------------------------------------
# 2. Health
# ---------------------------------------------------------------------------

def test_health_endpoint_works():
    # Deliberately a FRESH client, never touching get_context() -- /health
    # must respond even before any world/model has been built.
    client = appmod.app.test_client()
    response = client.get("/health")
    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == "ok"


# ---------------------------------------------------------------------------
# 3. World endpoint
# ---------------------------------------------------------------------------

def test_world_endpoint_schema(client, _context):
    response = client.get("/api/world")
    assert response.status_code == 200
    body = response.get_json()

    for key in (
        "world_id", "world_seed", "n_workers", "n_customers", "n_tasks",
        "window_days", "detour_factor", "exposure_top_n", "baseline_policy_epsilon",
        "capacity_enabled", "model_type", "feature_set", "feature_names",
    ):
        assert key in body, f"missing key {key!r} in /api/world response"

    assert body["world_seed"] == appmod.DEMO_WORLD_SEED
    assert body["world_id"] == _context.world.world_id
    assert body["n_workers"] == len(_context.world.workers)
    assert body["n_customers"] == len(_context.world.customers)
    assert body["n_tasks"] == len(_context.world.tasks)
    assert body["model_type"] == "m10_history_lgbm"
    assert body["feature_set"] == "M10_HISTORY"


# ---------------------------------------------------------------------------
# 4. Tasks endpoint
# ---------------------------------------------------------------------------

def test_tasks_endpoint_returns_observable_data(client, _context):
    response = client.get("/api/tasks")
    assert response.status_code == 200
    body = response.get_json()
    assert body["count"] == len(_context.world.tasks)
    assert len(body["tasks"]) == body["count"]

    first = body["tasks"][0]
    for key in ("task_id", "customer_id", "zone_id", "declared_category", "urgency", "budget", "posted_at", "candidate_pool_size"):
        assert key in first


# ---------------------------------------------------------------------------
# 5. Workers endpoint
# ---------------------------------------------------------------------------

def test_workers_endpoint_returns_observable_data(client, _context):
    response = client.get("/api/workers")
    assert response.status_code == 200
    body = response.get_json()
    assert body["count"] == len(_context.world.workers)

    first = body["workers"][0]
    for key in ("worker_id", "zone_id", "declared_category", "years_experience", "declared_price", "verification_flag"):
        assert key in first


# ---------------------------------------------------------------------------
# 6. Ranking endpoint
# ---------------------------------------------------------------------------

def test_ranking_endpoint_returns_ranked_candidates(client, a_task_with_candidates):
    response = client.get(f"/api/ranking/{a_task_with_candidates}")
    assert response.status_code == 200
    body = response.get_json()

    assert body["task_id"] == a_task_with_candidates
    assert body["model_type"] == "m10_history_lgbm"
    assert body["candidate_pool_size"] > 0
    assert len(body["candidates"]) == body["candidate_pool_size"]

    candidate = body["candidates"][0]
    for key in ("worker_id", "rank", "score", "shown", "baseline_b0_rank", "baseline_b0_score", "features", "worker"):
        assert key in candidate


# ---------------------------------------------------------------------------
# 7. Determinism
# ---------------------------------------------------------------------------

def test_ranking_is_deterministic_across_context_rebuilds(a_task_with_candidates):
    appmod.reset_context()
    client_a = appmod.app.test_client()
    result_a = client_a.get(f"/api/ranking/{a_task_with_candidates}").get_json()

    appmod.reset_context()
    client_b = appmod.app.test_client()
    result_b = client_b.get(f"/api/ranking/{a_task_with_candidates}").get_json()

    scores_a = [(c["worker_id"], c["score"], c["rank"]) for c in result_a["candidates"]]
    scores_b = [(c["worker_id"], c["score"], c["rank"]) for c in result_b["candidates"]]
    assert scores_a == scores_b


# ---------------------------------------------------------------------------
# 8. Rank ordering
# ---------------------------------------------------------------------------

def test_ranks_are_correctly_ordered(client, a_task_with_candidates):
    body = client.get(f"/api/ranking/{a_task_with_candidates}").get_json()
    candidates = body["candidates"]

    ranks = [c["rank"] for c in candidates]
    assert ranks == list(range(1, len(candidates) + 1)), "ranks must be 1..N, unique, and response-ordered by rank"

    scores = [c["score"] for c in candidates]
    assert scores == sorted(scores, reverse=True), "candidates must be sorted by descending score"

    shown_count = sum(1 for c in candidates if c["shown"])
    assert shown_count == min(body["top_n"], len(candidates))


# ---------------------------------------------------------------------------
# 9. Unknown task -> 4xx
# ---------------------------------------------------------------------------

def test_unknown_task_returns_404(client):
    response = client.get("/api/ranking/definitely_not_a_real_task_id")
    assert response.status_code == 404
    body = response.get_json()
    assert body["error"] == "task_not_found"


def test_malformed_split_query_returns_400(client):
    response = client.get("/api/tasks?split=not_a_real_split")
    assert response.status_code == 400
    assert response.get_json()["error"] == "malformed_request"


def test_unknown_route_returns_404(client):
    response = client.get("/api/does-not-exist")
    assert response.status_code == 404


# ---------------------------------------------------------------------------
# 10. No hidden ground-truth leakage
# ---------------------------------------------------------------------------

def _flatten_keys(obj, keys=None):
    if keys is None:
        keys = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(k)
            _flatten_keys(v, keys)
    elif isinstance(obj, list):
        for item in obj:
            _flatten_keys(item, keys)
    return keys


def test_no_hidden_ground_truth_fields_in_any_response(client, a_task_with_candidates):
    responses = [
        client.get("/api/world").get_json(),
        client.get("/api/tasks").get_json(),
        client.get("/api/workers").get_json(),
        client.get(f"/api/ranking/{a_task_with_candidates}").get_json(),
    ]
    for body in responses:
        keys = _flatten_keys(body)
        leaked = keys & HIDDEN_MARKERS
        assert not leaked, f"response exposed forbidden/hidden field name(s): {leaked}"


def test_demo_module_never_imports_ground_truth_or_hidden_state():
    """Static, IMPORT-STATEMENT-ONLY check (never a raw substring scan of
    the file, which would also match this module's own prose docstring
    describing what it does NOT do) -- mirrors tests/
    test_no_leakage_imports.py's own AST-based approach and its
    `test_demo_package_only_allows_candidate_filter` check, restated here as
    a demo/app.py-specific assertion so this file's own intent is
    self-documenting without relying solely on that other test file."""
    import ast

    tree = ast.parse(DEMO_APP_SOURCE, filename=str(REPO_ROOT / "demo" / "app.py"))
    imported_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported_names.add(node.module)
            for alias in node.names:
                imported_names.add(f"{node.module}.{alias.name}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add(alias.name)

    forbidden_simulator_modules = {
        "simulator.hidden_state", "simulator.suitability", "simulator.world_builder",
        "simulator.behavior_model", "simulator.exposure_policy", "simulator.persistence",
        "simulator.worker_gen", "simulator.customer_gen", "simulator.task_gen",
    }
    assert not (imported_names & forbidden_simulator_modules)
    assert "evaluation.funnel_metrics.GroundTruth" not in imported_names
    assert "evaluation.funnel_metrics.load_ground_truth" not in imported_names


# ---------------------------------------------------------------------------
# 11. Capacity not accidentally enabled
# ---------------------------------------------------------------------------

def test_capacity_is_not_enabled_in_demo_world(_context):
    capacity_cfg = _context.world_config.get("worker_capacity")
    assert not capacity_cfg or not capacity_cfg.get("enabled", False)


def test_world_response_reports_capacity_disabled(client):
    body = client.get("/api/world").get_json()
    assert body["capacity_enabled"] is False


# ---------------------------------------------------------------------------
# 12. M10HistoryLGBMRanker is actually the model
# ---------------------------------------------------------------------------

def test_m10_history_lgbm_ranker_is_the_ranking_model(_context):
    assert isinstance(_context.ranker, M10HistoryLGBMRanker)
    assert appmod.DEMO_MODEL_TYPE == "m10_history_lgbm"


def test_ranking_response_reports_correct_model_type(client, a_task_with_candidates):
    body = client.get(f"/api/ranking/{a_task_with_candidates}").get_json()
    assert body["model_type"] == "m10_history_lgbm"
    assert body["baseline_model_type"] == "b0"


# ---------------------------------------------------------------------------
# 13. No frozen recommender/simulator/evaluation code was modified
# ---------------------------------------------------------------------------

def test_frozen_recommender_chain_is_not_modified_in_the_working_tree():
    result = subprocess.run(
        ["git", "diff", "--name-only", "HEAD", "--"] + list(FROZEN_CHAIN_DIRS),
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    )
    changed = [line for line in result.stdout.splitlines() if line.strip()]
    assert changed == [], f"frozen recommender/simulator/evaluation files must not be modified: {changed}"


# ---------------------------------------------------------------------------
# 14. No new RNG
# ---------------------------------------------------------------------------

def test_demo_module_introduces_no_new_rng():
    forbidden_rng_markers = (
        "np.random", "numpy.random", "random.Random", "random.seed",
        "SeedSequence", "default_rng", "RandomState",
    )
    for marker in forbidden_rng_markers:
        assert marker not in DEMO_APP_SOURCE, f"demo/app.py must not introduce new randomness ({marker!r} found)"


# ---------------------------------------------------------------------------
# 15. No writes to simulator source/data generation paths
# ---------------------------------------------------------------------------

def test_demo_context_never_regenerates_the_world(monkeypatch):
    """The demo world is already cached under the current commit
    (data/cache/worlds/<world_id>/world_meta.json), so `acquire_world` must
    take the cache-READ path on every call -- never `build_world` (the only
    function in this pipeline that writes to data/ground_truth/,
    data/observable/, or data/cache/worlds/). Patching `build_world` to
    raise, inside the module `experiments.run_single` actually calls it
    from, proves the write path is never reached."""
    import experiments.run_single as run_single_module

    def _must_not_be_called(*args, **kwargs):
        raise AssertionError("acquire_world must not regenerate an already-cached world")

    monkeypatch.setattr(run_single_module, "build_world", _must_not_be_called)

    appmod.reset_context()
    context = appmod.get_context()
    assert context.world.world_id == "78d8e77306137b32"
    appmod.reset_context()  # leave a clean singleton for any later test


def test_demo_world_directory_contents_unchanged_by_requests(client, a_task_with_candidates):
    world_id = client.get("/api/world").get_json()["world_id"]
    cache_dir = REPO_ROOT / "data" / "cache" / "worlds" / world_id
    observable_dir = REPO_ROOT / "data" / "observable" / world_id
    ground_truth_dir = REPO_ROOT / "data" / "ground_truth" / world_id

    def _snapshot(directory: Path) -> set:
        return {p.name: p.stat().st_mtime for p in directory.iterdir()} if directory.exists() else set()

    before = (_snapshot(cache_dir), _snapshot(observable_dir), _snapshot(ground_truth_dir))

    client.get("/api/world")
    client.get("/api/tasks")
    client.get("/api/workers")
    client.get(f"/api/ranking/{a_task_with_candidates}")

    after = (_snapshot(cache_dir), _snapshot(observable_dir), _snapshot(ground_truth_dir))
    assert before == after, "demo requests must never modify world cache/observable/ground-truth files"
