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


# ---------------------------------------------------------------------------
# 16. Split visibility (tasks + ranking)
# ---------------------------------------------------------------------------

SPLIT_NAMES = {"train", "val", "test"}


def test_tasks_endpoint_reports_each_tasks_split(client, _context):
    expected = dict(zip(_context.world.split_assignment["task_id"], _context.world.split_assignment["split_name"]))
    tasks = client.get("/api/tasks").get_json()["tasks"]
    for task in tasks:
        assert task["split_name"] in SPLIT_NAMES
        assert task["split_name"] == expected[task["task_id"]]


def test_ranking_endpoint_reports_split(client, _context, a_task_with_candidates, an_empty_pool_task):
    expected = dict(zip(_context.world.split_assignment["task_id"], _context.world.split_assignment["split_name"]))
    for task_id in (a_task_with_candidates, an_empty_pool_task):
        body = client.get(f"/api/ranking/{task_id}").get_json()
        assert body["split_name"] == expected[task_id]


# ---------------------------------------------------------------------------
# 17. Live logged exposure + observed behavior (/api/exposure/<task_id>)
# ---------------------------------------------------------------------------

# Logged, OBSERVABLE interaction columns (data/observable/interactions.parquet)
# that /api/exposure exists to serve. features/boundary.py forbids them as
# FEATURE columns (they are outcome labels); they are not hidden state. Every
# other HIDDEN_MARKERS name stays forbidden in this response.
OBSERVED_INTERACTION_FIELDS = {"funnel_depth", "booking_outcome", "rating", "policy_id"}

EXPOSURE_CANDIDATE_KEYS = {
    "worker_id", "m10_rank", "m10_score", "m10_shown", "b0_rank", "b0_score", "b0_shown",
    "exposed", "exposure_rank", "propensity", "funnel_depth", "booking_outcome", "rating",
}


def _tasks(client):
    return client.get("/api/tasks").get_json()["tasks"]


@pytest.fixture(scope="session")
def an_empty_pool_task(client):
    return next(t["task_id"] for t in _tasks(client) if t["candidate_pool_size"] == 0)


@pytest.fixture(scope="session")
def a_non_binding_task(client, _context):
    """0 < |W(q)| <= top_n: the model's top-N contains the whole pool."""
    top_n = _context.world_config["exposure_top_n"]
    return next(t["task_id"] for t in _tasks(client) if 0 < t["candidate_pool_size"] <= top_n)


def test_exposure_endpoint_response_shape(client, _context, a_task_with_candidates):
    response = client.get(f"/api/exposure/{a_task_with_candidates}")
    assert response.status_code == 200
    body = response.get_json()
    for key in ("task_id", "world_id", "split_name", "policy", "candidate_pool_size", "top_n_binds", "task", "candidates"):
        assert key in body
    assert body["task_id"] == a_task_with_candidates
    assert body["world_id"] == _context.world.world_id
    assert body["split_name"] in SPLIT_NAMES
    assert body["task"]["task_id"] == a_task_with_candidates
    for candidate in body["candidates"]:
        assert set(candidate) == EXPOSURE_CANDIDATE_KEYS
        if not candidate["exposed"]:
            assert candidate["exposure_rank"] is None and candidate["propensity"] is None
            assert candidate["funnel_depth"] is None and candidate["booking_outcome"] is None and candidate["rating"] is None


def test_exposure_policy_metadata_matches_world_config(client, _context, a_task_with_candidates):
    policy = client.get(f"/api/exposure/{a_task_with_candidates}").get_json()["policy"]
    assert policy == {
        "policy_id": "baseline_v1",
        "epsilon": _context.world_config["baseline_policy_epsilon"],
        "top_n": _context.world_config["exposure_top_n"],
    }


def test_exposure_pool_size_and_top_n_binds(client, _context, a_task_with_candidates, a_non_binding_task):
    top_n = _context.world_config["exposure_top_n"]
    for task_id, binds in ((a_task_with_candidates, True), (a_non_binding_task, False)):
        body = client.get(f"/api/exposure/{task_id}").get_json()
        ranking = client.get(f"/api/ranking/{task_id}").get_json()
        assert body["candidate_pool_size"] == len(body["candidates"]) == ranking["candidate_pool_size"]
        assert {c["worker_id"] for c in body["candidates"]} == {c["worker_id"] for c in ranking["candidates"]}
        assert body["top_n_binds"] is binds
        assert body["top_n_binds"] == (body["candidate_pool_size"] > top_n)


def test_exposed_rows_match_persisted_interactions_exactly(client, _context):
    """Across EVERY task: the exposed rows the endpoint serves are exactly
    interactions.parquet -- same (task, worker), exposure_rank ==
    rank_position, and the same observed funnel_depth/booking_outcome/rating."""
    import math

    def _norm(value):
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return None
        return value.item() if hasattr(value, "item") else value

    persisted = {
        (r["task_id"], r["worker_id"]): (int(r["rank_position"]), int(r["funnel_depth"]), _norm(r["booking_outcome"]), _norm(r["rating"]))
        for r in _context.world.interactions.to_dict("records")
    }
    served = {}
    for task in _tasks(client):
        body = client.get(f"/api/exposure/{task['task_id']}").get_json()
        for c in body["candidates"]:
            if c["exposed"]:
                served[(task["task_id"], c["worker_id"])] = (c["exposure_rank"], c["funnel_depth"], c["booking_outcome"], c["rating"])
    assert served == persisted


def test_exposure_propensity_matches_compute_rank_propensity(client, _context, a_task_with_candidates, a_non_binding_task):
    from simulator.candidate_filter import compute_candidate_pool
    from simulator.exposure_policy import compute_rank_propensity, deterministic_heuristic_ranking

    epsilon = _context.world_config["baseline_policy_epsilon"]
    for task_id in (a_task_with_candidates, a_non_binding_task):
        task = _context.world.tasks.loc[_context.world.tasks["task_id"] == task_id].iloc[0]
        pool = compute_candidate_pool(task, _context.world.workers, _context.taxonomy, _context.zone_centroid_map, _context.detour_factor)
        heuristic = deterministic_heuristic_ranking(task, pool, _context.taxonomy, _context.zone_centroid_map, _context.detour_factor)
        heuristic_rank = dict(zip(heuristic["worker_id"], heuristic["heuristic_rank"]))

        body = client.get(f"/api/exposure/{task_id}").get_json()
        exposed = [c for c in body["candidates"] if c["exposed"]]
        assert exposed
        for c in exposed:
            expected = compute_rank_propensity(c["exposure_rank"], int(heuristic_rank[c["worker_id"]]), epsilon, len(pool))
            assert c["propensity"] == pytest.approx(expected, abs=1e-12)


def test_exposure_model_ranks_match_ranking_endpoint(client, _context, a_task_with_candidates, a_non_binding_task):
    top_n = _context.world_config["exposure_top_n"]
    for task_id in (a_task_with_candidates, a_non_binding_task):
        ranking = {c["worker_id"]: c for c in client.get(f"/api/ranking/{task_id}").get_json()["candidates"]}
        for c in client.get(f"/api/exposure/{task_id}").get_json()["candidates"]:
            r = ranking[c["worker_id"]]
            assert (c["m10_rank"], c["m10_score"], c["m10_shown"]) == (r["rank"], r["score"], r["shown"])
            assert (c["b0_rank"], c["b0_score"]) == (r["baseline_b0_rank"], r["baseline_b0_score"])
            assert c["b0_shown"] == (c["b0_rank"] <= top_n)


def test_exposure_is_not_derived_from_the_model_ranking(client, a_task_with_candidates):
    """Where the top-N binds, M10's would-show list and the logged exposure
    must be allowed to disagree -- and in the demo world's largest pool they
    do (a worker M10 would show was not exposed, or vice versa)."""
    candidates = client.get(f"/api/exposure/{a_task_with_candidates}").get_json()["candidates"]
    disagreements = [c for c in candidates if c["m10_shown"] != c["exposed"]]
    assert disagreements, "logged exposure must not simply mirror M10's top-N"


def test_exposure_empty_pool(client, _context, an_empty_pool_task):
    response = client.get(f"/api/exposure/{an_empty_pool_task}")
    assert response.status_code == 200
    body = response.get_json()
    assert body["candidate_pool_size"] == 0
    assert body["candidates"] == []
    assert body["top_n_binds"] is False
    assert body["policy"]["top_n"] == _context.world_config["exposure_top_n"]


def test_exposure_unknown_task_returns_404(client):
    response = client.get("/api/exposure/definitely_not_a_real_task_id")
    assert response.status_code == 404
    assert response.get_json()["error"] == "task_not_found"


def test_exposure_response_exposes_no_hidden_fields(client, a_task_with_candidates):
    keys = _flatten_keys(client.get(f"/api/exposure/{a_task_with_candidates}").get_json())
    leaked = keys & (HIDDEN_MARKERS - OBSERVED_INTERACTION_FIELDS)
    assert not leaked, f"exposure response exposed forbidden/hidden field name(s): {leaked}"


def test_exposure_is_reconstructed_once_per_context(_context):
    assert set(_context.actual_exposure) == set(_context.world.tasks["task_id"])


def test_exposure_requests_do_not_modify_world_files(client, a_task_with_candidates):
    world_id = client.get("/api/world").get_json()["world_id"]
    dirs = [REPO_ROOT / "data" / sub / world_id for sub in ("cache/worlds", "observable", "ground_truth")]

    def _snapshot():
        return [{p.name: p.stat().st_mtime for p in d.iterdir()} if d.exists() else {} for d in dirs]

    before = _snapshot()
    client.get(f"/api/exposure/{a_task_with_candidates}")
    assert _snapshot() == before
