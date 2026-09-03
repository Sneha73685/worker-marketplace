"""
Tests for the ground-truth reconstruction + evaluation input seam:

  simulator/behavior_model.py::build_task_hidden_state_bundle
      (promoted from the former private _build_task_hidden_state_bundle --
       the single canonical implementation; unchanged logic)
  simulator/replay.py
      (re-exports it, alongside KeyedReplayDrawSource)
  experiments/run_single.py::GroundTruth, load_ground_truth,
      build_replay_hidden_state_bundle
      (disk I/O + bookkeeping only -- zero hidden-state semantics)

Core thesis under test, restated from the milestone brief: "The recommender
never sees hidden truth. The exposure policy never sees hidden truth.
Replay receives hidden truth only through the canonical simulator-owned
ground-truth reconstruction path." These tests prove each clause directly.

Per the existing test-suite convention, fixtures are small, local, and
self-contained.
"""

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.harness import RankedCandidate, rank_candidates, ranking_worker_ids
from experiments.run_single import (
    ActualExposure,
    GroundTruth,
    ObservableWorld,
    build_replay_hidden_state_bundle,
    compute_actual_exposure,
    load_ground_truth,
    replay_actual_exposure,
)
from features.boundary import FORBIDDEN_FIELD_NAMES
from features.feature_sets import FeatureBuildContext, build_candidate_feature_frame
from models.b0_nearest import B0Nearest
from simulator.behavior_model import build_task_hidden_state_bundle as canonical_builder
from simulator.candidate_filter import compute_candidate_pool, zone_centroids
from simulator.replay import (
    KeyedReplayDrawSource,
    build_task_hidden_state_bundle,
    replay_funnel,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_SINGLE_SOURCE = REPO_ROOT / "experiments" / "run_single.py"
REPLAY_SOURCE = REPO_ROOT / "simulator" / "replay.py"
BEHAVIOR_MODEL_SOURCE = REPO_ROOT / "simulator" / "behavior_model.py"
HARNESS_SOURCE = REPO_ROOT / "evaluation" / "harness.py"


# ---------------------------------------------------------------------------
# Local, self-contained fixtures: a tiny multi-task, multi-customer,
# multi-worker world assembled directly as ground-truth/observable
# DataFrames (no real world_builder.build_world call needed for the
# hand-built-fixture tier -- Part B below exercises a real generated world).
# ---------------------------------------------------------------------------

def _taxonomy() -> dict:
    return {"categories": [{"category_id": "plumbing"}], "bridge_skills": []}


def _zones() -> dict:
    return {"zones": [{"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"}]}


def _observable_workers(worker_ids) -> pd.DataFrame:
    n = len(worker_ids)
    return pd.DataFrame({
        "worker_id": list(worker_ids),
        "zone_id": ["z1"] * n,
        "service_radius_km": [50.0] * n,
        "declared_category": ["plumbing"] * n,
        "declared_subskill_tags": [[] for _ in range(n)],
        "years_experience": [1] * n,
        "declared_price": [100.0] * n,
        "verification_flag": [True] * n,
        "joined_at": [pd.Timestamp("2024-01-01")] * n,
    })


def _hidden_workers(worker_ids, *, competence_by_worker=None, reliability_by_worker=None) -> pd.DataFrame:
    competence_by_worker = competence_by_worker or {}
    reliability_by_worker = reliability_by_worker or {}
    return pd.DataFrame({
        "worker_id": list(worker_ids),
        "true_specialization_vector": [[1.0] for _ in worker_ids],
        "true_competence": [competence_by_worker.get(w, 0.5) for w in worker_ids],
        "true_reliability": [reliability_by_worker.get(w, 0.5) for w in worker_ids],
        "bio_quality_noise": [0.0 for _ in worker_ids],
    })


def _hidden_customers(customer_ids, *, type_by_customer=None) -> pd.DataFrame:
    type_by_customer = type_by_customer or {}
    return pd.DataFrame({
        "customer_id": list(customer_ids),
        "customer_type": [type_by_customer.get(c, "satisficer") for c in customer_ids],
        "price_sensitivity": [0.5 for _ in customer_ids],
        "trust_sensitivity": [0.5 for _ in customer_ids],
        "comparison_thoroughness": [0.5 for _ in customer_ids],
    })


def _suitability_table(pairs_and_s) -> pd.DataFrame:
    """pairs_and_s: list of (task_id, worker_id, S)."""
    return pd.DataFrame({
        "task_id": [p[0] for p in pairs_and_s],
        "worker_id": [p[1] for p in pairs_and_s],
        "S": [p[2] for p in pairs_and_s],
    })


def _task(**overrides) -> pd.Series:
    base = dict(
        task_id="task_000001", customer_id="cust_000001", zone_id="z1",
        declared_category="plumbing", free_text="x", urgency=1,
        budget=100.0, posted_at=pd.Timestamp("2024-06-01"),
    )
    base.update(overrides)
    return pd.Series(base)


def _imported_modules(py_file: Path) -> set:
    tree = ast.parse(py_file.read_text(), filename=str(py_file))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                modules.add(node.module)
    return modules


# ===========================================================================
# PART A: hand-built fixtures -- canonical builder shape/selection/isolation
# ===========================================================================

# --- Canonical builder (1-10) ---

def test_builder_returns_the_exact_structure_replay_requires():
    workers = _observable_workers(["worker_000001"])
    hidden_workers = _hidden_workers(["worker_000001"])
    hidden_customers = _hidden_customers(["cust_000001"])
    suitability_by_pair = {("task_000001", "worker_000001"): 0.7}
    task = _task()
    customer_row = hidden_customers.set_index("customer_id").loc["cust_000001"]

    bundle = canonical_builder(
        task, customer_row, ["worker_000001"],
        hidden_workers.set_index("worker_id"), workers.set_index("worker_id"),
        suitability_by_pair, _taxonomy(),
    )
    assert set(bundle.keys()) == {"customer", "urgency", "posted_at", "workers"}
    # must not raise -- replay's own validation accepts it
    result = replay_funnel(["worker_000001"], bundle, KeyedReplayDrawSource(world_seed=1, task_id="task_000001"))
    assert "interactions" in result and "behavior_draws" in result


def test_required_customer_fields_are_present():
    bundle = _small_bundle()
    assert set(bundle["customer"].keys()) == {
        "customer_type", "price_sensitivity", "trust_sensitivity", "comparison_thoroughness",
    }


def test_required_worker_fields_are_present():
    bundle = _small_bundle()
    worker_fields = set(next(iter(bundle["workers"].values())).keys())
    assert worker_fields == {"S", "true_reliability", "true_competence", "category_match_score", "price_fit", "verification_flag"}


def test_required_task_fields_are_present():
    bundle = _small_bundle()
    assert "urgency" in bundle
    assert "posted_at" in bundle


def _small_bundle(**task_overrides):
    task = _task(**task_overrides)
    workers = _observable_workers(["worker_000001"])
    hidden_workers = _hidden_workers(["worker_000001"])
    hidden_customers = _hidden_customers(["cust_000001"])
    suitability_by_pair = {(task["task_id"], "worker_000001"): 0.7}
    customer_row = hidden_customers.set_index("customer_id").loc["cust_000001"]
    return canonical_builder(
        task, customer_row, ["worker_000001"],
        hidden_workers.set_index("worker_id"), workers.set_index("worker_id"),
        suitability_by_pair, _taxonomy(),
    )


def test_reconstruction_is_deterministic_across_repeated_calls():
    workers = _observable_workers(["worker_000001", "worker_000002"])
    hidden_workers = _hidden_workers(["worker_000001", "worker_000002"])
    hidden_customers = _hidden_customers(["cust_000001"])
    suitability_by_pair = {("task_000001", "worker_000001"): 0.3, ("task_000001", "worker_000002"): 0.9}
    task = _task()
    customer_row = hidden_customers.set_index("customer_id").loc["cust_000001"]

    args = (task, customer_row, ["worker_000001", "worker_000002"],
            hidden_workers.set_index("worker_id"), workers.set_index("worker_id"), suitability_by_pair, _taxonomy())
    bundle_a = canonical_builder(*args)
    bundle_b = canonical_builder(*args)
    assert bundle_a == bundle_b


def test_no_rng_is_used_by_the_builder_or_ground_truth_loader():
    for source in (BEHAVIOR_MODEL_SOURCE.read_text(), RUN_SINGLE_SOURCE.read_text()):
        pass  # (source-level check happens per-function below to avoid file-wide false positives)

    for func in (canonical_builder, load_ground_truth, build_replay_hidden_state_bundle):
        source = inspect.getsource(func)
        assert "np.random" not in source
        assert "SeedSequence" not in source
        assert ".random(" not in source
        assert ".choice(" not in source

    state_before = np.random.get_state()
    _small_bundle()
    state_after = np.random.get_state()
    assert state_before[0] == state_after[0]
    assert np.array_equal(state_before[1], state_after[1])


# --- Ground truth provenance (11-14) ---

def test_reconstruction_reads_generated_ground_truth_values_unchanged():
    workers = _observable_workers(["worker_000001"])
    hidden_workers = _hidden_workers(["worker_000001"], competence_by_worker={"worker_000001": 0.87}, reliability_by_worker={"worker_000001": 0.12})
    hidden_customers = _hidden_customers(["cust_000001"])
    suitability_by_pair = {("task_000001", "worker_000001"): 0.42}
    task = _task()
    customer_row = hidden_customers.set_index("customer_id").loc["cust_000001"]

    bundle = canonical_builder(
        task, customer_row, ["worker_000001"],
        hidden_workers.set_index("worker_id"), workers.set_index("worker_id"),
        suitability_by_pair, _taxonomy(),
    )
    assert bundle["workers"]["worker_000001"]["true_competence"] == pytest.approx(0.87)
    assert bundle["workers"]["worker_000001"]["true_reliability"] == pytest.approx(0.12)
    assert bundle["workers"]["worker_000001"]["S"] == pytest.approx(0.42)


def test_canonical_builder_signature_has_no_interactions_or_outcome_parameter():
    params = set(inspect.signature(canonical_builder).parameters)
    for forbidden in ("interactions", "rating", "booking_outcome", "funnel_depth", "rank_position"):
        assert forbidden not in params


def test_ground_truth_functions_never_reference_observed_outcome_fields():
    for func in (canonical_builder, load_ground_truth, build_replay_hidden_state_bundle):
        source = inspect.getsource(func)
        for forbidden in ("rating", "booking_outcome", "funnel_depth", "interactions[", "read_interactions"):
            assert forbidden not in source, f"{func.__name__} unexpectedly references {forbidden!r}"


def test_suitability_is_not_a_substitute_for_true_competence_or_true_reliability():
    """S and true_competence/true_reliability must be independently
    sourced -- proven by making them numerically different and confirming
    neither leaks into the other."""
    workers = _observable_workers(["worker_000001"])
    hidden_workers = _hidden_workers(["worker_000001"], competence_by_worker={"worker_000001": 0.9}, reliability_by_worker={"worker_000001": 0.8})
    hidden_customers = _hidden_customers(["cust_000001"])
    suitability_by_pair = {("task_000001", "worker_000001"): 0.1}  # deliberately far from competence/reliability
    task = _task()
    customer_row = hidden_customers.set_index("customer_id").loc["cust_000001"]

    bundle = canonical_builder(
        task, customer_row, ["worker_000001"],
        hidden_workers.set_index("worker_id"), workers.set_index("worker_id"),
        suitability_by_pair, _taxonomy(),
    )
    w = bundle["workers"]["worker_000001"]
    assert w["S"] == pytest.approx(0.1)
    assert w["true_competence"] == pytest.approx(0.9)
    assert w["true_reliability"] == pytest.approx(0.8)
    assert w["S"] != w["true_competence"]
    assert w["S"] != w["true_reliability"]


# --- Isolation (15-18) ---

def test_feature_frame_never_receives_hidden_state_fields():
    task = _task()
    workers = _observable_workers(["worker_000001"])
    ctx = FeatureBuildContext(
        task=task, worker_ids=["worker_000001"], workers=workers, tasks=pd.DataFrame([task]),
        interactions=pd.DataFrame({"task_id": [], "worker_id": [], "booking_outcome": [], "rating": []}),
        taxonomy=_taxonomy(), zones=_zones(), detour_factor=1.3,
        fitted_price_state={"category_medians": {}, "global_median": 100.0},
    )
    frame = build_candidate_feature_frame("B1", ctx)
    assert not (set(frame.columns) - {"task_id", "worker_id"}) & FORBIDDEN_FIELD_NAMES
    for hidden_field in ("true_competence", "true_reliability", "S", "customer_type"):
        assert hidden_field not in frame.columns


def test_model_score_input_never_receives_hidden_state_fields():
    task = _task()
    workers = _observable_workers(["worker_000001", "worker_000002"])
    ctx = FeatureBuildContext(
        task=task, worker_ids=["worker_000001", "worker_000002"], workers=workers, tasks=pd.DataFrame([task]),
        interactions=pd.DataFrame({"task_id": [], "worker_id": [], "booking_outcome": [], "rating": []}),
        taxonomy=_taxonomy(), zones=_zones(), detour_factor=1.3,
        fitted_price_state={"category_medians": {}, "global_median": 100.0},
    )
    frame = build_candidate_feature_frame("B0", ctx)
    scores = B0Nearest().score(frame)
    assert len(scores) == 2
    assert "true_competence" not in frame.columns  # what the model actually saw


def test_ranking_result_never_carries_hidden_state_fields():
    score_frame = pd.DataFrame({"task_id": ["task_000001"] * 2, "worker_id": ["worker_000001", "worker_000002"], "score": [1.0, 2.0]})
    ranking = rank_candidates(score_frame, top_n=2).task_rankings[0]
    for candidate in ranking.full_ranking:
        assert set(vars(candidate).keys()) == {"worker_id", "score", "rank"}
        assert isinstance(candidate, RankedCandidate)


def test_exposure_result_never_carries_hidden_state_fields():
    workers = _observable_workers(["worker_000001", "worker_000002"])
    task = _task()
    centroids = zone_centroids(_zones())
    pool = compute_candidate_pool(task, workers, _taxonomy(), centroids, detour_factor=1.3)
    from experiments.run_single import build_exposure_rng
    exposure = compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon=0.5, top_n=2, rng=build_exposure_rng(1))
    assert "true_competence" not in exposure.exposure_records.columns
    assert "S" not in exposure.exposure_records.columns


# ===========================================================================
# PART B: replay integration with a controlled fixture
# ===========================================================================

def test_reconstructed_bundle_can_be_passed_directly_to_replay_funnel():
    bundle = _small_bundle()
    rng = KeyedReplayDrawSource(world_seed=5, task_id="task_000001")
    result = replay_funnel(["worker_000001"], bundle, rng)
    assert result["interactions"][0]["worker_id"] == "worker_000001"


def test_replay_funnel_contract_still_exactly_three_arguments():
    params = list(inspect.signature(replay_funnel).parameters)
    assert params == ["ranking", "hidden_state_bundle", "rng"]


def test_replay_output_is_structurally_valid():
    bundle = _small_bundle()
    rng = KeyedReplayDrawSource(world_seed=5, task_id="task_000001")
    result = replay_funnel(["worker_000001"], bundle, rng)
    assert set(result.keys()) == {"interactions", "behavior_draws"}
    row = result["interactions"][0]
    assert row["funnel_depth"] in (0, 1, 2, 3, 4)


def test_known_fixture_produces_a_deterministic_expected_structure():
    bundle = _small_bundle()
    rng_a = KeyedReplayDrawSource(world_seed=123, task_id="task_000001")
    rng_b = KeyedReplayDrawSource(world_seed=123, task_id="task_000001")
    result_a = replay_funnel(["worker_000001"], bundle, rng_a)
    result_b = replay_funnel(["worker_000001"], bundle, rng_b)
    assert result_a == result_b


# ===========================================================================
# PART C: real generated world integration
# ===========================================================================

def _small_taxonomy() -> dict:
    return {
        "categories": [{"category_id": "plumbing"}, {"category_id": "electrical"}],
        "sub_skills": [
            {"skill_id": "plumbing_a", "category_id": "plumbing"},
            {"skill_id": "electrical_a", "category_id": "electrical"},
        ],
        "crosscutting_skills": [{"skill_id": "crosscutting_professionalism"}],
        "bridge_skills": [{"skill_id": "bridge_x", "grants_categories": ["plumbing", "electrical"]}],
        "task_types": [
            {"task_type_id": "leaking_pipe", "category_weights": {"plumbing": 1.0}, "difficulty_tag": "medium"},
            {"task_type_id": "switchboard_fault", "category_weights": {"electrical": 1.0}, "difficulty_tag": "high"},
        ],
    }


def _small_zones() -> dict:
    return {"zones": [
        {"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"},
        {"zone_id": "z2", "name": "Z2", "lat": 13.0, "long": 77.5, "density_tier": "medium"},
    ]}


def _small_world_config() -> dict:
    return {
        "world_seed": 800, "n_workers": 15, "n_customers": 10, "n_tasks": 30,
        "window_days": 60, "detour_factor": 1.3, "exposure_top_n": 5, "baseline_policy_epsilon": 0.15,
    }


def test_generated_world_ground_truth_builder_replay_pipeline_works(tmp_path):
    from experiments.run_single import acquire_world, build_exposure_rng

    world_config = _small_world_config()
    roots = dict(ground_truth_root=tmp_path / "gt", observable_root=tmp_path / "obs", cache_root=tmp_path / "cache")
    world = acquire_world(world_config["world_seed"], world_config, _small_taxonomy(), _small_zones(), **roots)

    task = world.tasks.iloc[3]
    centroids = zone_centroids(_small_zones())
    pool = compute_candidate_pool(task, world.workers, _small_taxonomy(), centroids, detour_factor=1.3)
    assert len(pool) > 0

    rng = build_exposure_rng(world_config["world_seed"])
    exposure = compute_actual_exposure(task, pool, _small_taxonomy(), centroids, 1.3, epsilon=0.15, top_n=3, rng=rng)
    assert len(exposure.exposed_ranking) > 0

    ground_truth = load_ground_truth(world.world_id, ground_truth_root=roots["ground_truth_root"])
    bundle = build_replay_hidden_state_bundle(task, exposure.exposed_ranking, world, ground_truth, _small_taxonomy())

    replay_rng = KeyedReplayDrawSource(world_seed=world_config["world_seed"], task_id=task["task_id"])
    result = replay_actual_exposure(exposure, bundle, replay_rng)

    observed = [row["worker_id"] for row in result["interactions"]]
    assert observed == list(exposure.exposed_ranking)


def test_builder_selects_the_correct_task_customer_and_workers_from_a_multi_task_world(tmp_path):
    """Cross-checks the reconstructed bundle's customer/urgency/posted_at
    and worker true_competence values against the raw ground-truth tables
    for a SPECIFIC task, in a world with many tasks/customers/workers --
    proving no cross-task/customer/worker mixup."""
    from experiments.run_single import acquire_world

    world_config = _small_world_config()
    roots = dict(ground_truth_root=tmp_path / "gt", observable_root=tmp_path / "obs", cache_root=tmp_path / "cache")
    world = acquire_world(world_config["world_seed"], world_config, _small_taxonomy(), _small_zones(), **roots)
    ground_truth = load_ground_truth(world.world_id, ground_truth_root=roots["ground_truth_root"])

    task = world.tasks.iloc[7]
    centroids = zone_centroids(_small_zones())
    pool = compute_candidate_pool(task, world.workers, _small_taxonomy(), centroids, detour_factor=1.3)
    shown = pool["worker_id"].tolist()[:2]
    assert len(shown) == 2

    bundle = build_replay_hidden_state_bundle(task, shown, world, ground_truth, _small_taxonomy())

    # correct task
    assert bundle["urgency"] == int(task["urgency"])
    assert bundle["posted_at"] == task["posted_at"]

    # correct customer
    expected_customer = ground_truth.hidden_customers.set_index("customer_id").loc[task["customer_id"]]
    assert bundle["customer"]["customer_type"] == expected_customer["customer_type"]
    assert bundle["customer"]["price_sensitivity"] == pytest.approx(expected_customer["price_sensitivity"])

    # correct workers -- exactly `shown`, not the whole world
    assert set(bundle["workers"].keys()) == set(shown)
    hidden_workers_idx = ground_truth.hidden_workers.set_index("worker_id")
    for worker_id in shown:
        assert bundle["workers"][worker_id]["true_competence"] == pytest.approx(hidden_workers_idx.loc[worker_id, "true_competence"])
        assert bundle["workers"][worker_id]["true_reliability"] == pytest.approx(hidden_workers_idx.loc[worker_id, "true_reliability"])


# ===========================================================================
# PART D: no duplicate implementation
# ===========================================================================

def test_exactly_one_canonical_bundle_builder_definition_exists_in_the_repository():
    definitions = []
    for py_file in REPO_ROOT.rglob("*.py"):
        if "__pycache__" in py_file.parts or py_file.parts[0:1] == (".venv",):
            continue
        if ".venv" in py_file.parts:
            continue
        tree = ast.parse(py_file.read_text(), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in (
                "build_task_hidden_state_bundle", "_build_task_hidden_state_bundle",
            ):
                definitions.append((str(py_file.relative_to(REPO_ROOT)), node.name))
    assert definitions == [("simulator/behavior_model.py", "build_task_hidden_state_bundle")], (
        f"expected exactly one canonical definition, found: {definitions}"
    )


def test_no_private_underscore_variant_remains():
    assert "_build_task_hidden_state_bundle" not in BEHAVIOR_MODEL_SOURCE.read_text()


def test_generate_behavior_routes_through_the_canonical_public_name():
    source = BEHAVIOR_MODEL_SOURCE.read_text()
    assert "bundle = build_task_hidden_state_bundle(" in source


def test_replay_and_run_single_import_the_same_object_not_copies():
    import experiments.run_single as run_single_module
    assert run_single_module.build_task_hidden_state_bundle is canonical_builder
    assert build_task_hidden_state_bundle is canonical_builder


# ===========================================================================
# PART E: architecture
# ===========================================================================

def test_ground_truth_specific_functions_reference_no_model_or_feature_symbol():
    """run_single.py as a whole legitimately imports models.b0_nearest/
    b1_weighted (for scoring, a different section of this file) -- so the
    real invariant to check is that THESE TWO functions specifically never
    reference any model/feature/ranking/exposure symbol, not that the file
    has zero such imports anywhere."""
    for func in (load_ground_truth, build_replay_hidden_state_bundle):
        source = inspect.getsource(func)
        assert "B0Nearest" not in source
        assert "B1Weighted" not in source
        assert "build_candidate_feature_frame" not in source
        assert "rank_candidates" not in source
        assert "apply_exposure_policy" not in source


def test_no_ad_hoc_filesystem_access_scattered_into_replay():
    source = REPLAY_SOURCE.read_text()
    assert "open(" not in source
    assert "read_parquet" not in source
    assert "Path(" not in source


def test_harness_still_has_zero_simulator_imports():
    imported = _imported_modules(HARNESS_SOURCE)
    assert not any(m == "simulator" or m.startswith("simulator.") for m in imported)


def test_no_hidden_state_builder_defined_in_the_pure_ranking_layer():
    source = HARNESS_SOURCE.read_text()
    assert "def build_task_hidden_state_bundle" not in source
    assert "hidden_state_bundle" not in source


def test_no_hidden_state_builder_defined_in_feature_code():
    for path in (REPO_ROOT / "features" / "feature_sets.py", REPO_ROOT / "features" / "point_in_time.py", REPO_ROOT / "features" / "boundary.py"):
        source = path.read_text()
        assert "hidden_state_bundle" not in source
        assert "def build_task_hidden_state_bundle" not in source


def test_no_hidden_state_fields_added_to_observable_world():
    assert set(ObservableWorld.__dataclass_fields__) == {
        "world_id", "workers", "customers", "tasks", "interactions", "split_assignment",
    }


def test_ground_truth_dataclass_fields_are_exactly_what_replay_reconstruction_needs():
    assert set(GroundTruth.__dataclass_fields__) == {"hidden_workers", "hidden_customers", "suitability_by_pair"}
