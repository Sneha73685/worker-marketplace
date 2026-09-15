"""
Tests for experiments/run_single.py: the first vertical slice of the
experiment orchestration pipeline (world -> split -> candidate pool ->
feature frame -> model fit -> model score), per the Evaluation/Experiment
Harness Audit's recommended next milestone.

Two tiers, matching the existing suite's own style (e.g.
tests/test_split_assignment.py mixes small synthetic checks with one real
end-to-end integration test):

  A. Fast, hand-built small fixtures (no real world generation) exercising
     ObservableWorld / tasks_for_split / build_task_feature_frame /
     build_split_feature_frame / groups / scoring helpers precisely.

  B. A small REAL generated world (via simulator.world_builder.build_world,
     written under tmp_path -- never data/) exercising acquisition,
     cache-reuse, determinism, and the full run_single pipeline.

No world data is committed anywhere by these tests; everything lives under
pytest's tmp_path and is discarded after the test session.
"""

import ast
import builtins
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.run_single import (
    ExperimentRunResult,
    ObservableWorld,
    _build_train_fit_input,
    acquire_world,
    attach_scores,
    build_ranker,
    build_split_feature_frame,
    build_task_feature_frame,
    build_task_id_groups,
    feature_set_for_model_type,
    run_single,
    tasks_for_split,
    validate_groups_alignment,
)
from features.boundary import FORBIDDEN_FIELD_NAMES, validate_feature_frame
from features.feature_sets import FEATURE_SETS
from models.b0_nearest import B0Nearest
from models.b1_weighted import B1Weighted
from simulator import candidate_filter, persistence
from simulator.config_loader import (
    load_and_validate_model_config,
    resolve_experiment_config,
)
from simulator.world_builder import build_world, compute_world_id, current_git_commit

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_SINGLE_SOURCE = REPO_ROOT / "experiments" / "run_single.py"

VALID_B1_WEIGHTS = {
    "distance_ratio": 1.0, "category_match": 2.0, "lexical_overlap": 1.0,
    "years_experience": 0.25, "price_fit": 1.0, "verification_flag": 0.25,
    "smoothed_reputation": 0.5,
}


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
# Tier A: hand-built small fixtures
# ===========================================================================

def _make_workers() -> pd.DataFrame:
    return pd.DataFrame({
        "worker_id": ["worker_000002", "worker_000001", "worker_000003"],
        "zone_id": ["z1", "z2", "z1"],
        "service_radius_km": [50.0, 50.0, 50.0],
        "declared_category": ["plumbing", "plumbing", "electrical"],
        "declared_subskill_tags": [["plumbing_leak_repair"], ["plumbing_pipe_fitting"], ["bridge_electrical"]],
        "years_experience": [2, 5, 0],
        "declared_price": [400.0, 500.0, 300.0],
        "verification_flag": [True, False, True],
        "joined_at": [pd.Timestamp("2024-01-01")] * 3,
    })


def _make_task(**overrides) -> pd.Series:
    base = dict(
        task_id="task_000010", customer_id="cust_000001", zone_id="z1",
        declared_category="plumbing", free_text="need a pipe fixed", urgency=1,
        budget=450.0, posted_at=pd.Timestamp("2024-06-01"),
    )
    base.update(overrides)
    return pd.Series(base)


def _make_taxonomy() -> dict:
    return {
        "categories": [{"category_id": "plumbing"}, {"category_id": "electrical"}],
        "bridge_skills": [{"skill_id": "bridge_electrical", "grants_categories": ["electrical"]}],
    }


def _make_zones() -> dict:
    return {"zones": [
        {"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"},
        {"zone_id": "z2", "name": "Z2", "lat": 13.0, "long": 77.7, "density_tier": "medium"},
    ]}


def _make_observable_world(*, tasks: pd.DataFrame, split_assignment: pd.DataFrame, interactions=None) -> ObservableWorld:
    return ObservableWorld(
        world_id="test_world",
        workers=_make_workers(),
        customers=pd.DataFrame({"customer_id": ["cust_000001"], "zone_id": ["z1"], "joined_at": [pd.Timestamp("2024-01-01")]}),
        tasks=tasks,
        interactions=interactions if interactions is not None else pd.DataFrame(
            {"task_id": [], "worker_id": [], "booking_outcome": [], "rating": []}
        ),
        split_assignment=split_assignment,
    )


# ---------------------------------------------------------------------------
# tasks_for_split (requirements 2, 3, 14)
# ---------------------------------------------------------------------------

def test_train_val_test_task_assignment_is_respected():
    tasks = pd.DataFrame({
        "task_id": [f"task_{i:06d}" for i in range(1, 6)],
        "posted_at": [pd.Timestamp("2024-01-01") + pd.Timedelta(days=i) for i in range(5)],
        "customer_id": ["c1"] * 5, "zone_id": ["z1"] * 5, "declared_category": ["plumbing"] * 5,
        "free_text": ["x"] * 5, "urgency": [1] * 5, "budget": [100.0] * 5,
    })
    split_assignment = pd.DataFrame({
        "task_id": tasks["task_id"],
        "split_name": ["train", "train", "train", "val", "test"],
        "day_index": range(5),
    })
    world = _make_observable_world(tasks=tasks, split_assignment=split_assignment)

    train_tasks = tasks_for_split(world, "train")
    val_tasks = tasks_for_split(world, "val")
    test_tasks = tasks_for_split(world, "test")

    assert list(train_tasks["task_id"]) == ["task_000001", "task_000002", "task_000003"]
    assert list(val_tasks["task_id"]) == ["task_000004"]
    assert list(test_tasks["task_id"]) == ["task_000005"]


def test_no_task_appears_in_more_than_one_split():
    tasks = pd.DataFrame({
        "task_id": [f"task_{i:06d}" for i in range(1, 11)],
        "posted_at": [pd.Timestamp("2024-01-01") + pd.Timedelta(days=i) for i in range(10)],
        "customer_id": ["c1"] * 10, "zone_id": ["z1"] * 10, "declared_category": ["plumbing"] * 10,
        "free_text": ["x"] * 10, "urgency": [1] * 10, "budget": [100.0] * 10,
    })
    split_assignment = pd.DataFrame({
        "task_id": tasks["task_id"],
        "split_name": ["train"] * 6 + ["val"] * 2 + ["test"] * 2,
        "day_index": range(10),
    })
    world = _make_observable_world(tasks=tasks, split_assignment=split_assignment)

    train_ids = set(tasks_for_split(world, "train")["task_id"])
    val_ids = set(tasks_for_split(world, "val")["task_id"])
    test_ids = set(tasks_for_split(world, "test")["task_id"])

    assert not (train_ids & val_ids)
    assert not (train_ids & test_ids)
    assert not (val_ids & test_ids)
    assert train_ids | val_ids | test_ids == set(tasks["task_id"])


def test_task_ordering_is_deterministic_by_posted_at_then_task_id():
    tasks = pd.DataFrame({
        "task_id": ["task_000003", "task_000001", "task_000002"],
        "posted_at": [pd.Timestamp("2024-01-01")] * 3,  # tie -> broken by task_id
        "customer_id": ["c1"] * 3, "zone_id": ["z1"] * 3, "declared_category": ["plumbing"] * 3,
        "free_text": ["x"] * 3, "urgency": [1] * 3, "budget": [100.0] * 3,
    })
    split_assignment = pd.DataFrame({"task_id": tasks["task_id"], "split_name": ["train"] * 3, "day_index": [0, 0, 0]})
    world = _make_observable_world(tasks=tasks, split_assignment=split_assignment)

    ordered_a = tasks_for_split(world, "train")
    ordered_b = tasks_for_split(world, "train")
    assert list(ordered_a["task_id"]) == ["task_000001", "task_000002", "task_000003"]
    assert list(ordered_a["task_id"]) == list(ordered_b["task_id"])


# ---------------------------------------------------------------------------
# Candidate pool -> FeatureBuildContext (requirements 4, 5)
# ---------------------------------------------------------------------------

def test_candidate_pool_is_computed_through_existing_candidate_filter():
    task = _make_task()
    zone_centroid_map = candidate_filter.zone_centroids(_make_zones())
    expected_pool = candidate_filter.compute_candidate_pool(
        task, _make_workers(), _make_taxonomy(), zone_centroid_map, detour_factor=1.3,
    )
    expected_worker_ids = expected_pool["worker_id"].tolist()

    frame = build_task_feature_frame(
        task, "B1", _make_observable_world(tasks=pd.DataFrame([task]), split_assignment=pd.DataFrame()),
        _make_taxonomy(), _make_zones(), zone_centroid_map, 1.3, {"category_medians": {}, "global_median": 400.0},
    )
    assert list(frame["worker_id"]) == expected_worker_ids


def test_feature_build_context_receives_exactly_wq_worker_ids(monkeypatch):
    """Spy on FeatureBuildContext construction (via build_candidate_feature_frame's
    module) to prove worker_ids passed into the feature layer is EXACTLY
    compute_candidate_pool's own worker_id column -- not a superset, not a
    re-sorted copy, not independently re-derived."""
    import experiments.run_single as run_single_module

    captured = {}
    original = run_single_module.FeatureBuildContext

    def _spy_context(*args, **kwargs):
        ctx = original(*args, **kwargs)
        captured["worker_ids"] = list(ctx.worker_ids)
        return ctx

    monkeypatch.setattr(run_single_module, "FeatureBuildContext", _spy_context)

    task = _make_task()
    zone_centroid_map = candidate_filter.zone_centroids(_make_zones())
    expected_pool = candidate_filter.compute_candidate_pool(
        task, _make_workers(), _make_taxonomy(), zone_centroid_map, detour_factor=1.3,
    )

    build_task_feature_frame(
        task, "B1", _make_observable_world(tasks=pd.DataFrame([task]), split_assignment=pd.DataFrame()),
        _make_taxonomy(), _make_zones(), zone_centroid_map, 1.3, {"category_medians": {}, "global_median": 400.0},
    )
    assert captured["worker_ids"] == expected_pool["worker_id"].tolist()


# ---------------------------------------------------------------------------
# Feature frame generation, B0/B1 (requirements 6, 7)
# ---------------------------------------------------------------------------

def test_b0_feature_frame_has_expected_columns():
    task = _make_task()
    world = _make_observable_world(tasks=pd.DataFrame([task]), split_assignment=pd.DataFrame())
    frame = build_split_feature_frame("B0", pd.DataFrame([task]), world, _make_taxonomy(), _make_zones(), 1.3, {"category_medians": {}, "global_median": 400.0})
    assert list(frame.columns) == ["task_id", "worker_id", "distance_ratio"]


def test_b1_feature_frame_has_expected_columns():
    task = _make_task()
    world = _make_observable_world(tasks=pd.DataFrame([task]), split_assignment=pd.DataFrame())
    frame = build_split_feature_frame("B1", pd.DataFrame([task]), world, _make_taxonomy(), _make_zones(), 1.3, {"category_medians": {}, "global_median": 400.0})
    assert list(frame.columns) == ["task_id", "worker_id", *FEATURE_SETS["B1"]]


def test_multi_task_split_frame_preserves_task_contiguity_and_order():
    task_a = _make_task(task_id="task_000001", posted_at=pd.Timestamp("2024-01-01"))
    task_b = _make_task(task_id="task_000002", posted_at=pd.Timestamp("2024-01-02"))
    tasks = pd.DataFrame([task_a, task_b])
    world = _make_observable_world(tasks=tasks, split_assignment=pd.DataFrame())

    frame = build_split_feature_frame("B0", tasks, world, _make_taxonomy(), _make_zones(), 1.3, {"category_medians": {}, "global_median": 400.0})

    task_id_sequence = frame["task_id"].tolist()
    # contiguous: once a task_id changes, it never reappears
    seen = []
    for task_id in task_id_sequence:
        if not seen or seen[-1] != task_id:
            assert task_id not in seen, f"{task_id} is not contiguous"
            seen.append(task_id)
    assert seen == ["task_000001", "task_000002"]


# ---------------------------------------------------------------------------
# Scoring alignment (requirements 8, 9, 10)
# ---------------------------------------------------------------------------

def test_b0_score_length_matches_candidate_rows():
    task = _make_task()
    world = _make_observable_world(tasks=pd.DataFrame([task]), split_assignment=pd.DataFrame())
    frame = build_split_feature_frame("B0", pd.DataFrame([task]), world, _make_taxonomy(), _make_zones(), 1.3, {"category_medians": {}, "global_median": 400.0})
    scores = B0Nearest().score(frame)
    assert len(scores) == len(frame)


def test_b1_score_length_matches_candidate_rows():
    task = _make_task()
    world = _make_observable_world(tasks=pd.DataFrame([task]), split_assignment=pd.DataFrame())
    frame = build_split_feature_frame("B1", pd.DataFrame([task]), world, _make_taxonomy(), _make_zones(), 1.3, {"category_medians": {}, "global_median": 400.0})
    scores = B1Weighted(weights=VALID_B1_WEIGHTS).score(frame)
    assert len(scores) == len(frame)


def test_attach_scores_preserves_worker_alignment():
    task = _make_task()
    world = _make_observable_world(tasks=pd.DataFrame([task]), split_assignment=pd.DataFrame())
    frame = build_split_feature_frame("B1", pd.DataFrame([task]), world, _make_taxonomy(), _make_zones(), 1.3, {"category_medians": {}, "global_median": 400.0})
    model = B1Weighted(weights=VALID_B1_WEIGHTS)
    scores = model.score(frame)

    result = attach_scores(frame, scores, split_name="train", model_type="b1")
    assert list(result["worker_id"]) == list(frame["worker_id"])
    assert list(result["task_id"]) == list(frame["task_id"])
    np.testing.assert_array_equal(result["score"].to_numpy(), scores)


def test_attach_scores_rejects_mismatched_length():
    task = _make_task()
    world = _make_observable_world(tasks=pd.DataFrame([task]), split_assignment=pd.DataFrame())
    frame = build_split_feature_frame("B0", pd.DataFrame([task]), world, _make_taxonomy(), _make_zones(), 1.3, {"category_medians": {}, "global_median": 400.0})
    with pytest.raises(ValueError):
        attach_scores(frame, np.array([1.0, 2.0, 3.0, 4.0, 5.0]), split_name="train", model_type="b0")


# ---------------------------------------------------------------------------
# Groups (requirements 11, 12)
# ---------------------------------------------------------------------------

def test_groups_are_exactly_task_id_per_row():
    task_a = _make_task(task_id="task_000001")
    task_b = _make_task(task_id="task_000002")
    tasks = pd.DataFrame([task_a, task_b])
    world = _make_observable_world(tasks=tasks, split_assignment=pd.DataFrame())
    frame = build_split_feature_frame("B0", tasks, world, _make_taxonomy(), _make_zones(), 1.3, {"category_medians": {}, "global_median": 400.0})

    groups = build_task_id_groups(frame)
    assert list(groups) == list(frame["task_id"])
    validate_groups_alignment(groups, frame)  # must not raise


def test_groups_misalignment_is_rejected():
    task = _make_task()
    world = _make_observable_world(tasks=pd.DataFrame([task]), split_assignment=pd.DataFrame())
    frame = build_split_feature_frame("B1", pd.DataFrame([task]), world, _make_taxonomy(), _make_zones(), 1.3, {"category_medians": {}, "global_median": 400.0})

    bad_groups = pd.Series(["wrong_task"] * len(frame))
    with pytest.raises(ValueError):
        validate_groups_alignment(bad_groups, frame)

    wrong_length_groups = pd.Series(["task_000010"] * (len(frame) + 1))
    with pytest.raises(ValueError):
        validate_groups_alignment(wrong_length_groups, frame)


# ---------------------------------------------------------------------------
# PIT reputation anchoring, boundary hygiene (requirements 17, 18, 19)
# ---------------------------------------------------------------------------

def test_smoothed_reputation_uses_each_tasks_own_posted_at():
    scored_task = _make_task(task_id="task_000099", posted_at=pd.Timestamp("2024-03-01"))
    interactions = pd.DataFrame({
        "task_id": ["task_before", "task_after"],
        "worker_id": ["worker_000001", "worker_000001"],
        "booking_outcome": ["completed", "completed"],
        "rating": [5, 1],
    })
    tasks = pd.DataFrame({
        "task_id": ["task_before", "task_after", scored_task["task_id"]],
        "posted_at": [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-04-01"), scored_task["posted_at"]],
        "customer_id": ["c1"] * 3, "zone_id": ["z1"] * 3, "declared_category": ["plumbing"] * 3,
        "free_text": ["x"] * 3, "urgency": [1] * 3, "budget": [100.0] * 3,
    })
    world = _make_observable_world(tasks=tasks, split_assignment=pd.DataFrame(), interactions=interactions)

    frame = build_split_feature_frame(
        "B1", pd.DataFrame([scored_task]), world, _make_taxonomy(), _make_zones(), 1.3,
        {"category_medians": {}, "global_median": 400.0},
    )
    row = frame.loc[frame["worker_id"] == "worker_000001"].iloc[0]

    k = 10.0
    global_prior = 5.0  # only "task_before" is eligible
    expected = (5 + k * global_prior) / (1 + k)
    assert row["smoothed_reputation"] == pytest.approx(expected)


def test_no_hidden_state_or_suitability_columns_ever_enter_feature_frames():
    task = _make_task()
    world = _make_observable_world(tasks=pd.DataFrame([task]), split_assignment=pd.DataFrame())
    frame = build_split_feature_frame("B1", pd.DataFrame([task]), world, _make_taxonomy(), _make_zones(), 1.3, {"category_medians": {}, "global_median": 400.0})
    # task_id/worker_id are legitimately present as METADATA columns (and
    # are themselves in FORBIDDEN_FIELD_NAMES as *feature* names, which is
    # exactly why they may only ever appear as metadata) -- the real check
    # is that nothing else forbidden snuck in among the FEATURE columns.
    feature_columns = set(frame.columns) - {"task_id", "worker_id"}
    assert not (feature_columns & FORBIDDEN_FIELD_NAMES)
    validate_feature_frame(frame)  # must not raise


def test_observable_world_has_no_hidden_state_fields():
    assert set(ObservableWorld.__dataclass_fields__) == {
        "world_id", "workers", "customers", "tasks", "interactions", "split_assignment",
    }


# ---------------------------------------------------------------------------
# Empty candidate pool (requirement 20)
# ---------------------------------------------------------------------------

def test_empty_candidate_pool_produces_a_correctly_shaped_empty_frame_not_a_crash():
    # A task in a declared_category no worker holds (and no bridge skill
    # grants) -> W(q) is empty by construction.
    task = _make_task(declared_category="cleaning")
    taxonomy = {
        "categories": [{"category_id": "plumbing"}, {"category_id": "electrical"}, {"category_id": "cleaning"}],
        "bridge_skills": [{"skill_id": "bridge_electrical", "grants_categories": ["electrical"]}],
    }
    world = _make_observable_world(tasks=pd.DataFrame([task]), split_assignment=pd.DataFrame())

    frame = build_split_feature_frame("B1", pd.DataFrame([task]), world, taxonomy, _make_zones(), 1.3, {"category_medians": {}, "global_median": 400.0})
    assert len(frame) == 0
    assert list(frame.columns) == ["task_id", "worker_id", *FEATURE_SETS["B1"]]

    scores = B1Weighted(weights=VALID_B1_WEIGHTS).score(frame)
    assert len(scores) == 0

    result = attach_scores(frame, scores, split_name="train", model_type="b1")
    assert len(result) == 0
    assert list(result.columns) == ["task_id", "worker_id", "score", "split", "model_type"]


def test_empty_split_task_list_produces_a_correctly_shaped_empty_frame():
    world = _make_observable_world(tasks=pd.DataFrame(columns=["task_id", "posted_at"]), split_assignment=pd.DataFrame())
    empty_tasks = pd.DataFrame(columns=["task_id", "posted_at", "customer_id", "zone_id", "declared_category", "free_text", "urgency", "budget"])
    frame = build_split_feature_frame("B0", empty_tasks, world, _make_taxonomy(), _make_zones(), 1.3, {"category_medians": {}, "global_median": 400.0})
    assert len(frame) == 0
    assert list(frame.columns) == ["task_id", "worker_id", "distance_ratio"]


# ---------------------------------------------------------------------------
# Model construction (feature_set_for_model_type / build_ranker)
# ---------------------------------------------------------------------------

def test_feature_set_for_model_type_maps_b0_b1():
    assert feature_set_for_model_type("b0") == "B0"
    assert feature_set_for_model_type("b1") == "B1"


def test_feature_set_for_model_type_maps_naive_booking_to_b1():
    """M9's ranker reuses B1's own 7-feature set verbatim -- no new
    feature set is declared for it."""
    assert feature_set_for_model_type("naive_booking") == "B1"


def test_feature_set_for_model_type_maps_m10_lite_to_m10_lite_feature_set():
    """M10-lite's ranker uses the EXPANDED "M10_LITE" feature set -- never
    silently reused from B1/naive_booking's own "B1" mapping."""
    assert feature_set_for_model_type("m10_lite") == "M10_LITE"


def test_feature_set_for_model_type_maps_m10_history_lgbm_to_m10_history_feature_set():
    """The LightGBM model-family control uses the "M10_HISTORY" feature
    set (B1's 7 + completion_rate + contact_booking_conversion) -- never
    "M10_LITE" (which also has urgency/budget_missing) or "B1"."""
    assert feature_set_for_model_type("m10_history_lgbm") == "M10_HISTORY"


def test_feature_set_for_model_type_maps_m10_lite_lgbm_to_m10_lite_feature_set():
    """The richer-features LightGBM variant uses the "M10_LITE" feature set
    (M10_HISTORY's 9 + urgency + budget_missing) -- never "M10_HISTORY"."""
    assert feature_set_for_model_type("m10_lite_lgbm") == "M10_LITE"


def test_feature_set_for_model_type_rejects_unsupported():
    for unsupported in ("m2_a", "m2_b", "m3", "m4", "not_a_model"):
        with pytest.raises(ValueError):
            feature_set_for_model_type(unsupported)


def test_build_ranker_constructs_b0():
    ranker = build_ranker({"model_type": "b0", "model_seed": 0})
    assert isinstance(ranker, B0Nearest)


def test_build_ranker_constructs_b1_with_supplied_weights_not_a_duplicate():
    ranker = build_ranker({"model_type": "b1", "model_seed": 0, "weights": VALID_B1_WEIGHTS})
    assert isinstance(ranker, B1Weighted)
    # proves weights flow through from the config, not a hardcoded duplicate
    assert ranker._weights == VALID_B1_WEIGHTS


def test_build_ranker_rejects_m3():
    with pytest.raises(ValueError):
        build_ranker({"model_type": "m3", "model_seed": 0})


def test_build_ranker_constructs_naive_booking():
    from models.naive_booking_ranker import NaiveBookingRanker

    ranker = build_ranker({"model_type": "naive_booking", "model_seed": 0})
    assert isinstance(ranker, NaiveBookingRanker)


def test_build_ranker_constructs_m10_lite():
    from models.m10_lite_booking_ranker import M10LiteBookingRanker

    ranker = build_ranker({"model_type": "m10_lite", "model_seed": 0})
    assert isinstance(ranker, M10LiteBookingRanker)


def test_build_ranker_constructs_m10_history_lgbm():
    from models.m10_history_lgbm_ranker import M10HistoryLGBMRanker

    ranker = build_ranker({"model_type": "m10_history_lgbm", "model_seed": 0})
    assert isinstance(ranker, M10HistoryLGBMRanker)


def test_build_ranker_constructs_m10_lite_lgbm():
    from models.m10_lite_lgbm_ranker import M10LiteLGBMRanker

    ranker = build_ranker({"model_type": "m10_lite_lgbm", "model_seed": 0})
    assert isinstance(ranker, M10LiteLGBMRanker)


def test_build_ranker_uses_the_real_committed_b1_weights_yaml(project_root):
    resolved = load_and_validate_model_config(project_root / "config" / "model" / "b1_weights.yaml")
    ranker = build_ranker(resolved)
    assert isinstance(ranker, B1Weighted)


# ===========================================================================
# Tier B: real generated world (tmp_path only, nothing committed)
# ===========================================================================

def make_small_taxonomy() -> dict:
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


def make_small_zones() -> dict:
    return {"zones": [
        {"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"},
        {"zone_id": "z2", "name": "Z2", "lat": 13.0, "long": 77.5, "density_tier": "medium"},
    ]}


def make_world_config(**overrides) -> dict:
    cfg = {
        "world_seed": 800, "n_workers": 15, "n_customers": 10, "n_tasks": 30,
        "window_days": 60, "detour_factor": 1.3,
        "exposure_top_n": 5, "baseline_policy_epsilon": 0.15,
    }
    cfg.update(overrides)
    return cfg


def _roots(tmp_path):
    return dict(
        ground_truth_root=tmp_path / "ground_truth",
        observable_root=tmp_path / "observable",
        cache_root=tmp_path / "cache" / "worlds",
    )


def test_world_can_be_acquired_through_existing_world_apis(tmp_path):
    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    world = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **_roots(tmp_path))

    assert world.world_id == compute_world_id(world_config["world_seed"], world_config, taxonomy, zones)
    assert len(world.workers) == world_config["n_workers"]
    assert len(world.tasks) == world_config["n_tasks"]
    assert set(world.split_assignment["task_id"]) == set(world.tasks["task_id"])


def test_acquire_world_reuses_the_cache_on_a_second_call(tmp_path, monkeypatch):
    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    roots = _roots(tmp_path)

    first = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)

    import experiments.run_single as run_single_module

    def _explode(*args, **kwargs):
        raise AssertionError("build_world must not be called on a cache hit")

    monkeypatch.setattr(run_single_module, "build_world", _explode)

    second = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)
    assert second.world_id == first.world_id
    pd.testing.assert_frame_equal(
        first.tasks.sort_values("task_id").reset_index(drop=True),
        second.tasks.sort_values("task_id").reset_index(drop=True),
    )


# ---------------------------------------------------------------------------
# Cache-validity gap fix (M8 Step 1): world_meta.json existing is NOT
# sufficient for a cache hit -- its generation_code_commit must also match
# the current repository commit (canonical-architecture.md Section 25).
# ---------------------------------------------------------------------------

def _overwrite_generation_code_commit(world_id: str, cache_root, value) -> None:
    meta = persistence.read_world_meta(world_id, cache_root=cache_root)
    meta["generation_code_commit"] = value
    persistence.write_world_meta(meta, world_id, cache_root=cache_root)


def test_cache_with_matching_commit_is_still_reused(tmp_path):
    """No regression: a cache whose recorded commit matches the current one
    (the ordinary case -- this repo's own commit does not change mid-test)
    is still accepted, exactly as before this fix."""
    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    roots = _roots(tmp_path)

    first = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)

    import experiments.run_single as run_single_module

    def _explode(*args, **kwargs):
        raise AssertionError("build_world must not be called on a valid cache hit")

    monkeypatch_target = run_single_module.build_world
    run_single_module.build_world = _explode
    try:
        second = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)
    finally:
        run_single_module.build_world = monkeypatch_target

    assert second.world_id == first.world_id


def test_cache_with_mismatched_commit_is_not_reused(tmp_path):
    """A cached world whose world_meta.json records a DIFFERENT
    generation_code_commit than the current one must be treated as stale --
    acquire_world must regenerate it, never silently trust a
    world_meta.json existence check alone (the gap this fix closes)."""
    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    roots = _roots(tmp_path)

    first = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)
    _overwrite_generation_code_commit(first.world_id, roots["cache_root"], "0" * 40)

    import experiments.run_single as run_single_module

    calls = []
    original_build_world = run_single_module.build_world

    def _spy(*args, **kwargs):
        calls.append(True)
        return original_build_world(*args, **kwargs)

    run_single_module.build_world = _spy
    try:
        second = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)
    finally:
        run_single_module.build_world = original_build_world

    assert len(calls) == 1, "a commit mismatch must force regeneration through build_world"
    assert second.world_id == first.world_id
    # Regeneration also refreshes world_meta.json's commit back to the real one.
    refreshed_meta = persistence.read_world_meta(first.world_id, cache_root=roots["cache_root"])
    assert refreshed_meta["generation_code_commit"] == current_git_commit()


def test_cache_with_missing_commit_key_is_not_trusted(tmp_path):
    """An old-format world_meta.json lacking generation_code_commit
    entirely must never be silently trusted as valid."""
    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    roots = _roots(tmp_path)

    first = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)
    meta = persistence.read_world_meta(first.world_id, cache_root=roots["cache_root"])
    del meta["generation_code_commit"]
    persistence.write_world_meta(meta, first.world_id, cache_root=roots["cache_root"])

    import experiments.run_single as run_single_module

    calls = []
    original_build_world = run_single_module.build_world

    def _spy(*args, **kwargs):
        calls.append(True)
        return original_build_world(*args, **kwargs)

    run_single_module.build_world = _spy
    try:
        acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)
    finally:
        run_single_module.build_world = original_build_world

    assert len(calls) == 1, "a malformed (missing-key) world_meta.json must force regeneration"


def test_full_pipeline_b0_and_b1_end_to_end(tmp_path):
    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    roots = _roots(tmp_path)

    for model_config in (
        {"model_type": "b0", "model_seed": 0},
        {"model_type": "b1", "model_seed": 0, "weights": VALID_B1_WEIGHTS},
    ):
        result = run_single(
            world_seed=world_config["world_seed"], world_config=world_config,
            taxonomy=taxonomy, zones=zones, model_config=model_config, **roots,
        )
        assert isinstance(result, ExperimentRunResult)
        for split_name in ("train", "val", "test"):
            frame = result.feature_frames[split_name]
            scores = result.scores[split_name]
            assert len(frame) == len(scores)
            assert list(frame["worker_id"]) == list(scores["worker_id"])
            assert list(frame["task_id"]) == list(scores["task_id"])
            validate_feature_frame(frame)


def test_price_fallback_is_fit_exactly_once_from_train_only(tmp_path, monkeypatch):
    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    roots = _roots(tmp_path)

    import experiments.run_single as run_single_module

    calls = []
    original = run_single_module.fit_price_fallback_state

    def _spy(tasks, split_assignment):
        calls.append((tasks, split_assignment))
        return original(tasks, split_assignment)

    monkeypatch.setattr(run_single_module, "fit_price_fallback_state", _spy)

    run_single(
        world_seed=world_config["world_seed"], world_config=world_config,
        taxonomy=taxonomy, zones=zones,
        model_config={"model_type": "b0", "model_seed": 0}, **roots,
    )

    assert len(calls) == 1


def test_same_frozen_price_state_used_for_val_and_test(tmp_path, monkeypatch):
    """The frozen fitted_price_state object passed into every split's
    FeatureBuildContext must be the SAME object (never refit per split) --
    checked by capturing every FeatureBuildContext built across all three
    splits and asserting they all reference an equal fitted_price_state."""
    import experiments.run_single as run_single_module

    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    roots = _roots(tmp_path)

    captured_states = []
    original = run_single_module.FeatureBuildContext

    def _spy_context(*args, **kwargs):
        captured_states.append(kwargs["fitted_price_state"])
        return original(*args, **kwargs)

    monkeypatch.setattr(run_single_module, "FeatureBuildContext", _spy_context)

    run_single(
        world_seed=world_config["world_seed"], world_config=world_config,
        taxonomy=taxonomy, zones=zones,
        model_config={"model_type": "b0", "model_seed": 0}, **roots,
    )

    assert len(captured_states) > 0
    first_state = captured_states[0]
    assert all(state == first_state for state in captured_states)


def test_running_the_pipeline_twice_with_identical_inputs_is_reproducible(tmp_path):
    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    model_config = {"model_type": "b1", "model_seed": 0, "weights": VALID_B1_WEIGHTS}

    result_a = run_single(
        world_seed=world_config["world_seed"], world_config=world_config,
        taxonomy=taxonomy, zones=zones, model_config=model_config, **_roots(tmp_path / "a"),
    )
    result_b = run_single(
        world_seed=world_config["world_seed"], world_config=world_config,
        taxonomy=taxonomy, zones=zones, model_config=model_config, **_roots(tmp_path / "b"),
    )

    assert result_a.world_id == result_b.world_id
    for split_name in ("train", "val", "test"):
        pd.testing.assert_frame_equal(result_a.scores[split_name], result_b.scores[split_name])


def test_different_model_seeds_do_not_alter_b0_or_b1_outputs(tmp_path):
    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    roots = _roots(tmp_path)

    result_seed_1 = run_single(
        world_seed=world_config["world_seed"], world_config=world_config, taxonomy=taxonomy, zones=zones,
        model_config={"model_type": "b1", "model_seed": 1, "weights": VALID_B1_WEIGHTS}, **roots,
    )
    result_seed_2 = run_single(
        world_seed=world_config["world_seed"], world_config=world_config, taxonomy=taxonomy, zones=zones,
        model_config={"model_type": "b1", "model_seed": 999999, "weights": VALID_B1_WEIGHTS}, **roots,
    )

    for split_name in ("train", "val", "test"):
        np.testing.assert_array_equal(
            result_seed_1.scores[split_name]["score"].to_numpy(),
            result_seed_2.scores[split_name]["score"].to_numpy(),
        )


def test_run_single_touches_no_global_random_state(tmp_path):
    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    state_before = np.random.get_state()

    run_single(
        world_seed=world_config["world_seed"], world_config=world_config,
        taxonomy=taxonomy, zones=zones,
        model_config={"model_type": "b1", "model_seed": 0, "weights": VALID_B1_WEIGHTS}, **_roots(tmp_path),
    )

    state_after = np.random.get_state()
    assert state_before[0] == state_after[0]
    assert np.array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]


def test_world_and_model_seed_are_never_conflated():
    """Structural proof: run_single's own source never passes model_seed
    into acquire_world/world generation, and never passes world_seed into
    ranker.fit."""
    source = RUN_SINGLE_SOURCE.read_text()
    # model_seed is read from model_config and used only as ranker.fit's arg
    assert 'model_seed = model_config["model_seed"]' in source
    assert "ranker.fit(train_fit_input, train_groups, model_seed)" in source
    # acquire_world is only ever called with world_seed, never model_seed
    assert "acquire_world(\n        world_seed, world_config, taxonomy, zones," in source


# ---------------------------------------------------------------------------
# Real experiment-config resolution integration (proves the "experiment
# config -> resolve -> acquire world" chain works through the actual
# resolve_experiment_config, not a bespoke path)
# ---------------------------------------------------------------------------

def _write_yaml(path: Path, data: dict) -> None:
    import yaml
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def test_resolve_experiment_config_feeds_directly_into_run_single(tmp_path):
    config_root = tmp_path / "config"

    world_cfg = make_world_config()
    world_cfg["sensitivity_parameters"] = {
        name: {"level": "medium", "allowed_levels": ["low", "medium", "high"]}
        for name in (
            "worker_density", "interaction_sparsity", "position_bias_strength",
            "cold_start_proportion", "profile_noise", "task_description_ambiguity",
            "customer_behavior_heterogeneity",
        )
    }
    _write_yaml(config_root / "world" / "small.yaml", world_cfg)

    model_cfg = {"model_type": "b1", "model_seed": 0, "weights": VALID_B1_WEIGHTS}
    _write_yaml(config_root / "model" / "b1_small.yaml", model_cfg)

    experiment_cfg = {
        "world_config": "small.yaml",
        "model_configs": ["b1_small.yaml"],
        "seeds": [world_cfg["world_seed"]],
        "split_strategy": "temporal",
    }
    experiment_path = config_root / "experiment" / "small_experiment.yaml"
    _write_yaml(experiment_path, experiment_cfg)

    resolved = resolve_experiment_config(experiment_path, config_root)

    taxonomy, zones = make_small_taxonomy(), make_small_zones()
    single_model_config = resolved["model_configs"]["b1_small.yaml"]

    result = run_single(
        world_seed=resolved["seeds"][0],
        world_config=resolved["world_config"],
        taxonomy=taxonomy,
        zones=zones,
        model_config=single_model_config,
        **_roots(tmp_path / "acquired"),
    )
    assert isinstance(result, ExperimentRunResult)
    assert len(result.scores["train"]) == len(result.feature_frames["train"])


# ---------------------------------------------------------------------------
# Import hygiene / no filesystem surprises beyond the sanctioned world I/O
# ---------------------------------------------------------------------------

def test_run_single_imports_only_the_two_evaluation_modules_that_own_shared_types():
    """Was "run_single never imports evaluation at all" -- true when this
    test was written (the ranking milestone), no longer the correct
    invariant now that the Funnel Evaluation Harness milestone resolved
    the ground-truth/ActualExposure type-ownership boundary by moving
    those types INTO evaluation.harness / evaluation.funnel_metrics and
    having run_single import them from there (the canonical, sanctioned
    `evaluation -> experiments` forward direction -- never the reverse).
    The real invariant going forward: run_single imports exactly those two
    modules for their shared types, and nothing else under evaluation/
    (no oracle_metrics, no exposure_metrics, no significance -- this
    module still does not reach into metric-computation territory)."""
    imported = _imported_modules(RUN_SINGLE_SOURCE)
    evaluation_imports = {m for m in imported if m == "evaluation" or m.startswith("evaluation.")}
    assert evaluation_imports <= {
        "evaluation.harness", "evaluation.harness.ActualExposure",
        "evaluation.funnel_metrics", "evaluation.funnel_metrics.GroundTruth",
        "evaluation.funnel_metrics.load_ground_truth",
    }
    assert any(m.startswith("evaluation.harness") for m in evaluation_imports)
    assert any(m.startswith("evaluation.funnel_metrics") for m in evaluation_imports)


def test_run_single_does_not_import_frontend_related_anything():
    imported = _imported_modules(RUN_SINGLE_SOURCE)
    assert not any("frontend" in m for m in imported)


# Feature/scoring-pipeline functions only -- the ones that must never touch
# rank_position/policy_id (forbidden as MODEL FEATURES, per
# features.boundary.FORBIDDEN_FIELD_NAMES) or any randomness. This is
# deliberately narrower than "the whole file" now that the Exposure +
# Replay Integration milestone added a separate exposure-orchestration
# section to this same module where rank_position/policy_id are legitimate
# exposure/propensity concepts (never model features) and exposure RNG
# construction is required and sanctioned (see
# tests/test_exposure_replay_integration.py for that section's own,
# equally strict checks).
_FEATURE_AND_SCORING_FUNCTIONS = (
    acquire_world, tasks_for_split, build_task_feature_frame, build_split_feature_frame,
    build_task_id_groups, validate_groups_alignment, build_ranker, feature_set_for_model_type,
    attach_scores, run_single, _build_train_fit_input,
)


def test_feature_and_scoring_functions_never_reference_rank_position_or_policy_id():
    for func in _FEATURE_AND_SCORING_FUNCTIONS:
        source = inspect.getsource(func)
        assert "rank_position" not in source, f"{func.__name__} unexpectedly references rank_position"
        assert "policy_id" not in source, f"{func.__name__} unexpectedly references policy_id"


def test_feature_and_scoring_functions_introduce_no_randomness():
    for func in _FEATURE_AND_SCORING_FUNCTIONS:
        source = inspect.getsource(func)
        assert "np.random.seed(" not in source
        assert "random.seed(" not in source
        assert "np.random.default_rng(" not in source
        assert "SeedSequence(" not in source, f"{func.__name__} unexpectedly constructs a SeedSequence"
