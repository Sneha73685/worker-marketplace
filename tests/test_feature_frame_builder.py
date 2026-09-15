"""
Tests for features/feature_sets.py's candidate feature frame builder
(`FeatureBuildContext`, `build_candidate_feature_frame`) -- the per-task
assembly seam identified as missing by the Evaluation/Experiment Harness
Audit's "Candidate Feature Construction" section.

Per the existing test-suite convention (tests/test_point_in_time.py,
tests/test_models.py), these are functional tests against small synthetic
DataFrames wherever a behavioral proof is available, with a small number of
static source/import checks reserved for what can only be proven that way.

These tests deliberately do NOT re-derive the seven individual primitives'
own computation logic -- that is exhaustively covered by
tests/test_point_in_time.py and tests/test_observable_features.py. They
exercise only the builder's own job: dispatch, alignment enforcement,
explicit row identity, and column assembly.
"""

import ast
import builtins
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import features.feature_sets as feature_sets
from features.boundary import validate_feature_frame
from features.feature_sets import (
    FeatureBuildContext,
    build_candidate_feature_frame,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FEATURE_SETS_SOURCE = REPO_ROOT / "features" / "feature_sets.py"

_FORBIDDEN_MODULES = {
    "simulator.hidden_state", "simulator.suitability", "simulator.world_builder",
    "simulator.behavior_model", "simulator.replay", "simulator.candidate_filter",
    "simulator.exposure_policy", "simulator.worker_gen", "simulator.customer_gen",
    "simulator.task_gen", "simulator.persistence", "simulator.config_loader",
    "evaluation", "experiments", "models",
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


# ---------------------------------------------------------------------------
# Shared fixtures -- a small synthetic world: 3 candidate workers (2 plumbing,
# 1 electrical-with-a-bridge-skill), 1 scored task, a couple of historical
# interactions for smoothed_reputation.
# ---------------------------------------------------------------------------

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
        task_id="task_000010",
        customer_id="cust_000001",
        zone_id="z1",
        declared_category="plumbing",
        free_text="need a pipe fixed",
        urgency=1,
        budget=450.0,
        posted_at=pd.Timestamp("2024-06-01"),
    )
    base.update(overrides)
    return pd.Series(base)


def _make_tasks(*task_rows: pd.Series) -> pd.DataFrame:
    return pd.DataFrame([row.to_dict() for row in task_rows])


def _make_interactions() -> pd.DataFrame:
    # funnel_depth added for M10-lite's completion_rate/contact_booking_
    # conversion (both booking_outcome="completed" rows are consistently
    # funnel_depth=4, matching Section 5's encoding: booking_outcome is
    # populated only once funnel_depth>=3, and rating only once
    # booking_outcome=="completed" i.e. funnel_depth>=4) -- the original
    # two columns (booking_outcome, rating) are unchanged, still exactly
    # what smoothed_reputation's own wiring here has always needed.
    # booked_at added for M14's worker_active_commitment_count, which reads
    # it directly (not via the owning task's posted_at) -- both rows here
    # are booked well before the scored task's own posted_at (2024-06-01)
    # and outside any default commitment window, so they contribute 0 to
    # that feature without needing a dedicated fixture per test.
    return pd.DataFrame({
        "task_id": ["task_000001", "task_000002"],
        "worker_id": ["worker_000001", "worker_000001"],
        "booking_outcome": ["completed", "completed"],
        "rating": [5, 3],
        "funnel_depth": [4, 4],
        "booked_at": [pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-06")],
    })


def _make_taxonomy() -> dict:
    return {
        "categories": [{"category_id": "plumbing"}, {"category_id": "electrical"}],
        "bridge_skills": [{"skill_id": "bridge_electrical", "grants_categories": ["electrical"]}],
    }


def _make_zones() -> dict:
    return {
        "zones": [
            {"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"},
            {"zone_id": "z2", "name": "Z2", "lat": 13.0, "long": 77.7, "density_tier": "medium"},
        ]
    }


def _make_fitted_price_state() -> dict:
    return {"category_medians": {"plumbing": 400.0, "electrical": 350.0}, "global_median": 380.0}


def _make_context(*, task=None, worker_ids=None, tasks=None, interactions=None) -> FeatureBuildContext:
    task = task if task is not None else _make_task()
    return FeatureBuildContext(
        task=task,
        worker_ids=worker_ids if worker_ids is not None else ["worker_000002", "worker_000001", "worker_000003"],
        workers=_make_workers(),
        tasks=tasks if tasks is not None else _make_tasks(task),
        interactions=interactions if interactions is not None else _make_interactions(),
        taxonomy=_make_taxonomy(),
        zones=_make_zones(),
        detour_factor=1.3,
        fitted_price_state=_make_fitted_price_state(),
    )


# ---------------------------------------------------------------------------
# A. Column shape (requirements 1, 2, 3)
# ---------------------------------------------------------------------------

def test_b0_frame_has_exactly_task_id_worker_id_distance_ratio():
    frame = build_candidate_feature_frame("B0", _make_context())
    assert list(frame.columns) == ["task_id", "worker_id", "distance_ratio"]


def test_b1_frame_has_exactly_the_nine_canonical_columns_in_feature_sets_order():
    frame = build_candidate_feature_frame("B1", _make_context())
    assert list(frame.columns) == [
        "task_id",
        "worker_id",
        "distance_ratio",
        "category_match",
        "lexical_overlap",
        "years_experience",
        "price_fit",
        "verification_flag",
        "smoothed_reputation",
    ]


def test_m10_lite_frame_has_exactly_the_thirteen_canonical_columns_in_feature_sets_order():
    frame = build_candidate_feature_frame("M10_LITE", _make_context())
    assert list(frame.columns) == [
        "task_id",
        "worker_id",
        "distance_ratio",
        "category_match",
        "lexical_overlap",
        "years_experience",
        "price_fit",
        "verification_flag",
        "smoothed_reputation",
        "urgency",
        "budget_missing",
        "completion_rate",
        "contact_booking_conversion",
    ]


def test_m10_lite_frame_passes_the_existing_forbidden_field_validation_unmodified():
    """M10-lite's four new columns must pass features.boundary.
    validate_feature_frame (unmodified by this milestone) exactly like
    every other declared feature -- build_candidate_feature_frame already
    calls it internally; this test additionally proves the result is
    accepted STANDALONE too, the way a downstream caller might re-validate
    a frame it received."""
    frame = build_candidate_feature_frame("M10_LITE", _make_context())
    validate_feature_frame(frame)  # must not raise


def test_m10_lite_frame_never_contains_a_forbidden_or_hidden_state_column():
    from features.boundary import ALLOWED_METADATA_COLUMNS, FORBIDDEN_FIELD_NAMES

    frame = build_candidate_feature_frame("M10_LITE", _make_context())
    feature_columns = set(frame.columns) - ALLOWED_METADATA_COLUMNS  # task_id/worker_id are legitimate metadata
    assert not (feature_columns & FORBIDDEN_FIELD_NAMES)
    assert not any(c.startswith("true_") for c in feature_columns)


def test_feature_column_order_follows_feature_sets_exactly():
    for stage in feature_sets.FEATURE_SETS:
        frame = build_candidate_feature_frame(stage, _make_context())
        assert list(frame.columns) == ["task_id", "worker_id", *feature_sets.FEATURE_SETS[stage]]


def test_unknown_feature_set_name_raises():
    with pytest.raises(ValueError):
        build_candidate_feature_frame("M3", _make_context())


# ---------------------------------------------------------------------------
# B. Order preservation / alignment (requirements 4, 5, 6)
# ---------------------------------------------------------------------------

def test_worker_ids_input_order_is_preserved_exactly():
    worker_ids = ["worker_000003", "worker_000002", "worker_000001"]  # deliberately not the natural order
    frame = build_candidate_feature_frame("B1", _make_context(worker_ids=worker_ids))
    assert list(frame["worker_id"]) == worker_ids
    for i, worker_id in enumerate(worker_ids):
        assert frame.iloc[i]["worker_id"] == worker_id


def test_every_feature_column_stays_aligned_to_the_correct_worker():
    """Cross-check every B1 feature value in the assembled frame against an
    independent, direct call to the same primitive -- proves alignment
    isn't a coincidence of a small/symmetric fixture."""
    from features.point_in_time import distance_ratio, years_experience

    worker_ids = ["worker_000003", "worker_000001", "worker_000002"]
    ctx = _make_context(worker_ids=worker_ids)
    frame = build_candidate_feature_frame("B1", ctx).set_index("worker_id")

    expected_distance = distance_ratio(ctx.workers, ctx.task, worker_ids, ctx.zones, ctx.detour_factor)
    expected_years = years_experience(ctx.workers, worker_ids)

    for worker_id in worker_ids:
        assert frame.loc[worker_id, "distance_ratio"] == pytest.approx(expected_distance[worker_id])
        assert frame.loc[worker_id, "years_experience"] == pytest.approx(expected_years[worker_id])


def test_row_identity_is_the_task_id_worker_id_pair_not_the_index():
    task_a = _make_task(task_id="task_000010")
    task_b = _make_task(task_id="task_000011")
    worker_ids = ["worker_000001", "worker_000002"]

    frame_a = build_candidate_feature_frame("B0", _make_context(task=task_a, worker_ids=worker_ids))
    frame_b = build_candidate_feature_frame("B0", _make_context(task=task_b, worker_ids=worker_ids))

    # Both frames share the same default RangeIndex (0, 1) -- identity must
    # come from the explicit columns, never the pandas index.
    assert list(frame_a.index) == list(frame_b.index)
    assert set(zip(frame_a["task_id"], frame_a["worker_id"])) == {
        ("task_000010", "worker_000001"), ("task_000010", "worker_000002"),
    }
    assert set(zip(frame_b["task_id"], frame_b["worker_id"])) == {
        ("task_000011", "worker_000001"), ("task_000011", "worker_000002"),
    }


# ---------------------------------------------------------------------------
# C. Fail-loudly enforcement (requirements 7, 8, 9)
# ---------------------------------------------------------------------------

def test_duplicate_worker_ids_in_context_fail_loudly():
    ctx = _make_context(worker_ids=["worker_000001", "worker_000001", "worker_000002"])
    with pytest.raises(ValueError, match="duplicate"):
        build_candidate_feature_frame("B0", ctx)


def test_misordered_feature_series_from_registry_fails_loudly(monkeypatch):
    """A deliberately misordered Series returned by a monkeypatched feature
    invoker must be rejected, never silently realigned by pandas."""
    worker_ids = ["worker_000001", "worker_000002", "worker_000003"]

    def _bad_invoker(ctx):
        # correct worker_id set, deliberately wrong order
        return pd.Series([1.0, 2.0, 3.0], index=pd.Index(list(reversed(worker_ids)), name="worker_id"))

    monkeypatch.setitem(feature_sets._FEATURE_INVOKERS, "distance_ratio", _bad_invoker)
    with pytest.raises(ValueError, match="wrong order"):
        build_candidate_feature_frame("B0", _make_context(worker_ids=worker_ids))


def test_feature_series_missing_a_worker_id_fails_loudly(monkeypatch):
    worker_ids = ["worker_000001", "worker_000002", "worker_000003"]

    def _bad_invoker(ctx):
        return pd.Series([1.0, 2.0], index=pd.Index(worker_ids[:2], name="worker_id"))

    monkeypatch.setitem(feature_sets._FEATURE_INVOKERS, "distance_ratio", _bad_invoker)
    with pytest.raises(ValueError):
        build_candidate_feature_frame("B0", _make_context(worker_ids=worker_ids))


def test_feature_series_with_an_unexpected_worker_id_fails_loudly(monkeypatch):
    worker_ids = ["worker_000001", "worker_000002", "worker_000003"]

    def _bad_invoker(ctx):
        bad_ids = ["worker_000001", "worker_000002", "worker_999999"]
        return pd.Series([1.0, 2.0, 3.0], index=pd.Index(bad_ids, name="worker_id"))

    monkeypatch.setitem(feature_sets._FEATURE_INVOKERS, "distance_ratio", _bad_invoker)
    with pytest.raises(ValueError, match="unexpected"):
        build_candidate_feature_frame("B0", _make_context(worker_ids=worker_ids))


def test_feature_series_with_duplicate_index_entries_fails_loudly(monkeypatch):
    worker_ids = ["worker_000001", "worker_000002", "worker_000003"]

    def _bad_invoker(ctx):
        bad_ids = ["worker_000001", "worker_000001", "worker_000003"]
        return pd.Series([1.0, 2.0, 3.0], index=pd.Index(bad_ids, name="worker_id"))

    monkeypatch.setitem(feature_sets._FEATURE_INVOKERS, "distance_ratio", _bad_invoker)
    with pytest.raises(ValueError, match="duplicate"):
        build_candidate_feature_frame("B0", _make_context(worker_ids=worker_ids))


def test_feature_series_with_wrong_length_fails_loudly(monkeypatch):
    worker_ids = ["worker_000001", "worker_000002", "worker_000003"]

    def _bad_invoker(ctx):
        return pd.Series([1.0, 2.0], index=pd.Index(worker_ids[:2], name="worker_id"))

    monkeypatch.setitem(feature_sets._FEATURE_INVOKERS, "years_experience", _bad_invoker)
    with pytest.raises(ValueError):
        build_candidate_feature_frame("B1", _make_context(worker_ids=worker_ids))


# ---------------------------------------------------------------------------
# D. Feature semantics preserved (requirements 10, 11, 12)
# ---------------------------------------------------------------------------

def test_b1_category_match_nan_is_not_folded_here():
    """The builder must pass category_match through untouched -- NaN-folding
    is B1Weighted's own model-local concern (models/b1_weighted.py), never
    the feature layer's."""
    task = _make_task(declared_category=None)
    frame = build_candidate_feature_frame("B1", _make_context(task=task))
    assert frame["category_match"].isna().all()


def test_smoothed_reputation_is_anchored_to_task_posted_at_not_something_else():
    task = _make_task(posted_at=pd.Timestamp("2024-03-01"))
    interactions = pd.DataFrame({
        "task_id": ["task_before", "task_after"],
        "worker_id": ["worker_000001", "worker_000001"],
        "booking_outcome": ["completed", "completed"],
        "rating": [5, 1],
    })
    tasks = pd.DataFrame({
        "task_id": ["task_before", "task_after", task["task_id"]],
        "posted_at": [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-04-01"), task["posted_at"]],
    })
    ctx = _make_context(task=task, worker_ids=["worker_000001"], tasks=tasks, interactions=interactions)

    frame = build_candidate_feature_frame("B1", ctx)

    # Only the rating from "task_before" (posted before task's own posted_at)
    # is eligible; "task_after" (posted after) must be excluded. If as_of had
    # been anchored to dataset max / now() / a split boundary instead, the
    # later rating (1) would leak in and pull the value down toward 1.0.
    k = 10.0  # SHRINKAGE_PRIOR_STRENGTH
    global_prior = 5.0  # only the "task_before" rating is eligible at all
    expected = (5 + k * global_prior) / (1 + k)
    assert frame.iloc[0]["smoothed_reputation"] == pytest.approx(expected)


def test_price_fit_uses_the_supplied_frozen_state_without_refitting():
    task = _make_task(budget=None, declared_category="electrical")
    fitted_price_state = {"category_medians": {"electrical": 300.0}, "global_median": 999.0}
    ctx = FeatureBuildContext(
        task=task,
        worker_ids=["worker_000003"],
        workers=_make_workers(),
        tasks=_make_tasks(task),
        interactions=_make_interactions(),
        taxonomy=_make_taxonomy(),
        zones=_make_zones(),
        detour_factor=1.3,
        fitted_price_state=fitted_price_state,
    )
    frame = build_candidate_feature_frame("B1", ctx)

    # worker_000003 declared_price=300.0; budget missing -> falls back to
    # category_medians["electrical"]=300.0 (not global_median=999.0).
    assert frame.iloc[0]["price_fit"] == pytest.approx(1.0)


def test_feature_build_context_has_no_split_assignment_field():
    """Structural proof the builder cannot inspect split_assignment at all:
    there is no field on the context to hold one."""
    assert "split_assignment" not in FeatureBuildContext.__dataclass_fields__


# ---------------------------------------------------------------------------
# E. Boundary / import / filesystem hygiene (requirements 13, 14, 15)
# ---------------------------------------------------------------------------

def test_result_passes_existing_feature_boundary_validation_directly():
    frame = build_candidate_feature_frame("B1", _make_context())
    validate_feature_frame(frame)  # must not raise


def test_feature_sets_module_introduces_no_forbidden_imports():
    imported = _imported_modules(FEATURE_SETS_SOURCE)
    assert not (imported & _FORBIDDEN_MODULES)
    assert not any(
        m.startswith("simulator") or m.startswith("evaluation")
        or m.startswith("experiments") or m.startswith("models")
        for m in imported
    )


def test_feature_sets_source_contains_no_file_or_random_apis():
    source = FEATURE_SETS_SOURCE.read_text()
    assert "open(" not in source
    assert "read_parquet" not in source
    assert "np.random" not in source
    assert "random.random" not in source
    assert "rank_position" not in source
    assert "policy_id" not in source


def test_builder_never_touches_the_filesystem(monkeypatch):
    def _guard_open(*args, **kwargs):
        raise AssertionError("build_candidate_feature_frame must never call open()")

    def _guard_read_parquet(*args, **kwargs):
        raise AssertionError("build_candidate_feature_frame must never call pandas.read_parquet")

    monkeypatch.setattr(builtins, "open", _guard_open)
    monkeypatch.setattr(pd, "read_parquet", _guard_read_parquet)

    build_candidate_feature_frame("B1", _make_context())


def test_builder_touches_no_global_random_state():
    state_before = np.random.get_state()
    build_candidate_feature_frame("B1", _make_context())
    state_after = np.random.get_state()
    assert state_before[0] == state_after[0]
    assert np.array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]


def test_implemented_feature_set_and_invokers_stay_in_sync():
    """The module-load-time assertion this relies on is itself proof this
    can't already be out of sync; this test documents/pins that fact."""
    assert set(feature_sets.IMPLEMENTED_FEATURE_SET) == set(feature_sets._FEATURE_INVOKERS)
