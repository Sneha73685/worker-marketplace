"""
Tests for features/point_in_time.py: the shared point-in-time aggregation
engine and its first real feature, smoothed_reputation
(canonical-architecture.md Sections 14, 15, 19, 20).

Per the milestone's test-design instruction, these are functional tests
wherever practical -- constructing small synthetic interactions/tasks
frames and asserting on actual computed values -- with a small number of
static source/import checks reserved for what can only be proven that way
(no filesystem access, import-boundary compliance).
"""

import ast
import builtins
from pathlib import Path

import pandas as pd
import pytest

from features.point_in_time import (
    GLOBAL_PRIOR_FALLBACK,
    SHRINKAGE_PRIOR_STRENGTH,
    smoothed_reputation,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
POINT_IN_TIME_SOURCE = REPO_ROOT / "features" / "point_in_time.py"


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
# A. Basic computation
# ---------------------------------------------------------------------------

def test_basic_smoothed_reputation_computation_matches_the_documented_formula():
    tasks = pd.DataFrame({
        "task_id": ["task_000001", "task_000002", "task_000003"],
        "posted_at": [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")],
    })
    interactions = pd.DataFrame({
        "task_id": ["task_000001", "task_000002", "task_000003"],
        "worker_id": ["worker_000001", "worker_000001", "worker_000002"],
        "booking_outcome": ["completed", "completed", "completed"],
        "rating": [5, 3, 4],
    })
    as_of = pd.Timestamp("2024-02-01")

    result = smoothed_reputation(interactions, tasks, ["worker_000001", "worker_000002"], as_of)

    global_prior = (5 + 3 + 4) / 3  # all three ratings are eligible
    k = SHRINKAGE_PRIOR_STRENGTH
    expected_w1 = (5 + 3 + k * global_prior) / (2 + k)
    expected_w2 = (4 + k * global_prior) / (1 + k)

    assert result["worker_000001"] == pytest.approx(expected_w1)
    assert result["worker_000002"] == pytest.approx(expected_w2)


def test_only_completed_interactions_contribute_ratings():
    tasks = pd.DataFrame({"task_id": ["t1", "t2"], "posted_at": [pd.Timestamp("2024-01-01")] * 2})
    interactions = pd.DataFrame({
        "task_id": ["t1", "t2"],
        "worker_id": ["worker_000001", "worker_000001"],
        "booking_outcome": ["completed", "not_completed"],
        "rating": [5, None],
    })
    as_of = pd.Timestamp("2024-02-01")

    result = smoothed_reputation(interactions, tasks, ["worker_000001"], as_of)
    # only the completed row (rating=5) is eligible -> global prior = 5.0, n=1
    k = SHRINKAGE_PRIOR_STRENGTH
    expected = (5 + k * 5.0) / (1 + k)
    assert result["worker_000001"] == pytest.approx(expected)


# ---------------------------------------------------------------------------
# B. Cold start
# ---------------------------------------------------------------------------

def test_zero_history_worker_equals_the_as_of_filtered_global_prior_exactly():
    tasks = pd.DataFrame({"task_id": ["t1"], "posted_at": [pd.Timestamp("2024-01-01")]})
    interactions = pd.DataFrame({
        "task_id": ["t1"], "worker_id": ["worker_000001"],
        "booking_outcome": ["completed"], "rating": [5],
    })
    as_of = pd.Timestamp("2024-02-01")

    result = smoothed_reputation(interactions, tasks, ["worker_000001", "worker_000099"], as_of)
    # worker_000099 has no history at all -> exactly the global prior (5.0), not NaN, not
    # an arbitrary fallback (the global prior IS well-defined here, since worker_000001's
    # rating makes it eligible).
    assert result["worker_000099"] == pytest.approx(5.0)
    assert not pd.isna(result["worker_000099"])


def test_no_eligible_ratings_anywhere_falls_back_to_the_documented_scale_midpoint():
    tasks = pd.DataFrame({"task_id": pd.Series([], dtype="object"), "posted_at": pd.Series([], dtype="datetime64[ns]")})
    interactions = pd.DataFrame({
        "task_id": pd.Series([], dtype="object"), "worker_id": pd.Series([], dtype="object"),
        "booking_outcome": pd.Series([], dtype="object"), "rating": pd.Series([], dtype="float64"),
    })
    as_of = pd.Timestamp("2024-01-01")

    result = smoothed_reputation(interactions, tasks, ["worker_000001"], as_of)
    assert result["worker_000001"] == pytest.approx(GLOBAL_PRIOR_FALLBACK)


# ---------------------------------------------------------------------------
# C. Temporal leakage
# ---------------------------------------------------------------------------

def test_future_task_interaction_is_excluded():
    as_of = pd.Timestamp("2024-01-05")
    tasks = pd.DataFrame({
        "task_id": ["task_past", "task_future"],
        "posted_at": [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-10")],
    })
    interactions = pd.DataFrame({
        "task_id": ["task_past", "task_future"],
        "worker_id": ["worker_000001", "worker_000001"],
        "booking_outcome": ["completed", "completed"],
        "rating": [5, 1],
    })

    result = smoothed_reputation(interactions, tasks, ["worker_000001"], as_of)

    global_prior = 5.0  # only the past task's rating is eligible
    k = SHRINKAGE_PRIOR_STRENGTH
    expected = (5 + k * global_prior) / (1 + k)
    assert result["worker_000001"] == pytest.approx(expected)


def test_interaction_posted_exactly_at_as_of_is_excluded_strict_less_than():
    as_of = pd.Timestamp("2024-01-05")
    tasks = pd.DataFrame({"task_id": ["task_at_cutoff"], "posted_at": [as_of]})
    interactions = pd.DataFrame({
        "task_id": ["task_at_cutoff"], "worker_id": ["worker_000001"],
        "booking_outcome": ["completed"], "rating": [5],
    })

    result = smoothed_reputation(interactions, tasks, ["worker_000001"], as_of)
    # the only rating in the dataset is excluded (posted_at == as_of, not < as_of) -> zero
    # eligible ratings anywhere -> the documented fallback, never the excluded 5.0.
    assert result["worker_000001"] == pytest.approx(GLOBAL_PRIOR_FALLBACK)


def test_earlier_task_with_late_completed_at_still_counts_cutoff_is_posted_at_not_completed_at():
    """canonical-architecture.md Section 19: the cutoff is the owning task's
    posted_at, never completed_at/rating timestamp."""
    as_of = pd.Timestamp("2024-01-05")
    tasks = pd.DataFrame({"task_id": ["task_early"], "posted_at": [pd.Timestamp("2024-01-01")]})
    interactions = pd.DataFrame({
        "task_id": ["task_early"], "worker_id": ["worker_000001"],
        "booking_outcome": ["completed"], "rating": [5],
        "completed_at": [pd.Timestamp("2024-06-01")],  # long after as_of
    })

    result = smoothed_reputation(interactions, tasks, ["worker_000001"], as_of)
    assert result["worker_000001"] == pytest.approx(5.0)  # eligible: posted_at < as_of


def test_future_interaction_rows_appended_do_not_change_an_earlier_feature():
    """The exact workflow the milestone specifies: compute at day 1, then
    add/change day-10 rows, recompute -- the day-1 result must be
    identical."""
    tasks_before = pd.DataFrame({"task_id": ["task_day1"], "posted_at": [pd.Timestamp("2024-01-01")]})
    interactions_before = pd.DataFrame({
        "task_id": ["task_day1"], "worker_id": ["worker_000001"],
        "booking_outcome": ["completed"], "rating": [5],
    })
    as_of = pd.Timestamp("2024-01-05")  # strictly after day1, strictly before day10

    before = smoothed_reputation(interactions_before, tasks_before, ["worker_000001"], as_of)

    tasks_after = pd.concat([tasks_before, pd.DataFrame({
        "task_id": ["task_day10"], "posted_at": [pd.Timestamp("2024-01-10")],
    })], ignore_index=True)
    interactions_after = pd.concat([interactions_before, pd.DataFrame({
        "task_id": ["task_day10"], "worker_id": ["worker_000001"],
        "booking_outcome": ["completed"], "rating": [1],  # a very different rating
    })], ignore_index=True)

    after = smoothed_reputation(interactions_after, tasks_after, ["worker_000001"], as_of)

    assert before["worker_000001"] == pytest.approx(after["worker_000001"])


# ---------------------------------------------------------------------------
# D. Determinism and split independence
# ---------------------------------------------------------------------------

def test_smoothed_reputation_is_deterministic_for_identical_inputs():
    tasks = pd.DataFrame({"task_id": ["t1", "t2"], "posted_at": [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02")]})
    interactions = pd.DataFrame({
        "task_id": ["t1", "t2"], "worker_id": ["worker_000001", "worker_000002"],
        "booking_outcome": ["completed", "completed"], "rating": [4, 3],
    })
    as_of = pd.Timestamp("2024-02-01")

    result_a = smoothed_reputation(interactions, tasks, ["worker_000001", "worker_000002"], as_of)
    result_b = smoothed_reputation(interactions, tasks, ["worker_000001", "worker_000002"], as_of)
    pd.testing.assert_series_equal(result_a, result_b)


def test_split_label_never_affects_the_result():
    """The engine must not receive split_name as part of its temporal
    cutoff logic -- identical (worker_id, as_of) must produce an identical
    value regardless of a task's split label, or whether a split column
    exists in the tasks frame at all."""
    as_of = pd.Timestamp("2024-02-01")
    interactions = pd.DataFrame({
        "task_id": ["t1"], "worker_id": ["worker_000001"],
        "booking_outcome": ["completed"], "rating": [4],
    })
    tasks_train = pd.DataFrame({
        "task_id": ["t1"], "posted_at": [pd.Timestamp("2024-01-01")], "split_name": ["train"],
    })
    tasks_val = pd.DataFrame({
        "task_id": ["t1"], "posted_at": [pd.Timestamp("2024-01-01")], "split_name": ["val"],
    })
    tasks_no_split_column = pd.DataFrame({
        "task_id": ["t1"], "posted_at": [pd.Timestamp("2024-01-01")],
    })

    result_train = smoothed_reputation(interactions, tasks_train, ["worker_000001"], as_of)
    result_val = smoothed_reputation(interactions, tasks_val, ["worker_000001"], as_of)
    result_no_split = smoothed_reputation(interactions, tasks_no_split_column, ["worker_000001"], as_of)

    pd.testing.assert_series_equal(result_train, result_val)
    pd.testing.assert_series_equal(result_train, result_no_split)


# ---------------------------------------------------------------------------
# E. Forbidden fields cannot influence the result
# ---------------------------------------------------------------------------

def test_rank_position_column_does_not_influence_the_result():
    tasks = pd.DataFrame({"task_id": ["t1", "t2"], "posted_at": [pd.Timestamp("2024-01-01")] * 2})
    base = dict(
        task_id=["t1", "t2"], worker_id=["worker_000001"] * 2,
        booking_outcome=["completed"] * 2, rating=[5, 3],
    )
    interactions_low_rank = pd.DataFrame({**base, "rank_position": [1, 1]})
    interactions_high_rank = pd.DataFrame({**base, "rank_position": [99, 50]})
    as_of = pd.Timestamp("2024-02-01")

    result_low = smoothed_reputation(interactions_low_rank, tasks, ["worker_000001"], as_of)
    result_high = smoothed_reputation(interactions_high_rank, tasks, ["worker_000001"], as_of)
    pd.testing.assert_series_equal(result_low, result_high)


def test_policy_id_column_does_not_influence_the_result():
    tasks = pd.DataFrame({"task_id": ["t1", "t2"], "posted_at": [pd.Timestamp("2024-01-01")] * 2})
    base = dict(
        task_id=["t1", "t2"], worker_id=["worker_000001"] * 2,
        booking_outcome=["completed"] * 2, rating=[5, 3],
    )
    interactions_a = pd.DataFrame({**base, "policy_id": ["baseline_v1", "baseline_v1"]})
    interactions_b = pd.DataFrame({**base, "policy_id": ["some_other_policy", "yet_another"]})
    as_of = pd.Timestamp("2024-02-01")

    result_a = smoothed_reputation(interactions_a, tasks, ["worker_000001"], as_of)
    result_b = smoothed_reputation(interactions_b, tasks, ["worker_000001"], as_of)
    pd.testing.assert_series_equal(result_a, result_b)


def test_extraneous_hidden_state_looking_columns_are_ignored():
    """Functional proof (not just a static import check) that the function
    never reaches for a hidden-state-shaped column even when one happens to
    be present in the input frame."""
    tasks = pd.DataFrame({"task_id": ["t1"], "posted_at": [pd.Timestamp("2024-01-01")]})
    interactions_plain = pd.DataFrame({
        "task_id": ["t1"], "worker_id": ["worker_000001"],
        "booking_outcome": ["completed"], "rating": [4],
    })
    interactions_with_hidden_looking_columns = interactions_plain.copy()
    interactions_with_hidden_looking_columns["S"] = [0.99]
    interactions_with_hidden_looking_columns["true_reliability"] = [0.01]
    as_of = pd.Timestamp("2024-02-01")

    result_plain = smoothed_reputation(interactions_plain, tasks, ["worker_000001"], as_of)
    result_with_extra = smoothed_reputation(interactions_with_hidden_looking_columns, tasks, ["worker_000001"], as_of)
    pd.testing.assert_series_equal(result_plain, result_with_extra)


# ---------------------------------------------------------------------------
# F. Purity / import boundary
# ---------------------------------------------------------------------------

def test_smoothed_reputation_never_touches_the_filesystem(monkeypatch):
    def _guard_open(*args, **kwargs):
        raise AssertionError("features/point_in_time.py must never call open()")

    def _guard_read_parquet(*args, **kwargs):
        raise AssertionError("features/point_in_time.py must never call pandas.read_parquet")

    monkeypatch.setattr(builtins, "open", _guard_open)
    monkeypatch.setattr(pd, "read_parquet", _guard_read_parquet)

    tasks = pd.DataFrame({"task_id": ["t1"], "posted_at": [pd.Timestamp("2024-01-01")]})
    interactions = pd.DataFrame({
        "task_id": ["t1"], "worker_id": ["worker_000001"],
        "booking_outcome": ["completed"], "rating": [4],
    })
    smoothed_reputation(interactions, tasks, ["worker_000001"], pd.Timestamp("2024-02-01"))


def test_point_in_time_module_imports_nothing_forbidden():
    imported = _imported_modules(POINT_IN_TIME_SOURCE)
    forbidden = {
        "simulator.hidden_state", "simulator.suitability", "simulator.world_builder",
        "simulator.behavior_model", "simulator.replay", "simulator.candidate_filter",
        "simulator.exposure_policy", "simulator.worker_gen", "simulator.customer_gen",
        "simulator.task_gen", "simulator.persistence", "evaluation", "models", "experiments",
    }
    assert not (imported & forbidden)
    assert not any(m.startswith("simulator") for m in imported)


def test_point_in_time_source_never_references_a_data_store_path():
    """Strips the module docstring first -- it legitimately DISCUSSES why
    pd.read_parquet/data store paths are never used, which would otherwise
    trip a naive substring search (same technique
    tests/test_behavior_model.py already uses for its own docstring)."""
    source = POINT_IN_TIME_SOURCE.read_text()
    tree = ast.parse(source)
    module_docstring = ast.get_docstring(tree, clean=False)
    if module_docstring:
        source = source.replace(module_docstring, "", 1)
    assert "read_parquet" not in source
    assert "data/observable" not in source
    assert "data/ground_truth" not in source
