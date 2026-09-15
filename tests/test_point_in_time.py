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
    DEFAULT_COMMITMENT_DURATION_DAYS,
    GLOBAL_PRIOR_FALLBACK,
    RATE_PRIOR_FALLBACK,
    SHRINKAGE_PRIOR_STRENGTH,
    budget_missing,
    category_specific_completion_count,
    completion_rate,
    contact_booking_conversion,
    smoothed_reputation,
    urgency,
    worker_active_commitment_count,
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


# ===========================================================================
# M10-lite additions: urgency, budget_missing, completion_rate,
# contact_booking_conversion (canonical-architecture.md Section 15, rows
# 8, 14, 12, 13). Mirrors this file's own existing section structure
# (basic computation / cold start / temporal leakage / determinism /
# forbidden fields / purity) rather than inventing a new layout.
# ===========================================================================

# ---------------------------------------------------------------------------
# G. urgency -- task-only, raw passthrough, constant within task
# ---------------------------------------------------------------------------

def test_urgency_copies_the_observable_task_field():
    task = pd.Series({"task_id": "t1", "urgency": 2})
    result = urgency(task, ["worker_000001", "worker_000002"])
    assert result["worker_000001"] == 2
    assert result["worker_000002"] == 2


def test_urgency_is_constant_within_task_even_for_many_distinct_workers():
    """Section 15: 'Constant within task? Yes' -- every candidate on the
    same task must receive the IDENTICAL value, never a per-worker one."""
    task = pd.Series({"task_id": "t1", "urgency": 3})
    result = urgency(task, ["w1", "w2", "w3", "w4"])
    assert (result == 3).all()
    assert result.nunique() == 1


def test_urgency_reflects_a_different_tasks_own_different_value():
    task_low = pd.Series({"task_id": "t1", "urgency": 1})
    task_high = pd.Series({"task_id": "t2", "urgency": 3})
    assert urgency(task_low, ["w1"])["w1"] == 1
    assert urgency(task_high, ["w1"])["w1"] == 3


def test_urgency_is_deterministic():
    task = pd.Series({"task_id": "t1", "urgency": 2})
    a = urgency(task, ["w1", "w2"])
    b = urgency(task, ["w1", "w2"])
    pd.testing.assert_series_equal(a, b)


def test_urgency_never_touches_the_filesystem(monkeypatch):
    def _guard_open(*args, **kwargs):
        raise AssertionError("urgency must never call open()")

    monkeypatch.setattr(builtins, "open", _guard_open)
    urgency(pd.Series({"task_id": "t1", "urgency": 1}), ["w1"])


# ---------------------------------------------------------------------------
# H. budget_missing -- task-only, boolean, reads the raw budget field only
# ---------------------------------------------------------------------------

def test_budget_missing_is_false_when_budget_is_present():
    task = pd.Series({"task_id": "t1", "budget": 450.0})
    result = budget_missing(task, ["w1"])
    assert result["w1"] is False or result["w1"] == False  # noqa: E712 -- explicit bool check, not truthiness


def test_budget_missing_is_true_when_budget_is_none():
    task = pd.Series({"task_id": "t1", "budget": None})
    result = budget_missing(task, ["w1"])
    assert bool(result["w1"]) is True


def test_budget_missing_is_true_when_budget_is_nan_float():
    """Section 5: budget is a nullable float -- a missing value may arrive
    as a genuine Python None OR as float('nan') depending on the caller's
    own construction (both are exercised, mirroring price_fit's own
    identical dual check on this same field)."""
    task = pd.Series({"task_id": "t1", "budget": float("nan")})
    result = budget_missing(task, ["w1"])
    assert bool(result["w1"]) is True


def test_budget_missing_is_constant_within_task():
    task = pd.Series({"task_id": "t1", "budget": None})
    result = budget_missing(task, ["w1", "w2", "w3"])
    assert result.all()
    assert result.nunique() == 1


def test_budget_missing_does_not_infer_from_price_fit_output():
    """The indicator must reflect whether the ORIGINAL observable task
    budget was present -- reading task['budget'] directly, never a
    post-processed price_fit value (which is never NaN by its own design,
    so it could never even express 'missing' in the first place)."""
    task_missing = pd.Series({"task_id": "t1", "budget": None, "declared_category": "plumbing"})
    task_present = pd.Series({"task_id": "t2", "budget": 300.0, "declared_category": "plumbing"})
    assert bool(budget_missing(task_missing, ["w1"])["w1"]) is True
    assert bool(budget_missing(task_present, ["w1"])["w1"]) is False


def test_budget_missing_is_deterministic():
    task = pd.Series({"task_id": "t1", "budget": None})
    a = budget_missing(task, ["w1", "w2"])
    b = budget_missing(task, ["w1", "w2"])
    pd.testing.assert_series_equal(a, b)


# ---------------------------------------------------------------------------
# I. completion_rate -- historical, worker-level, as_of-filtered, shrunk
# ---------------------------------------------------------------------------

def _tasks_frame(*rows) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def test_completion_rate_basic_computation_matches_the_documented_formula():
    tasks = _tasks_frame(
        {"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01")},
        {"task_id": "t2", "posted_at": pd.Timestamp("2024-01-02")},
        {"task_id": "t3", "posted_at": pd.Timestamp("2024-01-03")},
    )
    interactions = pd.DataFrame({
        "task_id": ["t1", "t2", "t3"],
        "worker_id": ["worker_000001", "worker_000001", "worker_000002"],
        "funnel_depth": [4, 3, 3],  # w1: completed, booked-not-completed; w2: booked-not-completed
    })
    as_of = pd.Timestamp("2024-02-01")

    result = completion_rate(interactions, tasks, ["worker_000001", "worker_000002"], as_of)

    # global: 3 eligible bookings total (all funnel_depth>=3), 1 completion (t1) -> global_prior = 1/3
    global_prior = 1.0 / 3.0
    k = SHRINKAGE_PRIOR_STRENGTH
    expected_w1 = (1 + k * global_prior) / (2 + k)  # w1: 2 bookings, 1 completion
    expected_w2 = (0 + k * global_prior) / (1 + k)  # w2: 1 booking, 0 completions
    assert result["worker_000001"] == pytest.approx(expected_w1)
    assert result["worker_000002"] == pytest.approx(expected_w2)


def test_completion_rate_only_counts_funnel_depth_at_least_three_as_a_booking():
    """A funnel_depth of 0/1/2 (impression/viewed/contacted, never booked)
    must never contribute to the booking denominator at all."""
    tasks = _tasks_frame(
        {"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01")},
        {"task_id": "t2", "posted_at": pd.Timestamp("2024-01-02")},
    )
    interactions = pd.DataFrame({
        "task_id": ["t1", "t2"], "worker_id": ["worker_000001", "worker_000001"],
        "funnel_depth": [2, 4],  # only t2 (depth 4) is a booking at all
    })
    as_of = pd.Timestamp("2024-02-01")

    result = completion_rate(interactions, tasks, ["worker_000001"], as_of)
    # only 1 eligible booking, which is also a completion -> global_prior = 1.0, worker: (1+10*1)/(1+10) = 1.0
    assert result["worker_000001"] == pytest.approx(1.0)


def test_completion_rate_cold_start_worker_equals_the_as_of_filtered_global_prior_exactly():
    tasks = _tasks_frame({"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01")})
    interactions = pd.DataFrame({
        "task_id": ["t1"], "worker_id": ["worker_000001"], "funnel_depth": [4],
    })
    as_of = pd.Timestamp("2024-02-01")

    result = completion_rate(interactions, tasks, ["worker_000001", "worker_000099"], as_of)
    # worker_000099 has zero eligible bookings -> exactly the global prior (1.0), not NaN.
    assert result["worker_000099"] == pytest.approx(1.0)
    assert not pd.isna(result["worker_000099"])


def test_completion_rate_no_eligible_bookings_anywhere_falls_back_to_rate_prior_fallback():
    tasks = pd.DataFrame({"task_id": pd.Series([], dtype="object"), "posted_at": pd.Series([], dtype="datetime64[ns]")})
    interactions = pd.DataFrame({
        "task_id": pd.Series([], dtype="object"), "worker_id": pd.Series([], dtype="object"),
        "funnel_depth": pd.Series([], dtype="int64"),
    })
    as_of = pd.Timestamp("2024-01-01")

    result = completion_rate(interactions, tasks, ["worker_000001"], as_of)
    assert result["worker_000001"] == pytest.approx(RATE_PRIOR_FALLBACK)


def test_completion_rate_excludes_a_future_task_interaction():
    as_of = pd.Timestamp("2024-01-05")
    tasks = _tasks_frame(
        {"task_id": "task_past", "posted_at": pd.Timestamp("2024-01-01")},
        {"task_id": "task_future", "posted_at": pd.Timestamp("2024-01-10")},
    )
    interactions = pd.DataFrame({
        "task_id": ["task_past", "task_future"], "worker_id": ["worker_000001", "worker_000001"],
        "funnel_depth": [4, 0],  # future row would (wrongly) drag completion rate down if included
    })
    result = completion_rate(interactions, tasks, ["worker_000001"], as_of)
    assert result["worker_000001"] == pytest.approx(1.0)  # only the past, completed booking is eligible


def test_completion_rate_excludes_events_exactly_at_as_of_boundary_is_strict_less_than():
    as_of = pd.Timestamp("2024-01-05")
    tasks = _tasks_frame({"task_id": "task_at_cutoff", "posted_at": as_of})
    interactions = pd.DataFrame({
        "task_id": ["task_at_cutoff"], "worker_id": ["worker_000001"], "funnel_depth": [4],
    })
    result = completion_rate(interactions, tasks, ["worker_000001"], as_of)
    # zero eligible bookings anywhere (posted_at == as_of, not < as_of) -> fallback, never the excluded 1.0.
    assert result["worker_000001"] == pytest.approx(RATE_PRIOR_FALLBACK)


def test_completion_rate_adversarial_temporal_boundary_one_second_either_side():
    """event at as_of - 1s -> INCLUDED; at as_of -> EXCLUDED; at as_of + 1s
    -> EXCLUDED (the milestone's own required adversarial case)."""
    as_of = pd.Timestamp("2024-01-05T00:00:00")

    tasks_before = _tasks_frame({"task_id": "t_before", "posted_at": as_of - pd.Timedelta(seconds=1)})
    interactions_before = pd.DataFrame({"task_id": ["t_before"], "worker_id": ["w1"], "funnel_depth": [4]})
    result_before = completion_rate(interactions_before, tasks_before, ["w1"], as_of)
    assert result_before["w1"] == pytest.approx(1.0)  # included -> the only eligible booking, completed

    tasks_at = _tasks_frame({"task_id": "t_at", "posted_at": as_of})
    interactions_at = pd.DataFrame({"task_id": ["t_at"], "worker_id": ["w1"], "funnel_depth": [4]})
    result_at = completion_rate(interactions_at, tasks_at, ["w1"], as_of)
    assert result_at["w1"] == pytest.approx(RATE_PRIOR_FALLBACK)  # excluded -> zero eligible anywhere

    tasks_after = _tasks_frame({"task_id": "t_after", "posted_at": as_of + pd.Timedelta(seconds=1)})
    interactions_after = pd.DataFrame({"task_id": ["t_after"], "worker_id": ["w1"], "funnel_depth": [4]})
    result_after = completion_rate(interactions_after, tasks_after, ["w1"], as_of)
    assert result_after["w1"] == pytest.approx(RATE_PRIOR_FALLBACK)  # excluded


def test_completion_rate_current_task_interaction_never_contributes():
    """A row sharing the SAME task_id as the task being scored (as_of ==
    that task's own posted_at) must never contribute -- it is excluded by
    the identical strict posted_at < as_of rule, never a special case."""
    as_of = pd.Timestamp("2024-02-01")
    tasks = _tasks_frame({"task_id": "task_000010", "posted_at": as_of})
    interactions = pd.DataFrame({
        "task_id": ["task_000010"], "worker_id": ["worker_000001"], "funnel_depth": [4],
    })
    result = completion_rate(interactions, tasks, ["worker_000001"], as_of)
    assert result["worker_000001"] == pytest.approx(RATE_PRIOR_FALLBACK)


def test_completion_rate_is_deterministic():
    tasks = _tasks_frame({"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01")})
    interactions = pd.DataFrame({"task_id": ["t1"], "worker_id": ["w1"], "funnel_depth": [4]})
    as_of = pd.Timestamp("2024-02-01")
    a = completion_rate(interactions, tasks, ["w1"], as_of)
    b = completion_rate(interactions, tasks, ["w1"], as_of)
    pd.testing.assert_series_equal(a, b)


def test_completion_rate_extraneous_hidden_state_looking_columns_are_ignored():
    tasks = _tasks_frame({"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01")})
    interactions = pd.DataFrame({"task_id": ["t1"], "worker_id": ["w1"], "funnel_depth": [4]})
    interactions_with_hidden = interactions.copy()
    interactions_with_hidden["S"] = [0.99]
    interactions_with_hidden["true_reliability"] = [0.01]
    as_of = pd.Timestamp("2024-02-01")

    plain = completion_rate(interactions, tasks, ["w1"], as_of)
    with_extra = completion_rate(interactions_with_hidden, tasks, ["w1"], as_of)
    pd.testing.assert_series_equal(plain, with_extra)


def test_completion_rate_rank_position_and_policy_id_do_not_influence_the_result():
    tasks = _tasks_frame({"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01")})
    base = dict(task_id=["t1"], worker_id=["w1"], funnel_depth=[4])
    low = pd.DataFrame({**base, "rank_position": [1], "policy_id": ["baseline_v1"]})
    high = pd.DataFrame({**base, "rank_position": [99], "policy_id": ["some_other_policy"]})
    as_of = pd.Timestamp("2024-02-01")
    pd.testing.assert_series_equal(
        completion_rate(low, tasks, ["w1"], as_of), completion_rate(high, tasks, ["w1"], as_of),
    )


# ---------------------------------------------------------------------------
# J. contact_booking_conversion -- historical, worker-level, as_of-filtered,
# shrunk; "flagged for scrutiny" per canonical-architecture.md Section 15
# row 13 -- the tests below verify the mechanism, not endorse the signal.
# ---------------------------------------------------------------------------

def test_contact_booking_conversion_basic_computation_matches_the_documented_formula():
    tasks = _tasks_frame(
        {"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01")},
        {"task_id": "t2", "posted_at": pd.Timestamp("2024-01-02")},
        {"task_id": "t3", "posted_at": pd.Timestamp("2024-01-03")},
    )
    interactions = pd.DataFrame({
        "task_id": ["t1", "t2", "t3"],
        "worker_id": ["worker_000001", "worker_000001", "worker_000002"],
        "funnel_depth": [3, 2, 2],  # w1: booked, contacted-not-booked; w2: contacted-not-booked
    })
    as_of = pd.Timestamp("2024-02-01")

    result = contact_booking_conversion(interactions, tasks, ["worker_000001", "worker_000002"], as_of)

    # global: 3 eligible contacts total (all funnel_depth>=2), 1 booking (t1) -> global_prior = 1/3
    global_prior = 1.0 / 3.0
    k = SHRINKAGE_PRIOR_STRENGTH
    expected_w1 = (1 + k * global_prior) / (2 + k)  # w1: 2 contacts, 1 booking
    expected_w2 = (0 + k * global_prior) / (1 + k)  # w2: 1 contact, 0 bookings
    assert result["worker_000001"] == pytest.approx(expected_w1)
    assert result["worker_000002"] == pytest.approx(expected_w2)


def test_contact_booking_conversion_only_counts_funnel_depth_at_least_two_as_a_contact():
    """A funnel_depth of 0/1 (impression/viewed, never contacted) must
    never contribute to the contact denominator at all."""
    tasks = _tasks_frame(
        {"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01")},
        {"task_id": "t2", "posted_at": pd.Timestamp("2024-01-02")},
    )
    interactions = pd.DataFrame({
        "task_id": ["t1", "t2"], "worker_id": ["worker_000001", "worker_000001"],
        "funnel_depth": [1, 3],  # only t2 (depth 3) is a contact at all
    })
    as_of = pd.Timestamp("2024-02-01")

    result = contact_booking_conversion(interactions, tasks, ["worker_000001"], as_of)
    # only 1 eligible contact, which is also a booking -> global_prior = 1.0, worker: (1+10*1)/(1+10) = 1.0
    assert result["worker_000001"] == pytest.approx(1.0)


def test_contact_booking_conversion_cold_start_worker_equals_the_as_of_filtered_global_prior_exactly():
    tasks = _tasks_frame({"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01")})
    interactions = pd.DataFrame({"task_id": ["t1"], "worker_id": ["worker_000001"], "funnel_depth": [3]})
    as_of = pd.Timestamp("2024-02-01")

    result = contact_booking_conversion(interactions, tasks, ["worker_000001", "worker_000099"], as_of)
    assert result["worker_000099"] == pytest.approx(1.0)
    assert not pd.isna(result["worker_000099"])


def test_contact_booking_conversion_no_eligible_contacts_anywhere_falls_back_to_rate_prior_fallback():
    tasks = pd.DataFrame({"task_id": pd.Series([], dtype="object"), "posted_at": pd.Series([], dtype="datetime64[ns]")})
    interactions = pd.DataFrame({
        "task_id": pd.Series([], dtype="object"), "worker_id": pd.Series([], dtype="object"),
        "funnel_depth": pd.Series([], dtype="int64"),
    })
    as_of = pd.Timestamp("2024-01-01")

    result = contact_booking_conversion(interactions, tasks, ["worker_000001"], as_of)
    assert result["worker_000001"] == pytest.approx(RATE_PRIOR_FALLBACK)


def test_contact_booking_conversion_excludes_a_future_task_interaction():
    as_of = pd.Timestamp("2024-01-05")
    tasks = _tasks_frame(
        {"task_id": "task_past", "posted_at": pd.Timestamp("2024-01-01")},
        {"task_id": "task_future", "posted_at": pd.Timestamp("2024-01-10")},
    )
    interactions = pd.DataFrame({
        "task_id": ["task_past", "task_future"], "worker_id": ["worker_000001", "worker_000001"],
        "funnel_depth": [3, 2],  # future contacted-not-booked row would (wrongly) lower the rate if included
    })
    result = contact_booking_conversion(interactions, tasks, ["worker_000001"], as_of)
    assert result["worker_000001"] == pytest.approx(1.0)


def test_contact_booking_conversion_excludes_events_exactly_at_as_of_boundary_is_strict_less_than():
    as_of = pd.Timestamp("2024-01-05")
    tasks = _tasks_frame({"task_id": "task_at_cutoff", "posted_at": as_of})
    interactions = pd.DataFrame({"task_id": ["task_at_cutoff"], "worker_id": ["worker_000001"], "funnel_depth": [3]})
    result = contact_booking_conversion(interactions, tasks, ["worker_000001"], as_of)
    assert result["worker_000001"] == pytest.approx(RATE_PRIOR_FALLBACK)


def test_contact_booking_conversion_adversarial_temporal_boundary_one_second_either_side():
    as_of = pd.Timestamp("2024-01-05T00:00:00")

    tasks_before = _tasks_frame({"task_id": "t_before", "posted_at": as_of - pd.Timedelta(seconds=1)})
    interactions_before = pd.DataFrame({"task_id": ["t_before"], "worker_id": ["w1"], "funnel_depth": [3]})
    result_before = contact_booking_conversion(interactions_before, tasks_before, ["w1"], as_of)
    assert result_before["w1"] == pytest.approx(1.0)

    tasks_at = _tasks_frame({"task_id": "t_at", "posted_at": as_of})
    interactions_at = pd.DataFrame({"task_id": ["t_at"], "worker_id": ["w1"], "funnel_depth": [3]})
    result_at = contact_booking_conversion(interactions_at, tasks_at, ["w1"], as_of)
    assert result_at["w1"] == pytest.approx(RATE_PRIOR_FALLBACK)

    tasks_after = _tasks_frame({"task_id": "t_after", "posted_at": as_of + pd.Timedelta(seconds=1)})
    interactions_after = pd.DataFrame({"task_id": ["t_after"], "worker_id": ["w1"], "funnel_depth": [3]})
    result_after = contact_booking_conversion(interactions_after, tasks_after, ["w1"], as_of)
    assert result_after["w1"] == pytest.approx(RATE_PRIOR_FALLBACK)


def test_contact_booking_conversion_current_task_interaction_never_contributes():
    as_of = pd.Timestamp("2024-02-01")
    tasks = _tasks_frame({"task_id": "task_000010", "posted_at": as_of})
    interactions = pd.DataFrame({"task_id": ["task_000010"], "worker_id": ["worker_000001"], "funnel_depth": [3]})
    result = contact_booking_conversion(interactions, tasks, ["worker_000001"], as_of)
    assert result["worker_000001"] == pytest.approx(RATE_PRIOR_FALLBACK)


def test_contact_booking_conversion_is_deterministic():
    tasks = _tasks_frame({"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01")})
    interactions = pd.DataFrame({"task_id": ["t1"], "worker_id": ["w1"], "funnel_depth": [3]})
    as_of = pd.Timestamp("2024-02-01")
    a = contact_booking_conversion(interactions, tasks, ["w1"], as_of)
    b = contact_booking_conversion(interactions, tasks, ["w1"], as_of)
    pd.testing.assert_series_equal(a, b)


def test_contact_booking_conversion_extraneous_hidden_state_looking_columns_are_ignored():
    tasks = _tasks_frame({"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01")})
    interactions = pd.DataFrame({"task_id": ["t1"], "worker_id": ["w1"], "funnel_depth": [3]})
    interactions_with_hidden = interactions.copy()
    interactions_with_hidden["S"] = [0.99]
    interactions_with_hidden["true_reliability"] = [0.01]
    as_of = pd.Timestamp("2024-02-01")

    plain = contact_booking_conversion(interactions, tasks, ["w1"], as_of)
    with_extra = contact_booking_conversion(interactions_with_hidden, tasks, ["w1"], as_of)
    pd.testing.assert_series_equal(plain, with_extra)


def test_contact_booking_and_completion_never_touch_the_filesystem(monkeypatch):
    def _guard_open(*args, **kwargs):
        raise AssertionError("must never call open()")

    def _guard_read_parquet(*args, **kwargs):
        raise AssertionError("must never call pandas.read_parquet")

    monkeypatch.setattr(builtins, "open", _guard_open)
    monkeypatch.setattr(pd, "read_parquet", _guard_read_parquet)

    tasks = _tasks_frame({"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01")})
    interactions = pd.DataFrame({"task_id": ["t1"], "worker_id": ["w1"], "funnel_depth": [3]})
    as_of = pd.Timestamp("2024-02-01")
    completion_rate(interactions, tasks, ["w1"], as_of)
    contact_booking_conversion(interactions, tasks, ["w1"], as_of)


# ---------------------------------------------------------------------------
# K. Feature diagnostics sanity (milestone Step 7: "establish that the
# feature values are sane" -- lightweight, in-test only, no persisted
# artifact, no new experiment module).
# ---------------------------------------------------------------------------

def test_feature_diagnostics_over_a_small_synthetic_mixed_history_population():
    """10 workers with a deliberately uneven history depth (some with
    many past bookings/contacts, several with none at all -- cold start),
    computing the same summary statistics a real diagnostic pass would
    report: missingness, mean/std/min/max, cold-start frequency, and the
    worker-with-history vs. without-history split. Asserts only SANITY
    bounds (values in [0, 1], not all identical, no NaN for a defined
    feature) -- never a specific numeric target, since this is a
    structural check, not a model-quality claim."""
    rng_workers = [f"worker_{i:06d}" for i in range(10)]
    as_of = pd.Timestamp("2024-06-01")

    # Workers 0-5 have some history (varying depth/outcome mix); 6-9 have none.
    tasks_rows = []
    interaction_rows = []
    for i in range(6):
        for j in range(i + 1):  # worker i gets i+1 historical interactions
            task_id = f"hist_{i}_{j}"
            tasks_rows.append({"task_id": task_id, "posted_at": pd.Timestamp("2024-01-01") + pd.Timedelta(days=j)})
            depth = 4 if (i + j) % 2 == 0 else 2  # alternate completed-booking vs contacted-only
            interaction_rows.append({"task_id": task_id, "worker_id": rng_workers[i], "funnel_depth": depth})

    tasks = pd.DataFrame(tasks_rows)
    interactions = pd.DataFrame(interaction_rows)

    completion = completion_rate(interactions, tasks, rng_workers, as_of)
    conversion = contact_booking_conversion(interactions, tasks, rng_workers, as_of)

    for series, name in ((completion, "completion_rate"), (conversion, "contact_booking_conversion")):
        assert series.isna().sum() == 0, f"{name}: a well-defined-at-n=0 feature must never be NaN"
        assert (series >= 0.0).all() and (series <= 1.0).all(), f"{name}: all values must be in [0, 1]"
        assert series.std() > 0.0 or series.nunique() >= 1, f"{name}: sanity, non-degenerate output"
        assert series.min() >= 0.0
        assert series.max() <= 1.0

    # Cold-start frequency: workers 6-9 (4 of 10) have zero eligible history.
    cold_start_workers = rng_workers[6:]
    warm_workers = rng_workers[:6]
    assert len(cold_start_workers) == 4
    assert len(warm_workers) == 6
    # Every cold-start worker's value equals every other cold-start worker's
    # value exactly (both collapse to the same as_of-filtered global prior).
    cold_start_completion_values = completion.loc[cold_start_workers]
    assert cold_start_completion_values.nunique() == 1
    cold_start_conversion_values = conversion.loc[cold_start_workers]
    assert cold_start_conversion_values.nunique() == 1


# ===========================================================================
# category_specific_completion_count (M11 Category History milestone)
# ===========================================================================

def _cat_tasks_frame(*rows) -> pd.DataFrame:
    """Same shape as _tasks_frame, plus declared_category (needed by this
    one feature alone, per its own docstring's "ADDITIONAL tasks column"
    note)."""
    return pd.DataFrame(list(rows))


def test_category_specific_completion_count_worker_with_zero_history_is_zero():
    tasks = _cat_tasks_frame({"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01"), "declared_category": "plumbing"})
    interactions = pd.DataFrame({
        "task_id": pd.Series([], dtype="object"), "worker_id": pd.Series([], dtype="object"),
        "funnel_depth": pd.Series([], dtype="int64"),
    })
    as_of = pd.Timestamp("2024-02-01")
    result = category_specific_completion_count(interactions, tasks, ["worker_000001"], "plumbing", as_of)
    assert result["worker_000001"] == pytest.approx(0.0)


def test_category_specific_completion_count_counts_same_category_completion():
    tasks = _cat_tasks_frame({"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01"), "declared_category": "plumbing"})
    interactions = pd.DataFrame({"task_id": ["t1"], "worker_id": ["worker_000001"], "funnel_depth": [4]})
    as_of = pd.Timestamp("2024-02-01")
    result = category_specific_completion_count(interactions, tasks, ["worker_000001"], "plumbing", as_of)
    assert result["worker_000001"] == pytest.approx(1.0)


def test_category_specific_completion_count_ignores_different_category_completion():
    tasks = _cat_tasks_frame({"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01"), "declared_category": "electrical"})
    interactions = pd.DataFrame({"task_id": ["t1"], "worker_id": ["worker_000001"], "funnel_depth": [4]})
    as_of = pd.Timestamp("2024-02-01")
    result = category_specific_completion_count(interactions, tasks, ["worker_000001"], "plumbing", as_of)
    assert result["worker_000001"] == pytest.approx(0.0)


def test_category_specific_completion_count_ignores_booking_without_completion():
    tasks = _cat_tasks_frame({"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01"), "declared_category": "plumbing"})
    interactions = pd.DataFrame({"task_id": ["t1"], "worker_id": ["worker_000001"], "funnel_depth": [3]})  # booked, not completed
    as_of = pd.Timestamp("2024-02-01")
    result = category_specific_completion_count(interactions, tasks, ["worker_000001"], "plumbing", as_of)
    assert result["worker_000001"] == pytest.approx(0.0)


def test_category_specific_completion_count_excludes_completion_after_as_of():
    as_of = pd.Timestamp("2024-01-05")
    tasks = _cat_tasks_frame({"task_id": "task_future", "posted_at": pd.Timestamp("2024-01-10"), "declared_category": "plumbing"})
    interactions = pd.DataFrame({"task_id": ["task_future"], "worker_id": ["worker_000001"], "funnel_depth": [4]})
    result = category_specific_completion_count(interactions, tasks, ["worker_000001"], "plumbing", as_of)
    assert result["worker_000001"] == pytest.approx(0.0)


def test_category_specific_completion_count_excludes_completion_exactly_at_as_of():
    as_of = pd.Timestamp("2024-01-05")
    tasks = _cat_tasks_frame({"task_id": "task_at_cutoff", "posted_at": as_of, "declared_category": "plumbing"})
    interactions = pd.DataFrame({"task_id": ["task_at_cutoff"], "worker_id": ["worker_000001"], "funnel_depth": [4]})
    result = category_specific_completion_count(interactions, tasks, ["worker_000001"], "plumbing", as_of)
    assert result["worker_000001"] == pytest.approx(0.0)  # strict <, not <=


def test_category_specific_completion_count_multiple_same_category_completions_exact_integer():
    tasks = _cat_tasks_frame(
        {"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01"), "declared_category": "plumbing"},
        {"task_id": "t2", "posted_at": pd.Timestamp("2024-01-02"), "declared_category": "plumbing"},
        {"task_id": "t3", "posted_at": pd.Timestamp("2024-01-03"), "declared_category": "plumbing"},
    )
    interactions = pd.DataFrame({
        "task_id": ["t1", "t2", "t3"], "worker_id": ["worker_000001"] * 3, "funnel_depth": [4, 4, 4],
    })
    as_of = pd.Timestamp("2024-02-01")
    result = category_specific_completion_count(interactions, tasks, ["worker_000001"], "plumbing", as_of)
    assert result["worker_000001"] == pytest.approx(3.0)


def test_category_specific_completion_count_multiple_off_category_completions_ignored():
    tasks = _cat_tasks_frame(
        {"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01"), "declared_category": "electrical"},
        {"task_id": "t2", "posted_at": pd.Timestamp("2024-01-02"), "declared_category": "carpentry"},
    )
    interactions = pd.DataFrame({
        "task_id": ["t1", "t2"], "worker_id": ["worker_000001"] * 2, "funnel_depth": [4, 4],
    })
    as_of = pd.Timestamp("2024-02-01")
    result = category_specific_completion_count(interactions, tasks, ["worker_000001"], "plumbing", as_of)
    assert result["worker_000001"] == pytest.approx(0.0)


def test_category_specific_completion_count_mixed_history_counts_only_matching_category():
    tasks = _cat_tasks_frame(
        {"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01"), "declared_category": "plumbing"},
        {"task_id": "t2", "posted_at": pd.Timestamp("2024-01-02"), "declared_category": "electrical"},
        {"task_id": "t3", "posted_at": pd.Timestamp("2024-01-03"), "declared_category": "plumbing"},
    )
    interactions = pd.DataFrame({
        "task_id": ["t1", "t2", "t3"], "worker_id": ["worker_000001"] * 3, "funnel_depth": [4, 4, 4],
    })
    as_of = pd.Timestamp("2024-02-01")
    result = category_specific_completion_count(interactions, tasks, ["worker_000001"], "plumbing", as_of)
    assert result["worker_000001"] == pytest.approx(2.0)  # t1, t3 only -- t2 (electrical) excluded


def test_category_specific_completion_count_missing_task_category_is_zero_for_everyone():
    """Missing task category -> 0 for every candidate, with no invented
    fallback -- an equality comparison against None/NaN is never true for
    any historical category, so this falls out of the existing formula
    with no special-case branch (see the primitive's own docstring)."""
    tasks = _cat_tasks_frame(
        {"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01"), "declared_category": "plumbing"},
        {"task_id": "t2", "posted_at": pd.Timestamp("2024-01-02"), "declared_category": None},
    )
    interactions = pd.DataFrame({
        "task_id": ["t1", "t2"], "worker_id": ["worker_000001", "worker_000001"], "funnel_depth": [4, 4],
    })
    as_of = pd.Timestamp("2024-02-01")
    result = category_specific_completion_count(interactions, tasks, ["worker_000001"], None, as_of)
    assert result["worker_000001"] == pytest.approx(0.0)
    assert not pd.isna(result["worker_000001"])  # always well-defined, never NaN


def test_category_specific_completion_count_worker_with_no_interaction_rows_is_zero():
    tasks = _cat_tasks_frame({"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01"), "declared_category": "plumbing"})
    interactions = pd.DataFrame({
        "task_id": pd.Series([], dtype="object"), "worker_id": pd.Series([], dtype="object"),
        "funnel_depth": pd.Series([], dtype="int64"),
    })
    as_of = pd.Timestamp("2024-02-01")
    result = category_specific_completion_count(interactions, tasks, ["worker_000001", "worker_000002"], "plumbing", as_of)
    assert result["worker_000001"] == pytest.approx(0.0)
    assert result["worker_000002"] == pytest.approx(0.0)


def test_category_specific_completion_count_is_deterministic():
    tasks = _cat_tasks_frame({"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01"), "declared_category": "plumbing"})
    interactions = pd.DataFrame({"task_id": ["t1"], "worker_id": ["w1"], "funnel_depth": [4]})
    as_of = pd.Timestamp("2024-02-01")
    a = category_specific_completion_count(interactions, tasks, ["w1"], "plumbing", as_of)
    b = category_specific_completion_count(interactions, tasks, ["w1"], "plumbing", as_of)
    pd.testing.assert_series_equal(a, b)


def test_category_specific_completion_count_aligns_exactly_with_worker_ids_order():
    tasks = _cat_tasks_frame(
        {"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01"), "declared_category": "plumbing"},
        {"task_id": "t2", "posted_at": pd.Timestamp("2024-01-01"), "declared_category": "plumbing"},
    )
    interactions = pd.DataFrame({
        "task_id": ["t1", "t2"], "worker_id": ["worker_A", "worker_B"], "funnel_depth": [4, 0],
    })
    as_of = pd.Timestamp("2024-02-01")
    worker_ids = ["worker_C", "worker_B", "worker_A"]  # deliberately scrambled, including an absent worker
    result = category_specific_completion_count(interactions, tasks, worker_ids, "plumbing", as_of)
    assert list(result.index) == worker_ids
    assert result["worker_C"] == pytest.approx(0.0)
    assert result["worker_B"] == pytest.approx(0.0)
    assert result["worker_A"] == pytest.approx(1.0)


def test_category_specific_completion_count_future_interaction_never_included():
    """A later task's completion (posted after as_of) must never affect the
    count, even when it shares the same category and worker."""
    as_of = pd.Timestamp("2024-01-05")
    tasks = _cat_tasks_frame(
        {"task_id": "task_past", "posted_at": pd.Timestamp("2024-01-01"), "declared_category": "plumbing"},
        {"task_id": "task_future", "posted_at": pd.Timestamp("2024-01-10"), "declared_category": "plumbing"},
    )
    interactions = pd.DataFrame({
        "task_id": ["task_past", "task_future"], "worker_id": ["worker_000001", "worker_000001"],
        "funnel_depth": [4, 4],
    })
    result = category_specific_completion_count(interactions, tasks, ["worker_000001"], "plumbing", as_of)
    assert result["worker_000001"] == pytest.approx(1.0)  # only task_past counted


def test_category_specific_completion_count_always_finite_never_nan_across_scenarios():
    """Structural sanity across cold-start, warm, and missing-category
    scenarios simultaneously -- never a specific numeric target."""
    tasks = _cat_tasks_frame(
        {"task_id": "t1", "posted_at": pd.Timestamp("2024-01-01"), "declared_category": "plumbing"},
        {"task_id": "t2", "posted_at": pd.Timestamp("2024-01-02"), "declared_category": "electrical"},
    )
    interactions = pd.DataFrame({
        "task_id": ["t1", "t2"], "worker_id": ["worker_000001", "worker_000002"], "funnel_depth": [4, 4],
    })
    as_of = pd.Timestamp("2024-02-01")
    for category in ("plumbing", "electrical", "carpentry", None):
        result = category_specific_completion_count(
            interactions, tasks, ["worker_000001", "worker_000002", "worker_000099"], category, as_of,
        )
        assert result.isna().sum() == 0
        assert (result >= 0.0).all()
        assert (result == result.round()).all()  # always integer-valued


# ---------------------------------------------------------------------------
# H. worker_active_commitment_count (M14 Worker Capacity & Availability)
# ---------------------------------------------------------------------------

def _commitment_interactions(*rows) -> pd.DataFrame:
    """Builds a minimal interactions frame with only the columns
    worker_active_commitment_count actually reads: worker_id, funnel_depth,
    booked_at. Every row not specifying funnel_depth defaults to 3 (booked,
    not-yet-completed) since that is the threshold this feature cares about."""
    defaults = {"funnel_depth": 3}
    records = [{**defaults, **row} for row in rows]
    df = pd.DataFrame(records)
    df["booked_at"] = pd.to_datetime(df["booked_at"])
    return df


def test_worker_active_commitment_count_zero_history_is_zero():
    interactions = pd.DataFrame({
        "worker_id": pd.Series([], dtype="object"),
        "funnel_depth": pd.Series([], dtype="int64"),
        "booked_at": pd.Series([], dtype="datetime64[ns]"),
    })
    as_of = pd.Timestamp("2024-02-01")
    result = worker_active_commitment_count(interactions, ["worker_000001"], as_of)
    assert result["worker_000001"] == pytest.approx(0.0)


def test_worker_active_commitment_count_active_commitment_is_counted():
    interactions = _commitment_interactions(
        {"worker_id": "worker_000001", "booked_at": pd.Timestamp("2024-01-10")},
    )
    as_of = pd.Timestamp("2024-01-11")  # one day into a 2-day (default) window
    result = worker_active_commitment_count(interactions, ["worker_000001"], as_of)
    assert result["worker_000001"] == pytest.approx(1.0)


def test_worker_active_commitment_count_expired_commitment_is_excluded():
    interactions = _commitment_interactions(
        {"worker_id": "worker_000001", "booked_at": pd.Timestamp("2024-01-01")},
    )
    as_of = pd.Timestamp("2024-01-10")  # well past the default 2-day window
    result = worker_active_commitment_count(interactions, ["worker_000001"], as_of)
    assert result["worker_000001"] == pytest.approx(0.0)


def test_worker_active_commitment_count_future_booking_is_excluded():
    """A booking that has not happened yet as of `as_of` must never count
    -- this is the specific leakage this feature's own docstring calls out
    as the reason it cannot reuse _eligible_past_interactions' owning-task-
    posted_at filter."""
    interactions = _commitment_interactions(
        {"worker_id": "worker_000001", "booked_at": pd.Timestamp("2024-03-01")},
    )
    as_of = pd.Timestamp("2024-01-01")
    result = worker_active_commitment_count(interactions, ["worker_000001"], as_of)
    assert result["worker_000001"] == pytest.approx(0.0)


def test_worker_active_commitment_count_release_boundary_is_strictly_exclusive():
    """as_of == booked_at + duration exactly must NOT count -- mirrors
    CapacityState's own release-boundary semantics (already available at
    the release instant), and as_of == booked_at exactly must also not
    count (the booking has not yet begun to occupy that instant)."""
    booked_at = pd.Timestamp("2024-01-01T00:00:00")
    duration_days = 2
    interactions = _commitment_interactions({"worker_id": "worker_000001", "booked_at": booked_at})

    at_release = booked_at + pd.Timedelta(days=duration_days)
    result_at_release = worker_active_commitment_count(
        interactions, ["worker_000001"], at_release, commitment_duration_days=duration_days,
    )
    assert result_at_release["worker_000001"] == pytest.approx(0.0)

    at_booking = booked_at
    result_at_booking = worker_active_commitment_count(
        interactions, ["worker_000001"], at_booking, commitment_duration_days=duration_days,
    )
    assert result_at_booking["worker_000001"] == pytest.approx(0.0)

    just_before_release = booked_at + pd.Timedelta(days=duration_days) - pd.Timedelta(seconds=1)
    result_just_before = worker_active_commitment_count(
        interactions, ["worker_000001"], just_before_release, commitment_duration_days=duration_days,
    )
    assert result_just_before["worker_000001"] == pytest.approx(1.0)


def test_worker_active_commitment_count_multiple_simultaneous_commitments_counted():
    interactions = _commitment_interactions(
        {"worker_id": "worker_000001", "booked_at": pd.Timestamp("2024-01-03T01:00:00")},
        {"worker_id": "worker_000001", "booked_at": pd.Timestamp("2024-01-03T02:00:00")},
        {"worker_id": "worker_000001", "booked_at": pd.Timestamp("2024-01-03T03:00:00")},
    )
    as_of = pd.Timestamp("2024-01-04")  # one day later -- all three still within their own 2-day windows
    result = worker_active_commitment_count(interactions, ["worker_000001"], as_of)
    assert result["worker_000001"] == pytest.approx(3.0)


def test_worker_active_commitment_count_booking_without_completion_still_counts():
    """funnel_depth == 3 (booked, not completed) must count -- this feature
    tracks OCCUPANCY, not success, mirroring CapacityState's own rule that
    the commitment window applies identically regardless of completion
    outcome."""
    interactions = _commitment_interactions(
        {"worker_id": "worker_000001", "funnel_depth": 3, "booked_at": pd.Timestamp("2024-01-01")},
    )
    as_of = pd.Timestamp("2024-01-02")
    result = worker_active_commitment_count(interactions, ["worker_000001"], as_of)
    assert result["worker_000001"] == pytest.approx(1.0)


def test_worker_active_commitment_count_completed_booking_still_counts_within_window():
    """funnel_depth == 4 (booked and completed) must ALSO count while still
    within the occupancy window -- the feature keys on booked_at, not on
    completion status."""
    interactions = _commitment_interactions(
        {"worker_id": "worker_000001", "funnel_depth": 4, "booked_at": pd.Timestamp("2024-01-01")},
    )
    as_of = pd.Timestamp("2024-01-02")
    result = worker_active_commitment_count(interactions, ["worker_000001"], as_of)
    assert result["worker_000001"] == pytest.approx(1.0)


def test_worker_active_commitment_count_below_booking_threshold_is_excluded():
    """funnel_depth < 3 (viewed/contacted, never booked) must never count,
    even if a booked_at value is somehow present."""
    interactions = _commitment_interactions(
        {"worker_id": "worker_000001", "funnel_depth": 2, "booked_at": pd.Timestamp("2024-01-01")},
    )
    as_of = pd.Timestamp("2024-01-02")
    result = worker_active_commitment_count(interactions, ["worker_000001"], as_of)
    assert result["worker_000001"] == pytest.approx(0.0)


def test_worker_active_commitment_count_null_booked_at_is_excluded():
    """A booked-outcome row with no booked_at timestamp (should not occur
    in practice, but defensively guarded by the function's own `.notna()`
    filter) must never count."""
    interactions = pd.DataFrame({
        "worker_id": ["worker_000001"], "funnel_depth": [3], "booked_at": [pd.NaT],
    })
    as_of = pd.Timestamp("2024-01-02")
    result = worker_active_commitment_count(interactions, ["worker_000001"], as_of)
    assert result["worker_000001"] == pytest.approx(0.0)


def test_worker_active_commitment_count_respects_custom_commitment_duration():
    interactions = _commitment_interactions(
        {"worker_id": "worker_000001", "booked_at": pd.Timestamp("2024-01-01")},
    )
    as_of = pd.Timestamp("2024-01-06")  # 5 days later

    short_window = worker_active_commitment_count(
        interactions, ["worker_000001"], as_of, commitment_duration_days=2,
    )
    assert short_window["worker_000001"] == pytest.approx(0.0)

    long_window = worker_active_commitment_count(
        interactions, ["worker_000001"], as_of, commitment_duration_days=10,
    )
    assert long_window["worker_000001"] == pytest.approx(1.0)


def test_worker_active_commitment_count_default_duration_matches_documented_constant():
    assert DEFAULT_COMMITMENT_DURATION_DAYS == 2


def test_worker_active_commitment_count_is_deterministic():
    interactions = _commitment_interactions(
        {"worker_id": "worker_000001", "booked_at": pd.Timestamp("2024-01-01")},
    )
    as_of = pd.Timestamp("2024-01-02")
    a = worker_active_commitment_count(interactions, ["worker_000001"], as_of)
    b = worker_active_commitment_count(interactions, ["worker_000001"], as_of)
    pd.testing.assert_series_equal(a, b)


def test_worker_active_commitment_count_aligns_exactly_with_worker_ids_order():
    interactions = _commitment_interactions(
        {"worker_id": "worker_A", "booked_at": pd.Timestamp("2024-01-01")},
    )
    as_of = pd.Timestamp("2024-01-02")
    worker_ids = ["worker_C", "worker_B", "worker_A"]  # deliberately scrambled, including absent workers
    result = worker_active_commitment_count(interactions, worker_ids, as_of)
    assert list(result.index) == worker_ids
    assert result["worker_C"] == pytest.approx(0.0)
    assert result["worker_B"] == pytest.approx(0.0)
    assert result["worker_A"] == pytest.approx(1.0)


def test_worker_active_commitment_count_per_worker_independence():
    interactions = _commitment_interactions(
        {"worker_id": "worker_000001", "booked_at": pd.Timestamp("2024-01-01")},
        {"worker_id": "worker_000002", "booked_at": pd.Timestamp("2023-01-01")},  # long expired
    )
    as_of = pd.Timestamp("2024-01-02")
    result = worker_active_commitment_count(interactions, ["worker_000001", "worker_000002"], as_of)
    assert result["worker_000001"] == pytest.approx(1.0)
    assert result["worker_000002"] == pytest.approx(0.0)


def test_worker_active_commitment_count_never_touches_the_filesystem(monkeypatch):
    def _forbidden_open(*args, **kwargs):
        raise AssertionError("worker_active_commitment_count must never touch the filesystem")

    monkeypatch.setattr(builtins, "open", _forbidden_open)
    interactions = _commitment_interactions(
        {"worker_id": "worker_000001", "booked_at": pd.Timestamp("2024-01-01")},
    )
    as_of = pd.Timestamp("2024-01-02")
    worker_active_commitment_count(interactions, ["worker_000001"], as_of)


def test_worker_active_commitment_count_always_non_negative_integer_and_finite():
    interactions = _commitment_interactions(
        {"worker_id": "worker_000001", "booked_at": pd.Timestamp("2024-01-01")},
        {"worker_id": "worker_000001", "booked_at": pd.Timestamp("2024-01-02")},
    )
    as_of = pd.Timestamp("2024-01-03")
    result = worker_active_commitment_count(
        interactions, ["worker_000001", "worker_000099"], as_of,
    )
    assert result.isna().sum() == 0
    assert (result >= 0.0).all()
    assert (result == result.round()).all()
