"""
Tests for the M20 fix: `experiments.run_single.build_task_feature_frame`/
`build_split_feature_frame` and `experiments.reward_training_data.
build_reward_training_frame` now accept an optional, keyword-only
`commitment_duration_days` parameter (default unchanged --
`features.point_in_time.DEFAULT_COMMITMENT_DURATION_DAYS`), forwarded into
`features.feature_sets.FeatureBuildContext` so `worker_active_commitment_
count` reflects the CALLER-SUPPLIED duration instead of always silently
defaulting to 2 days regardless of a world's real configured
`worker_capacity.commitment_duration_days`.

Established bug (M19's own finding, reproduced here as the pre-fix
behavior these tests would have failed against): a booking 5 days before
the scored task's `posted_at` is "active" under a 14-day commitment window
but not under the frozen default 2-day one -- before this fix,
`build_task_feature_frame`/`build_reward_training_frame` could never see
the 14-day answer no matter what a world's `worker_capacity` config said.

Uses a small REAL world (via `experiments.run_single.acquire_world`) with
one CONTROLLED, synthetic interaction row appended -- `dataclasses.replace`
on the frozen `ObservableWorld`, the same "small self-contained world
construction" pattern `tests/test_m15_capacity_evaluation.py` already uses
-- rather than a parallel PIT-testing mechanism (`tests/test_point_in_
time.py`'s own `_commitment_interactions` helper pattern is reused, not
reinvented, at the raw-primitive level; the point of this file is
specifically to test the INTEGRATION through `build_task_feature_frame`,
which the primitive-level tests cannot exercise).
"""

import dataclasses
from pathlib import Path

import pandas as pd
import pytest

from experiments.reward_training_data import build_reward_training_frame
from experiments.run_single import (
    ObservableWorld,
    acquire_world,
    build_split_feature_frame,
    build_task_feature_frame,
    tasks_for_split,
)
from features.feature_sets import FeatureBuildContext, fit_price_fallback_state
from features.point_in_time import DEFAULT_COMMITMENT_DURATION_DAYS
from simulator import candidate_filter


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


def _small_config(**overrides) -> dict:
    cfg = {
        "world_seed": 4201, "n_workers": 14, "n_customers": 8, "n_tasks": 40,
        "window_days": 90, "detour_factor": 1.3, "exposure_top_n": 5, "baseline_policy_epsilon": 0.15,
    }
    cfg.update(overrides)
    return cfg


def _roots(base: Path) -> dict:
    return dict(ground_truth_root=str(base / "gt"), observable_root=str(base / "obs"), cache_root=str(base / "cache"))


INTERACTION_COLUMNS = (
    "interaction_id", "task_id", "worker_id", "rank_position", "funnel_depth",
    "booking_outcome", "rating", "viewed_at", "contacted_at", "booked_at", "completed_at", "policy_id",
)


def _synthetic_interaction_row(*, task_id: str, worker_id: str, funnel_depth: int, booked_at) -> dict:
    """Mirrors `tests/test_point_in_time.py`'s own `_commitment_interactions`
    intent (a minimal, controlled interaction row), but shaped as a full
    INTERACTION_COLUMNS row so it can be appended directly to a real
    `ObservableWorld.interactions` frame."""
    return {
        "interaction_id": "interaction_synthetic_m20",
        "task_id": task_id,
        "worker_id": worker_id,
        "rank_position": 1,
        "funnel_depth": funnel_depth,
        "booking_outcome": "completed" if funnel_depth >= 4 else None,
        "rating": float("nan"),
        "viewed_at": pd.NaT,
        "contacted_at": pd.NaT,
        "booked_at": booked_at,
        "completed_at": pd.NaT,
        "policy_id": "baseline_v1",
    }


def _world_with_injected_prior_booking(world: ObservableWorld, worker_id: str, task_id: str, booked_at) -> ObservableWorld:
    """A real world's interactions, plus ONE controlled extra row -- a prior
    booking for `worker_id`, at `booked_at`, on a synthetic `task_id` that
    need not itself exist in `world.tasks` (`worker_active_commitment_
    count` only ever reads `interactions`' own worker_id/funnel_depth/
    booked_at columns, never joins against `tasks` -- verified directly in
    `features/point_in_time.py`)."""
    injected = pd.DataFrame([_synthetic_interaction_row(
        task_id=task_id, worker_id=worker_id, funnel_depth=3, booked_at=booked_at,
    )])
    augmented = pd.concat([world.interactions, injected[list(INTERACTION_COLUMNS)]], ignore_index=True)
    return dataclasses.replace(world, interactions=augmented)


def _pick_scored_task_and_candidate(world: ObservableWorld, taxonomy: dict, zones: dict, detour_factor: float, split_name: str = "test"):
    """The first split-`split_name` task with a non-empty candidate pool,
    plus one real candidate worker_id from that pool."""
    centroids = candidate_filter.zone_centroids(zones)
    for _, task in tasks_for_split(world, split_name).iterrows():
        pool = candidate_filter.compute_candidate_pool(task, world.workers, taxonomy, centroids, detour_factor)
        if len(pool) > 0:
            return task, pool["worker_id"].iloc[0], centroids
    pytest.skip(f"no {split_name}-split task with a non-empty candidate pool in this fixture")


# ---------------------------------------------------------------------------
# TEST 1 -- configured duration is propagated through build_task_feature_frame
# ---------------------------------------------------------------------------

def test_configured_duration_is_propagated_through_build_task_feature_frame(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = _small_config()
    world = acquire_world(cfg["world_seed"], cfg, taxonomy, zones, **_roots(tmp_path))
    task, worker_id, centroids = _pick_scored_task_and_candidate(world, taxonomy, zones, cfg["detour_factor"])

    # A booking 5 days before the scored task's posted_at: outside a 2-day
    # window, inside a 14-day one.
    booked_at = task["posted_at"] - pd.Timedelta(days=5)
    world_with_booking = _world_with_injected_prior_booking(world, worker_id, "task_synthetic_prior", booked_at)
    price_state = fit_price_fallback_state(world.tasks, world.split_assignment)

    frame_duration_14 = build_task_feature_frame(
        task, "M14_CAPACITY", world_with_booking, taxonomy, zones, centroids, cfg["detour_factor"], price_state,
        commitment_duration_days=14,
    )
    row = frame_duration_14.set_index("worker_id").loc[worker_id]
    assert row["worker_active_commitment_count"] == pytest.approx(1.0), (
        "configured duration=14 was not propagated -- the 5-day-old booking should count as active"
    )


# ---------------------------------------------------------------------------
# TEST 2 -- 2-day and 14-day semantics genuinely differ on the same timeline
# ---------------------------------------------------------------------------

def test_two_day_and_fourteen_day_windows_disagree_on_the_same_booking(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = _small_config()
    world = acquire_world(cfg["world_seed"], cfg, taxonomy, zones, **_roots(tmp_path))
    task, worker_id, centroids = _pick_scored_task_and_candidate(world, taxonomy, zones, cfg["detour_factor"])

    booked_at = task["posted_at"] - pd.Timedelta(days=5)  # outside 2d, inside 14d
    world_with_booking = _world_with_injected_prior_booking(world, worker_id, "task_synthetic_prior", booked_at)
    price_state = fit_price_fallback_state(world.tasks, world.split_assignment)

    frame_2 = build_task_feature_frame(
        task, "M14_CAPACITY", world_with_booking, taxonomy, zones, centroids, cfg["detour_factor"], price_state,
        commitment_duration_days=2,
    )
    frame_14 = build_task_feature_frame(
        task, "M14_CAPACITY", world_with_booking, taxonomy, zones, centroids, cfg["detour_factor"], price_state,
        commitment_duration_days=14,
    )
    value_2 = frame_2.set_index("worker_id").loc[worker_id, "worker_active_commitment_count"]
    value_14 = frame_14.set_index("worker_id").loc[worker_id, "worker_active_commitment_count"]

    assert value_2 == pytest.approx(0.0), "a 5-day-old booking must NOT count under a 2-day window"
    assert value_14 == pytest.approx(1.0), "a 5-day-old booking MUST count under a 14-day window"


# ---------------------------------------------------------------------------
# TEST 3 -- default behavior remains backward compatible
# ---------------------------------------------------------------------------

def test_omitting_commitment_duration_days_keeps_the_old_default_semantics(tmp_path):
    """Calling build_task_feature_frame WITHOUT commitment_duration_days at
    all must behave identically to explicitly passing the frozen default
    (2 days) -- the exact pre-M20 behavior, for every caller that has not
    been updated to pass a real duration."""
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = _small_config()
    world = acquire_world(cfg["world_seed"], cfg, taxonomy, zones, **_roots(tmp_path))
    task, worker_id, centroids = _pick_scored_task_and_candidate(world, taxonomy, zones, cfg["detour_factor"])

    booked_at = task["posted_at"] - pd.Timedelta(days=5)
    world_with_booking = _world_with_injected_prior_booking(world, worker_id, "task_synthetic_prior", booked_at)
    price_state = fit_price_fallback_state(world.tasks, world.split_assignment)

    frame_default = build_task_feature_frame(
        task, "M14_CAPACITY", world_with_booking, taxonomy, zones, centroids, cfg["detour_factor"], price_state,
    )
    frame_explicit_2 = build_task_feature_frame(
        task, "M14_CAPACITY", world_with_booking, taxonomy, zones, centroids, cfg["detour_factor"], price_state,
        commitment_duration_days=DEFAULT_COMMITMENT_DURATION_DAYS,
    )
    pd.testing.assert_frame_equal(
        frame_default.reset_index(drop=True), frame_explicit_2.reset_index(drop=True),
    )
    assert frame_default.set_index("worker_id").loc[worker_id, "worker_active_commitment_count"] == pytest.approx(0.0)


def test_default_signature_value_is_the_documented_constant():
    """`build_task_feature_frame`/`build_split_feature_frame`'s own default
    parameter value must literally BE `DEFAULT_COMMITMENT_DURATION_DAYS`
    (never a re-typed magic number that happens to match today)."""
    import inspect
    assert inspect.signature(build_task_feature_frame).parameters["commitment_duration_days"].default == DEFAULT_COMMITMENT_DURATION_DAYS
    assert inspect.signature(build_split_feature_frame).parameters["commitment_duration_days"].default == DEFAULT_COMMITMENT_DURATION_DAYS
    assert inspect.signature(build_reward_training_frame).parameters["commitment_duration_days"].default == DEFAULT_COMMITMENT_DURATION_DAYS
    assert inspect.signature(FeatureBuildContext).parameters["commitment_duration_days"].default == DEFAULT_COMMITMENT_DURATION_DAYS


def test_non_capacity_feature_sets_are_unaffected_by_the_new_parameter(tmp_path):
    """Capacity-absent / non-M14_CAPACITY feature sets must produce byte-
    identical frames whether or not `commitment_duration_days` is passed --
    the new parameter only ever reaches `worker_active_commitment_count`,
    never any other primitive."""
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = _small_config()  # no worker_capacity key at all -- capacity-disabled/canonical
    world = acquire_world(cfg["world_seed"], cfg, taxonomy, zones, **_roots(tmp_path))
    price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
    test_tasks = tasks_for_split(world, "test")

    frame_default = build_split_feature_frame(
        "M10_HISTORY", test_tasks, world, taxonomy, zones, cfg["detour_factor"], price_state,
    )
    frame_explicit = build_split_feature_frame(
        "M10_HISTORY", test_tasks, world, taxonomy, zones, cfg["detour_factor"], price_state,
        commitment_duration_days=999,  # deliberately absurd -- M10_HISTORY must never read this
    )
    pd.testing.assert_frame_equal(frame_default, frame_explicit)
    assert "worker_active_commitment_count" not in frame_default.columns


# ---------------------------------------------------------------------------
# TEST 4 -- the ACTUAL training feature frame reflects the corrected signal
# ---------------------------------------------------------------------------

def test_actual_training_feature_frame_reflects_the_configured_duration(tmp_path):
    """Builds the SAME kind of frame `experiments.m15_capacity_evaluation.
    ablation_oracle_summary`/M19's own ablation arm fits on
    (`build_reward_training_frame(..., feature_set="M14_CAPACITY")`), and
    verifies it reflects a 14-day configured duration -- impossible to pass
    while silently using DEFAULT_COMMITMENT_DURATION_DAYS=2, since the
    5-day-old booking used here is specifically chosen to be invisible
    under 2 days and visible under 14."""
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = _small_config()
    world = acquire_world(cfg["world_seed"], cfg, taxonomy, zones, **_roots(tmp_path))

    train_tasks = tasks_for_split(world, "train")
    if len(train_tasks) == 0:
        pytest.skip("no train-split tasks in this fixture")
    centroids = candidate_filter.zone_centroids(zones)
    already_exposed = set(zip(world.interactions["task_id"], world.interactions["worker_id"]))
    scored_task = None
    worker_id = None
    for _, task in train_tasks.iterrows():
        pool = candidate_filter.compute_candidate_pool(task, world.workers, taxonomy, centroids, cfg["detour_factor"])
        # Pick a candidate NOT already naturally exposed on this task, so
        # injecting a synthetic "own interaction" row below adds exactly
        # one row for this (task_id, worker_id) pair, never a duplicate.
        unexposed = [w for w in pool["worker_id"] if (task["task_id"], w) not in already_exposed]
        if unexposed:
            scored_task, worker_id = task, unexposed[0]
            break
    if scored_task is None:
        pytest.skip("no train-split task with an unexposed candidate in this fixture")

    # Two synthetic rows: (1) a PRIOR booking, 5 days before scored_task's
    # posted_at (active under 14d, not under 2d); (2) the worker's OWN
    # interaction row on scored_task itself (funnel_depth=1, not booked),
    # so this (task_id, worker_id) pair is actually "exposed" and therefore
    # present in build_reward_training_frame's own exposure-selected
    # population at all.
    prior = _synthetic_interaction_row(
        task_id="task_synthetic_prior", worker_id=worker_id, funnel_depth=3,
        booked_at=scored_task["posted_at"] - pd.Timedelta(days=5),
    )
    own = _synthetic_interaction_row(
        task_id=scored_task["task_id"], worker_id=worker_id, funnel_depth=1, booked_at=pd.NaT,
    )
    augmented = pd.concat(
        [world.interactions, pd.DataFrame([prior, own])[list(INTERACTION_COLUMNS)]], ignore_index=True,
    )
    world_with_booking = dataclasses.replace(world, interactions=augmented)
    price_state = fit_price_fallback_state(world.tasks, world.split_assignment)

    train_frame = build_reward_training_frame(
        world_with_booking, taxonomy, zones, cfg["detour_factor"], price_state,
        train_tasks, feature_set="M14_CAPACITY", commitment_duration_days=14,
    )
    row = train_frame.set_index(["task_id", "worker_id"]).loc[(scored_task["task_id"], worker_id)]
    assert row["worker_active_commitment_count"] == pytest.approx(1.0), (
        "the actual training feature frame must reflect the configured 14-day duration, "
        "not silently fall back to DEFAULT_COMMITMENT_DURATION_DAYS=2"
    )

    # And the control: the SAME population, built with NO commitment_
    # duration_days argument at all, must show the OLD (2-day) answer --
    # proving this test does not pass merely because build_reward_training_
    # frame ignores the parameter entirely.
    train_frame_default = build_reward_training_frame(
        world_with_booking, taxonomy, zones, cfg["detour_factor"], price_state,
        train_tasks, feature_set="M14_CAPACITY",
    )
    row_default = train_frame_default.set_index(["task_id", "worker_id"]).loc[(scored_task["task_id"], worker_id)]
    assert row_default["worker_active_commitment_count"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# TEST 5 -- no leakage/regression: a future booking must never count,
# regardless of the (now-propagated) duration.
# ---------------------------------------------------------------------------

def test_future_booking_never_counts_through_the_full_build_task_feature_frame_path(tmp_path):
    """Reuses the exact PIT invariant `tests/test_point_in_time.py::
    test_worker_active_commitment_count_future_booking_is_excluded` already
    establishes at the raw-primitive level, exercised here through the
    FULL `build_task_feature_frame` integration path this milestone
    changed -- confirms the M20 fix did not introduce a leakage regression."""
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = _small_config()
    world = acquire_world(cfg["world_seed"], cfg, taxonomy, zones, **_roots(tmp_path))
    task, worker_id, centroids = _pick_scored_task_and_candidate(world, taxonomy, zones, cfg["detour_factor"])

    # A booking strictly AFTER the scored task's own posted_at -- must never
    # count as an active commitment for THIS task's own feature computation,
    # under ANY duration (2 or 14 days).
    future_booking = task["posted_at"] + pd.Timedelta(days=1)
    world_with_future_booking = _world_with_injected_prior_booking(world, worker_id, "task_synthetic_future", future_booking)
    price_state = fit_price_fallback_state(world.tasks, world.split_assignment)

    for duration in (2, 14):
        frame = build_task_feature_frame(
            task, "M14_CAPACITY", world_with_future_booking, taxonomy, zones, centroids, cfg["detour_factor"], price_state,
            commitment_duration_days=duration,
        )
        value = frame.set_index("worker_id").loc[worker_id, "worker_active_commitment_count"]
        assert value == pytest.approx(0.0), f"a future booking leaked into the feature under duration={duration}"
