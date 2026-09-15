"""
Tests for experiments/m15_capacity_evaluation.py (M15: evaluating whether
the M14 worker-capacity mechanism creates a useful, learnable signal).

Per this milestone's own PIT-safety instruction ("audit the M14 capacity
feature during this milestone"), one dedicated leakage-safety test below
builds a REAL small world and confirms `worker_active_commitment_count`
never reflects a booking whose `booked_at` is not strictly before the
scored task's own `posted_at`, directly against the frame this module's
own `compute_commitment_feature_diagnostics` builds.
"""

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from experiments.m15_capacity_evaluation import (
    CANONICAL_BASE_WORLD_CONFIG,
    CANONICAL_SEEDS,
    CAPACITY_COMMITMENT_DURATION_DAYS,
    CAPACITY_MAX,
    CAPACITY_MIN,
    ablation_oracle_summary,
    compute_capacity_pressure_stats,
    compute_commitment_feature_diagnostics,
    compute_world_actual_exposure_capacity_aware,
    control_world_config,
    paired_delta_report,
    run_estimator_diagnostics_for_world,
    t0_oracle_ranking_summaries,
    treatment_world_config,
)
from experiments.run_multi import compute_world_actual_exposure
from experiments.run_single import ObservableWorld, acquire_world
from evaluation.funnel_metrics import load_ground_truth
from features.feature_sets import fit_price_fallback_state
from simulator.world_builder import build_world, compute_world_id

REPO_ROOT = Path(__file__).resolve().parent.parent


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


def _small_world_config(**overrides) -> dict:
    cfg = {
        "world_seed": 5001, "n_workers": 18, "n_customers": 10, "n_tasks": 40,
        "window_days": 60, "detour_factor": 1.3,
        "exposure_top_n": 5, "baseline_policy_epsilon": 0.15,
    }
    cfg.update(overrides)
    return cfg


VALID_B1_WEIGHTS = {
    "distance_ratio": 1.0, "category_match": 2.0, "lexical_overlap": 1.0,
    "years_experience": 0.25, "price_fit": 1.0, "verification_flag": 0.25,
    "smoothed_reputation": 0.5,
}
MODEL_CONFIGS = {
    "b0": {"model_type": "b0", "model_seed": 0},
    "b1": {"model_type": "b1", "model_seed": 0, "weights": VALID_B1_WEIGHTS},
    "naive_booking": {"model_type": "naive_booking", "model_seed": 0},
}


def _roots(base: Path) -> dict:
    return dict(ground_truth_root=str(base / "gt"), observable_root=str(base / "obs"), cache_root=str(base / "cache"))


# ---------------------------------------------------------------------------
# A. Control/treatment config builders
# ---------------------------------------------------------------------------

def test_control_config_has_no_worker_capacity_key():
    cfg = control_world_config(301)
    assert "worker_capacity" not in cfg
    assert cfg["world_seed"] == 301


def test_treatment_config_adds_only_worker_capacity():
    control = control_world_config(301)
    treatment = treatment_world_config(301)
    assert treatment["worker_capacity"] == {
        "enabled": True, "min": CAPACITY_MIN, "max": CAPACITY_MAX,
        "commitment_duration_days": CAPACITY_COMMITMENT_DURATION_DAYS,
    }
    treatment_minus_capacity = dict(treatment)
    del treatment_minus_capacity["worker_capacity"]
    assert treatment_minus_capacity == control


def test_treatment_commitment_duration_matches_feature_default():
    """module docstring: the feature always uses DEFAULT_COMMITMENT_
    DURATION_DAYS through the existing FeatureBuildContext pipeline, so the
    treatment world's OWN configured duration must match it exactly."""
    from features.point_in_time import DEFAULT_COMMITMENT_DURATION_DAYS
    assert CAPACITY_COMMITMENT_DURATION_DAYS == DEFAULT_COMMITMENT_DURATION_DAYS


def test_canonical_base_config_matches_established_real_world_regime():
    assert CANONICAL_BASE_WORLD_CONFIG["n_workers"] == 60
    assert CANONICAL_BASE_WORLD_CONFIG["n_customers"] == 40
    assert CANONICAL_BASE_WORLD_CONFIG["n_tasks"] == 150
    assert CANONICAL_BASE_WORLD_CONFIG["window_days"] == 90
    assert CANONICAL_BASE_WORLD_CONFIG["exposure_top_n"] == 8
    assert CANONICAL_BASE_WORLD_CONFIG["baseline_policy_epsilon"] == 0.15


def test_canonical_seeds_is_301_through_320():
    assert CANONICAL_SEEDS == tuple(range(301, 321))
    assert len(CANONICAL_SEEDS) == 20


def test_different_seeds_produce_different_world_ids_for_each_condition():
    taxonomy, zones = _small_taxonomy(), _small_zones()
    c1 = control_world_config(1, base=_small_world_config())
    c2 = control_world_config(2, base=_small_world_config())
    assert compute_world_id(1, c1, taxonomy, zones) != compute_world_id(2, c2, taxonomy, zones)


def test_control_and_treatment_world_ids_differ_at_the_same_seed():
    taxonomy, zones = _small_taxonomy(), _small_zones()
    control = control_world_config(42, base=_small_world_config())
    treatment = treatment_world_config(42, base=_small_world_config())
    assert compute_world_id(42, control, taxonomy, zones) != compute_world_id(42, treatment, taxonomy, zones)


# ---------------------------------------------------------------------------
# B. CRN verification -- control and treatment share identical hidden/
# observable state and suitability VALUES at the same seed (module
# docstring's own "METHODOLOGICAL FINDING", re-verified here as a real,
# reproducible test rather than only a one-off script).
# ---------------------------------------------------------------------------

def test_control_and_treatment_share_identical_hidden_and_observable_state(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    base = _small_world_config()
    control_cfg = control_world_config(base["world_seed"], base=base)
    treatment_cfg = treatment_world_config(base["world_seed"], base=base)

    r_control = build_world(base["world_seed"], control_cfg, taxonomy, zones, **_roots(tmp_path / "a"))
    r_treatment = build_world(base["world_seed"], treatment_cfg, taxonomy, zones, **_roots(tmp_path / "b"))

    for key in ["hidden_workers", "observable_workers", "hidden_customers", "observable_customers",
                "hidden_tasks", "observable_tasks", "split_assignment"]:
        assert r_control[key].reset_index(drop=True).equals(r_treatment[key].reset_index(drop=True)), key

    sa = r_control["suitability"].drop(columns=["world_id"]).sort_values(["task_id", "worker_id"]).reset_index(drop=True)
    sb = r_treatment["suitability"].drop(columns=["world_id"]).sort_values(["task_id", "worker_id"]).reset_index(drop=True)
    assert sa.equals(sb)

    assert r_control["world_id"] != r_treatment["world_id"]


# ---------------------------------------------------------------------------
# C. Capacity-aware exposure replay -- verified directly against
# build_world's own in-memory exposure table (never persisted, so this is
# the only ground truth available).
# ---------------------------------------------------------------------------

def test_capacity_aware_exposure_replay_matches_build_world_exactly(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = treatment_world_config(777, base=_small_world_config())

    built = build_world(777, cfg, taxonomy, zones, **_roots(tmp_path))
    world = ObservableWorld(
        world_id=built["world_id"], workers=built["observable_workers"], customers=built["observable_customers"],
        tasks=built["observable_tasks"], interactions=built["interactions"], split_assignment=built["split_assignment"],
    )

    replayed = compute_world_actual_exposure_capacity_aware(world, 777, taxonomy, zones, cfg)

    real_exposure = built["exposure"]
    exposed_task_ids = set(real_exposure["task_id"])
    for task_id, group in real_exposure.groupby("task_id"):
        expected_ranking = tuple(group.sort_values("rank_position")["worker_id"])
        assert replayed[task_id].exposed_ranking == expected_ranking, task_id
        expected_props = dict(zip(group["worker_id"], group["propensity"]))
        actual_props = dict(zip(replayed[task_id].exposure_records["worker_id"], replayed[task_id].exposure_records["propensity"]))
        assert expected_props == actual_props, task_id

    for task_id in set(world.tasks["task_id"]) - exposed_task_ids:
        assert replayed[task_id].exposed_ranking == ()

    assert set(replayed.keys()) == set(world.tasks["task_id"])


def test_capacity_aware_exposure_replay_disagrees_with_the_frozen_reconstruction(tmp_path):
    """
    M16 (Deterministic Event/RNG Semantics) fixed HALF of the original M15
    mismatch: `experiments.run_multi.compute_world_actual_exposure` (the
    disabled-path/"frozen" reconstruction) now derives the same task-keyed
    Generator per task `generate_exposure` itself does, so for a task where
    NO candidate was ever capacity-blocked, it now agrees exactly with a
    capacity-enabled world's real interactions (ordering/keying is no
    longer a source of mismatch). It still has NO AVAILABILITY AWARENESS
    at all, though -- it always computes exposure over the FULL candidate
    pool, never the availability-gated one -- so for a task where at least
    one candidate genuinely WAS capacity-blocked, it still reconstructs a
    DIFFERENT exposure event than what really happened. This test uses a
    capacity configuration with real, empirically-confirmed pressure (min=1,
    max=2, a long commitment window) so at least one such mismatch is
    guaranteed, and confirms `evaluation.harness.build_evaluation_input`'s
    own alignment check still catches it -- a real, still-correct safety
    check, now narrower in scope than before M16, not eliminated by it.
    """
    from evaluation.harness import build_evaluation_input, rank_candidates
    from experiments.m15_capacity_evaluation import _interactions_by_task_records

    taxonomy, zones = _small_taxonomy(), _small_zones()
    base = _small_world_config(n_workers=15, n_tasks=40, window_days=90)
    cfg = treatment_world_config(777, base=base)
    cfg["worker_capacity"] = {"enabled": True, "min": 1, "max": 2, "commitment_duration_days": 15}
    world = acquire_world(777, cfg, taxonomy, zones, **_roots(tmp_path))

    exposures_by_task = compute_world_actual_exposure(world, 777, taxonomy, zones, cfg)
    task_ids = set(world.tasks["task_id"])
    interactions_by_task = _interactions_by_task_records(world.interactions, task_ids)
    score_rows = []
    for _, task in world.tasks.iterrows():
        for worker_id in world.workers["worker_id"]:
            score_rows.append({"task_id": task["task_id"], "worker_id": worker_id, "score": 0.0})
    ranking = rank_candidates(pd.DataFrame(score_rows), top_n=cfg["exposure_top_n"])

    with pytest.raises(ValueError):
        build_evaluation_input(ranking, exposures_by_task, interactions_by_task)


# ---------------------------------------------------------------------------
# D. Capacity pressure / commitment-feature diagnostics on a real small world
# ---------------------------------------------------------------------------

def test_capacity_pressure_stats_reports_consistent_counts(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = treatment_world_config(11, base=_small_world_config())
    world = acquire_world(11, cfg, taxonomy, zones, **_roots(tmp_path))

    stats = compute_capacity_pressure_stats(world, cfg, taxonomy, zones)
    assert stats.n_workers == len(world.workers)
    assert stats.n_tasks == len(world.tasks)
    assert stats.capacity_min >= CAPACITY_MIN
    assert stats.capacity_max <= CAPACITY_MAX
    assert 0 <= stats.n_tasks_affected <= stats.n_tasks
    assert stats.n_constrained_opportunities >= 0
    assert sum(stats.capacity_counts.values()) == stats.n_workers
    assert stats.fraction_tasks_affected == pytest.approx(stats.n_tasks_affected / stats.n_tasks)


def test_commitment_feature_diagnostics_fractions_sum_to_one(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = treatment_world_config(11, base=_small_world_config())
    world = acquire_world(11, cfg, taxonomy, zones, **_roots(tmp_path))
    price_state = fit_price_fallback_state(world.tasks, world.split_assignment)

    diag = compute_commitment_feature_diagnostics(world, cfg, taxonomy, zones, price_state)
    if diag.n_candidate_rows > 0:
        assert diag.fraction_zero + diag.fraction_nonzero == pytest.approx(1.0)
        assert diag.max_value >= diag.mean_value >= 0.0


def test_commitment_feature_diagnostics_empty_split_returns_nan(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = treatment_world_config(11, base=_small_world_config())
    world = acquire_world(11, cfg, taxonomy, zones, **_roots(tmp_path))
    empty_world = ObservableWorld(
        world_id=world.world_id, workers=world.workers, customers=world.customers,
        tasks=world.tasks.iloc[0:0], interactions=world.interactions, split_assignment=world.split_assignment.iloc[0:0],
    )
    price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
    diag = compute_commitment_feature_diagnostics(empty_world, cfg, taxonomy, zones, price_state)
    assert diag.n_candidate_rows == 0
    assert diag.fraction_zero != diag.fraction_zero  # NaN


# ---------------------------------------------------------------------------
# E. PIT/leakage audit -- worker_active_commitment_count, as actually
# computed through this module's own pipeline, never reflects a booking
# at or after the scored task's own posted_at.
# ---------------------------------------------------------------------------

def test_commitment_feature_never_reflects_a_booking_at_or_after_posted_at(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = treatment_world_config(2024, base=_small_world_config(n_tasks=60, window_days=90))
    world = acquire_world(2024, cfg, taxonomy, zones, **_roots(tmp_path))
    price_state = fit_price_fallback_state(world.tasks, world.split_assignment)

    from experiments.run_single import build_split_feature_frame, tasks_for_split
    test_tasks = tasks_for_split(world, "test")
    frame = build_split_feature_frame(
        "M14_CAPACITY", test_tasks, world, taxonomy, zones, cfg["detour_factor"], price_state,
    )
    if len(frame) == 0:
        pytest.skip("empty test split for this fixture")

    tasks_idx = world.tasks.set_index("task_id")
    bookings = world.interactions.loc[
        (world.interactions["funnel_depth"] >= 3) & world.interactions["booked_at"].notna()
    ]
    duration = pd.Timedelta(days=CAPACITY_COMMITMENT_DURATION_DAYS)

    nonzero_rows = frame.loc[frame["worker_active_commitment_count"] > 0]
    for _, row in nonzero_rows.iterrows():
        as_of = tasks_idx.loc[row["task_id"], "posted_at"]
        worker_bookings = bookings.loc[bookings["worker_id"] == row["worker_id"]]
        active = worker_bookings.loc[
            (worker_bookings["booked_at"] < as_of) & ((worker_bookings["booked_at"] + duration) > as_of)
        ]
        assert len(active) == int(row["worker_active_commitment_count"])
        # every contributing booking is STRICTLY before as_of -- never at or after.
        assert (worker_bookings.loc[bookings["worker_id"] == row["worker_id"], "booked_at"] < as_of).sum() >= len(active)
        assert not (active["booked_at"] >= as_of).any()


# ---------------------------------------------------------------------------
# F. Paired delta report -- pure function, synthetic inputs
# ---------------------------------------------------------------------------

def test_paired_delta_report_basic_mean_and_counts():
    treatment = {1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0}
    control = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    report = paired_delta_report(treatment, control)
    assert report["n"] == 4
    assert report["mean"] == pytest.approx(2.5)
    assert report["n_positive"] == 4
    assert report["n_negative"] == 0
    assert report["n_zero"] == 0
    assert report["standard_error"] == pytest.approx(report["std"] / (4 ** 0.5))
    assert report["ci95_low"] < report["mean"] < report["ci95_high"]


def test_paired_delta_report_mixed_signs():
    treatment = {1: 1.0, 2: -1.0, 3: 0.0}
    control = {1: 0.0, 2: 0.0, 3: 0.0}
    report = paired_delta_report(treatment, control)
    assert report["n_positive"] == 1
    assert report["n_negative"] == 1
    assert report["n_zero"] == 1
    assert report["mean"] == pytest.approx(0.0)


def test_paired_delta_report_single_seed_has_nan_std_and_ci():
    report = paired_delta_report({1: 5.0}, {1: 3.0})
    assert report["n"] == 1
    assert report["mean"] == pytest.approx(2.0)
    assert report["std"] != report["std"]  # NaN
    assert report["standard_error"] != report["standard_error"]
    assert report["ci95_low"] != report["ci95_low"]


def test_paired_delta_report_ignores_seeds_missing_from_either_side():
    treatment = {1: 1.0, 2: 2.0}
    control = {1: 0.0}  # seed 2 missing
    report = paired_delta_report(treatment, control)
    assert report["n"] == 1


# ---------------------------------------------------------------------------
# G. T0-vs-oracle ranking + ablation smoke tests on a real small world
# ---------------------------------------------------------------------------

def test_t0_oracle_ranking_summaries_returns_both_oracle_objectives(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = control_world_config(55, base=_small_world_config())
    world = acquire_world(55, cfg, taxonomy, zones, **_roots(tmp_path))
    ground_truth = load_ground_truth(world.world_id, ground_truth_root=str(tmp_path / "gt"))

    bv, suit = t0_oracle_ranking_summaries(world, cfg, taxonomy, zones, ground_truth)
    assert bv.oracle_name == "behavioral_value"
    assert suit.oracle_name == "suitability"
    for summary in (bv, suit):
        assert summary.task_count >= 0
        if summary.task_count > 0:
            assert -1.0 <= summary.mean_kendall_tau <= 1.0 or summary.mean_kendall_tau != summary.mean_kendall_tau
            assert 0.0 <= summary.top1_agreement_rate <= 1.0 or summary.top1_agreement_rate != summary.top1_agreement_rate


def test_ablation_oracle_summary_base_and_capacity_use_same_task_population(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = treatment_world_config(66, base=_small_world_config())
    world = acquire_world(66, cfg, taxonomy, zones, **_roots(tmp_path))
    ground_truth = load_ground_truth(world.world_id, ground_truth_root=str(tmp_path / "gt"))
    price_state = fit_price_fallback_state(world.tasks, world.split_assignment)

    base = ablation_oracle_summary("M10_HISTORY", world, cfg, taxonomy, zones, ground_truth, price_state)
    capacity = ablation_oracle_summary("M14_CAPACITY", world, cfg, taxonomy, zones, ground_truth, price_state)
    assert base.task_count == capacity.task_count


def test_run_estimator_diagnostics_for_world_control_runs_cleanly(tmp_path):
    from experiments.run_multi import compute_world_actual_exposure as control_exposure_fn

    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = control_world_config(77, base=_small_world_config())
    results = run_estimator_diagnostics_for_world(
        77, cfg, taxonomy, zones, MODEL_CONFIGS, control_exposure_fn, **_roots(tmp_path),
    )
    assert set(results.keys()) == {"b0", "b1", "naive_booking"}
    for policy_name, diag in results.items():
        assert diag.evaluated_count >= diag.supported_count >= 0
        assert diag.ips_mae >= 0.0 or diag.ips_mae != diag.ips_mae
        assert diag.maximum_weight >= 0.0 or diag.maximum_weight != diag.maximum_weight


def test_run_estimator_diagnostics_for_world_treatment_runs_cleanly(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = treatment_world_config(88, base=_small_world_config())
    results = run_estimator_diagnostics_for_world(
        88, cfg, taxonomy, zones, MODEL_CONFIGS, compute_world_actual_exposure_capacity_aware, **_roots(tmp_path),
    )
    assert set(results.keys()) == {"b0", "b1", "naive_booking"}
    for policy_name, diag in results.items():
        assert diag.evaluated_count >= diag.supported_count >= 0
