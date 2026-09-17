"""
Tests for experiments/m19_capacity_evaluation.py -- the full recommender
evaluation under M18's meaningful-pressure regime (min=2/max=4/
duration=14). Config identity, CRN cleanliness, the "actual vs corrected"
training-frame commitment-feature diagnostic, BASE/CAPACITY feature-set
separation, and report persistence. The underlying M15/M17/M18 machinery
this module reuses is already tested by its own test suites -- not
duplicated here.
"""

from pathlib import Path

import numpy as np
import pytest

from experiments.m19_capacity_evaluation import (
    M19_CAPACITY_MAX,
    M19_CAPACITY_MIN,
    M19_COMMITMENT_DURATION_DAYS,
    M19_SEEDS,
    build_m19_report,
    compute_actual_training_frame_commitment_diagnostics,
    compute_capacity_ablation_feature_importance,
    m19_treatment_world_config,
    run_m19_seed,
    write_m19_report,
)
from experiments.m15_capacity_evaluation import CANONICAL_SEEDS, control_world_config
from experiments.run_single import acquire_world
from features.feature_sets import FEATURE_SETS, fit_price_fallback_state
from features.point_in_time import DEFAULT_COMMITMENT_DURATION_DAYS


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


def _small_base(**overrides) -> dict:
    cfg = {
        "n_workers": 20, "n_customers": 12, "n_tasks": 70, "window_days": 90,
        "detour_factor": 1.3, "exposure_top_n": 5, "baseline_policy_epsilon": 0.15,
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
# A. Config identity
# ---------------------------------------------------------------------------

def test_m19_config_constants_match_spec():
    assert M19_CAPACITY_MIN == 2
    assert M19_CAPACITY_MAX == 4
    assert M19_COMMITMENT_DURATION_DAYS == 14
    assert M19_SEEDS == CANONICAL_SEEDS
    assert M19_SEEDS == tuple(range(301, 321))


def test_m19_treatment_config_differs_from_m17_only_in_duration():
    cfg = m19_treatment_world_config(301)
    assert cfg["worker_capacity"] == {"enabled": True, "min": 2, "max": 4, "commitment_duration_days": 14}
    control = control_world_config(301)
    treatment_minus_capacity = dict(cfg)
    del treatment_minus_capacity["worker_capacity"]
    assert treatment_minus_capacity == control


# ---------------------------------------------------------------------------
# B. "Actual vs corrected" training-frame commitment diagnostic -- the
# module's own critical finding, verified directly.
# ---------------------------------------------------------------------------

def test_actual_training_frame_uses_frozen_default_duration_not_the_worlds_real_one(tmp_path):
    """Pins the discovered gap: `build_reward_training_frame`'s own
    `worker_active_commitment_count` column always reflects DEFAULT_
    COMMITMENT_DURATION_DAYS (2), never the world's real configured
    duration -- confirmed here on a real small world with a much longer
    duration (30 days), where the corrected (duration=30) values must be
    >= the actual (duration=2) values for every row (a longer occupancy
    window can only ever count the same or more prior bookings as
    'active')."""
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = m19_treatment_world_config(11, base=_small_base())
    cfg["worker_capacity"]["commitment_duration_days"] = 30
    cfg["worker_capacity"]["min"] = 1
    cfg["worker_capacity"]["max"] = 1
    world = acquire_world(11, cfg, taxonomy, zones, **_roots(tmp_path))
    price_state = fit_price_fallback_state(world.tasks, world.split_assignment)

    diag = compute_actual_training_frame_commitment_diagnostics(world, cfg, taxonomy, zones, price_state)
    assert diag.frozen_pipeline_duration_days == DEFAULT_COMMITMENT_DURATION_DAYS
    assert diag.world_configured_duration_days == 30
    if diag.n_training_rows > 0:
        # The corrected (duration=30) distribution must show AT LEAST as
        # much nonzero prevalence as the actual (duration=2) one -- a
        # longer window can only capture the same or more prior bookings.
        assert diag.corrected["fraction_nonzero"] >= diag.actual["fraction_nonzero"]


def test_actual_and_corrected_are_identical_when_duration_is_the_frozen_default(tmp_path):
    """Sanity check on the diagnostic itself: when a world's configured
    duration happens to equal the frozen pipeline's own default (2, M15/
    M17's own regime), actual and corrected must coincide exactly."""
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = m19_treatment_world_config(12, base=_small_base())
    cfg["worker_capacity"]["commitment_duration_days"] = DEFAULT_COMMITMENT_DURATION_DAYS
    world = acquire_world(12, cfg, taxonomy, zones, **_roots(tmp_path))
    price_state = fit_price_fallback_state(world.tasks, world.split_assignment)

    diag = compute_actual_training_frame_commitment_diagnostics(world, cfg, taxonomy, zones, price_state)
    if diag.n_training_rows > 0:
        assert diag.actual["mean"] == pytest.approx(diag.corrected["mean"])
        assert diag.actual["fraction_nonzero"] == pytest.approx(diag.corrected["fraction_nonzero"])


# ---------------------------------------------------------------------------
# C. Feature-set separation -- BASE excludes, CAPACITY includes
# ---------------------------------------------------------------------------

def test_base_feature_set_excludes_commitment_count_capacity_includes_it():
    assert "worker_active_commitment_count" not in FEATURE_SETS["M10_HISTORY"]
    assert "worker_active_commitment_count" in FEATURE_SETS["M14_CAPACITY"]
    # CAPACITY = BASE + exactly one feature, in BASE's own order.
    assert FEATURE_SETS["M14_CAPACITY"][:-1] == FEATURE_SETS["M10_HISTORY"]


def test_capacity_ablation_feature_importance_shape(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = m19_treatment_world_config(13, base=_small_base())
    world = acquire_world(13, cfg, taxonomy, zones, **_roots(tmp_path))
    price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
    importances = compute_capacity_ablation_feature_importance(world, cfg, taxonomy, zones, price_state)
    if importances:  # empty only on single-class training data
        assert set(importances.keys()) == set(FEATURE_SETS["M14_CAPACITY"])
        assert "worker_active_commitment_count" in importances
        assert abs(sum(importances.values()) - 1.0) < 1e-6 or all(v == 0.0 for v in importances.values())


# ---------------------------------------------------------------------------
# D. Smoke: run_m19_seed end to end on a real small world, CRN + reporting
# ---------------------------------------------------------------------------

def test_run_m19_seed_smoke(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    # Use a small base via monkeypatch of the treatment/control builders'
    # own default is not possible without editing run_m19_seed itself
    # (it always uses the canonical base, mirroring M15/M17's own design) --
    # so this smoke test exercises the REAL canonical-sized world for one
    # seed, same as M17's own smoke-level tests do.
    result = run_m19_seed(301, taxonomy, zones, MODEL_CONFIGS, **_roots(tmp_path))

    assert result.world_seed == 301
    assert result.control_world_id != result.treatment_world_id
    assert result.crn.upstream_identical is True
    assert result.crn.n_never_constrained_exposure_mismatches == 0
    assert result.crn.n_never_constrained_interaction_mismatches == 0
    assert result.capacity_pressure.n_tasks == 150
    assert result.training_frame_commitment.world_configured_duration_days == 14
    assert set(result.control_estimator.keys()) == {"b0", "b1", "naive_booking"}
    assert set(result.treatment_estimator.keys()) == {"b0", "b1", "naive_booking"}


def test_build_and_write_m19_report_smoke(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    results = [run_m19_seed(seed, taxonomy, zones, MODEL_CONFIGS, **_roots(tmp_path)) for seed in (301, 302)]
    report = build_m19_report(results)

    assert report["n_seeds"] == 2
    assert report["treatment_config"]["worker_capacity"]["commitment_duration_days"] == 14
    assert "crn_diagnostic" in report
    assert "training_frame_commitment_feature" in report
    assert "feature_importance" in report
    assert set(report["estimator_deltas"].keys()) == {"b0", "b1", "naive_booking"}

    out_dir = tmp_path / "runs" / "m19_capacity_evaluation"
    path = write_m19_report(report, run_root=str(out_dir))
    assert path.exists()


# ---------------------------------------------------------------------------
# E. Guardrails -- output persistence under the correct, separate directory
# ---------------------------------------------------------------------------

def test_run_root_default_is_m19_specific_and_distinct_from_m15_m17_m18():
    from experiments.m19_capacity_evaluation import M19_RUN_ROOT
    assert M19_RUN_ROOT == "runs/m19_capacity_evaluation"
    assert M19_RUN_ROOT not in ("runs/m15", "runs/m15_capacity_evaluation", "runs/m17_capacity_clean", "runs/m18_capacity_pressure_recon")
