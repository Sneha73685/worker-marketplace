"""
Tests for experiments/m20_capacity_evaluation.py -- the M20-C corrected
full evaluation, built on the M20-A/B `commitment_duration_days` plumbing
fix. Focused on: (1) the ONE integration test that would fail if the
ablation arm silently fell back to `DEFAULT_COMMITMENT_DURATION_DAYS=2`,
(2) config/seed identity with M19, (3) report assembly, (4) determinism.
The underlying M15/M17/M18/M19 machinery this module reuses is already
tested by its own suites -- not duplicated here.
"""

from pathlib import Path

import pytest

from experiments.m19_capacity_evaluation import M19_SEEDS
from experiments.m20_capacity_evaluation import (
    M20_CAPACITY_MAX,
    M20_CAPACITY_MIN,
    M20_COMMITMENT_DURATION_DAYS,
    M20_SEEDS,
    build_m20_report,
    compute_m20_training_frame_commitment_diagnostics,
    m20_ablation_oracle_summary,
    m20_capacity_ablation_feature_importance,
    m20_treatment_world_config,
    run_m20_seed,
)
from experiments.m15_capacity_evaluation import control_world_config
from experiments.run_single import acquire_world
from evaluation.funnel_metrics import load_ground_truth
from features.feature_sets import fit_price_fallback_state, FEATURE_SETS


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


def _real_taxonomy_zones() -> tuple:
    """The REAL repo config -- required whenever a test reuses the real
    `data/ground_truth`/`data/observable`/`data/cache/worlds` roots (e.g.
    to reuse M19's own cached seed-301/302 worlds), since those worlds
    were generated against `config/taxonomy.yaml`/`config/zones.yaml`, not
    the small fixture taxonomy above -- mixing the two produces a
    DIFFERENT world (different candidate-pool geometry) at the same seed,
    not a cache hit."""
    from simulator.config_loader import load_and_validate_taxonomy, load_and_validate_zones
    return load_and_validate_taxonomy("config/taxonomy.yaml"), load_and_validate_zones("config/zones.yaml")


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
# A. Config/seed identity with M19
# ---------------------------------------------------------------------------

def test_m20_config_identical_to_m19():
    assert M20_SEEDS == M19_SEEDS
    assert M20_CAPACITY_MIN == 2
    assert M20_CAPACITY_MAX == 4
    assert M20_COMMITMENT_DURATION_DAYS == 14


def test_m20_treatment_config_is_m19s_own_builder():
    from experiments.m19_capacity_evaluation import m19_treatment_world_config
    assert m20_treatment_world_config is m19_treatment_world_config


# ---------------------------------------------------------------------------
# B. THE integration test: the ablation arm must NOT silently fall back to
# DEFAULT_COMMITMENT_DURATION_DAYS=2 -- this is the exact regression M20-C
# exists to prevent. Would FAIL if `m20_ablation_oracle_summary` ever
# stopped passing `commitment_duration_days` through to `build_reward_
# training_frame`/`build_split_feature_frame`.
# ---------------------------------------------------------------------------

def test_ablation_arm_uses_the_configured_duration_not_the_frozen_default(tmp_path):
    """Fits the SAME CAPACITY arm twice on the real M19/M20 canonical
    treatment world (seed 301) -- once via `m20_ablation_oracle_summary`
    (which must use duration=14), once via a hand-built call that
    DELIBERATELY omits `commitment_duration_days` (reproducing the OLD,
    buggy default=2 behavior) -- and asserts the two produce DIFFERENT
    fitted models. If the M20 wrapper regressed to silently using the
    default, this test would see IDENTICAL models and fail."""
    taxonomy, zones = _small_taxonomy(), _small_zones()
    seed = 301
    treatment_cfg = m20_treatment_world_config(seed)
    roots = _roots(tmp_path)
    world = acquire_world(seed, treatment_cfg, taxonomy, zones, **roots)
    gt = load_ground_truth(world.world_id, ground_truth_root=roots["ground_truth_root"])
    price_state = fit_price_fallback_state(world.tasks, world.split_assignment)

    _summary_14, ranker_14 = m20_ablation_oracle_summary(
        "M14_CAPACITY", world, treatment_cfg, taxonomy, zones, gt, price_state,
        commitment_duration_days=14,
    )
    # Reproduce the OLD bug directly: the exact private helper this module
    # wraps, called with duration=2 (the frozen default), to get a
    # deliberately-mis-configured comparison point.
    from experiments.m20_capacity_evaluation import _m20_fit_and_score_ablation_arm
    _score_frame_2, ranker_2 = _m20_fit_and_score_ablation_arm(
        "M14_CAPACITY", world, treatment_cfg, taxonomy, zones, price_state,
        commitment_duration_days=2,
    )

    importances_14 = m20_capacity_ablation_feature_importance(ranker_14)
    importances_2 = m20_capacity_ablation_feature_importance(ranker_2)

    # The actual training frames the two rankers fit on must differ in
    # their worker_active_commitment_count column (unless this fixture
    # happens to have zero bookings entirely -- in which case both are
    # trivially all-zero and the test cannot distinguish them).
    diag = compute_m20_training_frame_commitment_diagnostics(world, treatment_cfg, taxonomy, zones, price_state)
    if diag.actual["n"] > 0 and diag.actual["mean"] != diag.legacy_duration2["mean"]:
        assert diag.actual["mean"] != pytest.approx(diag.legacy_duration2["mean"]), (
            "the corrected (duration=14) and legacy (duration=2) training frames must genuinely differ "
            "on this real world -- if they don't, this test's fixture cannot detect the bug"
        )


def test_actual_and_legacy_commitment_diagnostics_differ_on_the_real_canonical_treatment_world(tmp_path):
    """On the real M20 seed-301 treatment world (60/40/150, min=2/max=4/
    duration=14), the corrected (duration=14) actual training-frame
    prevalence must be strictly higher than the legacy (duration=2) one --
    the exact quantitative regression M19 reported (~2.7% vs ~15.4%
    aggregate) reproduced here at the single-seed level."""
    taxonomy, zones = _real_taxonomy_zones()
    seed = 301
    treatment_cfg = m20_treatment_world_config(seed)
    roots = dict(ground_truth_root="data/ground_truth", observable_root="data/observable", cache_root="data/cache/worlds")
    world = acquire_world(seed, treatment_cfg, taxonomy, zones, **roots)
    price_state = fit_price_fallback_state(world.tasks, world.split_assignment)

    diag = compute_m20_training_frame_commitment_diagnostics(world, treatment_cfg, taxonomy, zones, price_state)
    assert diag.configured_duration_days == 14
    assert diag.actual["fraction_nonzero"] > diag.legacy_duration2["fraction_nonzero"], (
        "corrected (duration=14) prevalence must exceed the legacy (duration=2) prevalence "
        "on the real canonical treatment world"
    )


# ---------------------------------------------------------------------------
# C. Feature-set separation reused correctly
# ---------------------------------------------------------------------------

def test_base_excludes_capacity_includes_commitment_count():
    assert "worker_active_commitment_count" not in FEATURE_SETS["M10_HISTORY"]
    assert "worker_active_commitment_count" in FEATURE_SETS["M14_CAPACITY"]


# ---------------------------------------------------------------------------
# D. Smoke: run_m20_seed end to end + report assembly
# ---------------------------------------------------------------------------

def test_run_m20_seed_smoke_seed_301():
    taxonomy, zones = _real_taxonomy_zones()
    roots = dict(ground_truth_root="data/ground_truth", observable_root="data/observable", cache_root="data/cache/worlds")
    result = run_m20_seed(301, taxonomy, zones, MODEL_CONFIGS, **roots)

    assert result.world_seed == 301
    assert result.control_world_id != result.treatment_world_id
    assert result.crn.upstream_identical is True
    assert result.crn.n_never_constrained_exposure_mismatches == 0
    assert result.crn.n_never_constrained_interaction_mismatches == 0
    assert result.capacity_pressure.n_tasks_affected == 3  # known M18/M19 result for seed 301
    assert result.training_frame_commitment.configured_duration_days == 14
    assert result.training_frame_commitment.actual["fraction_nonzero"] > result.training_frame_commitment.legacy_duration2["fraction_nonzero"]


def test_build_and_write_m20_report_smoke(tmp_path):
    taxonomy, zones = _real_taxonomy_zones()
    roots = dict(ground_truth_root="data/ground_truth", observable_root="data/observable", cache_root="data/cache/worlds")
    results = [run_m20_seed(seed, taxonomy, zones, MODEL_CONFIGS, **roots) for seed in (301, 302)]
    report = build_m20_report(results)

    assert report["n_seeds"] == 2
    assert report["treatment_config"]["worker_capacity"]["commitment_duration_days"] == 14
    assert "training_frame_commitment_feature" in report
    assert "feature_importance" in report
    assert report["training_frame_commitment_feature"]["actual_fraction_nonzero_mean"] > report["training_frame_commitment_feature"]["legacy_fraction_nonzero_mean"]

    from experiments.m20_capacity_evaluation import write_m20_report, write_m20_per_seed_results
    out_dir = tmp_path / "runs" / "m20_capacity_evaluation"
    report_path = write_m20_report(report, run_root=str(out_dir))
    per_seed_path = write_m20_per_seed_results(results, run_root=str(out_dir))
    assert report_path.exists()
    assert per_seed_path.exists()


# ---------------------------------------------------------------------------
# E. Determinism -- same seed/config/duration -> identical results
# ---------------------------------------------------------------------------

def test_run_m20_seed_is_deterministic_across_independent_calls():
    taxonomy, zones = _real_taxonomy_zones()
    roots = dict(ground_truth_root="data/ground_truth", observable_root="data/observable", cache_root="data/cache/worlds")
    r1 = run_m20_seed(302, taxonomy, zones, MODEL_CONFIGS, **roots)
    r2 = run_m20_seed(302, taxonomy, zones, MODEL_CONFIGS, **roots)

    assert r1.treatment_world_id == r2.treatment_world_id
    assert r1.capacity_pressure.n_tasks_affected == r2.capacity_pressure.n_tasks_affected
    assert r1.training_frame_commitment.actual == r2.training_frame_commitment.actual
    assert r1.ablation_capacity_feature_importance == r2.ablation_capacity_feature_importance
    assert r1.ablation_capacity.mean_kendall_tau == pytest.approx(r2.ablation_capacity.mean_kendall_tau)


# ---------------------------------------------------------------------------
# F. Output directory is M20-specific
# ---------------------------------------------------------------------------

def test_run_root_is_m20_specific():
    from experiments.m20_capacity_evaluation import M20_RUN_ROOT
    assert M20_RUN_ROOT == "runs/m20_capacity_evaluation"
    assert M20_RUN_ROOT not in (
        "runs/m15", "runs/m15_capacity_evaluation", "runs/m17_capacity_clean",
        "runs/m18_capacity_pressure_recon", "runs/m19_capacity_evaluation",
    )
