"""
Tests for experiments/m17_capacity_clean_evaluation.py -- the M17-only
additions on top of the (already M16-correct, unmodified) `experiments.
m15_capacity_evaluation` evaluator: the CRN diagnostic, commitment-count
percentile diagnostics, and report assembly. Config/seed identity with the
M15 evaluator, and the underlying M16 RNG-keying guarantees themselves, are
already covered by tests/test_m15_capacity_evaluation.py and tests/
test_m16_deterministic_rng.py -- not duplicated here.
"""

from pathlib import Path

import pytest

from experiments.m17_capacity_clean_evaluation import (
    M17_SEEDS,
    build_m17_report,
    compute_commitment_count_percentiles,
    crn_diagnostic_is_clean,
    run_crn_diagnostic,
    write_m17_report,
)
from experiments.m15_capacity_evaluation import (
    CANONICAL_SEEDS,
    ablation_oracle_summary,
    control_world_config,
    run_m15,
    t0_oracle_ranking_summaries,
    treatment_world_config,
)
from evaluation.funnel_metrics import load_ground_truth
from experiments.reward_training_data import build_reward_training_frame
from experiments.run_single import acquire_world, tasks_for_split
from features.feature_sets import FEATURE_SETS, fit_price_fallback_state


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
        "n_workers": 18, "n_customers": 10, "n_tasks": 40, "window_days": 60,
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
# A. M17 seeds/config identity with M15's own canonical seeds
# ---------------------------------------------------------------------------

def test_m17_seeds_equal_m15_canonical_seeds():
    assert M17_SEEDS == CANONICAL_SEEDS
    assert M17_SEEDS == tuple(range(301, 321))


# ---------------------------------------------------------------------------
# B. CRN diagnostic -- real small world, both branches of the gate
# ---------------------------------------------------------------------------

def test_crn_diagnostic_reports_upstream_identical_and_zero_mismatches_on_a_real_world(tmp_path):
    """Regardless of how much capacity pressure this particular small world
    happens to realize, M16's own guarantee means never-constrained tasks
    must always match exactly -- this is the actual success criterion, not
    an assumption about pressure level."""
    taxonomy, zones = _small_taxonomy(), _small_zones()
    result = run_crn_diagnostic(
        123, taxonomy, zones, base=_small_base(), **_roots(tmp_path),
    )
    assert result.upstream_identical is True
    assert result.n_never_constrained_exposure_mismatches == 0
    assert result.n_never_constrained_interaction_mismatches == 0
    assert result.n_never_constrained_tasks + result.n_ever_constrained_tasks == result.n_tasks
    assert crn_diagnostic_is_clean([result])


def test_crn_diagnostic_is_clean_across_several_seeds(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    results = [
        run_crn_diagnostic(seed, taxonomy, zones, base=_small_base(), **_roots(tmp_path))
        for seed in (301, 302, 303)
    ]
    assert crn_diagnostic_is_clean(results)


def test_crn_diagnostic_is_clean_returns_false_if_any_seed_has_upstream_mismatch():
    from experiments.m17_capacity_clean_evaluation import CRNDiagnosticResult

    clean = CRNDiagnosticResult(
        world_seed=1, control_world_id="a", treatment_world_id="b", upstream_identical=True,
        n_tasks=10, n_never_constrained_tasks=10, n_ever_constrained_tasks=0,
        n_never_constrained_exposure_mismatches=0, n_never_constrained_interaction_mismatches=0,
        mismatch_examples=(),
    )
    dirty = CRNDiagnosticResult(
        world_seed=2, control_world_id="c", treatment_world_id="d", upstream_identical=False,
        n_tasks=10, n_never_constrained_tasks=10, n_ever_constrained_tasks=0,
        n_never_constrained_exposure_mismatches=0, n_never_constrained_interaction_mismatches=0,
        mismatch_examples=(),
    )
    assert crn_diagnostic_is_clean([clean])
    assert not crn_diagnostic_is_clean([clean, dirty])


# ---------------------------------------------------------------------------
# C. Commitment-count percentile diagnostics
# ---------------------------------------------------------------------------

def test_commitment_count_percentiles_are_monotonic_and_bounded_by_max(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = treatment_world_config(11, base=_small_base())
    world = acquire_world(11, cfg, taxonomy, zones, **_roots(tmp_path))
    price_state = fit_price_fallback_state(world.tasks, world.split_assignment)

    result = compute_commitment_count_percentiles(world, cfg, taxonomy, zones, price_state)
    if result.n > 0:
        assert result.median <= result.p90 <= result.p95 <= result.p99 <= result.max_value


# ---------------------------------------------------------------------------
# D. Report assembly -- small end-to-end smoke test (2 seeds, small world)
# ---------------------------------------------------------------------------

def test_build_and_write_m17_report_smoke(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    seeds = (301, 302)

    # run_m15_seed builds control/treatment worlds at the CANONICAL
    # (60/40/150) size (no `base` override) -- a true small-world smoke test
    # of run_m15_seed itself already exists in tests/test_m15_capacity_
    # evaluation.py. Here we only smoke-test THIS module's own pure
    # aggregation/report-writing code, using the real canonical seeds but
    # kept to n=2 for test speed.
    seed_results = run_m15(
        seeds, taxonomy, zones, MODEL_CONFIGS, **_roots(tmp_path),
    )
    crn_results = [
        run_crn_diagnostic(seed, taxonomy, zones, **_roots(tmp_path))
        for seed in seeds
    ]
    percentile_results = []
    for r in seed_results:
        cfg = treatment_world_config(r.world_seed)
        world = acquire_world(r.world_seed, cfg, taxonomy, zones, **_roots(tmp_path))
        price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
        percentile_results.append(compute_commitment_count_percentiles(world, cfg, taxonomy, zones, price_state))

    report = build_m17_report(seed_results, crn_results, percentile_results)
    assert report["n_seeds"] == 2
    assert report["seeds"] == [301, 302]
    assert "t0_behavioral_value_deltas" in report
    assert "t0_suitability_deltas" in report
    assert "feature_ablation_deltas" in report
    assert "estimator_deltas" in report
    assert set(report["estimator_deltas"].keys()) == {"b0", "b1", "naive_booking"}

    out_dir = tmp_path / "runs" / "m17_capacity_clean"
    path = write_m17_report(report, run_root=str(out_dir))
    assert path.exists()


# ---------------------------------------------------------------------------
# E. Diagnosis regression tests -- the canonical 20-seed M17 run (seeds
# 301-320, min=2/max=4/duration=2 capacity over 60 workers/150 tasks/90
# days) produced EXACT-ZERO paired deltas for every oracle/estimator/
# ablation metric, at every seed. Investigation (see conversation) found
# this is NOT a bug:
#
#   1. At this pressure level, at most 1 (worker, task) opportunity is ever
#      actually capacity-constrained in any of the 20 canonical seeds
#      (seed 318 is the only one with any constraint at all: worker_000051
#      is genuinely excluded from task_000094's available pool). But that
#      worker's own T0/heuristic rank in the full 22-candidate pool is 12th
#      -- well outside the exposure_top_n=8 cutoff -- so excluding them
#      changes nothing about which candidates are shown or booked. The
#      realized `world.interactions` tables for control and treatment are
#      therefore identical in every column except the purely cosmetic
#      `interaction_id` counter (a row-numbering artifact of the two
#      different generation loops, never read downstream) -- confirmed
#      directly below. Since T0's reward model is fit on this identical
#      data, its ranking, and every oracle/estimator metric derived from
#      it, comes out bit-for-bit identical too.
#   2. The BASE-vs-CAPACITY feature ablation is separately, and always,
#      null for a different, purely mechanical reason: `models.m10_
#      history_lgbm_ranker.LGBM_PARAMS["min_child_samples"] == 20` (frozen,
#      never tuned per this milestone's own rules), while `worker_active_
#      commitment_count` is nonzero for only ~2-4% of the training
#      population at this capacity level (real variance -- confirmed
#      below, NOT an all-zero column) -- far fewer than 20 examples, so
#      LightGBM's own regularization structurally forbids ever splitting on
#      it, regardless of whether the feature carries real signal.
#      `feature_importances_` is exactly 0 for this feature in all 20
#      treatment worlds (verified in the diagnosis, not re-asserted here to
#      avoid a slow, LightGBM-internals-coupled test).
#
# Neither explanation is an M17-code bug: `run_m15_seed`/`t0_oracle_
# ranking_summaries`/`ablation_oracle_summary` are `experiments.m15_
# capacity_evaluation`'s own frozen, already-tested functions, reused
# unmodified. The tests below pin (1) directly on the real canonical seed
# 318, and (2) prove the SAME oracle-ranking machinery DOES report a large,
# nonzero, seed-varying delta once real pressure exists -- ruling out any
# aliasing/collapsing bug in this module's own aggregation code.
# ---------------------------------------------------------------------------

def test_seed_318_canonical_world_has_exactly_one_constrained_opportunity_with_no_downstream_effect(tmp_path):
    """Pins the diagnosed root cause on real data: seed 318 (the only one of
    the 20 canonical seeds with any capacity pressure at all) has exactly
    one constrained (worker, task) opportunity, control and treatment
    remain upstream-identical, and -- because the excluded worker was never
    competitive enough to be shown -- the two worlds' realized behavioral
    columns end up identical (only the cosmetic interaction_id counter
    differs)."""
    # NOTE: this seed's finding is specific to the REAL repo taxonomy/zones
    # config AND the CANONICAL (60/40/150) world size -- the small fixture
    # taxonomy/zones used elsewhere in this file produce a DIFFERENT world
    # (different candidate pools) and must not be substituted here.
    from simulator.config_loader import load_and_validate_taxonomy, load_and_validate_zones
    taxonomy = load_and_validate_taxonomy("config/taxonomy.yaml")
    zones = load_and_validate_zones("config/zones.yaml")
    result = run_crn_diagnostic(318, taxonomy, zones, **_roots(tmp_path))

    assert result.upstream_identical is True
    assert result.n_ever_constrained_tasks == 1
    assert result.n_never_constrained_tasks == result.n_tasks - 1
    assert result.n_never_constrained_exposure_mismatches == 0
    assert result.n_never_constrained_interaction_mismatches == 0

    control_cfg = control_world_config(318)
    treatment_cfg = treatment_world_config(318)
    cw = acquire_world(318, control_cfg, taxonomy, zones, **_roots(tmp_path))
    tw = acquire_world(318, treatment_cfg, taxonomy, zones, **_roots(tmp_path))
    assert cw.world_id != tw.world_id, "control/treatment must be genuinely different worlds, never aliased"

    c = cw.interactions.set_index(["task_id", "worker_id"]).sort_index()
    t = tw.interactions.set_index(["task_id", "worker_id"]).sort_index()
    assert list(c.index) == list(t.index)
    behavioral_columns = ["rank_position", "funnel_depth", "booking_outcome", "rating",
                           "viewed_at", "contacted_at", "booked_at", "completed_at", "policy_id"]
    for col in behavioral_columns:
        same = (c[col] == t[col]) | (c[col].isna() & t[col].isna())
        assert same.all(), f"column {col!r} unexpectedly differs between control and treatment at seed 318"
    # interaction_id is the ONE column allowed (expected) to differ -- a
    # cosmetic row-numbering artifact of the two different generation loops.
    assert (c["interaction_id"].to_numpy() != t["interaction_id"].to_numpy()).any()


def test_capacity_effect_changes_oracle_metrics_when_pressure_is_real(tmp_path):
    """Proves `t0_oracle_ranking_summaries` (the exact function `run_m15_
    seed` calls for both control and treatment) is NOT structurally
    incapable of detecting a treatment/control difference -- at high enough
    capacity pressure (min=1/max=1, a long commitment window, few workers),
    it reports a real, nonzero, seed-varying delta. This rules out an
    aliasing/collapsing bug as the explanation for the canonical M17 run's
    exact-zero result -- the zero there is a real consequence of near-zero
    realized pressure at that specific (untuned) configuration, not a
    defect in this evaluation code."""
    taxonomy, zones = _small_taxonomy(), _small_zones()
    base = _small_base(n_workers=10, n_customers=8, n_tasks=60, window_days=90, exposure_top_n=5)

    found_nonzero = False
    for seed in range(9001, 9010):
        control_cfg = control_world_config(seed, base=dict(base))
        treatment_cfg = treatment_world_config(seed, base=dict(base))
        treatment_cfg["worker_capacity"] = {"enabled": True, "min": 1, "max": 1, "commitment_duration_days": 20}

        cw = acquire_world(seed, control_cfg, taxonomy, zones, **_roots(tmp_path))
        tw = acquire_world(seed, treatment_cfg, taxonomy, zones, **_roots(tmp_path))
        cgt = load_ground_truth(cw.world_id, ground_truth_root=str(tmp_path / "gt"))
        tgt = load_ground_truth(tw.world_id, ground_truth_root=str(tmp_path / "gt"))

        c_bv, _ = t0_oracle_ranking_summaries(cw, control_cfg, taxonomy, zones, cgt)
        t_bv, _ = t0_oracle_ranking_summaries(tw, treatment_cfg, taxonomy, zones, tgt)
        if t_bv.mean_kendall_tau != c_bv.mean_kendall_tau:
            found_nonzero = True
            break

    assert found_nonzero, (
        "expected at least one high-pressure seed to show a nonzero behavioral-value oracle "
        "delta -- if none do, the shared t0_oracle_ranking_summaries pipeline may be broken"
    )


def test_commitment_count_has_real_nonzero_variance_in_the_canonical_training_population():
    """The ablation's null result is NOT because `worker_active_commitment_
    count` is an all-zero column at canonical pressure -- it has real,
    nonzero variance in the training population `ablation_oracle_summary`'s
    own LGBM model is fit on (~2-4%% nonzero here); LightGBM's frozen
    `min_child_samples=20` (far above that prevalence) is what prevents any
    split on it, not a lack of underlying variance."""
    from simulator.config_loader import load_and_validate_taxonomy, load_and_validate_zones
    taxonomy = load_and_validate_taxonomy("config/taxonomy.yaml")
    zones = load_and_validate_zones("config/zones.yaml")
    roots = dict(ground_truth_root="data/ground_truth", observable_root="data/observable", cache_root="data/cache/worlds")

    cfg = treatment_world_config(308)
    world = acquire_world(308, cfg, taxonomy, zones, **roots)
    price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
    train_frame = build_reward_training_frame(
        world, taxonomy, zones, cfg["detour_factor"], price_state,
        tasks_for_split(world, "train"), feature_set="M14_CAPACITY",
    )
    n_nonzero = int((train_frame["worker_active_commitment_count"] > 0).sum())
    assert n_nonzero > 0, "expected real nonzero commitment-count variance in the canonical training population"
    assert n_nonzero < 20, "this test documents the specific low-prevalence regime min_child_samples=20 forbids splitting on"
