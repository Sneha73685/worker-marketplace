"""
experiments/m19_capacity_evaluation.py

M19 (Full Worker-Capacity Recommender Evaluation Under the M18 Meaningful-
Pressure Regime): does worker capacity create useful observable signal for
the recommender when capacity is causally active under a meaningful, but
not stress-test-like, pressure regime?

CANONICAL M19 REGIME: identical to M17's canonical world (60 workers, 40
customers, 150 tasks, 90-day window, detour_factor=1.3, exposure_top_n=8,
baseline_policy_epsilon=0.15, the same inert sensitivity_parameters), except
`commitment_duration_days=14` instead of M17's `2` -- the primary regime
M18's reconnaissance identified as producing meaningful, CRN-clean pressure
(2-10% of tasks affected at seeds 301-303) with the smallest possible
causal footprint (duration alone, capacity min/max left at the current
canonical 2/4). Capacity min/max are UNCHANGED from M15/M17.

===============================================================================
REUSE DISCIPLINE -- EVERYTHING BELOW IS ORCHESTRATION
===============================================================================

  - World/config construction: `experiments.m15_capacity_evaluation.
    control_world_config` (unmodified -- capacity absent) and `experiments.
    m18_capacity_pressure_recon.pressure_treatment_world_config` (unmodified
    -- the parameterized sibling of M15's own fixed-value `treatment_world_
    config`, already built for exactly this purpose).
  - CRN verification: `experiments.m18_capacity_pressure_recon.
    run_crn_sanity_check` -- unmodified; M17's own `run_crn_diagnostic` is
    hardwired to M15/M17's fixed duration=2 and cannot be reused for
    duration=14 without either modifying it (forbidden -- frozen, already-
    reviewed M17 code) or generalizing it (already done, in M18).
  - Capacity pressure / oracle / ablation / estimator diagnostics:
    `experiments.m15_capacity_evaluation.compute_capacity_pressure_stats`,
    `t0_oracle_ranking_summaries`, `ablation_oracle_summary`, `run_
    estimator_diagnostics_for_world`, `compute_world_actual_exposure_
    capacity_aware`, `paired_delta_report` -- ALL unmodified, called
    exactly as M15/M17 call them, only against M19's own (duration=14)
    control/treatment configs instead of M15/M17's fixed ones. None of
    these functions has any opinion on WHAT commitment_duration_days is;
    they are already fully generic over `world_config["worker_capacity"]`.
  - Feature ablation model: `models.m10_history_lgbm_ranker.
    M10HistoryLGBMRanker` with `feature_names=features.feature_sets.
    FEATURE_SETS["M14_CAPACITY"]` -- unmodified, exactly M15's own
    `ablation_oracle_summary`/`_fit_and_score_ablation_arm` usage. This
    module additionally inspects the fitted model's OWN `feature_
    importances_` (a small, self-contained duplicate of `_fit_and_score_
    ablation_arm`'s own build-train-frame-then-fit steps -- that function is
    private (`_`-prefixed) in `experiments.m15_capacity_evaluation` and,
    per this codebase's own established convention, never imported across
    a module boundary; only the already-tested `M10HistoryLGBMRanker`/
    `build_reward_training_frame` calls it itself makes are reused here).

===============================================================================
CRITICAL FINDING (discovered during inspection, before writing any code
below) -- THE "ACTUAL TRAINING FRAME" DURATION MISALIGNMENT
===============================================================================

`experiments.run_single.build_task_feature_frame` constructs `features.
feature_sets.FeatureBuildContext` WITHOUT passing `commitment_duration_
days` (verified directly by reading that function's body) -- so EVERY
caller reached through `build_split_feature_frame`/`build_reward_training_
frame` (both frozen, both reused unmodified here) computes `worker_active_
commitment_count` using `FeatureBuildContext`'s own default,
`features.point_in_time.DEFAULT_COMMITMENT_DURATION_DAYS = 2`, REGARDLESS
of what a given world's `worker_capacity.commitment_duration_days` actually
is. `experiments.m15_capacity_evaluation`'s own module docstring already
names this exact gap ("WHY commitment_duration_days IS FIXED AT 2, NOT A
NEW min/max SWEEP") and worked around it by fixing M15/M17's own duration
at 2, so the frozen default happened to be correct for those milestones.

M19 deliberately uses duration=14, so this gap is now a REAL, ACTIVE
confound: the CAPACITY ablation arm's `worker_active_commitment_count`
column, as computed by the ACTUAL frozen recommender pipeline
(`build_reward_training_frame`), reflects a 2-DAY occupancy window even
though the treatment world was generated with a 14-day one. Per this
milestone's own explicit instruction ("measure worker_active_commitment_
count in the ACTUAL training feature frame used by the recommender," and
"do not modify frozen feature sets"/"do not modify M10/M11/M12/M14/M17
frozen logic"), this module does NOT patch `build_task_feature_frame`/
`FeatureBuildContext`'s call sites -- it reports the frozen pipeline's
REAL (duration=2-based) prevalence exactly as-is (`commitment_feature_
actual_training_frame` below), and, purely as a DIAGNOSTIC, ALSO reports
what the SAME (task_id, worker_id) training population's `worker_active_
commitment_count` would be under the world's TRUE duration=14 (`features.
point_in_time.worker_active_commitment_count`, called directly, exactly
mirroring `experiments.m18_capacity_pressure_recon`'s own established
"call the PIT primitive directly with the real duration" pattern) --
labeled `commitment_feature_corrected_duration14` and never fed into any
model fit. Both numbers are reported side by side in the final report
precisely so this gap is visible, not silently smoothed over.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import json
import numpy as np
import pandas as pd

from evaluation.funnel_metrics import load_ground_truth
from experiments.m15_capacity_evaluation import (
    ABLATION_MODEL_SEED,
    CANONICAL_BASE_WORLD_CONFIG,
    CANONICAL_SEEDS,
    CapacityPressureStats,
    CommitmentFeatureDiagnostics,
    ESTIMATOR_TARGET_POLICY_NAMES,
    EstimatorDiagnostics,
    OracleRankingSummary,
    ablation_oracle_summary,
    compute_capacity_pressure_stats,
    compute_commitment_feature_diagnostics,
    compute_world_actual_exposure_capacity_aware,
    control_world_config,
    paired_delta_report,
    run_estimator_diagnostics_for_world,
    t0_oracle_ranking_summaries,
)
from experiments.m18_capacity_pressure_recon import (
    CRNSanityResult,
    pressure_treatment_world_config,
    run_crn_sanity_check,
)
from experiments.reward_training_data import build_reward_training_frame
from experiments.run_multi import compute_world_actual_exposure
from experiments.run_single import acquire_world, tasks_for_split
from features.feature_sets import FEATURE_SETS, fit_price_fallback_state
from features.point_in_time import DEFAULT_COMMITMENT_DURATION_DAYS, worker_active_commitment_count
from models.m10_history_lgbm_ranker import M10HistoryLGBMRanker

# ---------------------------------------------------------------------------
# M19 config/seed identity
# ---------------------------------------------------------------------------

M19_SEEDS: tuple = CANONICAL_SEEDS  # 301..320, identical to M15/M17
M19_CAPACITY_MIN = 2
M19_CAPACITY_MAX = 4
M19_COMMITMENT_DURATION_DAYS = 14  # M18's own primary recommendation
M19_RUN_ROOT = "runs/m19_capacity_evaluation"

MODEL_CONFIGS: dict = {
    "b0": {"model_type": "b0", "model_seed": 0},
    "b1": {"model_type": "b1", "model_seed": 0, "weights": {
        "distance_ratio": 1.0, "category_match": 2.0, "lexical_overlap": 1.0,
        "years_experience": 0.25, "price_fit": 1.0, "verification_flag": 0.25,
        "smoothed_reputation": 0.5,
    }},
    "naive_booking": {"model_type": "naive_booking", "model_seed": 0},
}


def m19_treatment_world_config(world_seed: int, *, base: dict = CANONICAL_BASE_WORLD_CONFIG) -> dict:
    """M19's own fixed treatment config -- `experiments.m18_capacity_
    pressure_recon.pressure_treatment_world_config`, pinned to this
    milestone's own (min=2, max=4, duration=14) regime."""
    return pressure_treatment_world_config(
        world_seed, capacity_min=M19_CAPACITY_MIN, capacity_max=M19_CAPACITY_MAX,
        commitment_duration_days=M19_COMMITMENT_DURATION_DAYS, base=base,
    )


def _assert_config_matches_m19_spec() -> None:
    base = CANONICAL_BASE_WORLD_CONFIG
    assert base["n_workers"] == 60
    assert base["n_customers"] == 40
    assert base["n_tasks"] == 150
    assert base["window_days"] == 90
    assert base["detour_factor"] == 1.3
    assert base["exposure_top_n"] == 8
    assert base["baseline_policy_epsilon"] == 0.15
    assert M19_CAPACITY_MIN == 2
    assert M19_CAPACITY_MAX == 4
    assert M19_COMMITMENT_DURATION_DAYS == 14
    assert M19_SEEDS == tuple(range(301, 321))
    assert len(M19_SEEDS) == 20


_assert_config_matches_m19_spec()


# ---------------------------------------------------------------------------
# "Actual training frame" commitment-feature diagnostics -- see module
# docstring's "CRITICAL FINDING". Reuses `build_reward_training_frame`
# UNMODIFIED to get the REAL frame the CAPACITY ablation arm fits on, then
# additionally (diagnostic only, never fed to any model) recomputes the
# SAME population's feature under the world's true duration via `features.
# point_in_time.worker_active_commitment_count` directly.
# ---------------------------------------------------------------------------

def _distribution_stats(values: np.ndarray) -> dict:
    n = len(values)
    if n == 0:
        nan = float("nan")
        return dict(n=0, fraction_zero=nan, fraction_nonzero=nan, mean=nan, median=nan, p90=nan, p95=nan, p99=nan, max=nan)
    return dict(
        n=n,
        fraction_zero=float((values == 0).mean()),
        fraction_nonzero=float((values != 0).mean()),
        mean=float(values.mean()),
        median=float(np.percentile(values, 50)),
        p90=float(np.percentile(values, 90)),
        p95=float(np.percentile(values, 95)),
        p99=float(np.percentile(values, 99)),
        max=float(values.max()),
    )


@dataclass(frozen=True)
class TrainingFrameCommitmentDiagnostics:
    world_seed: int
    n_training_rows: int
    frozen_pipeline_duration_days: float  # always DEFAULT_COMMITMENT_DURATION_DAYS (2) -- the ACTUAL bug/gap
    world_configured_duration_days: float  # the world's TRUE duration (14 for M19)
    actual: dict  # distribution stats of the REAL column the ablation model fits on (duration=2-baked)
    corrected: dict  # SAME (task_id, worker_id) rows, recomputed with the world's TRUE duration -- diagnostic only


def compute_actual_training_frame_commitment_diagnostics(
    world, world_config: dict, taxonomy: dict, zones: dict, fitted_price_state: dict,
) -> TrainingFrameCommitmentDiagnostics:
    train_tasks = tasks_for_split(world, "train")
    train_frame = build_reward_training_frame(
        world, taxonomy, zones, world_config["detour_factor"], fitted_price_state,
        train_tasks, feature_set="M14_CAPACITY",
    )
    actual_values = train_frame["worker_active_commitment_count"].to_numpy(dtype=float)

    true_duration = world_config["worker_capacity"]["commitment_duration_days"]
    tasks_idx = world.tasks.set_index("task_id")
    corrected_values = []
    for task_id, group in train_frame.groupby("task_id"):
        as_of = tasks_idx.loc[task_id, "posted_at"]
        counts = worker_active_commitment_count(world.interactions, group["worker_id"].tolist(), as_of, true_duration)
        corrected_values.extend(counts.tolist())

    return TrainingFrameCommitmentDiagnostics(
        world_seed=world_config["world_seed"],
        n_training_rows=len(train_frame),
        frozen_pipeline_duration_days=DEFAULT_COMMITMENT_DURATION_DAYS,
        world_configured_duration_days=true_duration,
        actual=_distribution_stats(actual_values),
        corrected=_distribution_stats(np.asarray(corrected_values, dtype=float)),
    )


# ---------------------------------------------------------------------------
# LightGBM feature-importance extraction for the CAPACITY ablation arm --
# small, self-contained duplicate of `experiments.m15_capacity_evaluation.
# _fit_and_score_ablation_arm`'s own build-train-frame-then-fit steps
# (that function is private and, per this codebase's convention, never
# imported across a module boundary). `M10HistoryLGBMRanker`/`build_
# reward_training_frame` themselves are reused UNMODIFIED.
# ---------------------------------------------------------------------------

def compute_capacity_ablation_feature_importance(
    world, world_config: dict, taxonomy: dict, zones: dict, fitted_price_state: dict,
) -> dict:
    """Fits the SAME CAPACITY-arm model `ablation_oracle_summary("M14_CAPACITY", ...)`
    itself fits (identical feature set, identical model_seed), and returns
    `{feature_name: normalized_importance}` from the fitted `LGBMClassifier.
    feature_importances_` -- `{}` if training data was single-class (the
    constant-prediction fallback, no LGBM model exists to inspect)."""
    feature_names = FEATURE_SETS["M14_CAPACITY"]
    train_frame = build_reward_training_frame(
        world, taxonomy, zones, world_config["detour_factor"], fitted_price_state,
        tasks_for_split(world, "train"), feature_set="M14_CAPACITY",
    )
    ranker = M10HistoryLGBMRanker(feature_names=feature_names)
    ranker.fit(train_frame, train_frame["task_id"], ABLATION_MODEL_SEED)
    if ranker._model is None:
        return {}
    importances = ranker._model.feature_importances_
    total = importances.sum()
    return {
        name: (float(imp) / total if total > 0 else 0.0)
        for name, imp in zip(feature_names, importances)
    }


# ---------------------------------------------------------------------------
# Per-seed orchestration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class M19SeedResult:
    world_seed: int
    control_world_id: str
    treatment_world_id: str
    crn: CRNSanityResult
    capacity_pressure: CapacityPressureStats
    commitment_feature_legacy: CommitmentFeatureDiagnostics  # M15's own diagnostic (also duration=2-baked, kept for continuity)
    training_frame_commitment: TrainingFrameCommitmentDiagnostics
    control_behavioral_value: OracleRankingSummary
    control_suitability: OracleRankingSummary
    treatment_behavioral_value: OracleRankingSummary
    treatment_suitability: OracleRankingSummary
    ablation_base: OracleRankingSummary
    ablation_capacity: OracleRankingSummary
    ablation_capacity_feature_importance: dict
    control_estimator: Mapping[str, EstimatorDiagnostics]
    treatment_estimator: Mapping[str, EstimatorDiagnostics]


def run_m19_seed(
    world_seed: int,
    taxonomy: dict,
    zones: dict,
    model_configs: Mapping[str, dict],
    *,
    ground_truth_root: str,
    observable_root: str,
    cache_root: str,
) -> M19SeedResult:
    roots = dict(ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root)
    control_cfg = control_world_config(world_seed)
    treatment_cfg = m19_treatment_world_config(world_seed)

    control_world = acquire_world(world_seed, control_cfg, taxonomy, zones, **roots)
    treatment_world = acquire_world(world_seed, treatment_cfg, taxonomy, zones, **roots)
    control_gt = load_ground_truth(control_world.world_id, ground_truth_root=ground_truth_root)
    treatment_gt = load_ground_truth(treatment_world.world_id, ground_truth_root=ground_truth_root)

    control_price_state = fit_price_fallback_state(control_world.tasks, control_world.split_assignment)
    treatment_price_state = fit_price_fallback_state(treatment_world.tasks, treatment_world.split_assignment)

    crn = run_crn_sanity_check(world_seed, treatment_cfg, taxonomy, zones, **roots)

    capacity_pressure = compute_capacity_pressure_stats(treatment_world, treatment_cfg, taxonomy, zones)
    commitment_feature_legacy = compute_commitment_feature_diagnostics(
        treatment_world, treatment_cfg, taxonomy, zones, treatment_price_state,
    )
    training_frame_commitment = compute_actual_training_frame_commitment_diagnostics(
        treatment_world, treatment_cfg, taxonomy, zones, treatment_price_state,
    )

    control_bv, control_suit = t0_oracle_ranking_summaries(control_world, control_cfg, taxonomy, zones, control_gt)
    treatment_bv, treatment_suit = t0_oracle_ranking_summaries(
        treatment_world, treatment_cfg, taxonomy, zones, treatment_gt,
    )

    ablation_base = ablation_oracle_summary(
        "M10_HISTORY", treatment_world, treatment_cfg, taxonomy, zones, treatment_gt, treatment_price_state,
    )
    ablation_capacity = ablation_oracle_summary(
        "M14_CAPACITY", treatment_world, treatment_cfg, taxonomy, zones, treatment_gt, treatment_price_state,
    )
    ablation_capacity_feature_importance = compute_capacity_ablation_feature_importance(
        treatment_world, treatment_cfg, taxonomy, zones, treatment_price_state,
    )

    control_estimator = run_estimator_diagnostics_for_world(
        world_seed, control_cfg, taxonomy, zones, model_configs, compute_world_actual_exposure, **roots,
    )
    treatment_estimator = run_estimator_diagnostics_for_world(
        world_seed, treatment_cfg, taxonomy, zones, model_configs, compute_world_actual_exposure_capacity_aware, **roots,
    )

    return M19SeedResult(
        world_seed=world_seed,
        control_world_id=control_world.world_id,
        treatment_world_id=treatment_world.world_id,
        crn=crn,
        capacity_pressure=capacity_pressure,
        commitment_feature_legacy=commitment_feature_legacy,
        training_frame_commitment=training_frame_commitment,
        control_behavioral_value=control_bv,
        control_suitability=control_suit,
        treatment_behavioral_value=treatment_bv,
        treatment_suitability=treatment_suit,
        ablation_base=ablation_base,
        ablation_capacity=ablation_capacity,
        ablation_capacity_feature_importance=ablation_capacity_feature_importance,
        control_estimator=control_estimator,
        treatment_estimator=treatment_estimator,
    )


def run_m19(
    seeds: Sequence[int], taxonomy: dict, zones: dict, model_configs: Mapping[str, dict], *,
    ground_truth_root: str, observable_root: str, cache_root: str,
) -> list:
    return [
        run_m19_seed(
            seed, taxonomy, zones, model_configs,
            ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
        )
        for seed in seeds
    ]


# ---------------------------------------------------------------------------
# Report assembly -- pure aggregation, no new statistical procedure
# (`paired_delta_report` reused verbatim throughout).
# ---------------------------------------------------------------------------

_ORACLE_METRICS = ("mean_kendall_tau", "top1_agreement_rate", "mean_regret", "mean_ndcg_at_5")
_ESTIMATOR_METRICS = ("ips_mae", "snips_mae", "dr_mae", "support_rate", "effective_sample_size", "maximum_weight")


def _oracle_paired_deltas(results: Sequence[M19SeedResult], control_attr: str, treatment_attr: str) -> dict:
    return {
        metric: paired_delta_report(
            {r.world_seed: getattr(getattr(r, treatment_attr), metric) for r in results},
            {r.world_seed: getattr(getattr(r, control_attr), metric) for r in results},
        )
        for metric in _ORACLE_METRICS
    }


def _ablation_deltas(results: Sequence[M19SeedResult]) -> dict:
    return {
        metric: paired_delta_report(
            {r.world_seed: getattr(r.ablation_capacity, metric) for r in results},
            {r.world_seed: getattr(r.ablation_base, metric) for r in results},
        )
        for metric in _ORACLE_METRICS
    }


def _estimator_deltas(results: Sequence[M19SeedResult]) -> dict:
    return {
        policy_name: {
            metric: paired_delta_report(
                {r.world_seed: getattr(r.treatment_estimator[policy_name], metric) for r in results},
                {r.world_seed: getattr(r.control_estimator[policy_name], metric) for r in results},
            )
            for metric in _ESTIMATOR_METRICS
        }
        for policy_name in ESTIMATOR_TARGET_POLICY_NAMES
    }


def _crn_summary(results: Sequence[M19SeedResult]) -> dict:
    return {
        "all_upstream_identical": all(r.crn.upstream_identical for r in results),
        "all_never_constrained_clean": all(
            r.crn.n_never_constrained_exposure_mismatches == 0 and r.crn.n_never_constrained_interaction_mismatches == 0
            for r in results
        ),
        "per_seed": [asdict(r.crn) for r in results],
    }


def _capacity_pressure_summary(results: Sequence[M19SeedResult]) -> dict:
    fractions = [r.capacity_pressure.fraction_tasks_affected for r in results]
    n_affected = [r.capacity_pressure.n_tasks_affected for r in results]
    n_constrained_opps = [r.capacity_pressure.n_constrained_opportunities for r in results]
    return {
        "per_seed": [
            {
                "world_seed": r.world_seed,
                "capacity_min": r.capacity_pressure.capacity_min,
                "capacity_max": r.capacity_pressure.capacity_max,
                "capacity_mean": r.capacity_pressure.capacity_mean,
                "n_bookings": r.capacity_pressure.n_bookings,
                "n_constrained_opportunities": r.capacity_pressure.n_constrained_opportunities,
                "n_tasks_affected": r.capacity_pressure.n_tasks_affected,
                "fraction_tasks_affected": r.capacity_pressure.fraction_tasks_affected,
            }
            for r in results
        ],
        "fraction_tasks_affected_mean": float(np.mean(fractions)),
        "fraction_tasks_affected_max": float(np.max(fractions)),
        "n_tasks_affected_mean": float(np.mean(n_affected)),
        "n_constrained_opportunities_mean": float(np.mean(n_constrained_opps)),
        "n_constrained_opportunities_total": int(np.sum(n_constrained_opps)),
    }


def _training_frame_commitment_summary(results: Sequence[M19SeedResult]) -> dict:
    return {
        "per_seed": [
            {
                "world_seed": r.world_seed,
                "n_training_rows": r.training_frame_commitment.n_training_rows,
                "actual": r.training_frame_commitment.actual,
                "corrected_duration14": r.training_frame_commitment.corrected,
            }
            for r in results
        ],
        "actual_fraction_nonzero_mean": float(np.mean([
            r.training_frame_commitment.actual["fraction_nonzero"] for r in results
            if not np.isnan(r.training_frame_commitment.actual["fraction_nonzero"])
        ])),
        "corrected_fraction_nonzero_mean": float(np.mean([
            r.training_frame_commitment.corrected["fraction_nonzero"] for r in results
            if not np.isnan(r.training_frame_commitment.corrected["fraction_nonzero"])
        ])),
    }


def _feature_importance_summary(results: Sequence[M19SeedResult]) -> dict:
    importances_by_feature = {name: [] for name in FEATURE_SETS["M14_CAPACITY"]}
    n_models_fit = 0
    n_used_commitment_feature = 0
    for r in results:
        if not r.ablation_capacity_feature_importance:
            continue
        n_models_fit += 1
        for name, value in r.ablation_capacity_feature_importance.items():
            importances_by_feature[name].append(value)
        if r.ablation_capacity_feature_importance.get("worker_active_commitment_count", 0.0) > 0:
            n_used_commitment_feature += 1
    return {
        "n_models_fit": n_models_fit,
        "n_models_that_split_on_commitment_count": n_used_commitment_feature,
        "mean_importance_by_feature": {
            name: (float(np.mean(vals)) if vals else float("nan")) for name, vals in importances_by_feature.items()
        },
    }


def build_m19_report(results: Sequence[M19SeedResult]) -> dict:
    return {
        "control_config": control_world_config(results[0].world_seed) if results else None,
        "treatment_config": m19_treatment_world_config(results[0].world_seed) if results else None,
        "seeds": [r.world_seed for r in results],
        "n_seeds": len(results),
        "crn_diagnostic": _crn_summary(results),
        "capacity_pressure": _capacity_pressure_summary(results),
        "training_frame_commitment_feature": _training_frame_commitment_summary(results),
        "t0_behavioral_value_deltas": _oracle_paired_deltas(results, "control_behavioral_value", "treatment_behavioral_value"),
        "t0_suitability_deltas": _oracle_paired_deltas(results, "control_suitability", "treatment_suitability"),
        "feature_ablation_deltas": _ablation_deltas(results),
        "feature_importance": _feature_importance_summary(results),
        "estimator_deltas": _estimator_deltas(results),
        "world_ids": [
            {"world_seed": r.world_seed, "control_world_id": r.control_world_id, "treatment_world_id": r.treatment_world_id}
            for r in results
        ],
    }


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"not JSON serializable: {value!r}")


def write_m19_report(report: dict, run_root: str = M19_RUN_ROOT) -> Path:
    path = Path(run_root) / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(report, f, indent=2, sort_keys=True, default=_json_default)
    return path


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main(
    *,
    ground_truth_root: str = "data/ground_truth",
    observable_root: str = "data/observable",
    cache_root: str = "data/cache/worlds",
    run_root: str = M19_RUN_ROOT,
    seeds: Sequence[int] = M19_SEEDS,
) -> dict:
    from simulator.config_loader import load_and_validate_taxonomy, load_and_validate_zones

    taxonomy = load_and_validate_taxonomy("config/taxonomy.yaml")
    zones = load_and_validate_zones("config/zones.yaml")

    print(f"[M19] Running evaluation on seeds {list(seeds)}...")
    results = run_m19(
        seeds, taxonomy, zones, MODEL_CONFIGS,
        ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
    )
    for r in results:
        print(
            f"[M19] seed {r.world_seed}: CRN_clean={r.crn.upstream_identical and r.crn.n_never_constrained_exposure_mismatches == 0} "
            f"tasks_affected={r.capacity_pressure.n_tasks_affected}/{r.capacity_pressure.n_tasks} "
            f"commit_feat_actual_nonzero={r.training_frame_commitment.actual['fraction_nonzero']:.4f} "
            f"commit_feat_corrected_nonzero={r.training_frame_commitment.corrected['fraction_nonzero']:.4f} "
            f"lgbm_commitment_importance={r.ablation_capacity_feature_importance.get('worker_active_commitment_count', float('nan')):.4f}"
        )

    report = build_m19_report(results)
    path = write_m19_report(report, run_root=run_root)
    print(f"[M19] Report written to {path}")
    return report


if __name__ == "__main__":
    main()
