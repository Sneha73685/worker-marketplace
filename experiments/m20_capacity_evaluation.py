"""
experiments/m20_capacity_evaluation.py

M20-C (Corrected Full Evaluation of Worker Capacity, PIT Duration Fixed):
reruns M19's exact experiment (control vs treatment, min=2/max=4/
duration=14, seeds 301-320) now that `experiments.run_single.
build_task_feature_frame`/`build_split_feature_frame` and `experiments.
reward_training_data.build_reward_training_frame` (the M20-A/B fix) can
actually be told a world's real `commitment_duration_days` instead of
always silently defaulting to `features.point_in_time.DEFAULT_
COMMITMENT_DURATION_DAYS = 2`.

CORE QUESTION: does `worker_active_commitment_count` provide useful
observable signal to the recommender when (1) the marketplace mechanism
uses a 14-day commitment duration, AND (2) the recommender's own PIT
feature computation ALSO correctly uses that same 14-day duration?

===============================================================================
WHY THIS IS A NARROW WRAPPER, NOT A COPY OF M15/M19
===============================================================================

Inspecting exactly which M15/M19 functions are affected by the M19-
discovered bug (before writing anything):

  - `t0_oracle_ranking_summaries` fits T0 via `experiments.run_multi.
    build_world_reward_model`, which builds ONLY "B1"-feature-set frames
    (`models.reward_booking.REWARD_FEATURE_NAMES` is fixed to B1's seven
    names). B1 does NOT include `worker_active_commitment_count` --
    UNAFFECTED by the duration bug. Reused from `experiments.m15_capacity_
    evaluation` completely UNCHANGED.
  - `run_estimator_diagnostics_for_world` scores b0/b1/naive_booking (none
    of which read `worker_active_commitment_count` either) and reuses the
    SAME B1-based reward model for DR -- also UNAFFECTED. Reused UNCHANGED.
  - `compute_capacity_pressure_stats`, `experiments.m18_capacity_pressure_
    recon.run_crn_sanity_check`, `experiments.run_multi.
    compute_world_actual_exposure`, `experiments.m15_capacity_evaluation.
    compute_world_actual_exposure_capacity_aware` are all simulator-side
    replay/exposure-reconstruction -- they never call `build_task_feature_
    frame` at all, so the duration bug never touched them. All reused
    UNCHANGED.
  - `ablation_oracle_summary` (via its private `_fit_and_score_ablation_arm`)
    IS affected: it calls `build_reward_training_frame`/`build_split_
    feature_frame` for the `"M14_CAPACITY"` arm without ever passing
    `commitment_duration_days` -- this is the ONE place M19's actual
    recommender input silently used duration=2. This module's own `m20_
    ablation_oracle_summary`/`_m20_fit_and_score_ablation_arm` are a
    small, self-contained, NARROWLY-SCOPED duplicate of that private M15
    pair (the established repo convention for a private helper that must
    behave differently -- never a cross-module private import), differing
    in EXACTLY one respect: `commitment_duration_days` is threaded through
    to both calls, using the M20-A/B fix's new keyword-only parameter.
  - The "actual training-frame prevalence" diagnostic (M19's own
    `compute_actual_training_frame_commitment_diagnostics`) is likewise
    affected -- its "actual" measurement called `build_reward_training_
    frame` without the new parameter (that WAS the bug, reproduced
    faithfully for M19's own report). This module's own `compute_m20_
    training_frame_commitment_diagnostics` calls the SAME now-fixed
    function WITH the world's real duration, so its "actual" value now
    genuinely IS the recommender's real input -- never a diagnostic-only
    side channel (module docstring, "IMPORTANT INTERPRETATION RULE" in
    this milestone's own brief). It also reports the OLD (duration=2)
    value side by side, labeled `legacy_duration2`, purely for direct
    before/after comparison against M19's own report -- never fed to any
    model.

Nothing in `simulator/`, `models/`, `evaluation/`, `features/feature_sets.py`,
`experiments.m15_capacity_evaluation`, `experiments.m17_capacity_clean_
evaluation`, `experiments.m18_capacity_pressure_recon`, or `experiments.
m19_capacity_evaluation` is modified by this module. World/seed/config
identity (`M19_SEEDS`, `m19_treatment_world_config`, `MODEL_CONFIGS`) is
imported directly from `experiments.m19_capacity_evaluation`, unchanged --
M20-C is the IDENTICAL experiment M19 ran, only with the feature-
computation bug now fixed.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import json
import numpy as np
import pandas as pd

from evaluation.funnel_metrics import GroundTruth, load_ground_truth
from evaluation.harness import rank_candidates
from evaluation.oracle_metrics import evaluate_oracle_ranking, oracle_results_to_frame
from experiments.m15_capacity_evaluation import (
    ABLATION_MODEL_SEED,
    CANONICAL_BASE_WORLD_CONFIG,
    CapacityPressureStats,
    ESTIMATOR_TARGET_POLICY_NAMES,
    EstimatorDiagnostics,
    OracleRankingSummary,
    compute_capacity_pressure_stats,
    compute_world_actual_exposure_capacity_aware,
    control_world_config,
    paired_delta_report,
    run_estimator_diagnostics_for_world,
    t0_oracle_ranking_summaries,
)
from experiments.m18_capacity_pressure_recon import CRNSanityResult, run_crn_sanity_check
from experiments.m19_capacity_evaluation import (
    M19_CAPACITY_MAX,
    M19_CAPACITY_MIN,
    M19_COMMITMENT_DURATION_DAYS,
    M19_SEEDS,
    MODEL_CONFIGS,
    m19_treatment_world_config,
)
from experiments.oracle_ranking_evaluation import expected_booking_value_by_pair
from experiments.reward_training_data import build_reward_training_frame
from experiments.run_multi import compute_world_actual_exposure
from experiments.run_single import acquire_world, build_split_feature_frame, tasks_for_split
from features.feature_sets import FEATURE_SETS, fit_price_fallback_state
from features.point_in_time import DEFAULT_COMMITMENT_DURATION_DAYS
from models.m10_history_lgbm_ranker import M10HistoryLGBMRanker
from simulator import candidate_filter
from simulator.worker_capacity import CapacityState, generate_worker_capacity

# ---------------------------------------------------------------------------
# M20 config/seed identity -- IDENTICAL to M19's, imported directly (never
# redefined) so any accidental drift fails loudly rather than silently.
# ---------------------------------------------------------------------------

M20_SEEDS: tuple = M19_SEEDS
M20_CAPACITY_MIN = M19_CAPACITY_MIN
M20_CAPACITY_MAX = M19_CAPACITY_MAX
M20_COMMITMENT_DURATION_DAYS = M19_COMMITMENT_DURATION_DAYS
M20_RUN_ROOT = "runs/m20_capacity_evaluation"

m20_treatment_world_config = m19_treatment_world_config  # identical config builder, reused directly


def _assert_config_matches_m20_spec() -> None:
    base = CANONICAL_BASE_WORLD_CONFIG
    assert base["n_workers"] == 60
    assert base["n_customers"] == 40
    assert base["n_tasks"] == 150
    assert base["window_days"] == 90
    assert base["detour_factor"] == 1.3
    assert base["exposure_top_n"] == 8
    assert base["baseline_policy_epsilon"] == 0.15
    assert M20_CAPACITY_MIN == 2
    assert M20_CAPACITY_MAX == 4
    assert M20_COMMITMENT_DURATION_DAYS == 14
    assert M20_SEEDS == tuple(range(301, 321))


_assert_config_matches_m20_spec()


# ---------------------------------------------------------------------------
# Corrected CAPACITY ablation arm -- small, self-contained duplicate of
# `experiments.m15_capacity_evaluation`'s private `_fit_and_score_ablation_
# arm`/`ablation_oracle_summary`/`_world_level_oracle_summary`, differing
# in EXACTLY one respect: `commitment_duration_days` is threaded through to
# `build_reward_training_frame`/`build_split_feature_frame` via the M20-A/B
# fix's new keyword-only parameter. `M10HistoryLGBMRanker`, `FEATURE_SETS`,
# `rank_candidates`, `evaluate_oracle_ranking`, `expected_booking_value_by_
# pair` are all reused UNMODIFIED.
# ---------------------------------------------------------------------------

def _m20_world_level_oracle_summary(world_seed: int, oracle_name: str, evaluation) -> OracleRankingSummary:
    frame = oracle_results_to_frame(evaluation)
    regret = frame["regret"].dropna()
    ndcg5 = frame["ndcg_at_5"].dropna()
    return OracleRankingSummary(
        world_seed=world_seed,
        oracle_name=oracle_name,
        task_count=evaluation.task_count,
        mean_kendall_tau=evaluation.mean_kendall_tau,
        top1_agreement_rate=evaluation.top1_agreement_rate,
        mean_regret=float(regret.mean()) if len(regret) else float("nan"),
        mean_ndcg_at_5=float(ndcg5.mean()) if len(ndcg5) else float("nan"),
    )


def _m20_fit_and_score_ablation_arm(
    feature_set_name: str,
    world,
    world_config: dict,
    taxonomy: dict,
    zones: dict,
    fitted_price_state: dict,
    *,
    commitment_duration_days: float,
) -> pd.DataFrame:
    train_frame = build_reward_training_frame(
        world, taxonomy, zones, world_config["detour_factor"], fitted_price_state,
        tasks_for_split(world, "train"), feature_set=feature_set_name,
        commitment_duration_days=commitment_duration_days,
    )
    ranker = M10HistoryLGBMRanker(feature_names=FEATURE_SETS[feature_set_name])
    ranker.fit(train_frame, train_frame["task_id"], ABLATION_MODEL_SEED)

    test_frame = build_split_feature_frame(
        feature_set_name, tasks_for_split(world, "test"), world, taxonomy, zones,
        world_config["detour_factor"], fitted_price_state,
        commitment_duration_days=commitment_duration_days,
    )
    scores = ranker.score(test_frame)
    score_frame = test_frame[["task_id", "worker_id"]].copy()
    score_frame["score"] = scores
    return score_frame, ranker


def m20_ablation_oracle_summary(
    feature_set_name: str,
    world,
    world_config: dict,
    taxonomy: dict,
    zones: dict,
    ground_truth: GroundTruth,
    fitted_price_state: dict,
    *,
    commitment_duration_days: float,
) -> tuple:
    """Returns `(OracleRankingSummary, fitted_ranker)` -- the ranker is
    returned too (unlike M15's own `ablation_oracle_summary`) so this
    module can inspect `feature_importances_` without a second, redundant
    fit (module docstring: "small, self-contained duplicate")."""
    score_frame, ranker = _m20_fit_and_score_ablation_arm(
        feature_set_name, world, world_config, taxonomy, zones, fitted_price_state,
        commitment_duration_days=commitment_duration_days,
    )
    ranking_result = rank_candidates(score_frame, top_n=world_config["exposure_top_n"])
    test_tasks = tasks_for_split(world, "test")
    value_by_pair = expected_booking_value_by_pair(world, ground_truth, taxonomy, test_tasks)
    evaluation = evaluate_oracle_ranking(ranking_result, value_by_pair)
    summary = _m20_world_level_oracle_summary(world_config["world_seed"], feature_set_name, evaluation)
    return summary, ranker


def m20_capacity_ablation_feature_importance(ranker: M10HistoryLGBMRanker) -> dict:
    if ranker._model is None:
        return {}
    feature_names = FEATURE_SETS["M14_CAPACITY"]
    importances = ranker._model.feature_importances_
    total = importances.sum()
    return {
        name: (float(imp) / total if total > 0 else 0.0)
        for name, imp in zip(feature_names, importances)
    }


# ---------------------------------------------------------------------------
# Corrected training-frame commitment-feature diagnostics -- `actual` now
# uses the world's real duration (the true recommender input); `legacy_
# duration2` is the SAME population recomputed with the old, buggy default,
# reported only for direct before/after comparison against M19's report.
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
class M20TrainingFrameCommitmentDiagnostics:
    world_seed: int
    n_training_rows: int
    configured_duration_days: float
    actual: dict  # corrected -- the REAL recommender input (duration=14)
    legacy_duration2: dict  # for comparison only -- M19's mistaken input


def compute_m20_training_frame_commitment_diagnostics(
    world, world_config: dict, taxonomy: dict, zones: dict, fitted_price_state: dict,
) -> M20TrainingFrameCommitmentDiagnostics:
    true_duration = world_config["worker_capacity"]["commitment_duration_days"]
    train_tasks = tasks_for_split(world, "train")

    corrected_frame = build_reward_training_frame(
        world, taxonomy, zones, world_config["detour_factor"], fitted_price_state,
        train_tasks, feature_set="M14_CAPACITY", commitment_duration_days=true_duration,
    )
    legacy_frame = build_reward_training_frame(
        world, taxonomy, zones, world_config["detour_factor"], fitted_price_state,
        train_tasks, feature_set="M14_CAPACITY",  # omitted -> DEFAULT_COMMITMENT_DURATION_DAYS (2), M19's own bug
    )
    return M20TrainingFrameCommitmentDiagnostics(
        world_seed=world_config["world_seed"],
        n_training_rows=len(corrected_frame),
        configured_duration_days=true_duration,
        actual=_distribution_stats(corrected_frame["worker_active_commitment_count"].to_numpy(dtype=float)),
        legacy_duration2=_distribution_stats(legacy_frame["worker_active_commitment_count"].to_numpy(dtype=float)),
    )


# ---------------------------------------------------------------------------
# Pressure/exposure-consequence diagnostics -- small, self-contained
# duplicate of `experiments.m18_capacity_pressure_recon`'s private
# `_classify_tasks_by_constraint`/`_exposure_consequences`, combined into
# one pass; every underlying primitive (`CapacityState`, `generate_worker_
# capacity`, `candidate_filter`, `compute_world_actual_exposure`,
# `compute_world_actual_exposure_capacity_aware`) is reused UNMODIFIED.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class M20ExposureConsequences:
    world_seed: int
    n_tasks: int
    n_never_constrained_tasks: int
    n_ever_constrained_tasks: int
    n_workers_affected: int
    total_candidate_opportunities: int
    fraction_opportunities_blocked: float
    n_tasks_with_changed_exposed_set: int
    n_tasks_with_propensity_only_change: int
    mean_propensity_change_on_affected_tasks: float
    max_propensity_change_on_affected_tasks: float


def compute_m20_exposure_consequences(
    control_world, treatment_world, treatment_cfg: dict, world_seed: int, taxonomy: dict, zones: dict,
) -> M20ExposureConsequences:
    worker_capacity_cfg = treatment_cfg["worker_capacity"]
    capacity_by_worker = generate_worker_capacity(
        world_seed, treatment_world.workers["worker_id"].tolist(), worker_capacity_cfg["min"], worker_capacity_cfg["max"],
    )
    centroids = candidate_filter.zone_centroids(zones)
    detour_factor = treatment_cfg["detour_factor"]
    duration = pd.Timedelta(days=worker_capacity_cfg["commitment_duration_days"])
    state = CapacityState({w: int(c) for w, c in capacity_by_worker.items()})

    tasks_sorted = treatment_world.tasks.sort_values(["posted_at", "task_id"], kind="mergesort")
    interactions_by_task = {tid: grp for tid, grp in treatment_world.interactions.groupby("task_id")}

    never_constrained, ever_constrained, workers_affected = set(), set(), set()
    for _, task in tasks_sorted.iterrows():
        task_id = task["task_id"]
        as_of = task["posted_at"]
        pool = candidate_filter.compute_candidate_pool(task, treatment_world.workers, taxonomy, centroids, detour_factor)
        unavailable = [w for w in pool["worker_id"] if not state.is_available(w, as_of)]
        (ever_constrained if unavailable else never_constrained).add(task_id)
        workers_affected.update(unavailable)

        rows = interactions_by_task.get(task_id)
        if rows is not None:
            for _, row in rows.iterrows():
                if row["funnel_depth"] >= 3 and pd.notna(row["booked_at"]):
                    state.open_commitment(row["worker_id"], row["booked_at"] + duration)

    total_opportunities = int(
        candidate_filter.compute_all_candidate_pools(
            treatment_world.tasks, treatment_world.workers, taxonomy, zones, detour_factor,
        ).shape[0]
    )

    control_cfg = control_world_config(world_seed)
    exposures_control = compute_world_actual_exposure(control_world, world_seed, taxonomy, zones, control_cfg)
    exposures_treatment = compute_world_actual_exposure_capacity_aware(treatment_world, world_seed, taxonomy, zones, treatment_cfg)

    n_changed_set = 0
    n_propensity_only = 0
    propensity_diffs = []
    n_constrained_opps = 0
    for task_id in ever_constrained:
        exp_c = exposures_control.get(task_id)
        exp_t = exposures_treatment.get(task_id)
        c_ranking = exp_c.exposed_ranking if exp_c is not None else ()
        t_ranking = exp_t.exposed_ranking if exp_t is not None else ()
        if set(c_ranking) != set(t_ranking):
            n_changed_set += 1
            continue
        c_props = dict(zip(exp_c.exposure_records["worker_id"], exp_c.exposure_records["propensity"])) if exp_c is not None else {}
        t_props = dict(zip(exp_t.exposure_records["worker_id"], exp_t.exposure_records["propensity"])) if exp_t is not None else {}
        diffs = [abs(c_props[w] - t_props[w]) for w in c_props if w in t_props]
        if diffs and any(d > 0 for d in diffs):
            n_propensity_only += 1
            propensity_diffs.extend(diffs)

    pressure = compute_capacity_pressure_stats(treatment_world, treatment_cfg, taxonomy, zones)
    n_constrained_opps = pressure.n_constrained_opportunities

    return M20ExposureConsequences(
        world_seed=world_seed,
        n_tasks=len(treatment_world.tasks),
        n_never_constrained_tasks=len(never_constrained),
        n_ever_constrained_tasks=len(ever_constrained),
        n_workers_affected=len(workers_affected),
        total_candidate_opportunities=total_opportunities,
        fraction_opportunities_blocked=(n_constrained_opps / total_opportunities) if total_opportunities else float("nan"),
        n_tasks_with_changed_exposed_set=n_changed_set,
        n_tasks_with_propensity_only_change=n_propensity_only,
        mean_propensity_change_on_affected_tasks=float(np.mean(propensity_diffs)) if propensity_diffs else float("nan"),
        max_propensity_change_on_affected_tasks=float(np.max(propensity_diffs)) if propensity_diffs else float("nan"),
    )


# ---------------------------------------------------------------------------
# Per-seed orchestration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class M20SeedResult:
    world_seed: int
    control_world_id: str
    treatment_world_id: str
    crn: CRNSanityResult
    capacity_pressure: CapacityPressureStats
    exposure_consequences: M20ExposureConsequences
    training_frame_commitment: M20TrainingFrameCommitmentDiagnostics
    control_behavioral_value: OracleRankingSummary
    control_suitability: OracleRankingSummary
    treatment_behavioral_value: OracleRankingSummary
    treatment_suitability: OracleRankingSummary
    ablation_base: OracleRankingSummary
    ablation_capacity: OracleRankingSummary
    ablation_capacity_feature_importance: dict
    control_estimator: Mapping[str, EstimatorDiagnostics]
    treatment_estimator: Mapping[str, EstimatorDiagnostics]


def run_m20_seed(
    world_seed: int,
    taxonomy: dict,
    zones: dict,
    model_configs: Mapping[str, dict],
    *,
    ground_truth_root: str,
    observable_root: str,
    cache_root: str,
) -> M20SeedResult:
    roots = dict(ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root)
    control_cfg = control_world_config(world_seed)
    treatment_cfg = m20_treatment_world_config(world_seed)
    true_duration = treatment_cfg["worker_capacity"]["commitment_duration_days"]

    control_world = acquire_world(world_seed, control_cfg, taxonomy, zones, **roots)
    treatment_world = acquire_world(world_seed, treatment_cfg, taxonomy, zones, **roots)
    control_gt = load_ground_truth(control_world.world_id, ground_truth_root=ground_truth_root)
    treatment_gt = load_ground_truth(treatment_world.world_id, ground_truth_root=ground_truth_root)

    control_price_state = fit_price_fallback_state(control_world.tasks, control_world.split_assignment)
    treatment_price_state = fit_price_fallback_state(treatment_world.tasks, treatment_world.split_assignment)

    crn = run_crn_sanity_check(world_seed, treatment_cfg, taxonomy, zones, **roots)
    capacity_pressure = compute_capacity_pressure_stats(treatment_world, treatment_cfg, taxonomy, zones)
    exposure_consequences = compute_m20_exposure_consequences(
        control_world, treatment_world, treatment_cfg, world_seed, taxonomy, zones,
    )
    training_frame_commitment = compute_m20_training_frame_commitment_diagnostics(
        treatment_world, treatment_cfg, taxonomy, zones, treatment_price_state,
    )

    control_bv, control_suit = t0_oracle_ranking_summaries(control_world, control_cfg, taxonomy, zones, control_gt)
    treatment_bv, treatment_suit = t0_oracle_ranking_summaries(
        treatment_world, treatment_cfg, taxonomy, zones, treatment_gt,
    )

    ablation_base, _base_ranker = m20_ablation_oracle_summary(
        "M10_HISTORY", treatment_world, treatment_cfg, taxonomy, zones, treatment_gt, treatment_price_state,
        commitment_duration_days=true_duration,
    )
    ablation_capacity, capacity_ranker = m20_ablation_oracle_summary(
        "M14_CAPACITY", treatment_world, treatment_cfg, taxonomy, zones, treatment_gt, treatment_price_state,
        commitment_duration_days=true_duration,
    )
    ablation_capacity_feature_importance = m20_capacity_ablation_feature_importance(capacity_ranker)

    control_estimator = run_estimator_diagnostics_for_world(
        world_seed, control_cfg, taxonomy, zones, model_configs, compute_world_actual_exposure, **roots,
    )
    treatment_estimator = run_estimator_diagnostics_for_world(
        world_seed, treatment_cfg, taxonomy, zones, model_configs, compute_world_actual_exposure_capacity_aware, **roots,
    )

    return M20SeedResult(
        world_seed=world_seed,
        control_world_id=control_world.world_id,
        treatment_world_id=treatment_world.world_id,
        crn=crn,
        capacity_pressure=capacity_pressure,
        exposure_consequences=exposure_consequences,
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


def run_m20(
    seeds: Sequence[int], taxonomy: dict, zones: dict, model_configs: Mapping[str, dict], *,
    ground_truth_root: str, observable_root: str, cache_root: str,
) -> list:
    return [
        run_m20_seed(
            seed, taxonomy, zones, model_configs,
            ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
        )
        for seed in seeds
    ]


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

_ORACLE_METRICS = ("mean_kendall_tau", "top1_agreement_rate", "mean_regret", "mean_ndcg_at_5")
_ESTIMATOR_METRICS = ("ips_mae", "snips_mae", "dr_mae", "support_rate", "effective_sample_size", "maximum_weight")


def _oracle_paired_deltas(results: Sequence[M20SeedResult], control_attr: str, treatment_attr: str) -> dict:
    return {
        metric: paired_delta_report(
            {r.world_seed: getattr(getattr(r, treatment_attr), metric) for r in results},
            {r.world_seed: getattr(getattr(r, control_attr), metric) for r in results},
        )
        for metric in _ORACLE_METRICS
    }


def _ablation_deltas(results: Sequence[M20SeedResult]) -> dict:
    return {
        metric: paired_delta_report(
            {r.world_seed: getattr(r.ablation_capacity, metric) for r in results},
            {r.world_seed: getattr(r.ablation_base, metric) for r in results},
        )
        for metric in _ORACLE_METRICS
    }


def _estimator_deltas(results: Sequence[M20SeedResult]) -> dict:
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


def _crn_summary(results: Sequence[M20SeedResult]) -> dict:
    return {
        "all_upstream_identical": all(r.crn.upstream_identical for r in results),
        "all_never_constrained_clean": all(
            r.crn.n_never_constrained_exposure_mismatches == 0 and r.crn.n_never_constrained_interaction_mismatches == 0
            for r in results
        ),
        "per_seed": [asdict(r.crn) for r in results],
    }


def _pressure_summary(results: Sequence[M20SeedResult]) -> dict:
    fractions = [r.capacity_pressure.fraction_tasks_affected for r in results]
    n_affected = [r.capacity_pressure.n_tasks_affected for r in results]
    n_constrained_opps = [r.capacity_pressure.n_constrained_opportunities for r in results]
    return {
        "per_seed": [
            {
                "world_seed": r.world_seed,
                "capacity_mean": r.capacity_pressure.capacity_mean,
                "n_bookings": r.capacity_pressure.n_bookings,
                "n_constrained_opportunities": r.capacity_pressure.n_constrained_opportunities,
                "n_tasks_affected": r.capacity_pressure.n_tasks_affected,
                "fraction_tasks_affected": r.capacity_pressure.fraction_tasks_affected,
                "n_workers_affected": r.exposure_consequences.n_workers_affected,
                "fraction_opportunities_blocked": r.exposure_consequences.fraction_opportunities_blocked,
                "n_tasks_with_changed_exposed_set": r.exposure_consequences.n_tasks_with_changed_exposed_set,
                "n_tasks_with_propensity_only_change": r.exposure_consequences.n_tasks_with_propensity_only_change,
            }
            for r in results
        ],
        "fraction_tasks_affected_mean": float(np.mean(fractions)),
        "fraction_tasks_affected_max": float(np.max(fractions)),
        "n_tasks_affected_mean": float(np.mean(n_affected)),
        "n_constrained_opportunities_total": int(np.sum(n_constrained_opps)),
    }


def _training_frame_commitment_summary(results: Sequence[M20SeedResult]) -> dict:
    return {
        "per_seed": [
            {
                "world_seed": r.world_seed,
                "n_training_rows": r.training_frame_commitment.n_training_rows,
                "actual": r.training_frame_commitment.actual,
                "legacy_duration2": r.training_frame_commitment.legacy_duration2,
            }
            for r in results
        ],
        "actual_fraction_nonzero_mean": float(np.mean([
            r.training_frame_commitment.actual["fraction_nonzero"] for r in results
            if not np.isnan(r.training_frame_commitment.actual["fraction_nonzero"])
        ])),
        "legacy_fraction_nonzero_mean": float(np.mean([
            r.training_frame_commitment.legacy_duration2["fraction_nonzero"] for r in results
            if not np.isnan(r.training_frame_commitment.legacy_duration2["fraction_nonzero"])
        ])),
    }


def _feature_importance_summary(results: Sequence[M20SeedResult]) -> dict:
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
        "per_seed_commitment_importance": {
            r.world_seed: r.ablation_capacity_feature_importance.get("worker_active_commitment_count", float("nan"))
            for r in results
        },
        "mean_importance_by_feature": {
            name: (float(np.mean(vals)) if vals else float("nan")) for name, vals in importances_by_feature.items()
        },
    }


def build_m20_report(results: Sequence[M20SeedResult]) -> dict:
    return {
        "control_config": control_world_config(results[0].world_seed) if results else None,
        "treatment_config": m20_treatment_world_config(results[0].world_seed) if results else None,
        "seeds": [r.world_seed for r in results],
        "n_seeds": len(results),
        "crn_diagnostic": _crn_summary(results),
        "pressure": _pressure_summary(results),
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


def write_m20_report(report: dict, run_root: str = M20_RUN_ROOT) -> Path:
    path = Path(run_root) / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(report, f, indent=2, sort_keys=True, default=_json_default)
    return path


def write_m20_per_seed_results(results: Sequence[M20SeedResult], run_root: str = M20_RUN_ROOT) -> Path:
    path = Path(run_root) / "per_seed_results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [asdict(r) for r in results]
    with path.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=_json_default)
    return path


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main(
    *,
    ground_truth_root: str = "data/ground_truth",
    observable_root: str = "data/observable",
    cache_root: str = "data/cache/worlds",
    run_root: str = M20_RUN_ROOT,
    seeds: Sequence[int] = M20_SEEDS,
) -> dict:
    from simulator.config_loader import load_and_validate_taxonomy, load_and_validate_zones

    taxonomy = load_and_validate_taxonomy("config/taxonomy.yaml")
    zones = load_and_validate_zones("config/zones.yaml")

    print(f"[M20] Running corrected evaluation on seeds {list(seeds)}...")
    results = run_m20(
        seeds, taxonomy, zones, MODEL_CONFIGS,
        ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
    )
    for r in results:
        print(
            f"[M20] seed {r.world_seed}: CRN_clean={r.crn.upstream_identical and r.crn.n_never_constrained_exposure_mismatches == 0} "
            f"tasks_affected={r.capacity_pressure.n_tasks_affected}/{r.capacity_pressure.n_tasks} "
            f"actual_nonzero={r.training_frame_commitment.actual['fraction_nonzero']:.4f} "
            f"legacy_nonzero={r.training_frame_commitment.legacy_duration2['fraction_nonzero']:.4f} "
            f"lgbm_commitment_importance={r.ablation_capacity_feature_importance.get('worker_active_commitment_count', float('nan')):.4f}"
        )

    report = build_m20_report(results)
    report_path = write_m20_report(report, run_root=run_root)
    per_seed_path = write_m20_per_seed_results(results, run_root=run_root)
    print(f"[M20] Report written to {report_path}")
    print(f"[M20] Per-seed results written to {per_seed_path}")
    return report


if __name__ == "__main__":
    main()
