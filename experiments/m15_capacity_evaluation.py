"""
experiments/m15_capacity_evaluation.py

M15 (Evaluation of the M14 Worker Capacity & Availability Mechanism) --
NOT the same "M15" as `experiments/m15_realization_replication_experiment.
py` (a stochastic-robustness replication of the UNRELATED M14-B softmax
logging-policy variant, already frozen alongside `runs/m15/`). That is a
pre-existing naming collision in this repository -- see this repo's own
established precedent for the identical M14/M14-B collision
(`simulator/worker_capacity.py`'s module docstring). This module's own
persisted artifacts, if any, live under `runs/m15_capacity_evaluation/`,
never `runs/m15/`.

QUESTION THIS MODULE ANSWERS: does introducing worker capacity/availability
(M14) create a genuinely useful, LEARNABLE historical signal for
recommendation -- or does it only add noise? This is Question 2 (M14
already answered Question 1: capacity has a real, nonzero causal effect on
the simulated marketplace). A null or mixed result is a valid, useful
answer and must be reported as such -- this module never manufactures a
positive result.

===============================================================================
REUSE DISCIPLINE -- EVERYTHING BELOW IS ORCHESTRATION, NOTHING IS REIMPLEMENTED
===============================================================================

  - World/model orchestration: `experiments.run_single`/`experiments.
    run_multi` (acquire_world, build_split_feature_frame,
    compute_world_actual_exposure, build_world_reward_model,
    _interactions_by_task) -- UNMODIFIED. Neither file needed a single
    change: both already handle `world_config["worker_capacity"]`
    generically, because `simulator.world_builder.build_world` branches on
    it internally (M14), and neither module has any opinion on that key.
  - Oracle ranking metrics (Kendall tau, top-1, regret, NDCG):
    `evaluation.oracle_metrics.evaluate_oracle_ranking` -- UNMODIFIED,
    fully generic over any `{(task_id, worker_id): value}` oracle.
  - The two oracle objectives themselves: `experiments.
    oracle_ranking_evaluation.expected_booking_value_by_pair` (behavioral-
    value oracle) and `evaluation.funnel_metrics.GroundTruth.
    suitability_by_pair` (suitability oracle) -- both UNMODIFIED, both
    already established by M10.
  - IPS/SNIPS/DR-vs-oracle diagnostics (MAE, support, ESS, max weight):
    `experiments.m12_estimator_validation.run_m12a_world` -- UNMODIFIED,
    called once for the control config and once for the treatment config
    at each seed. This module never recomputes an estimator.
  - Paired-world statistics (mean/std/n, n_positive/n_negative/n_zero):
    `evaluation.oracle_metrics.describe_across_worlds`/`paired_differences`
    -- UNMODIFIED. No new statistical test is introduced; a plain
    standard-error/95%-CI is derived arithmetically from the SAME `std`/`n`
    those functions already return (not a new inferential procedure).
  - Feature-ablation model: `models.m10_history_lgbm_ranker.
    M10HistoryLGBMRanker` already accepts a `feature_names` override
    (added for exactly this kind of feature-set-isolation experiment,
    M10-lite precedent) -- UNMODIFIED. `M10HistoryLGBMRanker(feature_names=
    FEATURE_SETS["M14_CAPACITY"])` is used AS-IS; no new model file.
  - The capacity mechanism itself: `simulator.worker_capacity` --
    UNMODIFIED. `generate_worker_capacity`/`CapacityState` are called
    read-only, purely for REPORTING capacity pressure (mirrors M14's own
    sanity-check script, never a new generation path).

===============================================================================
METHODOLOGICAL FINDING -- READ BEFORE INTERPRETING ANY RESULT BELOW
===============================================================================

Verified empirically (not assumed): building a CONTROL world (no
`worker_capacity` key) and a TREATMENT world (`worker_capacity: enabled`)
at the IDENTICAL `world_seed` produces byte-identical `hidden_workers`,
`observable_workers`/`observable_customers`/`observable_tasks`,
`split_assignment`, and every `suitability` VALUE (S and every component
term, excluding the `world_id` tag column itself) -- true common random
numbers hold through the entire DGP up to and including S(w,q), because
none of `worker_gen.py`/`customer_gen.py`/`task_gen.py`/`hidden_state.py`/
`suitability.py` ever reads `world_config["worker_capacity"]`.

However, `interactions.parquet` (and therefore every metric computed FROM
the realized historical log -- T0's training population, IPS/SNIPS/DR)
diverges far more than the capacity mechanism's own causal effect alone
would predict. Root cause: `simulator.worker_capacity.
generate_marketplace_with_capacity` processes tasks in `(posted_at,
task_id)` order (a temporal-correctness requirement -- you cannot apply an
availability gate correctly in any other order), while the DISABLED path's
`generate_exposure`/`generate_behavior` process tasks in native `task_id`
(generation-index) order -- and BOTH share ONE sequential RNG stream per
namespace (`(7,)` exposure, `(8,)` behavior). Reordering desynchronizes
which random draw lands on which task almost globally: empirically, only a
handful of tasks are ever actually capacity-CONSTRAINED in a 150-task,
60-worker world at (min=2, max=4, duration=2), yet roughly 80% of tasks
show a DIFFERENT realized outcome between control and treatment.

CONSEQUENCE: this module's control/treatment comparison is a PAIRED-SEED
comparison, never a claim of identical realized worlds -- per the explicit
instruction not to modify M14 to manufacture CRN. Every metric grounded in
suitability/hidden state alone (the suitability oracle) reflects TRUE CRN.
Every metric grounded in the realized log (T0's fitted parameters,
IPS/SNIPS/DR, the behavioral-value oracle's own denominator population)
reflects the CAPACITY MECHANISM'S effect ENTANGLED WITH this ordering
artifact -- a genuine limitation, stated here once and not repeated at
every call site below, but never silently smoothed over in the final
report.

===============================================================================
WHY commitment_duration_days IS FIXED AT 2, NOT A NEW min/max SWEEP
===============================================================================

`experiments.run_single.build_task_feature_frame` constructs
`FeatureBuildContext` WITHOUT threading a per-world
`commitment_duration_days` value (frozen; not modified by this milestone) --
so `features.point_in_time.worker_active_commitment_count` always uses ITS
OWN default (`DEFAULT_COMMITMENT_DURATION_DAYS = 2`) when reached through
the existing `build_split_feature_frame` pipeline, regardless of what a
world's `worker_capacity.commitment_duration_days` config value actually
is. Setting the treatment config's `commitment_duration_days` to anything
other than 2 would silently misalign the FEATURE's assumed occupancy
window from the TRUE generation-time window -- a self-inflicted confound.
This module therefore fixes `commitment_duration_days=2` for every
treatment world, so feature and generation semantics agree exactly,
without threading a new parameter through frozen `run_single.py` plumbing.
"""

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from evaluation.funnel_metrics import GroundTruth, load_ground_truth
from evaluation.harness import ActualExposure, build_evaluation_input, rank_candidates
from evaluation.ips import RewardKind, model_top1_at_rank1
from evaluation.oracle_metrics import (
    ValueByPair,
    describe_across_worlds,
    evaluate_oracle_ranking,
    oracle_results_to_frame,
    paired_differences,
)
from evaluation.policy_evaluation import PolicyEvaluationResult, evaluate_policy
from experiments.oracle_ranking_evaluation import expected_booking_value_by_pair
from experiments.policy_value_oracle import rank1_target_values
from experiments.reward_training_data import build_reward_training_frame
from experiments.run_multi import build_world_reward_model, compute_world_actual_exposure
from experiments.run_single import (
    ObservableWorld,
    acquire_world,
    build_split_feature_frame,
    compute_actual_exposure,
    run_single,
    tasks_for_split,
)
from features.feature_sets import FEATURE_SETS, fit_price_fallback_state
from features.point_in_time import DEFAULT_COMMITMENT_DURATION_DAYS
from models.m10_history_lgbm_ranker import M10HistoryLGBMRanker
from simulator import candidate_filter, exposure_policy
from simulator.worker_capacity import CapacityState, generate_worker_capacity

# ---------------------------------------------------------------------------
# Section 5/2: control and treatment configuration
# ---------------------------------------------------------------------------

#: The established real-world regime (confirmed via runs/m9_validation_20seed/
#: */config.json, runs/m12_a's own docstring, and experiments/
#: m12_estimator_validation.py's/m14_softmax_logging_experiment.py's own
#: "seeds 301-320" prose) -- reused verbatim, never silently changed.
#: `sensitivity_parameters` is included only because the established real
#: configs always include it (M13's own audit found it validated but never
#: consumed by generation code -- inert, but reproduced here for config-
#: shape consistency with every prior real-world experiment, not because
#: M15 depends on it).
CANONICAL_BASE_WORLD_CONFIG: dict = {
    "n_workers": 60,
    "n_customers": 40,
    "n_tasks": 150,
    "window_days": 90,
    "detour_factor": 1.3,
    "exposure_top_n": 8,
    "baseline_policy_epsilon": 0.15,
    "sensitivity_parameters": {
        name: {"allowed_levels": ["low", "medium", "high"], "level": "medium"}
        for name in (
            "cold_start_proportion", "customer_behavior_heterogeneity", "interaction_sparsity",
            "position_bias_strength", "profile_noise", "task_description_ambiguity", "worker_density",
        )
    },
}

#: The canonical development-world seed regime this milestone's spec names
#: explicitly ("seeds 301-320") -- 20 worlds, matching every prior
#: established real-world experiment's own population size.
CANONICAL_SEEDS: tuple = tuple(range(301, 321))

#: M15's own deliberate capacity configuration -- not tuned against any
#: result below (chosen once, before any metric in this module was
#: computed). min=2/max=4 mirrors M14's own sanity-check script.
#: commitment_duration_days=2 matches `DEFAULT_COMMITMENT_DURATION_DAYS`
#: exactly (module docstring, "WHY commitment_duration_days IS FIXED AT 2").
CAPACITY_MIN = 2
CAPACITY_MAX = 4
CAPACITY_COMMITMENT_DURATION_DAYS = DEFAULT_COMMITMENT_DURATION_DAYS  # == 2


def control_world_config(world_seed: int, *, base: dict = CANONICAL_BASE_WORLD_CONFIG) -> dict:
    """CONTROL: capacity absent -- the exact pre-M14 config shape, never a
    `worker_capacity: {enabled: false}` block (a config with the key
    present but disabled would still be a valid disabled-path config, but
    absence is the more conservative, more-widely-precedented choice, and
    is what every pre-M14 real-world config already used)."""
    cfg = dict(base)
    cfg["world_seed"] = world_seed
    return cfg


def treatment_world_config(world_seed: int, *, base: dict = CANONICAL_BASE_WORLD_CONFIG) -> dict:
    """TREATMENT: identical to `control_world_config` except for one
    additive `worker_capacity` block -- every other key byte-identical,
    per the "isolate the effect of the capacity mechanism rather than
    differences in unrelated configuration" instruction."""
    cfg = dict(base)
    cfg["world_seed"] = world_seed
    cfg["worker_capacity"] = {
        "enabled": True,
        "min": CAPACITY_MIN,
        "max": CAPACITY_MAX,
        "commitment_duration_days": CAPACITY_COMMITMENT_DURATION_DAYS,
    }
    return cfg


# ---------------------------------------------------------------------------
# Capacity-specific analysis (spec's own primary section) -- read-only
# reconstruction, mirrors M14's own sanity-check script exactly, never a
# new generation path.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CapacityPressureStats:
    """One treatment world's capacity-pressure facts -- module docstring
    section "CAPACITY-SPECIFIC ANALYSIS". `n_constrained_opportunities` and
    `tasks_affected` are recomputed exactly as M14's own sanity check did:
    replaying `CapacityState` forward through `(posted_at, task_id)` order
    using the world's OWN already-realized `interactions` to advance state,
    and checking `is_available` for every W(q) candidate at that task's
    `posted_at` before that task's own outcome is applied."""

    world_seed: int
    n_workers: int
    n_tasks: int
    capacity_min: int
    capacity_max: int
    capacity_mean: float
    capacity_counts: Mapping[int, int]
    n_bookings: int
    n_constrained_opportunities: int
    n_tasks_affected: int
    fraction_tasks_affected: float


def compute_capacity_pressure_stats(
    world: ObservableWorld, world_config: dict, taxonomy: dict, zones: dict,
) -> CapacityPressureStats:
    worker_capacity_cfg = world_config["worker_capacity"]
    capacity_by_worker = generate_worker_capacity(
        world_config["world_seed"], world.workers["worker_id"].tolist(),
        worker_capacity_cfg["min"], worker_capacity_cfg["max"],
    )
    capacity_counts = {int(k): int(v) for k, v in capacity_by_worker.value_counts().sort_index().items()}

    centroids = candidate_filter.zone_centroids(zones)
    detour_factor = world_config["detour_factor"]
    duration = pd.Timedelta(days=worker_capacity_cfg["commitment_duration_days"])
    state = CapacityState({w: int(c) for w, c in capacity_by_worker.items()})

    tasks_sorted = world.tasks.sort_values(["posted_at", "task_id"], kind="mergesort")
    interactions_by_task = {tid: grp for tid, grp in world.interactions.groupby("task_id")}

    n_constrained_opportunities = 0
    tasks_affected = set()
    for _, task in tasks_sorted.iterrows():
        task_id = task["task_id"]
        as_of = task["posted_at"]
        pool = candidate_filter.compute_candidate_pool(task, world.workers, taxonomy, centroids, detour_factor)
        for worker_id in pool["worker_id"]:
            if not state.is_available(worker_id, as_of):
                n_constrained_opportunities += 1
                tasks_affected.add(task_id)
        rows = interactions_by_task.get(task_id)
        if rows is None:
            continue
        for _, row in rows.iterrows():
            if row["funnel_depth"] >= 3 and pd.notna(row["booked_at"]):
                state.open_commitment(row["worker_id"], row["booked_at"] + duration)

    n_bookings = int((world.interactions["funnel_depth"] >= 3).sum())
    n_tasks = len(world.tasks)

    return CapacityPressureStats(
        world_seed=world_config["world_seed"],
        n_workers=len(world.workers),
        n_tasks=n_tasks,
        capacity_min=int(capacity_by_worker.min()),
        capacity_max=int(capacity_by_worker.max()),
        capacity_mean=float(capacity_by_worker.mean()),
        capacity_counts=capacity_counts,
        n_bookings=n_bookings,
        n_constrained_opportunities=n_constrained_opportunities,
        n_tasks_affected=len(tasks_affected),
        fraction_tasks_affected=(len(tasks_affected) / n_tasks) if n_tasks else float("nan"),
    )


# ---------------------------------------------------------------------------
# worker_active_commitment_count diagnostics -- distribution + a plain
# CORRELATIONAL (never causal) association with this same candidate's own
# future exposure/booking on the SAME task, computed leakage-safely: the
# feature value at as_of == task.posted_at is compared only against an
# outcome that is necessarily AFTER as_of (this task's own exposure/booking
# decision), never against information already folded into the feature.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CommitmentFeatureDiagnostics:
    world_seed: int
    n_candidate_rows: int
    fraction_zero: float
    fraction_nonzero: float
    max_value: float
    mean_value: float
    mean_value_given_exposed: float
    mean_value_given_not_exposed: float
    mean_value_given_booked: float
    mean_value_given_not_booked: float


def compute_commitment_feature_diagnostics(
    world: ObservableWorld, world_config: dict, taxonomy: dict, zones: dict, fitted_price_state: dict,
) -> CommitmentFeatureDiagnostics:
    """
    Builds the M14_CAPACITY test-split candidate feature frame (via the
    UNMODIFIED `build_split_feature_frame`, so `worker_active_commitment_
    count` is computed exactly as any real model would see it -- PIT-safe
    by construction, `as_of = task.posted_at`), then reports its
    distribution and its association with THIS SAME (task_id, worker_id)
    pair's own actual exposure/booking outcome on `world.interactions` --
    a plain descriptive comparison of group means, never a causal claim
    and never information that reaches back INTO the feature's own
    computation (the feature's `as_of` cutoff is unaffected by this
    diagnostic; this only compares the feature's value against a LATER,
    already-realized outcome for reporting purposes).
    """
    test_tasks = tasks_for_split(world, "test")
    frame = build_split_feature_frame(
        "M14_CAPACITY", test_tasks, world, taxonomy, zones, world_config["detour_factor"], fitted_price_state,
    )
    n = len(frame)
    if n == 0:
        nan = float("nan")
        return CommitmentFeatureDiagnostics(
            world_seed=world_config["world_seed"], n_candidate_rows=0,
            fraction_zero=nan, fraction_nonzero=nan, max_value=nan, mean_value=nan,
            mean_value_given_exposed=nan, mean_value_given_not_exposed=nan,
            mean_value_given_booked=nan, mean_value_given_not_booked=nan,
        )

    values = frame["worker_active_commitment_count"]
    interactions_idx = world.interactions.set_index(["task_id", "worker_id"])
    pair_index = pd.MultiIndex.from_arrays([frame["task_id"], frame["worker_id"]])
    exposed = pair_index.isin(interactions_idx.index)
    funnel_depth = pd.Series(
        [interactions_idx.loc[pair, "funnel_depth"] if pair in interactions_idx.index else -1 for pair in pair_index],
        index=frame.index,
    )
    booked = funnel_depth >= 3

    def _mean_or_nan(mask) -> float:
        subset = values[mask]
        return float(subset.mean()) if len(subset) else float("nan")

    return CommitmentFeatureDiagnostics(
        world_seed=world_config["world_seed"],
        n_candidate_rows=n,
        fraction_zero=float((values == 0).mean()),
        fraction_nonzero=float((values != 0).mean()),
        max_value=float(values.max()),
        mean_value=float(values.mean()),
        mean_value_given_exposed=_mean_or_nan(pd.Series(exposed, index=frame.index)),
        mean_value_given_not_exposed=_mean_or_nan(~pd.Series(exposed, index=frame.index)),
        mean_value_given_booked=_mean_or_nan(booked),
        mean_value_given_not_booked=_mean_or_nan(~booked),
    )


# ---------------------------------------------------------------------------
# T0-vs-oracle ranking metrics (Sections A/B) -- TEST split only, per the
# spec's explicit "test split only for final ranking evaluation" instruction
# (a deliberate divergence from experiments.oracle_ranking_evaluation.
# ORACLE_SPLIT_NAME's own "train" default, which exists for a DIFFERENT
# reason specific to that milestone -- both `expected_booking_value_by_pair`
# and `evaluate_oracle_ranking` are fully generic over whichever split's
# tasks/ranking they are given).
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OracleRankingSummary:
    """One world's oracle-ranking summary for one oracle objective --
    world-level scalars only (module docstring: this module never claims a
    task is the unit of a cross-WORLD comparison; `paired_differences`
    below operates on exactly these per-world scalars)."""

    world_seed: int
    oracle_name: str
    task_count: int
    mean_kendall_tau: float
    top1_agreement_rate: float
    mean_regret: float
    mean_ndcg_at_5: float


def _world_level_oracle_summary(world_seed: int, oracle_name: str, evaluation) -> OracleRankingSummary:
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


def t0_oracle_ranking_summaries(
    world: ObservableWorld, world_config: dict, taxonomy: dict, zones: dict, ground_truth: GroundTruth,
) -> tuple:
    """
    T0's (`models.reward_booking.BookingRewardModel`, fit via the
    UNMODIFIED `experiments.run_multi.build_world_reward_model`) own
    predicted-P(booking) full ranking over the TEST split's complete
    candidate population W(q), scored against BOTH oracle objectives —
    behavioral-value (Section A) and suitability (Section B), never
    combined. Returns `(behavioral_value_summary, suitability_summary)`.
    """
    reward_model, test_feature_frame = build_world_reward_model(
        world, taxonomy, zones, world_config, world_config["world_seed"],
    )
    scores = reward_model.predict_proba(test_feature_frame)
    score_frame = test_feature_frame[["task_id", "worker_id"]].copy()
    score_frame["score"] = scores
    ranking_result = rank_candidates(score_frame, top_n=world_config["exposure_top_n"])

    test_tasks = tasks_for_split(world, "test")
    behavioral_value_by_pair: ValueByPair = expected_booking_value_by_pair(world, ground_truth, taxonomy, test_tasks)
    behavioral_eval = evaluate_oracle_ranking(ranking_result, behavioral_value_by_pair)
    suitability_eval = evaluate_oracle_ranking(ranking_result, ground_truth.suitability_by_pair)

    return (
        _world_level_oracle_summary(world_config["world_seed"], "behavioral_value", behavioral_eval),
        _world_level_oracle_summary(world_config["world_seed"], "suitability", suitability_eval),
    )


# ---------------------------------------------------------------------------
# Feature ablation / learnability (BASE = M10_HISTORY vs CAPACITY =
# M10_HISTORY + worker_active_commitment_count) -- M15 DIAGNOSTIC ONLY,
# never a replacement for M10_HISTORY, never declared production-worthy
# here. Reuses `models.m10_history_lgbm_ranker.M10HistoryLGBMRanker`
# UNMODIFIED via its own existing `feature_names` constructor override;
# same learner, target, training population, split, and model_seed for
# both arms -- the ONLY difference is the feature set.
# ---------------------------------------------------------------------------

ABLATION_MODEL_SEED = 0  # fixed, never tuned -- matches every other model_seed=0 convention in this repo's real-world experiments.


def _fit_and_score_ablation_arm(
    feature_set_name: str,
    world: ObservableWorld,
    world_config: dict,
    taxonomy: dict,
    zones: dict,
    fitted_price_state: dict,
) -> "pd.DataFrame":
    train_frame = build_reward_training_frame(
        world, taxonomy, zones, world_config["detour_factor"], fitted_price_state,
        tasks_for_split(world, "train"), feature_set=feature_set_name,
    )
    ranker = M10HistoryLGBMRanker(feature_names=FEATURE_SETS[feature_set_name])
    ranker.fit(train_frame, train_frame["task_id"], ABLATION_MODEL_SEED)

    test_frame = build_split_feature_frame(
        feature_set_name, tasks_for_split(world, "test"), world, taxonomy, zones,
        world_config["detour_factor"], fitted_price_state,
    )
    scores = ranker.score(test_frame)
    score_frame = test_frame[["task_id", "worker_id"]].copy()
    score_frame["score"] = scores
    return score_frame


def ablation_oracle_summary(
    feature_set_name: str,
    world: ObservableWorld,
    world_config: dict,
    taxonomy: dict,
    zones: dict,
    ground_truth: GroundTruth,
    fitted_price_state: dict,
) -> OracleRankingSummary:
    """One (world, arm)'s behavioral-value oracle-ranking summary for the
    M15 feature-ablation diagnostic -- BASE ("M10_HISTORY") or CAPACITY
    ("M14_CAPACITY"). Scored against the SAME behavioral-value oracle
    Section A uses (never suitability -- the ablation's own question is
    "does this feature help predict booking," not suitability alignment)."""
    score_frame = _fit_and_score_ablation_arm(feature_set_name, world, world_config, taxonomy, zones, fitted_price_state)
    ranking_result = rank_candidates(score_frame, top_n=world_config["exposure_top_n"])
    test_tasks = tasks_for_split(world, "test")
    value_by_pair = expected_booking_value_by_pair(world, ground_truth, taxonomy, test_tasks)
    evaluation = evaluate_oracle_ranking(ranking_result, value_by_pair)
    return _world_level_oracle_summary(world_config["world_seed"], feature_set_name, evaluation)


# ---------------------------------------------------------------------------
# Paired-delta reporting -- reuses evaluation.oracle_metrics.
# paired_differences/describe_across_worlds VERBATIM; the only addition is
# a plain arithmetic standard-error/95%-CI derived from the SAME std/n
# those functions already return (not a new statistical procedure).
# ---------------------------------------------------------------------------

def paired_delta_report(treatment_by_seed: Mapping[int, float], control_by_seed: Mapping[int, float]) -> dict:
    """`treatment - control`, per seed, summarized via `paired_differences`
    (mean/std/min/max/n, n_positive/n_negative/n_zero -- UNMODIFIED), plus
    `standard_error = std / sqrt(n)` and a 95% CI (`mean +/- 1.96 * se`) --
    both `float("nan")` when `n < 2`, mirroring `describe_across_worlds`'s
    own "never a misleading 0.0" convention."""
    summary = paired_differences(treatment_by_seed, control_by_seed)
    n = summary["n"]
    if n is not None and n >= 2 and not (isinstance(summary["std"], float) and np.isnan(summary["std"])):
        se = summary["std"] / np.sqrt(n)
        summary["standard_error"] = float(se)
        summary["ci95_low"] = float(summary["mean"] - 1.96 * se)
        summary["ci95_high"] = float(summary["mean"] + 1.96 * se)
    else:
        summary["standard_error"] = float("nan")
        summary["ci95_low"] = float("nan")
        summary["ci95_high"] = float("nan")
    return summary


# ---------------------------------------------------------------------------
# IPS/SNIPS/DR-vs-oracle diagnostics (Section C) -- originally BLOCKED for
# the treatment condition through the frozen `experiments.run_multi`/
# `experiments.m12_estimator_validation` pipeline; see module docstring,
# "METHODOLOGICAL FINDING" (that finding -- true CRN through suitability,
# but NOT through the realized log, under the ORIGINAL M14 sequential-
# stream implementation -- is a historical fact about the M14/M15 code as
# it stood then, and is preserved here unedited as the M15 record).
#
# M16 UPDATE (Deterministic Event/RNG Semantics for Stateful Marketplace
# Simulation, a LATER milestone): both `simulator.exposure_policy.
# generate_exposure` (the disabled path) and `simulator.worker_capacity.
# generate_marketplace_with_capacity` (this path) now derive a FRESH,
# task-keyed Generator per task (`exposure_policy.task_keyed_rng`) instead
# of threading one shared sequential stream -- `experiments.run_multi.
# compute_world_actual_exposure` (frozen estimator-chain code, unmodified
# in its own MATH) was updated by M16 to match this for the CONTROL path,
# and `compute_world_actual_exposure_capacity_aware` below was likewise
# updated to keep matching the TREATMENT path's own real generation-time
# RNG exactly -- this is a functional-correctness fix to M15's OWN
# diagnostic tooling (keeping it working against the simulator it
# inspects), never a rewrite of M15's reported CONCLUSIONS, which are
# untouched. `compute_world_actual_exposure_capacity_aware` still mirrors
# `generate_marketplace_with_capacity`'s OWN exposure-computation logic
# exactly -- same availability replay (a pure function of `world.
# interactions`'s already-realized `booked_at` history, needing no new
# randomness), same `(posted_at, task_id)` task order, same "skip apply_
# exposure_policy entirely whenever the pool or the available pool is
# empty" short-circuit (now purely a "nothing to compute" convenience,
# not an RNG-stream-preservation requirement, since each task's Generator
# is independently derived). Its correctness was re-verified directly
# against `simulator.world_builder.build_world`'s own in-memory `exposure`
# table for a real, capacity-enabled world -- see tests/test_m15_capacity_
# evaluation.py::test_capacity_aware_exposure_replay_matches_build_world_
# exactly.
# ---------------------------------------------------------------------------

def compute_world_actual_exposure_capacity_aware(
    world: ObservableWorld, world_seed: int, taxonomy: dict, zones: dict, world_config: dict,
) -> Mapping[str, ActualExposure]:
    worker_capacity_cfg = world_config["worker_capacity"]
    centroids = candidate_filter.zone_centroids(zones)
    detour_factor = world_config["detour_factor"]
    epsilon = world_config["baseline_policy_epsilon"]
    top_n = world_config["exposure_top_n"]
    duration = pd.Timedelta(days=worker_capacity_cfg["commitment_duration_days"])

    capacity_by_worker = generate_worker_capacity(
        world_seed, world.workers["worker_id"].tolist(), worker_capacity_cfg["min"], worker_capacity_cfg["max"],
    )
    state = CapacityState({w: int(c) for w, c in capacity_by_worker.items()})

    tasks_sorted = world.tasks.sort_values(["posted_at", "task_id"], kind="mergesort")
    interactions_by_task = {tid: grp for tid, grp in world.interactions.groupby("task_id")}

    empty_records = pd.DataFrame(columns=list(exposure_policy.EXPOSURE_COLUMNS))

    exposures = {}
    for _, task in tasks_sorted.iterrows():
        task_id = task["task_id"]
        as_of = task["posted_at"]

        pool = candidate_filter.compute_candidate_pool(task, world.workers, taxonomy, centroids, detour_factor)
        available_pool = pd.DataFrame()
        if len(pool) > 0:
            available_mask = pool["worker_id"].apply(lambda worker_id: state.is_available(worker_id, as_of))
            available_pool = pool.loc[available_mask]

        if len(pool) == 0 or len(available_pool) == 0:
            exposures[task_id] = ActualExposure(
                task_id=task_id, policy_id=exposure_policy.DEFAULT_POLICY_ID,
                exposed_ranking=(), exposure_records=empty_records,
            )
        else:
            rng = exposure_policy.task_keyed_rng(world_seed, exposure_policy.EXPOSURE_SPAWN_KEY, task_id)
            exposures[task_id] = compute_actual_exposure(
                task, available_pool, taxonomy, centroids, detour_factor, epsilon, top_n, rng,
            )

        rows = interactions_by_task.get(task_id)
        if rows is not None:
            for _, row in rows.iterrows():
                if row["funnel_depth"] >= 3 and pd.notna(row["booked_at"]):
                    state.open_commitment(row["worker_id"], row["booked_at"] + duration)

    return exposures


#: Deliberately excludes `heuristic_top1` (M12-A's own pseudo-policy,
#: `_heuristic_top1_ranking_result` -- a private helper this module never
#: imports, per the "small self-contained duplicate, never cross-module
#: private import" convention; duplicating it added no scientific value
#: here since it never depends on a fitted model) -- the SAME three real
#: model policies for BOTH control and treatment, computed through this
#: module's own (not `experiments.m12_estimator_validation`'s) pipeline so
#: that control and treatment use the IDENTICAL code path, differing only
#: in which `exposure_fn` they call.
ESTIMATOR_TARGET_POLICY_NAMES: tuple = ("b0", "b1", "naive_booking")


@dataclass(frozen=True)
class EstimatorDiagnostics:
    """One (world, target policy)'s IPS/SNIPS/DR-vs-oracle result --
    mirrors `experiments.m12_estimator_validation.PolicyValidationResult`'s
    own fields, computed the identical way (oracle value read from
    `experiments.policy_value_oracle.rank1_target_values`, unmodified,
    over the EXACT target actions the estimator itself evaluated)."""

    policy_name: str
    world_seed: int
    true_value_booking: float
    ips_estimate: float
    snips_estimate: float
    dr_estimate: float
    ips_mae: float
    snips_mae: float
    dr_mae: float
    evaluated_count: int
    supported_count: int
    unsupported_count: int
    support_rate: float
    maximum_weight: float
    effective_sample_size: float


def _interactions_by_task_records(interactions: pd.DataFrame, task_ids) -> dict:
    """Small, self-contained duplicate of `experiments.run_multi.
    _interactions_by_task` (private; never imported across a module
    boundary per this repo's own convention) -- identical body: group
    `interactions` by `task_id`, restricted to `task_ids`, normalizing
    `booking_outcome`'s pandas-string-dtype NaN back to Python `None`."""
    filtered = interactions[interactions["task_id"].isin(task_ids)]
    grouped = {}
    for task_id, group in filtered.groupby("task_id"):
        records = group.to_dict("records")
        for record in records:
            outcome = record.get("booking_outcome")
            if isinstance(outcome, float) and pd.isna(outcome):
                record["booking_outcome"] = None
        grouped[task_id] = records
    return grouped


def run_estimator_diagnostics_for_world(
    world_seed: int,
    world_config: dict,
    taxonomy: dict,
    zones: dict,
    model_configs: Mapping[str, dict],
    exposure_fn: Callable,
    *,
    ground_truth_root: str,
    observable_root: str,
    cache_root: str,
) -> Mapping[str, EstimatorDiagnostics]:
    """
    The IPS/SNIPS/DR-vs-oracle pipeline for ONE world, for
    `ESTIMATOR_TARGET_POLICY_NAMES`, parameterized by `exposure_fn` (either
    the frozen `experiments.run_multi.compute_world_actual_exposure` for a
    CONTROL world, or `compute_world_actual_exposure_capacity_aware` for a
    TREATMENT world) -- every other step (`build_world_reward_model`,
    `build_evaluation_input`, `evaluate_policy`, `rank1_target_values`) is
    the SAME already-existing, UNMODIFIED function called by `experiments.
    m12_estimator_validation.run_m12a_world`, reused here directly.
    """
    world = acquire_world(
        world_seed, world_config, taxonomy, zones,
        ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
    )
    ground_truth = load_ground_truth(world.world_id, ground_truth_root=ground_truth_root)

    exposures_by_task = exposure_fn(world, world_seed, taxonomy, zones, world_config)
    test_task_ids = list(tasks_for_split(world, "test")["task_id"])
    test_task_id_set = set(test_task_ids)
    test_exposures = {tid: exp for tid, exp in exposures_by_task.items() if tid in test_task_id_set}
    test_interactions_by_task = _interactions_by_task_records(world.interactions, test_task_id_set)

    reward_model, reward_model_feature_frame = build_world_reward_model(world, taxonomy, zones, world_config, world_seed)
    top_n = world_config["exposure_top_n"]

    results = {}
    for policy_name in ESTIMATOR_TARGET_POLICY_NAMES:
        run_result = run_single(
            world_seed=world_seed, world_config=world_config, taxonomy=taxonomy, zones=zones,
            model_config=model_configs[policy_name], ground_truth_root=ground_truth_root,
            observable_root=observable_root, cache_root=cache_root,
        )
        ranking = rank_candidates(run_result.scores["test"], top_n)
        evaluation_input = build_evaluation_input(ranking, test_exposures, test_interactions_by_task)
        evaluation: PolicyEvaluationResult = evaluate_policy(
            evaluation_input, target_policy=model_top1_at_rank1, reward_kind=RewardKind.BOOKING,
            reward_model=reward_model, reward_model_feature_frame=reward_model_feature_frame,
        )

        target_actions = []
        for task_estimate in evaluation.ips.task_estimates:
            if task_estimate.target_action is None:
                continue
            if task_estimate.target_action.target_rank != 1:
                raise ValueError(
                    f"run_estimator_diagnostics_for_world: task {task_estimate.task_id!r} has target_rank "
                    f"{task_estimate.target_action.target_rank!r} -- only target_rank=1 is supported here"
                )
            target_actions.append((task_estimate.task_id, task_estimate.target_action.worker_id))
        oracle_values = rank1_target_values(target_actions, world, ground_truth, taxonomy)
        per_task_true_booking = {tid: oracle_values[(tid, wid)]["booking"] for tid, wid in target_actions}
        true_value_booking = float(np.mean(list(per_task_true_booking.values()))) if per_task_true_booking else float("nan")

        evaluated_count = evaluation.ips.evaluated_count
        supported_count = evaluation.ips.supported_count
        support_rate = (supported_count / evaluated_count) if evaluated_count else float("nan")
        dr_estimate = evaluation.dr.estimate if evaluation.dr is not None else float("nan")

        results[policy_name] = EstimatorDiagnostics(
            policy_name=policy_name,
            world_seed=world_seed,
            true_value_booking=true_value_booking,
            ips_estimate=evaluation.ips.estimate,
            snips_estimate=evaluation.snips.estimate,
            dr_estimate=dr_estimate,
            ips_mae=abs(evaluation.ips.estimate - true_value_booking),
            snips_mae=abs(evaluation.snips.estimate - true_value_booking),
            dr_mae=abs(dr_estimate - true_value_booking) if evaluation.dr is not None else float("nan"),
            evaluated_count=evaluated_count,
            supported_count=supported_count,
            unsupported_count=evaluation.ips.unsupported_count,
            support_rate=support_rate,
            maximum_weight=evaluation.ips.maximum_weight,
            effective_sample_size=evaluation.ips.effective_sample_size,
        )

    return results


# ---------------------------------------------------------------------------
# Per-seed orchestration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SeedResult:
    world_seed: int
    control_world_id: str
    treatment_world_id: str
    capacity_pressure: CapacityPressureStats
    commitment_feature: CommitmentFeatureDiagnostics
    control_behavioral_value: OracleRankingSummary
    control_suitability: OracleRankingSummary
    treatment_behavioral_value: OracleRankingSummary
    treatment_suitability: OracleRankingSummary
    ablation_base: OracleRankingSummary
    ablation_capacity: OracleRankingSummary
    control_estimator: Mapping[str, EstimatorDiagnostics]
    treatment_estimator: Mapping[str, EstimatorDiagnostics]


def run_m15_seed(
    world_seed: int,
    taxonomy: dict,
    zones: dict,
    model_configs: Mapping[str, dict],
    *,
    ground_truth_root: str,
    observable_root: str,
    cache_root: str,
) -> SeedResult:
    control_cfg = control_world_config(world_seed)
    treatment_cfg = treatment_world_config(world_seed)

    control_world = acquire_world(
        world_seed, control_cfg, taxonomy, zones,
        ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
    )
    treatment_world = acquire_world(
        world_seed, treatment_cfg, taxonomy, zones,
        ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
    )
    control_gt = load_ground_truth(control_world.world_id, ground_truth_root=ground_truth_root)
    treatment_gt = load_ground_truth(treatment_world.world_id, ground_truth_root=ground_truth_root)

    control_price_state = fit_price_fallback_state(control_world.tasks, control_world.split_assignment)
    treatment_price_state = fit_price_fallback_state(treatment_world.tasks, treatment_world.split_assignment)

    capacity_pressure = compute_capacity_pressure_stats(treatment_world, treatment_cfg, taxonomy, zones)
    commitment_feature = compute_commitment_feature_diagnostics(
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

    control_estimator = run_estimator_diagnostics_for_world(
        world_seed, control_cfg, taxonomy, zones, model_configs, compute_world_actual_exposure,
        ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
    )
    treatment_estimator = run_estimator_diagnostics_for_world(
        world_seed, treatment_cfg, taxonomy, zones, model_configs, compute_world_actual_exposure_capacity_aware,
        ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
    )

    return SeedResult(
        world_seed=world_seed,
        control_world_id=control_world.world_id,
        treatment_world_id=treatment_world.world_id,
        capacity_pressure=capacity_pressure,
        commitment_feature=commitment_feature,
        control_behavioral_value=control_bv,
        control_suitability=control_suit,
        treatment_behavioral_value=treatment_bv,
        treatment_suitability=treatment_suit,
        ablation_base=ablation_base,
        ablation_capacity=ablation_capacity,
        control_estimator=control_estimator,
        treatment_estimator=treatment_estimator,
    )


def run_m15(
    seeds: Sequence[int],
    taxonomy: dict,
    zones: dict,
    model_configs: Mapping[str, dict],
    *,
    ground_truth_root: str,
    observable_root: str,
    cache_root: str,
) -> list:
    """The cartesian axis this milestone actually varies: `seeds`, control
    vs treatment computed together per seed (module docstring). Ordering is
    deterministic (`seeds`' own given order); a per-seed failure raises
    immediately, mirroring `experiments.run_multi.run_multi`'s own "no
    partial-success return" discipline."""
    return [
        run_m15_seed(
            seed, taxonomy, zones, model_configs,
            ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
        )
        for seed in seeds
    ]
