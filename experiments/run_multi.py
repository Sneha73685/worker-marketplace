"""
experiments/run_multi.py

M8: the smallest correct multi-run harness on top of `run_single` --
executes the cartesian product of a small set of world seeds and model
configurations, evaluates each cell through the EXISTING, unmodified
evaluation machinery, and persists just enough to reproduce and audit the
result. This module is orchestration ONLY: it reuses `run_single`,
`rank_candidates`, `compute_actual_exposure`, `build_evaluation_input`, and
`evaluate_policy` verbatim -- no ranking, exposure, propensity, or
estimator logic is reimplemented here.

Scope, explicitly: this is NOT `config_expand`/`run_sweep`/`run_ablation`.
There is no sweep DSL, no ablation semantics, no parameter-space expansion
-- just an explicit, small `world_seeds x model_configs` loop with real
identity and real persistence attached to each cell. Building the
generalized version is deferred until this concrete case has been
exercised for real (see this module's own docstring sections below for the
exact deferred boundary).

===============================================================================
THE MODEL-INDEPENDENT EXPOSURE INVARIANT -- READ BEFORE MODIFYING
===============================================================================

`simulator.exposure_policy.generate_exposure` (called once, internally, by
`simulator.world_builder.build_world` at world-generation time) derives a
FRESH, task-keyed Generator per task (M16: Deterministic Event/RNG
Semantics -- `exposure_policy.task_keyed_rng(world_seed, EXPOSURE_
SPAWN_KEY, task_id)`, `SeedSequence(world_seed, spawn_key=(7, task_id_
int))`) -- this is the single historical exposure realization whose
behavioral outcomes (`funnel_depth`/`booking_outcome`/`rating`) are
persisted in `world.interactions`. Crucially, `interactions.parquet` does
NOT carry `propensity` (`simulator.behavior_model.INTERACTION_COLUMNS` has
no such column -- Section 9: exposure is cheap to recompute and
deliberately not persisted twice), so recovering propensity for policy
evaluation REQUIRES recomputing exposure via
`experiments.run_single.compute_actual_exposure` (a thin wrapper around
`simulator.exposure_policy.apply_exposure_policy`).

For that recomputation to correspond to the SAME historical event whose
outcomes are in `world.interactions`, it replays `compute_actual_exposure`
for EVERY task in `world.tasks`, deriving the IDENTICAL per-task keyed
Generator `generate_exposure` itself now derives (`exposure_policy.
task_keyed_rng`) -- never a single shared sequential stream (that was the
PRE-M16 design; M15's own control/treatment diagnostic discovered its
central weakness: it made reconstruction depend on task VISITATION ORDER,
which is exactly the coupling M16 removes). Because each task's draw now
depends only on its own task_id, `world.tasks`' iteration order is no
longer significant to this reconstruction, and recomputing exposure for
only a subset of tasks (e.g. test-split tasks alone) is no longer a
desynchronization risk the way it was under the old sequential design --
though this module still computes it for every task, once, for clarity and
because propensity is genuinely needed for every task's own actual-
exposure record regardless. `compute_world_actual_exposure` below is the
one place this replay happens; every other function in this module
receives its result already computed and never re-derives it.

This exposure computation is MODEL-INDEPENDENT by construction --
`apply_exposure_policy` has no parameter for a model ranking at all -- so
it is computed EXACTLY ONCE per `world_seed`, before the model loop, and
the identical result is reused for every `model_config` compared at that
seed (this is the scientific point of the milestone: B0 and B1 are
evaluated against the literal same logged exposure/outcomes, never two
independently-drawn realizations).

===============================================================================
REWARD MODEL (DR)
===============================================================================

`evaluation.policy_evaluation.evaluate_policy`'s DR term needs a fitted
`models.base.RewardModel` plus a B1-shaped feature frame covering every
evaluated task's target worker (`evaluation.dr.compute_dr`'s own
`_lookup_target_features` contract) -- regardless of which model_type is
actually being evaluated, since the reward model always predicts from the
fixed B1 feature set (`models.reward_booking.REWARD_FEATURE_NAMES`). Built
ONCE per `world_seed` (never per model_config): fit on that world's TRAIN
split via `experiments.reward_training_data.build_reward_training_frame`
(exposure-selected, point-in-time-safe, leakage-safe -- unchanged), scored
against a B1 feature frame built over the TEST split's candidate pool. The
identical `(reward_model, feature_frame)` pair is passed to `evaluate_policy`
for every `model_config` at that seed -- never refit, never rebuilt.

`reward_model.fit`'s own `seed` parameter is set to `world_seed` -- the
reward model is a per-WORLD artifact, not a per-model or per-comparison
one, so its own seed is tied to the same axis, introducing no new seed
concept and no new provenance field.

===============================================================================
EVALUATION SPLIT
===============================================================================

Ranking is computed for every split (mirroring `ExperimentRunResult.scores`'
own convention), but policy evaluation (`evaluate_policy`) is performed
ONLY on the TEST split -- canonical-architecture.md Section 29's execution
contract: "test-split exposures + ground truth cross into exposure
evaluation." Train-split data is used only to fit the reward model; never
re-used as an evaluation population.
"""

import json
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from evaluation.harness import (
    ActualExposure,
    RankingResult,
    build_evaluation_input,
    rank_candidates,
)
from evaluation.ips import RewardKind, TargetPolicy, model_top1_at_rank1
from evaluation.policy_evaluation import PolicyEvaluationResult, evaluate_policy
from evaluation.significance import compare_dr, compare_ips, compare_snips
from experiments.reward_training_data import build_reward_training_frame
from experiments.run_single import (
    ExperimentRunResult,
    ObservableWorld,
    acquire_world,
    build_split_feature_frame,
    compute_actual_exposure,
    run_single,
    tasks_for_split,
)
from features.feature_sets import fit_price_fallback_state
from models.reward_booking import REWARD_FEATURE_NAMES, BookingRewardModel
from simulator import candidate_filter, exposure_policy, persistence
from simulator.world_builder import current_git_commit

# ---------------------------------------------------------------------------
# Run identity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunKey:
    """
    Identity for one cell of a multi-run experiment -- exactly the axes
    that vary across `run_single` calls, nothing invented. Deliberately NOT
    a content hash: `world_id` (computed elsewhere, from `world_seed` +
    `world_config` + taxonomy + zones) already identifies the generated
    world; `model_config_ref` is the experiment-level label/reference for a
    model configuration (e.g. a config file name) -- cheap enough that a
    plain string is sufficient identity, unlike a world, which is
    expensive enough to be worth content-addressing and caching.
    """

    world_seed: int
    model_config_ref: str
    model_type: str

    def __post_init__(self) -> None:
        if not isinstance(self.world_seed, int) or isinstance(self.world_seed, bool):
            raise ValueError(f"RunKey: world_seed must be an integer, got {self.world_seed!r}")
        if not isinstance(self.model_config_ref, str) or not self.model_config_ref:
            raise ValueError(f"RunKey: model_config_ref must be a non-empty string, got {self.model_config_ref!r}")
        if "/" in self.model_config_ref or ".." in self.model_config_ref:
            raise ValueError(
                f"RunKey: model_config_ref must not contain '/' or '..' (used as a directory "
                f"name component by write_run_result), got {self.model_config_ref!r}"
            )
        if not isinstance(self.model_type, str) or not self.model_type:
            raise ValueError(f"RunKey: model_type must be a non-empty string, got {self.model_type!r}")


def _validate_run_key_matches_model_config(key: RunKey, model_config: dict) -> None:
    """`RunKey.model_type` must always be exactly `model_config["model_type"]`
    for the SAME cell -- never an independently-supplied value that could
    silently drift from the config actually used to run it."""
    if key.model_type != model_config.get("model_type"):
        raise ValueError(
            f"RunKey model_type {key.model_type!r} does not match model_config['model_type'] "
            f"{model_config.get('model_type')!r} for model_config_ref {key.model_config_ref!r}"
        )


# ---------------------------------------------------------------------------
# Per-cell result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MultiRunResult:
    """
    One cell's complete result -- an orchestration container, not a
    duplicate of `ExperimentRunResult`. `run` is `run_single`'s own,
    unmodified return value (feature frames + scores, by reference -- never
    copied). `ranking` covers every split (mirroring `run.scores`'
    per-split convention); `exposure` covers only the TEST split's tasks
    (the population `evaluation` was actually computed over).

    `world_config`/`model_config` are the exact (already-validated) dicts
    this cell was run with -- small plain dicts, not DataFrames, carried
    here (a deliberate, small deviation from the initially-proposed field
    list) so `write_run_result` can persist `config.json` from `result`
    alone, with no extra caller-supplied arguments and no risk of the
    persisted config silently drifting from what was actually run.
    """

    key: RunKey
    world_id: str
    run: ExperimentRunResult
    ranking: Mapping[str, RankingResult]
    exposure: Mapping[str, ActualExposure]
    evaluation: PolicyEvaluationResult
    world_config: dict
    model_config: dict


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def _validate_run_multi_inputs(world_seeds: Sequence[int], model_configs: Mapping[str, dict]) -> None:
    if len(world_seeds) == 0:
        raise ValueError("run_multi: world_seeds must be non-empty")
    if len(model_configs) == 0:
        raise ValueError("run_multi: model_configs must be non-empty")

    seen_seeds = set()
    duplicate_seeds = []
    for seed in world_seeds:
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise ValueError(f"run_multi: world_seeds must contain only integers, got {seed!r}")
        if seed in seen_seeds:
            duplicate_seeds.append(seed)
        seen_seeds.add(seed)
    if duplicate_seeds:
        raise ValueError(f"run_multi: world_seeds contains duplicate value(s): {sorted(set(duplicate_seeds))}")

    for ref, model_config in model_configs.items():
        if not isinstance(ref, str) or not ref:
            raise ValueError(f"run_multi: model_configs key must be a non-empty string, got {ref!r}")
        if not isinstance(model_config, dict) or "model_type" not in model_config:
            raise ValueError(f"run_multi: model_configs[{ref!r}] must be a dict with a 'model_type' key")


# ---------------------------------------------------------------------------
# Model-independent actual exposure (see module docstring)
# ---------------------------------------------------------------------------


def compute_world_actual_exposure(
    world: ObservableWorld,
    world_seed: int,
    taxonomy: dict,
    zones: dict,
    world_config: dict,
) -> dict:
    """
    Reconstruct the exact historical actual-exposure event for EVERY task
    in `world.tasks`, by replaying `experiments.run_single.
    compute_actual_exposure` for each of them.

    RNG (M16: Deterministic Event/RNG Semantics): `simulator.exposure_
    policy.generate_exposure` (the real generation-time function this
    reconstruction must match) now derives a FRESH, task-keyed Generator
    per task (`exposure_policy.task_keyed_rng`) rather than threading one
    shared stream across `observable_tasks`' row order -- this function
    mirrors that exact change, deriving the identical per-task keyed
    Generator here, so its reconstruction continues to match the real
    persisted `world.interactions` exactly (verified directly by tests/
    test_run_multi.py's own `test_compute_world_actual_exposure_matches_
    persisted_interactions_exactly`). Before M16 this function threaded
    ONE shared `experiments.run_single.build_exposure_rng(world_seed)`
    stream across `world.tasks`' native row order, matching the pre-M16
    `generate_exposure`'s own sequential design -- that design is no
    longer what `generate_exposure` does, so this function no longer uses
    it either. `world.tasks`' own row order is now irrelevant to the
    result (each task's draw depends only on its own task_id), so the
    "never re-sorted" native-order requirement this docstring previously
    stated no longer applies -- iterating in any order produces the same
    per-task result.

    Returns `{task_id: ActualExposure}` covering every task, not just one
    split -- callers select the subset they need (this milestone: the test
    split). Computed exactly ONCE per `world_seed` by `run_multi`'s own
    loop, then reused unchanged for every `model_config` at that seed.
    """
    zone_centroid_map = candidate_filter.zone_centroids(zones)
    detour_factor = world_config["detour_factor"]
    epsilon = world_config["baseline_policy_epsilon"]
    top_n = world_config["exposure_top_n"]

    exposures = {}
    for _, task in world.tasks.iterrows():
        candidate_workers = candidate_filter.compute_candidate_pool(
            task, world.workers, taxonomy, zone_centroid_map, detour_factor,
        )
        rng = exposure_policy.task_keyed_rng(world_seed, exposure_policy.EXPOSURE_SPAWN_KEY, task["task_id"])
        exposures[task["task_id"]] = compute_actual_exposure(
            task, candidate_workers, taxonomy, zone_centroid_map, detour_factor, epsilon, top_n, rng,
        )
    return exposures


def _interactions_by_task(interactions: pd.DataFrame, task_ids) -> dict:
    """`world.interactions`, restricted to `task_ids` and grouped into
    `{task_id: [interaction_dict, ...]}` -- the exact shape
    `evaluation.harness.build_evaluation_input`'s `interactions_by_task`
    parameter requires. A task with no rows in `interactions` simply has no
    key here; `build_evaluation_input` already defaults a missing key to
    `()` (no observed interaction data), so no explicit empty-list entry is
    added here.

    `booking_outcome` is normalized from pandas' modern "str" extension
    dtype's own missing-value marker back to Python `None` after dict
    conversion -- empirically, that dtype re-coerces any assignment back to
    its own internal missing marker (surfacing as a float `NaN` once
    materialized, e.g. via `.to_dict`/iteration) even when the assigned
    value is already `None`, so the normalization must happen on the
    plain dicts `.to_dict("records")` produces, not on the DataFrame
    column itself. `evaluation.funnel_metrics` validates `booking_outcome`
    against the EXACT set `{None, "completed", "not_completed"}`
    (canonical-architecture.md Section 5), so this is a boundary
    dtype-representation fix, not a change to any evaluation semantics or
    validation rule. `rating`/`funnel_depth` need no such normalization:
    `evaluation.ips.extract_reward` already treats a NaN `rating` as
    missing, and `funnel_depth` is never null for a real interaction row.
    """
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


# ---------------------------------------------------------------------------
# Reward model (DR) -- one per world_seed, reused across model_configs
# ---------------------------------------------------------------------------


def build_world_reward_model(
    world: ObservableWorld, taxonomy: dict, zones: dict, world_config: dict, world_seed: int,
) -> tuple:
    """
    Fit one `models.reward_booking.BookingRewardModel` on `world`'s TRAIN
    split (via `experiments.reward_training_data.build_reward_training_frame`
    -- exposure-selected, point-in-time-safe, unchanged) and build the
    B1-shaped feature frame over the TEST split's candidate pool that
    `evaluation.dr.compute_dr` needs to look up target-worker features from
    -- module docstring, "REWARD MODEL (DR)". Returns
    `(reward_model, test_feature_frame)`; both are computed ONCE per
    `world_seed` and reused, unchanged, across every `model_config`
    compared at that seed.

    `reward_model.fit`'s `seed` is `world_seed` itself -- the reward model
    is a per-world artifact, not a per-model one, so no new seed concept is
    introduced.
    """
    fitted_price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
    detour_factor = world_config["detour_factor"]

    train_frame = build_reward_training_frame(
        world, taxonomy, zones, detour_factor, fitted_price_state,
        tasks_for_split(world, "train"), feature_set="B1",
    )

    reward_model = BookingRewardModel()
    reward_model.fit(
        train_frame[list(REWARD_FEATURE_NAMES)], train_frame["booking_reward"], world_seed,
    )

    test_feature_frame = build_split_feature_frame(
        "B1", tasks_for_split(world, "test"), world, taxonomy, zones, detour_factor, fitted_price_state,
    )
    return reward_model, test_feature_frame


# ---------------------------------------------------------------------------
# run_multi
# ---------------------------------------------------------------------------


def run_multi(
    *,
    world_seeds: Sequence[int],
    world_config: dict,
    taxonomy: dict,
    zones: dict,
    model_configs: Mapping[str, dict],
    target_policy: TargetPolicy = model_top1_at_rank1,
    reward_kind: RewardKind = RewardKind.BOOKING,
    top_n: int,
    ground_truth_root="data/ground_truth",
    observable_root="data/observable",
    cache_root="data/cache/worlds",
) -> list:
    """
    The cartesian product of `world_seeds` x `model_configs`: exactly
    `len(world_seeds) * len(model_configs)` `MultiRunResult`s, one per
    cell. Ordering is deterministic: `world_seeds` in the caller's own
    supplied order (outer loop), then `model_configs` in the caller's own
    supplied dict-iteration order (inner loop) -- no re-sorting of either.
    A per-cell failure raises immediately and propagates unchanged; there
    is no partial-success return and no cell is ever silently dropped.

    Per `world_seed` (computed ONCE, before the model_config loop, and
    reused for every model_config at that seed -- module docstring's
    "MODEL-INDEPENDENT EXPOSURE INVARIANT" and "REWARD MODEL (DR)"):
    `acquire_world`, `compute_world_actual_exposure`, and
    `build_world_reward_model`. Per `(world_seed, model_config)` cell:
    `run_single` -> `rank_candidates` (every split) ->
    `build_evaluation_input` (test split only) -> `evaluate_policy`.

    `top_n` is the MODEL's own ranking top_n (`evaluation.harness.
    rank_candidates`'s `shown_ranking` truncation) -- an independent
    knob from `world_config["exposure_top_n"]` (the BASELINE POLICY's own
    top_n, used by `compute_world_actual_exposure`); the two are never
    conflated.
    """
    _validate_run_multi_inputs(world_seeds, model_configs)

    results = []
    for world_seed in world_seeds:
        world = acquire_world(
            world_seed, world_config, taxonomy, zones,
            ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
        )

        exposures_by_task = compute_world_actual_exposure(world, world_seed, taxonomy, zones, world_config)
        test_task_ids = set(tasks_for_split(world, "test")["task_id"])
        test_exposures = {tid: exp for tid, exp in exposures_by_task.items() if tid in test_task_ids}
        test_interactions_by_task = _interactions_by_task(world.interactions, test_task_ids)

        reward_model, reward_model_feature_frame = build_world_reward_model(
            world, taxonomy, zones, world_config, world_seed,
        )

        for model_config_ref, model_config in model_configs.items():
            key = RunKey(
                world_seed=world_seed, model_config_ref=model_config_ref, model_type=model_config["model_type"],
            )
            _validate_run_key_matches_model_config(key, model_config)

            run_result = run_single(
                world_seed=world_seed, world_config=world_config, taxonomy=taxonomy, zones=zones,
                model_config=model_config, ground_truth_root=ground_truth_root,
                observable_root=observable_root, cache_root=cache_root,
            )

            ranking = {
                split_name: rank_candidates(run_result.scores[split_name], top_n)
                for split_name in ("train", "val", "test")
            }

            evaluation_input = build_evaluation_input(
                ranking["test"], test_exposures, test_interactions_by_task,
            )
            evaluation = evaluate_policy(
                evaluation_input,
                target_policy=target_policy,
                reward_kind=reward_kind,
                reward_model=reward_model,
                reward_model_feature_frame=reward_model_feature_frame,
            )

            results.append(MultiRunResult(
                key=key,
                world_id=world.world_id,
                run=run_result,
                ranking=ranking,
                exposure=test_exposures,
                # Shallow-copied, not the caller's own dict reference: a
                # `dataclass(frozen=True)` only blocks reassigning
                # `result.world_config`, not mutating the dict's contents --
                # storing the caller's own object would let a later in-place
                # mutation of `world_config`/`model_config` (e.g. reusing the
                # same dict across calls) silently change what an ALREADY-
                # RETURNED MultiRunResult appears to have been run with. A
                # shallow copy is sufficient: both configs are flat mappings
                # at every field write_run_result/provenance actually reads.
                world_config=dict(world_config),
                model_config=dict(model_config),
                evaluation=evaluation,
            ))

    return results


# ---------------------------------------------------------------------------
# Seed-level table -- pure assembly, no new evaluation computation
# ---------------------------------------------------------------------------

SEED_LEVEL_TABLE_COLUMNS = (
    "world_seed", "world_id", "model_config_ref", "model_type",
    "task_count", "ips_estimate", "snips_estimate", "dr_estimate",
)


def build_seed_level_table(results: Sequence[MultiRunResult]) -> pd.DataFrame:
    """
    One row per `MultiRunResult`, in the exact order `results` is given
    (already deterministic -- `run_multi`'s own world_seed-then-
    model_config_ref nested-loop order; this function does not re-sort).
    Reads every value directly off already-computed fields
    (`result.evaluation.ips/.snips/.dr`) -- no estimator is invoked here.
    `dr_estimate` is `float("nan")` (never `0.0`, never `None`) when DR was
    not computed for that cell (`result.evaluation.dr is None`), matching
    every other "undefined statistic" convention already established
    throughout `evaluation/` (never a misleading `0.0`).

    Raises `ValueError` on a duplicate `(world_seed, model_config_ref)`
    pair across `results` -- each `RunKey` must contribute exactly one row.
    """
    seen_keys = set()
    rows = []
    for result in results:
        key_tuple = (result.key.world_seed, result.key.model_config_ref)
        if key_tuple in seen_keys:
            raise ValueError(
                f"build_seed_level_table: duplicate (world_seed, model_config_ref) pair {key_tuple!r} "
                "-- each RunKey must contribute exactly one row"
            )
        seen_keys.add(key_tuple)

        rows.append({
            "world_seed": result.key.world_seed,
            "world_id": result.world_id,
            "model_config_ref": result.key.model_config_ref,
            "model_type": result.key.model_type,
            "task_count": result.evaluation.task_count,
            "ips_estimate": result.evaluation.ips.estimate,
            "snips_estimate": result.evaluation.snips.estimate,
            "dr_estimate": result.evaluation.dr.estimate if result.evaluation.dr is not None else float("nan"),
        })

    return pd.DataFrame(rows, columns=list(SEED_LEVEL_TABLE_COLUMNS))


# ---------------------------------------------------------------------------
# Cross-seed comparison
#
# WITHIN one world_seed: evaluation.significance.compare_ips/compare_snips/
# compare_dr, reused VERBATIM -- the exact same paired, task-level bootstrap
# this project already has, never a second implementation.
#
# ACROSS world_seeds: purely DESCRIPTIVE aggregation of those per-seed point
# differences (mean/std/min/max/n) -- deliberately NOT a second bootstrap
# and NOT a claimed inferential confidence interval over worlds. Each
# world is one independently-generated realization of the synthetic
# environment; a principled cross-world inferential procedure (e.g. a
# random-effects model over seeds) is a genuine, separate methodological
# decision for a LATER milestone, once real multi-seed data exists to
# design it against -- this module does not invent one speculatively.
# ---------------------------------------------------------------------------

_METRIC_EXTRACTORS = {
    "ips": (lambda result: result.evaluation.ips, compare_ips),
    "snips": (lambda result: result.evaluation.snips, compare_snips),
    "dr": (lambda result: result.evaluation.dr, compare_dr),
}


@dataclass(frozen=True)
class SeedAggregateComparison:
    """
    `per_seed` is `((world_seed, point_difference), ...)`, sorted by
    `world_seed` ascending -- `point_difference` is
    `evaluation.significance.PolicyComparisonResult.estimate` for that
    seed's own within-world paired comparison (`model_a - model_b`), NOT
    re-derived here. `mean_across_seeds`/`std_across_seeds` (sample
    standard deviation, `ddof=1`) /`min_across_seeds`/`max_across_seeds`
    are a plain DESCRIPTIVE summary of those `n_seeds` point differences --
    NOT a confidence interval, NOT a second bootstrap, and NOT a claim that
    seeds are being treated as an i.i.d. sample for inference (module
    docstring). `std_across_seeds` is `float("nan")` when `n_seeds < 2`
    (a sample standard deviation is not identified from one observation --
    the same "NaN, never a misleading 0.0" convention this project already
    uses everywhere else for an undefined statistic, e.g.
    `evaluation.ips`'s own zero-denominator policy).
    """

    model_a_ref: str
    model_b_ref: str
    metric: str
    per_seed: tuple
    mean_across_seeds: float
    std_across_seeds: float
    min_across_seeds: float
    max_across_seeds: float
    n_seeds: int


def compare_across_seeds(
    results: Sequence[MultiRunResult],
    model_a_ref: str,
    model_b_ref: str,
    *,
    metric: str = "ips",
) -> SeedAggregateComparison:
    """
    For every `world_seed` present for BOTH `model_a_ref` and
    `model_b_ref` in `results`: extract each model's already-computed
    `IPSEstimate`/`SNIPSEstimate`/`DREstimate` (per `metric`) and call the
    matching `evaluation.significance.compare_*` function -- the identical
    within-seed paired bootstrap this project already has, never
    reimplemented. Then summarize the resulting per-seed point differences
    descriptively (module docstring / class docstring -- NOT a second
    bootstrap over seeds).

    Raises `ValueError` if `metric` is not one of `"ips"`/`"snips"`/`"dr"`,
    or if `model_a_ref`/`model_b_ref` do not cover the identical
    `world_seed` population within `results` (a seed present for one model
    but not the other is a caller error -- never silently dropped from the
    comparison, mirroring `evaluation.significance`'s own strict task-
    alignment discipline, applied here to seeds instead of tasks).
    """
    if metric not in _METRIC_EXTRACTORS:
        raise ValueError(f"compare_across_seeds: metric must be one of {sorted(_METRIC_EXTRACTORS)}, got {metric!r}")
    extract_estimate, compare_fn = _METRIC_EXTRACTORS[metric]

    by_seed_a = {r.key.world_seed: r for r in results if r.key.model_config_ref == model_a_ref}
    by_seed_b = {r.key.world_seed: r for r in results if r.key.model_config_ref == model_b_ref}

    seeds_a, seeds_b = set(by_seed_a), set(by_seed_b)
    if not seeds_a or not seeds_b:
        missing_ref = model_a_ref if not seeds_a else model_b_ref
        raise ValueError(f"compare_across_seeds: no results found for model_config_ref {missing_ref!r}")
    if seeds_a != seeds_b:
        missing_from_b = sorted(seeds_a - seeds_b)
        missing_from_a = sorted(seeds_b - seeds_a)
        raise ValueError(
            f"compare_across_seeds: {model_a_ref!r} and {model_b_ref!r} do not cover the identical "
            f"world_seed population -- present for {model_a_ref!r} but not {model_b_ref!r}: {missing_from_b}; "
            f"present for {model_b_ref!r} but not {model_a_ref!r}: {missing_from_a}"
        )

    per_seed = []
    for world_seed in sorted(seeds_a):
        estimate_a = extract_estimate(by_seed_a[world_seed])
        estimate_b = extract_estimate(by_seed_b[world_seed])
        comparison = compare_fn(estimate_a, estimate_b, policy_a_name=model_a_ref, policy_b_name=model_b_ref)
        per_seed.append((world_seed, comparison.estimate))

    values = np.array([difference for _, difference in per_seed], dtype=float)
    return SeedAggregateComparison(
        model_a_ref=model_a_ref,
        model_b_ref=model_b_ref,
        metric=metric,
        per_seed=tuple(per_seed),
        mean_across_seeds=float(np.mean(values)),
        std_across_seeds=float(np.std(values, ddof=1)) if len(values) >= 2 else float("nan"),
        min_across_seeds=float(np.min(values)),
        max_across_seeds=float(np.max(values)),
        n_seeds=len(values),
    )


# ---------------------------------------------------------------------------
# Persistence -- explicit, composable, never triggered automatically by
# run_multi itself (a pure orchestration/computation function should not
# have a hidden filesystem side effect; a caller who wants artifacts on
# disk calls these separately: results = run_multi(...); write_run_result
# (...) / write_seed_level_table(...)).
# ---------------------------------------------------------------------------


def _json_safe(value):
    """
    Recursively convert an already-computed result (frozen dataclasses,
    Enums, frozensets, tuples/lists, dicts, numpy scalars) into plain
    JSON-safe Python types -- every existing field, verbatim, never a
    hand-picked subset (mirroring evaluation/policy_evaluation.py's own
    auditability discipline: "every field is a FULL underlying estimator
    result object, never reduced"). No numeric value is rounded, clipped,
    or renamed. NaN/Infinity round-trip through Python's own `json` module
    (non-standard JSON, but the only consumer of these files is this same
    project's own tooling).
    """
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _json_safe(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, frozenset):
        return sorted(_json_safe(v) for v in value)
    if isinstance(value, (tuple, list)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _policy_evaluation_summary(evaluation: PolicyEvaluationResult) -> dict:
    """
    `PolicyEvaluationResult`'s own fields, MINUS `observed_funnel`/
    `exposure_metrics` -- each of those already gets its own
    `metrics/funnel.json`/`metrics/exposure.json` file (see
    `write_run_result`), so this file does not triplicate that content.
    `ips`/`snips`/`dr` are each serialized in full via `_json_safe` --
    every field of `IPSEstimate`/`SNIPSEstimate`/`DREstimate`, task_estimates
    included, exactly as computed.
    """
    return {
        "target_policy_name": evaluation.target_policy_name,
        "reward_kind": evaluation.reward_kind.value,
        "logging_policy_ids": sorted(evaluation.logging_policy_ids),
        "task_count": evaluation.task_count,
        "ips": _json_safe(evaluation.ips),
        "snips": _json_safe(evaluation.snips),
        "dr": _json_safe(evaluation.dr) if evaluation.dr is not None else None,
    }


def _validate_experiment_label(experiment_label: str) -> None:
    if not isinstance(experiment_label, str) or not experiment_label:
        raise ValueError(f"experiment_label must be a non-empty string, got {experiment_label!r}")
    if "/" in experiment_label or ".." in experiment_label:
        raise ValueError(
            f"experiment_label must not contain '/' or '..' (used as a directory name component), "
            f"got {experiment_label!r}"
        )


def _cell_dir(runs_root, experiment_label: str, key: RunKey) -> Path:
    return Path(runs_root) / experiment_label / f"{key.world_seed}__{key.model_config_ref}"


def write_run_result(
    result: MultiRunResult,
    experiment_label: str,
    runs_root="runs",
    *,
    cache_root="data/cache/worlds",
) -> Path:
    """
    Persist one cell's provenance and measured result under
    `runs/<experiment_label>/<world_seed>__<model_config_ref>/`:

        config.json                    -- result.world_config + result.model_config, verbatim
        world_ref.json                  -- {world_id, world_seed}
        metrics/funnel.json             -- evaluation.observed_funnel (FunnelMetrics), full
        metrics/exposure.json           -- evaluation.exposure_metrics (ExposureMetrics), full
        metrics/policy_evaluation.json  -- target_policy_name/reward_kind/ips/snips/dr
        provenance.json                 -- identity + code/dependency provenance (module docstring)

    Deliberately NOT persisted here: `result.run.feature_frames`/
    `result.run.scores` (large, one row per scored candidate -- reproducible
    from the cached world + `result.key` any time, per Section 25's own
    reproducibility guarantee, so persisting them again would be a second,
    driftable copy of the same information), `result.ranking`/
    `result.exposure` (same reasoning), `model_artifacts/` (B0/B1 have
    none), `plots/`, `logs/` (not this milestone's job).

    `experiment_label` must be a non-empty string with no `/` or `..`
    (used directly as a directory-path component). Returns the cell
    directory's `Path`.
    """
    _validate_experiment_label(experiment_label)
    cell_dir = _cell_dir(runs_root, experiment_label, result.key)
    metrics_dir = cell_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    with (cell_dir / "config.json").open("w") as f:
        json.dump(
            {"world_config": result.world_config, "model_config": result.model_config},
            f, indent=2, sort_keys=True,
        )

    with (cell_dir / "world_ref.json").open("w") as f:
        json.dump({"world_id": result.world_id, "world_seed": result.key.world_seed}, f, indent=2, sort_keys=True)

    with (metrics_dir / "funnel.json").open("w") as f:
        json.dump(_json_safe(result.evaluation.observed_funnel), f, indent=2, sort_keys=True)

    with (metrics_dir / "exposure.json").open("w") as f:
        json.dump(_json_safe(result.evaluation.exposure_metrics), f, indent=2, sort_keys=True)

    with (metrics_dir / "policy_evaluation.json").open("w") as f:
        json.dump(_policy_evaluation_summary(result.evaluation), f, indent=2, sort_keys=True)

    world_meta = persistence.read_world_meta(result.world_id, cache_root=cache_root)
    provenance = {
        "experiment_label": experiment_label,
        "world_seed": result.key.world_seed,
        "model_config_ref": result.key.model_config_ref,
        "model_type": result.key.model_type,
        "model_seed": result.model_config.get("model_seed"),
        "world_id": result.world_id,
        "generation_code_commit": world_meta.get("generation_code_commit"),
        "current_code_commit": current_git_commit(),
        "dependency_versions": world_meta.get("dependency_versions"),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with (cell_dir / "provenance.json").open("w") as f:
        json.dump(provenance, f, indent=2, sort_keys=True)

    return cell_dir


def write_seed_level_table(table: pd.DataFrame, experiment_label: str, runs_root="runs") -> Path:
    """Write `runs/<experiment_label>/seed_level_results.parquet` -- one
    file per experiment (never per cell), exactly `build_seed_level_table`'s
    own output, unmodified."""
    _validate_experiment_label(experiment_label)
    path = Path(runs_root) / experiment_label / "seed_level_results.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    return path
