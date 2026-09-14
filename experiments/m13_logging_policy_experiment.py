"""
experiments/m13_logging_policy_experiment.py

M13-B: a controlled intervention on the LOGGING policy's exploration level
(`baseline_policy_epsilon`), holding the underlying world (hidden state,
observable worker/task/customer tables, suitability, target-policy
rankings, and the rank-1 oracle) completely fixed. Reuses `simulator.
exposure_policy.generate_exposure` and `simulator.behavior_model.
generate_behavior` -- both already PUBLIC, `epsilon`-parameterized
functions with no coupling to `acquire_world`'s world-identity hashing --
directly, in-memory, per (world, epsilon) condition. Neither the
simulator, `evaluation/ips.py`/`dr.py`/`policy_evaluation.py`/
`harness.py`, nor any existing model is modified.

===============================================================================
WHY WORLD IDENTITY IS UNAFFECTED (verified from source before writing this
module -- see the M13-A/M12 audits' own RNG-namespace trace, re-confirmed
here)
===============================================================================

`acquire_world` is called EXACTLY ONCE per `world_seed`, with `world_config`
carrying the CANONICAL `baseline_policy_epsilon` (0.15, matching every
prior M9-M13 milestone) -- this module never varies `world_config[
"baseline_policy_epsilon"]` when calling `acquire_world`, so `world_id` and
every persisted ground-truth/observable table are byte-identical to every
prior milestone's own world. The EXPERIMENTAL epsilon values (0.05, 0.15,
0.30) are passed as a wholly separate, explicit `epsilon` argument directly
to `generate_exposure` -- never written into `world_config`, never touching
`compute_world_id`'s hash input.

Hidden-state generation (`simulator/hidden_state.py`, namespaces (1),(3),
(5)) and suitability (`simulator/suitability.py`, namespace (6,)) derive
their `SeedSequence`s from `world_seed` + worker/customer/task counts +
taxonomy/zones/detour_factor ONLY -- never from `epsilon`. Exposure
(namespace (7,)) and behavior (namespace (8,)) are the only two stages
`epsilon` ever reaches, and both are called HERE directly (never through
`acquire_world`), so no world regeneration of any kind occurs.

===============================================================================
WHY THE THREE EPSILON CONDITIONS ARE GENUINELY DISTINGUISHABLE, NOT A
SHARED-DRAW ARTIFACT
===============================================================================

`generate_exposure(world_seed, ...)` constructs a FRESH `np.random.
Generator` from `SeedSequence(world_seed, spawn_key=(7,))` on every call --
the exact same namespace `simulator/exposure_policy.py`'s own module
docstring documents, reused unmodified. `apply_exposure_policy`'s
branch-selection draw (`rng.random() < epsilon`) is compared against a
DIFFERENT threshold per epsilon condition, and only the random branch
consumes an additional `rng.permutation(...)` draw -- so as soon as one
task's branch decision differs between two epsilon conditions (which
happens almost immediately, since the same underlying uniform draw
compared against 0.05 vs. 0.30 very often disagrees), the two conditions'
RNG streams desynchronize for every subsequent task. This is the CORRECT,
already-architected behavior (identical to how two ordinary calls to
`generate_exposure` with different `epsilon` already behave at
world-generation time) -- no new RNG namespace was introduced or was
needed; this module STOPS and reports rather than inventing one if that
were ever untrue (it is not, per the trace above).

===============================================================================
ORACLE INVARIANCE BY CONSTRUCTION
===============================================================================

`evaluation.ips.compute_task_ips` determines each task's target action
from `CandidateEvaluationRow.model_rank` alone, BEFORE consulting any
exposure/interaction data (`evaluation/ips.py`'s own documented
discipline) -- and `model_rank` comes from a `RankingResult` that is built
from the world/model ALONE, never from exposure. Consequently, for a
fixed `(world, target_policy)`, the exact same set of (task_id, worker_id)
target actions is identified regardless of `epsilon`, and
`experiments.policy_value_oracle.rank1_target_values` (itself
epsilon-independent by construction -- see that module's own docstring)
therefore returns IDENTICAL values across all three epsilon conditions.
This module computes the ranking and the oracle value ONCE per (world,
target_policy) and reuses them across all three epsilon conditions --
both for correctness (there is nothing to recompute) and as the
invariant's own proof by construction, additionally asserted at runtime
(`_true_value_for_policy`'s cross-check against each epsilon condition's
own `evaluation.ips.task_estimates`).

===============================================================================
DR REWARD MODEL: FIT SEPARATELY PER (world, epsilon)
===============================================================================

`experiments.reward_training_data.build_reward_training_frame`'s only
exposure-selection step is an inner join against its caller-supplied
`world.interactions` -- reusing an epsilon=0.15-fitted reward model to
evaluate an epsilon=0.05/0.30 condition would silently score DR against a
reward-model training distribution disconnected from the very exposure
condition being evaluated (`models/reward_booking.py`'s own "REWARD-MODEL
TRAINING DATA IS EXPOSURE-SELECTED" discipline, unmodified, still applies).
`fit_epsilon_reward_model` below therefore builds a modified VIEW of
`world` (`dataclasses.replace`, `.interactions` swapped to this epsilon
condition's own freshly-generated, in-memory interactions -- `world`
itself is never mutated, and nothing is written to `data/observable/`)
and calls `build_reward_training_frame`/`BookingRewardModel.fit`
UNCHANGED. Train/test split boundaries, feature construction, and model
configuration are otherwise identical to M12-A.
"""

import dataclasses
from dataclasses import dataclass
from typing import Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from evaluation.funnel_metrics import GroundTruth, load_ground_truth
from evaluation.harness import ActualExposure, RankingResult, build_evaluation_input, rank_candidates
from evaluation.ips import RewardKind, model_top1_at_rank1
from evaluation.policy_evaluation import PolicyEvaluationResult, evaluate_policy
from experiments.m12_estimator_validation import HEURISTIC_TOP1, TARGET_POLICY_NAMES, _heuristic_top1_ranking_result
from experiments.policy_value_oracle import rank1_target_values
from experiments.reward_training_data import build_reward_training_frame
from experiments.run_multi import _interactions_by_task
from experiments.run_single import (
    ObservableWorld,
    acquire_world,
    build_split_feature_frame,
    fit_price_fallback_state,
    run_single,
    tasks_for_split,
)
from models.reward_booking import REWARD_FEATURE_NAMES, BookingRewardModel
from simulator.behavior_model import generate_behavior
from simulator.exposure_policy import DEFAULT_POLICY_ID, generate_exposure
from simulator.replay import read_suitability

#: The three M13-B experimental conditions -- exactly as specified, never
#: optimized, never chosen after seeing results.
EPSILON_CONDITIONS: Tuple[float, ...] = (0.05, 0.15, 0.30)


# ---------------------------------------------------------------------------
# Epsilon-varied exposure/behavior generation -- in-memory only
# ---------------------------------------------------------------------------

def _actual_exposures_from_generated(exposure_df: pd.DataFrame, policy_id: str) -> Mapping[str, ActualExposure]:
    """
    `{task_id: ActualExposure}` from `generate_exposure`'s own pooled,
    multi-task output -- mirrors `experiments.run_single.
    compute_actual_exposure`'s per-task shaping (`exposed_ranking` =
    worker_ids ordered by `rank_position`; `exposure_records` = that
    task's own raw rows, unmodified) via a groupby, since `generate_
    exposure` already returns every task's rows in one frame rather than
    one-task-at-a-time. Exposure is never recomputed a second time -- this
    function only reshapes `generate_exposure`'s own already-correct
    output.
    """
    result = {}
    for task_id, group in exposure_df.groupby("task_id"):
        ordered = group.sort_values("rank_position", kind="mergesort")
        result[task_id] = ActualExposure(
            task_id=task_id, policy_id=policy_id,
            exposed_ranking=tuple(ordered["worker_id"]), exposure_records=group,
        )
    return result


def generate_epsilon_realization(
    world: ObservableWorld,
    world_seed: int,
    taxonomy: dict,
    zones: dict,
    detour_factor: float,
    top_n: int,
    epsilon: float,
    hidden_workers: pd.DataFrame,
    hidden_customers: pd.DataFrame,
    suitability: pd.DataFrame,
) -> Tuple[Mapping[str, ActualExposure], pd.DataFrame]:
    """
    One FRESH, in-memory exposure + behavior realization for `world` at
    `epsilon` -- `simulator.exposure_policy.generate_exposure` followed by
    `simulator.behavior_model.generate_behavior`, both UNMODIFIED and
    called directly over `world.tasks`/`world.workers` (every task, both
    splits, native row order -- matching how both functions are already
    called at world-generation time). Never writes to disk, never touches
    `world.interactions`, never mutates `world`. Returns
    `({task_id: ActualExposure}, interactions_df)` covering every task.
    """
    exposure_df = generate_exposure(
        world_seed, world.tasks, world.workers, taxonomy, zones, detour_factor, epsilon, top_n,
        policy_id=DEFAULT_POLICY_ID,
    )
    interactions_df, _behavior_draws_df = generate_behavior(
        world_seed, world.tasks, world.workers, hidden_workers, hidden_customers, suitability, exposure_df, taxonomy,
    )
    exposures_by_task = _actual_exposures_from_generated(exposure_df, DEFAULT_POLICY_ID)
    return exposures_by_task, interactions_df


# ---------------------------------------------------------------------------
# DR reward model, fit separately per (world, epsilon) -- module docstring
# ---------------------------------------------------------------------------

def fit_epsilon_reward_model(
    world: ObservableWorld,
    taxonomy: dict,
    zones: dict,
    detour_factor: float,
    world_seed: int,
    interactions_eps: pd.DataFrame,
    fitted_price_state: dict,
) -> BookingRewardModel:
    """
    Fit a fresh `BookingRewardModel` on `world`'s TRAIN split, using
    `interactions_eps` (THIS epsilon condition's own generated
    interactions) in place of `world.interactions` -- module docstring,
    "DR REWARD MODEL: FIT SEPARATELY PER (world, epsilon)". `world` itself
    is never mutated; `dataclasses.replace` builds a new, independent
    `ObservableWorld` value sharing every other field.
    """
    world_view = dataclasses.replace(world, interactions=interactions_eps)
    train_frame = build_reward_training_frame(
        world_view, taxonomy, zones, detour_factor, fitted_price_state,
        tasks_for_split(world, "train"), feature_set="B1",
    )
    reward_model = BookingRewardModel()
    reward_model.fit(train_frame[list(REWARD_FEATURE_NAMES)], train_frame["booking_reward"], world_seed)
    return reward_model


# ---------------------------------------------------------------------------
# Per-world orchestration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class M13BConditionResult:
    """One (world, target_policy, epsilon) cell's complete result."""

    world_seed: int
    world_id: str
    target_policy: str
    epsilon: float

    true_value_booking: float

    evaluated_count: int
    supported_count: int
    unsupported_count: int
    support_rate: float
    min_positive_propensity: float

    heuristic_agreement_rate: float

    evaluation: PolicyEvaluationResult


def _heuristic_agreement_rate(ranking: RankingResult, heuristic_ranking: RankingResult) -> float:
    """Fraction of tasks where `ranking`'s own #1 pick equals `heuristic_
    ranking`'s own #1 pick -- a support-mechanism diagnostic (M13-A's own
    finding: support tracks heuristic agreement almost one-for-one), never
    a new support DEFINITION (that remains `evaluation.ips`'s own
    `supported` field, read verbatim elsewhere in this module)."""
    heuristic_top1_by_task = {tr.task_id: tr.full_ranking[0].worker_id for tr in heuristic_ranking.task_rankings if tr.full_ranking}
    matches = 0
    total = 0
    for tr in ranking.task_rankings:
        if not tr.full_ranking:
            continue
        total += 1
        if tr.full_ranking[0].worker_id == heuristic_top1_by_task.get(tr.task_id):
            matches += 1
    return (matches / total) if total else float("nan")


def run_m13b_world(
    *,
    world_seed: int,
    world_config: dict,
    taxonomy: dict,
    zones: dict,
    model_configs: Mapping[str, dict],
    top_n: int,
    ground_truth_root: str,
    observable_root: str,
    cache_root: str,
    epsilons: Sequence[float] = EPSILON_CONDITIONS,
) -> Mapping[Tuple[str, float], M13BConditionResult]:
    """
    The complete M13-B pipeline for one world: acquire the world ONCE
    (canonical `world_config["baseline_policy_epsilon"]`, never varied --
    module docstring), build every target policy's ranking and rank-1
    oracle value ONCE (both epsilon-independent), then for each `epsilon`
    in `epsilons`: generate a fresh exposure/behavior realization, fit a
    fresh reward model on it, and evaluate all four target policies
    against it via the unmodified `evaluation.policy_evaluation.
    evaluate_policy`.

    Returns `{(target_policy_name, epsilon): M13BConditionResult}`.
    """
    world = acquire_world(
        world_seed, world_config, taxonomy, zones,
        ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
    )
    ground_truth = load_ground_truth(world.world_id, ground_truth_root=ground_truth_root)
    suitability_df = read_suitability(world.world_id, ground_truth_root=ground_truth_root)

    detour_factor = world_config["detour_factor"]
    fitted_price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
    test_task_ids = list(tasks_for_split(world, "test")["task_id"])
    test_task_id_set = set(test_task_ids)
    reward_model_feature_frame = build_split_feature_frame(
        "B1", tasks_for_split(world, "test"), world, taxonomy, zones, detour_factor, fitted_price_state,
    )

    # Rankings + oracle values: computed ONCE, reused across every epsilon
    # condition (module docstring, "ORACLE INVARIANCE BY CONSTRUCTION").
    rankings: Mapping[str, RankingResult] = {
        HEURISTIC_TOP1: _heuristic_top1_ranking_result(world, test_task_ids, taxonomy, zones, detour_factor, top_n),
    }
    for name, model_config in model_configs.items():
        run_result = run_single(
            world_seed=world_seed, world_config=world_config, taxonomy=taxonomy, zones=zones,
            model_config=model_config, ground_truth_root=ground_truth_root,
            observable_root=observable_root, cache_root=cache_root,
        )
        rankings[name] = rank_candidates(run_result.scores["test"], top_n)

    target_actions_by_policy = {}
    oracle_by_policy = {}
    true_value_by_policy = {}
    for policy_name, ranking in rankings.items():
        target_actions = [
            (tr.task_id, tr.full_ranking[0].worker_id) for tr in ranking.task_rankings if tr.full_ranking
        ]
        oracle_values = rank1_target_values(target_actions, world, ground_truth, taxonomy)
        target_actions_by_policy[policy_name] = target_actions
        oracle_by_policy[policy_name] = oracle_values
        true_value_by_policy[policy_name] = (
            float(np.mean([oracle_values[k]["booking"] for k in target_actions])) if target_actions else float("nan")
        )

    results = {}
    for epsilon in epsilons:
        exposures_by_task, interactions_eps = generate_epsilon_realization(
            world, world_seed, taxonomy, zones, detour_factor, top_n, epsilon,
            ground_truth.hidden_workers, ground_truth.hidden_customers, suitability_df,
        )
        test_exposures = {tid: exp for tid, exp in exposures_by_task.items() if tid in test_task_id_set}
        test_interactions_by_task = _interactions_by_task(interactions_eps, test_task_id_set)

        reward_model = fit_epsilon_reward_model(
            world, taxonomy, zones, detour_factor, world_seed, interactions_eps, fitted_price_state,
        )

        for policy_name, ranking in rankings.items():
            evaluation_input = build_evaluation_input(ranking, test_exposures, test_interactions_by_task)
            evaluation = evaluate_policy(
                evaluation_input,
                target_policy=model_top1_at_rank1,
                reward_kind=RewardKind.BOOKING,
                reward_model=reward_model,
                reward_model_feature_frame=reward_model_feature_frame,
            )

            eval_target_actions = {
                (t.task_id, t.target_action.worker_id)
                for t in evaluation.ips.task_estimates if t.target_action is not None
            }
            if eval_target_actions != set(target_actions_by_policy[policy_name]):
                raise AssertionError(
                    f"run_m13b_world: epsilon={epsilon} changed the identified target actions for "
                    f"policy {policy_name!r} -- oracle invariance requires target actions to depend only "
                    "on the model ranking, never on exposure/epsilon"
                )

            evaluated_count = evaluation.ips.evaluated_count
            supported_count = evaluation.ips.supported_count
            unsupported_count = evaluation.ips.unsupported_count
            support_rate = (supported_count / evaluated_count) if evaluated_count else float("nan")
            positive_propensities = [t.propensity for t in evaluation.ips.task_estimates if t.propensity is not None]
            min_positive_propensity = min(positive_propensities) if positive_propensities else float("nan")

            results[(policy_name, epsilon)] = M13BConditionResult(
                world_seed=world_seed,
                world_id=world.world_id,
                target_policy=policy_name,
                epsilon=epsilon,
                true_value_booking=true_value_by_policy[policy_name],
                evaluated_count=evaluated_count,
                supported_count=supported_count,
                unsupported_count=unsupported_count,
                support_rate=support_rate,
                min_positive_propensity=min_positive_propensity,
                heuristic_agreement_rate=_heuristic_agreement_rate(ranking, rankings[HEURISTIC_TOP1]),
                evaluation=evaluation,
            )

    return results


# ---------------------------------------------------------------------------
# Persistence -- one flat table under runs/m13_b/, mirroring experiments/
# run_multi.py's own "one flat seed-level table" convention without
# reusing its MultiRunResult/RunKey shape (which has no epsilon axis and
# is not modified by this module).
# ---------------------------------------------------------------------------

RESULT_TABLE_COLUMNS = (
    "world_seed", "world_id", "target_policy", "epsilon",
    "true_value_booking", "ips_estimate", "snips_estimate", "dr_estimate",
    "ips_error", "snips_error", "dr_error",
    "evaluated_count", "supported_count", "unsupported_count", "support_rate",
    "min_positive_propensity", "heuristic_agreement_rate",
    "ips_effective_sample_size", "ips_maximum_weight",
)


def result_table_row(result: M13BConditionResult) -> dict:
    """One `RESULT_TABLE_COLUMNS`-shaped row for `result` -- pure
    reshaping of already-computed fields, no new computation."""
    ips = result.evaluation.ips
    snips = result.evaluation.snips
    dr = result.evaluation.dr
    dr_estimate = dr.estimate if dr is not None else float("nan")
    return {
        "world_seed": result.world_seed, "world_id": result.world_id,
        "target_policy": result.target_policy, "epsilon": result.epsilon,
        "true_value_booking": result.true_value_booking,
        "ips_estimate": ips.estimate, "snips_estimate": snips.estimate, "dr_estimate": dr_estimate,
        "ips_error": ips.estimate - result.true_value_booking,
        "snips_error": snips.estimate - result.true_value_booking,
        "dr_error": dr_estimate - result.true_value_booking,
        "evaluated_count": result.evaluated_count, "supported_count": result.supported_count,
        "unsupported_count": result.unsupported_count, "support_rate": result.support_rate,
        "min_positive_propensity": result.min_positive_propensity,
        "heuristic_agreement_rate": result.heuristic_agreement_rate,
        "ips_effective_sample_size": ips.effective_sample_size, "ips_maximum_weight": ips.maximum_weight,
    }


def write_m13b_result_table(rows: Sequence[dict], runs_root: str = "runs") -> "pd.io.common.FilePathOrBuffer":
    """
    Persist the flat M13-B result table to `<runs_root>/m13_b/
    seed_level_table.csv` -- one row per `(world_seed, target_policy,
    epsilon)` cell (module docstring RESULT_TABLE_COLUMNS). Never
    overwrites `data/observable/*`, `data/ground_truth/*`, `data/cache/
    worlds/*`, or any existing `runs/<other_label>/` directory.
    """
    from pathlib import Path
    out_dir = Path(runs_root) / "m13_b"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows, columns=list(RESULT_TABLE_COLUMNS))
    out_path = out_dir / "seed_level_table.csv"
    table.to_csv(out_path, index=False)
    return out_path
