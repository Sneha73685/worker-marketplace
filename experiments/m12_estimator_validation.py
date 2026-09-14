"""
experiments/m12_estimator_validation.py

M12-A: validates IPS/SNIPS/DR against `experiments.policy_value_oracle`'s
exact, log-independent rank-1 ground truth, for exactly four target
policies -- `heuristic_top1`, `b0`, `b1`, `naive_booking` -- over the
established real worlds (seeds 301-320).

REUSES THE EXISTING ESTIMATOR PIPELINE, NEVER REIMPLEMENTS IT: `run_m12a_
world` below performs exactly the same steps `experiments.run_multi.
run_multi`'s own per-world loop performs -- `compute_world_actual_exposure`,
`build_world_reward_model`, `_interactions_by_task`, `evaluation.harness.
build_evaluation_input`, `evaluation.policy_evaluation.evaluate_policy` --
all imported and reused UNCHANGED (several directly from
`experiments.run_multi`, never reimplemented here). `run_multi` itself is
not called directly because it has no path for a non-`Ranker` "model"
(`heuristic_top1`); this module's own loop performs the identical
per-world setup once, then evaluates all four policies against it
uniformly, which also avoids computing the (deterministic, but not free)
exposure reconstruction and reward-model fit twice.

heuristic_top1 IS A PSEUDO-MODEL, NEVER A NEW Ranker: `_heuristic_top1_
ranking_result` builds a `RankingResult` whose rank-1 candidate is
`simulator.exposure_policy.deterministic_heuristic_ranking`'s own #1 pick
(the SAME function `experiments/heuristic_similarity.py` already reuses
for an unrelated diagnostic) -- score = `-heuristic_rank`, mirroring
`models.b0_nearest.B0Nearest`'s own "negate so the harness's descending
sort reproduces an ascending convention" trick. This exists ONLY so
heuristic_top1 can be expressed through the EXISTING `evaluation.ips.
model_top1_at_rank1` target-policy machinery exactly like B0/B1/
naive_booking -- it is never registered in `models/`, never claims to
implement the `Ranker` protocol, and is used nowhere except this module.

TARGET RANK IS ALWAYS 1: every one of the four policies is evaluated
ONLY via `evaluation.ips.model_top1_at_rank1` (the existing default
`TargetPolicy`, unmodified, unparameterized) -- `target_rank > 1` is never
constructed or requested anywhere in this module.

ESTIMAND ALIGNMENT IS VERIFIED, NOT ASSUMED: `run_m12a_world` reads the
target actions the oracle is evaluated against DIRECTLY off
`PolicyEvaluationResult.ips.task_estimates` -- i.e. the EXACT `(task_id,
worker_id, target_rank)` triples `compute_ips`/`compute_snips`/`compute_dr`
themselves used internally -- never a separately-reconstructed list that
could silently drift from what the estimators actually evaluated. Every
`target_rank` read this way is asserted `== 1` before being passed to the
oracle.

GROUND TRUTH AND ESTIMATOR ARE COMPUTED INDEPENDENTLY, IN THAT ORDER:
`evaluate_policy` (the estimator) is called FIRST; `experiments.
policy_value_oracle.rank1_target_values` (the oracle) is called SECOND,
reading only the target actions `evaluate_policy`'s own output already
recorded -- never an `IPSEstimate`/`SNIPSEstimate`/`DREstimate` value, an
observed reward, or a propensity. The two results are compared only AFTER
both exist; nothing here ever feeds an estimator output back into the
oracle, and nothing here ever feeds the oracle's output into `evaluate_
policy`'s own computation.

EVALUATION SPLIT: TEST, matching `experiments/run_multi.py`'s own
documented, established convention (canonical-architecture.md Section 29:
"test-split exposures + ground truth cross into exposure evaluation") --
not re-derived or reconsidered here, simply followed.
"""

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from evaluation.funnel_metrics import GroundTruth, load_ground_truth
from evaluation.harness import RankingResult, build_evaluation_input, rank_candidates
from evaluation.ips import RewardKind, model_top1_at_rank1
from evaluation.policy_evaluation import PolicyEvaluationResult, evaluate_policy
from experiments.policy_value_oracle import rank1_target_values
from experiments.run_multi import (
    _interactions_by_task,
    build_world_reward_model,
    compute_world_actual_exposure,
)
from experiments.run_single import ObservableWorld, acquire_world, run_single, tasks_for_split
from simulator import candidate_filter
from simulator.exposure_policy import deterministic_heuristic_ranking

HEURISTIC_TOP1 = "heuristic_top1"

#: The exact four M12-A target policies (M12-A Section 3) -- never more,
#: never a deliberately constructed fifth policy.
TARGET_POLICY_NAMES = (HEURISTIC_TOP1, "b0", "b1", "naive_booking")


def _heuristic_top1_ranking_result(
    world: ObservableWorld,
    task_ids,
    taxonomy: dict,
    zones: dict,
    detour_factor: float,
    top_n: int,
) -> RankingResult:
    """
    A `RankingResult` over exactly `task_ids` whose rank-1 candidate on
    every task is `deterministic_heuristic_ranking`'s own #1 pick -- module
    docstring, "heuristic_top1 IS A PSEUDO-MODEL". `heuristic_rank` is
    already a unique 1..n integer per task (`deterministic_heuristic_
    ranking`'s own tie-break, `worker_id` ascending, guarantees no ties),
    so `score = -heuristic_rank` is a strict total order -- `rank_
    candidates`' own tie-break is never actually exercised here.
    """
    zone_centroid_map = candidate_filter.zone_centroids(zones)
    tasks_idx = world.tasks.set_index("task_id", drop=False)

    rows = []
    for task_id in task_ids:
        task = tasks_idx.loc[task_id]
        pool = candidate_filter.compute_candidate_pool(task, world.workers, taxonomy, zone_centroid_map, detour_factor)
        ranking = deterministic_heuristic_ranking(task, pool, taxonomy, zone_centroid_map, detour_factor)
        for _, row in ranking.iterrows():
            rows.append({"task_id": task_id, "worker_id": row["worker_id"], "score": -float(row["heuristic_rank"])})

    score_frame = pd.DataFrame(rows, columns=["task_id", "worker_id", "score"])
    return rank_candidates(score_frame, top_n=top_n)


@dataclass(frozen=True)
class PolicyValidationResult:
    """
    One (world, target policy)'s complete M12-A result: the estimator's
    full `PolicyEvaluationResult` (IPS/SNIPS/DR, unmodified), the
    independently-computed oracle true value (mean over the exact same
    evaluated tasks IPS's own `evaluated_count` covers -- module docstring,
    "ESTIMAND ALIGNMENT IS VERIFIED"), and the support diagnostics already
    exposed by the estimator infrastructure (never recomputed).
    """

    policy_name: str
    world_seed: int
    world_id: str
    reward_kind: RewardKind

    true_value_booking: float
    true_value_completion: float
    per_task_true_booking: dict
    per_task_true_completion: dict

    evaluated_count: int
    supported_count: int
    unsupported_count: int
    support_rate: float
    min_positive_propensity: float

    evaluation: PolicyEvaluationResult


def _true_values_for_evaluation(
    evaluation: PolicyEvaluationResult,
    world: ObservableWorld,
    ground_truth: GroundTruth,
    taxonomy: dict,
) -> tuple:
    """
    Read the target actions `evaluation.ips` (== `evaluation.snips`'s,
    `evaluation.dr`'s, by construction -- `evaluation.ips.py`'s own module
    docstring section 11) actually evaluated, assert every one is a
    rank-1 action, and compute the independent oracle value for exactly
    that set -- module docstring, "ESTIMAND ALIGNMENT IS VERIFIED".
    Returns `(true_value_booking, true_value_completion,
    per_task_true_booking, per_task_true_completion)`.
    """
    target_actions = []
    for task_estimate in evaluation.ips.task_estimates:
        if task_estimate.target_action is None:
            continue
        if task_estimate.target_action.target_rank != 1:
            raise ValueError(
                f"_true_values_for_evaluation: task {task_estimate.task_id!r} has target_rank "
                f"{task_estimate.target_action.target_rank!r} -- M12-A only ever evaluates target_rank=1"
            )
        target_actions.append((task_estimate.task_id, task_estimate.target_action.worker_id))

    oracle_values = rank1_target_values(target_actions, world, ground_truth, taxonomy)

    per_task_true_booking = {task_id: oracle_values[(task_id, worker_id)]["booking"] for task_id, worker_id in target_actions}
    per_task_true_completion = {task_id: oracle_values[(task_id, worker_id)]["completion"] for task_id, worker_id in target_actions}

    true_value_booking = float(np.mean(list(per_task_true_booking.values()))) if per_task_true_booking else float("nan")
    true_value_completion = float(np.mean(list(per_task_true_completion.values()))) if per_task_true_completion else float("nan")

    return true_value_booking, true_value_completion, per_task_true_booking, per_task_true_completion


def run_m12a_world(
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
) -> Mapping[str, PolicyValidationResult]:
    """
    The complete M12-A pipeline for one world: acquire the world and its
    ground truth once, reconstruct the exact historical actual-exposure
    event once (`compute_world_actual_exposure`, unmodified -- the SAME
    call `run_multi` makes), fit the DR reward model once
    (`build_world_reward_model`, unmodified), then evaluate all four
    target policies -- `heuristic_top1` plus every key in `model_configs`
    (expected: `"b0"`, `"b1"`, `"naive_booking"`) -- against the identical
    test-split exposures/interactions/reward model.

    `model_configs` keys other than `heuristic_top1` are passed straight
    to `experiments.run_single.run_single`, unmodified -- this function
    performs no model fitting or scoring logic of its own for those three.
    """
    world = acquire_world(
        world_seed, world_config, taxonomy, zones,
        ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
    )
    ground_truth = load_ground_truth(world.world_id, ground_truth_root=ground_truth_root)

    exposures_by_task = compute_world_actual_exposure(world, world_seed, taxonomy, zones, world_config)
    test_task_ids = list(tasks_for_split(world, "test")["task_id"])
    test_task_id_set = set(test_task_ids)
    test_exposures = {tid: exp for tid, exp in exposures_by_task.items() if tid in test_task_id_set}
    test_interactions_by_task = _interactions_by_task(world.interactions, test_task_id_set)

    reward_model, reward_model_feature_frame = build_world_reward_model(world, taxonomy, zones, world_config, world_seed)

    rankings = {
        HEURISTIC_TOP1: _heuristic_top1_ranking_result(
            world, test_task_ids, taxonomy, zones, world_config["detour_factor"], top_n,
        ),
    }
    for name, model_config in model_configs.items():
        run_result = run_single(
            world_seed=world_seed, world_config=world_config, taxonomy=taxonomy, zones=zones,
            model_config=model_config, ground_truth_root=ground_truth_root,
            observable_root=observable_root, cache_root=cache_root,
        )
        rankings[name] = rank_candidates(run_result.scores["test"], top_n)

    results = {}
    for policy_name, ranking in rankings.items():
        evaluation_input = build_evaluation_input(ranking, test_exposures, test_interactions_by_task)
        evaluation = evaluate_policy(
            evaluation_input,
            target_policy=model_top1_at_rank1,
            reward_kind=RewardKind.BOOKING,
            reward_model=reward_model,
            reward_model_feature_frame=reward_model_feature_frame,
        )

        true_value_booking, true_value_completion, per_task_booking, per_task_completion = _true_values_for_evaluation(
            evaluation, world, ground_truth, taxonomy,
        )

        evaluated_count = evaluation.ips.evaluated_count
        supported_count = evaluation.ips.supported_count
        unsupported_count = evaluation.ips.unsupported_count
        support_rate = (supported_count / evaluated_count) if evaluated_count else float("nan")
        positive_propensities = [t.propensity for t in evaluation.ips.task_estimates if t.propensity is not None]
        min_positive_propensity = min(positive_propensities) if positive_propensities else float("nan")

        results[policy_name] = PolicyValidationResult(
            policy_name=policy_name,
            world_seed=world_seed,
            world_id=world.world_id,
            reward_kind=RewardKind.BOOKING,
            true_value_booking=true_value_booking,
            true_value_completion=true_value_completion,
            per_task_true_booking=per_task_booking,
            per_task_true_completion=per_task_completion,
            evaluated_count=evaluated_count,
            supported_count=supported_count,
            unsupported_count=unsupported_count,
            support_rate=support_rate,
            min_positive_propensity=min_positive_propensity,
            evaluation=evaluation,
        )

    return results
