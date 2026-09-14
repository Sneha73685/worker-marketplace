"""
experiments/m14_softmax_logging_experiment.py

M14-B: a controlled comparison of two LOGGING policies -- baseline_v1
(epsilon=0.15) vs. the new, additive `simulator.exposure_policy.
softmax_top1_heuristic_fill` -- holding the underlying world AND every
target policy's own ranking/target-action completely fixed. This module
reuses, unmodified: `experiments.m13_logging_policy_experiment.
generate_epsilon_realization` (for the baseline condition),
`fit_epsilon_reward_model` (fully generic despite its name -- takes any
`interactions` frame, reused verbatim for BOTH conditions here),
`_heuristic_top1_ranking_result`/`HEURISTIC_TOP1` (M12-A), `experiments.
policy_value_oracle.rank1_target_values` (M12-A), `experiments.run_multi.
_interactions_by_task`, and the entire `evaluation.harness`/`evaluation.
ips`/`evaluation.dr`/`evaluation.policy_evaluation` stack. The ONLY new
generation-side logic is `simulator.exposure_policy.
generate_softmax_top1_exposure` (additive, M14-B's own simulator-layer
change) -- no estimator, oracle, or model code is modified anywhere.

===============================================================================
TARGET-POLICY FREEZING (the central methodological requirement)
===============================================================================

`run_m14b_world` computes every target policy's `RankingResult` -- via
`_heuristic_top1_ranking_result` for `heuristic_top1`, and `run_single` +
`rank_candidates` for `b0`/`b1`/`naive_booking` -- EXACTLY ONCE per world,
BEFORE either logging condition is generated. `run_single` trains M9 on
`world.interactions` (the canonical, persisted, byte-identical-to-
baseline_v1-epsilon=0.15 log -- see `experiments.m13_logging_policy_
experiment`'s own module docstring for the proof this reproduces the
identical historical event) -- this is the ONE and ONLY place M9 is ever
fit in this module. The resulting rankings (and hence every target
action) are then reused, byte-for-byte, for BOTH the baseline and softmax
conditions -- there is no code path in this module that could retrain M9,
refit B0/B1 (they are no-op-fit and stateless anyway), or otherwise let
the softmax treatment influence a target policy's own ranking. The
runtime assertion in the per-world loop (mirroring `experiments.m13_
logging_policy_experiment.run_m13b_world`'s own oracle-invariance check)
raises `AssertionError` immediately if the two conditions' `evaluation.ips.
task_estimates` ever disagree on a target action for the same (world,
target_policy) -- this can only happen from a genuine implementation
defect, since both conditions read `target_action` from the identical,
frozen `RankingResult`.

===============================================================================
TEMPERATURE: PRE-REGISTERED, OUTCOME-INDEPENDENT ENTROPY MATCHING
===============================================================================

`derive_temperature` chooses T so that the MEAN entropy of the softmax
top-1 distribution, over the fixed candidate-pool population (test-split
tasks across seeds 301-320), equals the MEAN entropy of baseline_v1's own
top-1 distribution (epsilon=0.15) over the SAME pool population --
computed via `scipy.optimize.brentq`, a deterministic, reproducible root
finder, using ONLY `simulator.exposure_policy.compute_rank_propensity`
(baseline) and `softmax_top1_probabilities` (softmax) -- both already
unmodified, existing formulas. NOTHING in this derivation reads
`world.interactions`, an `ActualExposure`, an `EvaluationInput`, or any
IPS/SNIPS/DR/oracle result -- it is computed once, before any estimator is
ever evaluated, from candidate-pool sizes alone.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from evaluation.funnel_metrics import load_ground_truth
from evaluation.harness import ActualExposure, RankingResult, build_evaluation_input, rank_candidates
from evaluation.ips import RewardKind, model_top1_at_rank1
from evaluation.policy_evaluation import PolicyEvaluationResult, evaluate_policy
from experiments.m12_estimator_validation import HEURISTIC_TOP1, _heuristic_top1_ranking_result
from experiments.m13_logging_policy_experiment import fit_epsilon_reward_model, generate_epsilon_realization
from experiments.policy_value_oracle import rank1_target_values
from experiments.run_multi import _interactions_by_task
from experiments.run_single import (
    ObservableWorld,
    acquire_world,
    build_split_feature_frame,
    fit_price_fallback_state,
    run_single,
    tasks_for_split,
)
from simulator import candidate_filter
from simulator.behavior_model import generate_behavior
from simulator.exposure_policy import (
    SOFTMAX_TOP1_POLICY_ID,
    compute_rank_propensity,
    deterministic_heuristic_ranking,
    generate_softmax_top1_exposure,
    softmax_top1_probabilities,
)
from simulator.replay import read_suitability

BASELINE_LOGGING_POLICY = "baseline_v1"
SOFTMAX_LOGGING_POLICY = SOFTMAX_TOP1_POLICY_ID
LOGGING_POLICIES = (BASELINE_LOGGING_POLICY, SOFTMAX_LOGGING_POLICY)

CANONICAL_EPSILON = 0.15  # never varied -- matches every M9-M13 milestone's own baseline_v1 condition

TARGET_POLICY_NAMES = (HEURISTIC_TOP1, "b0", "b1", "naive_booking")

HEURISTIC_RANK_BINS = (("rank_1", lambda h: h == 1), ("rank_2_3", lambda h: 2 <= h <= 3),
                        ("rank_4_5", lambda h: 4 <= h <= 5), ("rank_6_plus", lambda h: h >= 6))


# ---------------------------------------------------------------------------
# Temperature derivation -- pre-registered, deterministic, outcome-independent
# ---------------------------------------------------------------------------

def collect_test_split_pool_sizes(
    world_seeds: Sequence[int], world_config: dict, taxonomy: dict, zones: dict,
    ground_truth_root: str, observable_root: str, cache_root: str,
) -> list:
    """
    |W(q)| for every TEST-split task across `world_seeds` with a NON-EMPTY
    candidate pool, via `simulator.candidate_filter.compute_candidate_pool`
    (unmodified) -- the exact candidate-pool population the temperature
    derivation and the M14-B evaluation both operate over. Reads only
    already-acquired world tables; never touches exposure, interactions,
    or any outcome.

    A task with |W(q)|=0 contributes no row here -- neither baseline_v1's
    own `compute_rank_propensity` nor `softmax_top1_probabilities` is
    defined for an empty pool, matching the identical "no candidates, no
    target action" convention `evaluation.ips.model_rank_at_target_rank`
    already applies (such a task never has an identifiable target action
    anywhere in this pipeline, so it is correctly absent from the
    temperature-matching population too, not an omission).
    """
    detour_factor = world_config["detour_factor"]
    centroids = candidate_filter.zone_centroids(zones)
    pool_sizes = []
    for world_seed in world_seeds:
        world = acquire_world(
            world_seed, world_config, taxonomy, zones,
            ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
        )
        tasks_idx = world.tasks.set_index("task_id", drop=False)
        for task_id in tasks_for_split(world, "test")["task_id"]:
            task = tasks_idx.loc[task_id]
            pool = candidate_filter.compute_candidate_pool(task, world.workers, taxonomy, centroids, detour_factor)
            if len(pool) > 0:
                pool_sizes.append(len(pool))
    return pool_sizes


def _baseline_top1_probabilities(pool_size: int, epsilon: float) -> np.ndarray:
    """Baseline_v1's own top-1 categorical distribution over heuristic
    ranks 1..pool_size, using ONLY the existing, unmodified `compute_rank_
    propensity` -- never a new or re-derived formula."""
    return np.array([compute_rank_propensity(1, k, epsilon, pool_size) for k in range(1, pool_size + 1)])


def _entropy(probabilities: np.ndarray) -> float:
    p = probabilities[probabilities > 0]
    return float(-(p * np.log(p)).sum())


def mean_entropy_over_pools(pool_sizes: Sequence[int], probability_fn) -> float:
    return float(np.mean([_entropy(probability_fn(m)) for m in pool_sizes]))


@dataclass(frozen=True)
class TemperatureDerivation:
    temperature: float
    matching_criterion: str
    baseline_mean_entropy: float
    softmax_mean_entropy: float
    entropy_difference: float
    tolerance: float
    candidate_pool_count: int
    epsilon: float


def derive_temperature(
    pool_sizes: Sequence[int], *, epsilon: float = CANONICAL_EPSILON,
    tolerance: float = 1e-6, t_bounds: Tuple[float, float] = (1e-4, 1e4),
) -> TemperatureDerivation:
    """
    Pre-registered temperature derivation (module docstring). Finds T such
    that `mean_entropy_over_pools(pool_sizes, softmax_top1_probabilities(.,
    T)) == mean_entropy_over_pools(pool_sizes, baseline_v1's own top-1
    distribution at `epsilon`)`, via `scipy.optimize.brentq` (deterministic
    bisection-family root finder). Uses ONLY `pool_sizes` (candidate-pool
    population, computed before any exposure/interaction/outcome exists)
    and the two existing, unmodified probability formulas -- never an
    estimator result, an observed interaction, or a booking outcome.

    Raises `RuntimeError` if `t_bounds` does not bracket the target entropy
    (softmax entropy is monotonically increasing in T -- near-0 at
    `t_bounds[0]`, approaching the mean pool's own uniform-distribution
    ceiling at `t_bounds[1]` -- so a valid root should always exist for any
    epsilon in (0, 1) at these bounds; this is a genuine, loud failure
    mode, never silently substituted).
    """
    if not pool_sizes:
        raise ValueError("derive_temperature: pool_sizes must be non-empty")

    baseline_entropy = mean_entropy_over_pools(pool_sizes, lambda m: _baseline_top1_probabilities(m, epsilon))

    def softmax_entropy_at(temperature: float) -> float:
        return mean_entropy_over_pools(pool_sizes, lambda m: softmax_top1_probabilities(m, temperature))

    def objective(temperature: float) -> float:
        return softmax_entropy_at(temperature) - baseline_entropy

    t_low, t_high = t_bounds
    f_low, f_high = objective(t_low), objective(t_high)
    if f_low > 0 or f_high < 0:
        raise RuntimeError(
            f"derive_temperature: no valid T in bounds {t_bounds} brackets the target entropy "
            f"(baseline_mean_entropy={baseline_entropy:.6f}, softmax_entropy(t_low)={f_low + baseline_entropy:.6f}, "
            f"softmax_entropy(t_high)={f_high + baseline_entropy:.6f})"
        )

    temperature = float(brentq(objective, t_low, t_high, xtol=tolerance))
    achieved = softmax_entropy_at(temperature)

    return TemperatureDerivation(
        temperature=temperature,
        matching_criterion="mean top-1 entropy matched to baseline_v1 (epsilon=0.15) over the fixed test-split candidate-pool population",
        baseline_mean_entropy=baseline_entropy,
        softmax_mean_entropy=achieved,
        entropy_difference=achieved - baseline_entropy,
        tolerance=tolerance,
        candidate_pool_count=len(pool_sizes),
        epsilon=epsilon,
    )


# ---------------------------------------------------------------------------
# Softmax realization -- mirrors experiments.m13_logging_policy_experiment.
# generate_epsilon_realization exactly, substituting the new simulator
# generator for the baseline_v1 one.
# ---------------------------------------------------------------------------

def generate_softmax_realization(
    world: ObservableWorld, world_seed: int, taxonomy: dict, zones: dict,
    detour_factor: float, top_n: int, temperature: float,
    hidden_workers: pd.DataFrame, hidden_customers: pd.DataFrame, suitability: pd.DataFrame,
):
    """One fresh, in-memory softmax_top1_heuristic_fill exposure + behavior
    realization -- structurally identical to `generate_epsilon_realization`
    (M13-B), using `generate_softmax_top1_exposure` (new, additive,
    namespace (9,)) in place of `generate_exposure`. Never writes to disk,
    never touches `world.interactions`, never mutates `world`."""
    exposure_df = generate_softmax_top1_exposure(
        world_seed, world.tasks, world.workers, taxonomy, zones, detour_factor, temperature, top_n,
    )
    interactions_df, _draws = generate_behavior(
        world_seed, world.tasks, world.workers, hidden_workers, hidden_customers, suitability, exposure_df, taxonomy,
    )
    exposures_by_task = {}
    for task_id, group in exposure_df.groupby("task_id"):
        ordered = group.sort_values("rank_position", kind="mergesort")
        exposures_by_task[task_id] = ActualExposure(
            task_id=task_id, policy_id=SOFTMAX_LOGGING_POLICY,
            exposed_ranking=tuple(ordered["worker_id"]), exposure_records=group,
        )
    return exposures_by_task, interactions_df


# ---------------------------------------------------------------------------
# Heuristic-rank diagnostic bins
# ---------------------------------------------------------------------------

def heuristic_rank_bin(heuristic_rank: int) -> str:
    for label, predicate in HEURISTIC_RANK_BINS:
        if predicate(heuristic_rank):
            return label
    raise ValueError(f"heuristic_rank_bin: no bin matched heuristic_rank={heuristic_rank!r}")


# ---------------------------------------------------------------------------
# Per-world orchestration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class M14BConditionResult:
    world_seed: int
    world_id: str
    logging_policy: str
    temperature: float  # math.nan for baseline_v1
    target_policy: str
    oracle_value: float
    evaluated_count: int
    supported_count: int
    unsupported_count: int
    support_rate: float
    min_positive_propensity: float
    mean_target_propensity: float
    median_target_propensity: float
    per_task_heuristic_rank: Mapping[str, int]  # task_id -> target worker's heuristic_rank
    evaluation: PolicyEvaluationResult


def run_m14b_world(
    *,
    world_seed: int,
    world_config: dict,
    taxonomy: dict,
    zones: dict,
    model_configs: Mapping[str, dict],
    top_n: int,
    temperature: float,
    ground_truth_root: str,
    observable_root: str,
    cache_root: str,
) -> Mapping[Tuple[str, str], M14BConditionResult]:
    """
    The complete M14-B pipeline for one world. Target-policy rankings (and
    hence M9's own single fit) are computed ONCE, before either logging
    condition is generated -- module docstring, "TARGET-POLICY FREEZING".
    Returns `{(target_policy_name, logging_policy): M14BConditionResult}`.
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

    # --- Target-policy rankings: computed ONCE, epsilon/softmax-independent ---
    rankings: Mapping[str, RankingResult] = {
        HEURISTIC_TOP1: _heuristic_top1_ranking_result(world, test_task_ids, taxonomy, zones, detour_factor, top_n),
    }
    for name, model_config in model_configs.items():
        run_result = run_single(  # <-- THE ONE PLACE M9 IS EVER FIT FOR M14-B
            world_seed=world_seed, world_config=world_config, taxonomy=taxonomy, zones=zones,
            model_config=model_config, ground_truth_root=ground_truth_root,
            observable_root=observable_root, cache_root=cache_root,
        )
        rankings[name] = rank_candidates(run_result.scores["test"], top_n)

    # --- Oracle: computed ONCE per (world, target_policy), logging-independent ---
    target_actions_by_policy = {}
    heuristic_rank_by_policy_task = {}
    oracle_by_policy = {}
    for policy_name, ranking in rankings.items():
        target_actions = [
            (tr.task_id, tr.full_ranking[0].worker_id) for tr in ranking.task_rankings if tr.full_ranking
        ]
        target_actions_by_policy[policy_name] = target_actions
        oracle_by_policy[policy_name] = rank1_target_values(target_actions, world, ground_truth, taxonomy)

    # heuristic rank of each target worker, for the diagnostic breakdown
    zone_centroid_map = candidate_filter.zone_centroids(zones)
    tasks_idx = world.tasks.set_index("task_id", drop=False)
    heuristic_rank_cache = {}
    for policy_name, target_actions in target_actions_by_policy.items():
        per_task = {}
        for task_id, worker_id in target_actions:
            key = (task_id, worker_id)
            if key not in heuristic_rank_cache:
                task = tasks_idx.loc[task_id]
                pool = candidate_filter.compute_candidate_pool(task, world.workers, taxonomy, zone_centroid_map, detour_factor)
                heuristic = deterministic_heuristic_ranking(task, pool, taxonomy, zone_centroid_map, detour_factor)
                rank_by_worker = dict(zip(heuristic["worker_id"], heuristic["heuristic_rank"]))
                for w, h in rank_by_worker.items():
                    heuristic_rank_cache[(task_id, w)] = int(h)
            per_task[task_id] = heuristic_rank_cache[key]
        heuristic_rank_by_policy_task[policy_name] = per_task

    results = {}
    for logging_policy in LOGGING_POLICIES:
        if logging_policy == BASELINE_LOGGING_POLICY:
            exposures_by_task, interactions_realization = generate_epsilon_realization(
                world, world_seed, taxonomy, zones, detour_factor, top_n, CANONICAL_EPSILON,
                ground_truth.hidden_workers, ground_truth.hidden_customers, suitability_df,
            )
            condition_temperature = math.nan
        else:
            exposures_by_task, interactions_realization = generate_softmax_realization(
                world, world_seed, taxonomy, zones, detour_factor, top_n, temperature,
                ground_truth.hidden_workers, ground_truth.hidden_customers, suitability_df,
            )
            condition_temperature = temperature

        test_exposures = {tid: exp for tid, exp in exposures_by_task.items() if tid in test_task_id_set}
        test_interactions_by_task = _interactions_by_task(interactions_realization, test_task_id_set)

        reward_model = fit_epsilon_reward_model(
            world, taxonomy, zones, detour_factor, world_seed, interactions_realization, fitted_price_state,
        )

        for policy_name, ranking in rankings.items():
            evaluation_input = build_evaluation_input(ranking, test_exposures, test_interactions_by_task)
            evaluation = evaluate_policy(
                evaluation_input, target_policy=model_top1_at_rank1, reward_kind=RewardKind.BOOKING,
                reward_model=reward_model, reward_model_feature_frame=reward_model_feature_frame,
            )

            eval_target_actions = {
                (t.task_id, t.target_action.worker_id)
                for t in evaluation.ips.task_estimates if t.target_action is not None
            }
            if eval_target_actions != set(target_actions_by_policy[policy_name]):
                raise AssertionError(
                    f"run_m14b_world: logging_policy={logging_policy!r} changed the identified target actions "
                    f"for policy {policy_name!r} -- target-policy freezing requires target actions to depend "
                    "only on the frozen model ranking, never on the logging condition"
                )

            target_actions = target_actions_by_policy[policy_name]
            oracle_values = oracle_by_policy[policy_name]
            oracle_value = (
                float(np.mean([oracle_values[k]["booking"] for k in target_actions])) if target_actions else float("nan")
            )

            evaluated_count = evaluation.ips.evaluated_count
            supported_count = evaluation.ips.supported_count
            unsupported_count = evaluation.ips.unsupported_count
            support_rate = (supported_count / evaluated_count) if evaluated_count else float("nan")
            propensities = [t.propensity for t in evaluation.ips.task_estimates if t.propensity is not None]
            min_positive_propensity = min(propensities) if propensities else float("nan")
            mean_target_propensity = float(np.mean(propensities)) if propensities else float("nan")
            median_target_propensity = float(np.median(propensities)) if propensities else float("nan")

            results[(policy_name, logging_policy)] = M14BConditionResult(
                world_seed=world_seed, world_id=world.world_id, logging_policy=logging_policy,
                temperature=condition_temperature, target_policy=policy_name, oracle_value=oracle_value,
                evaluated_count=evaluated_count, supported_count=supported_count, unsupported_count=unsupported_count,
                support_rate=support_rate, min_positive_propensity=min_positive_propensity,
                mean_target_propensity=mean_target_propensity, median_target_propensity=median_target_propensity,
                per_task_heuristic_rank=heuristic_rank_by_policy_task[policy_name],
                evaluation=evaluation,
            )

    return results


# ---------------------------------------------------------------------------
# Result table / persistence
# ---------------------------------------------------------------------------

RESULT_TABLE_COLUMNS = (
    "world_seed", "world_id", "logging_policy", "temperature", "target_policy", "target_task_count",
    "oracle_value", "ips", "snips", "dr", "ips_error", "snips_error", "dr_error",
    "ips_abs_error", "snips_abs_error", "dr_abs_error",
    "support_rate", "ess", "max_weight", "mean_target_propensity", "median_target_propensity",
)


def result_table_row(result: M14BConditionResult) -> dict:
    ips, snips, dr = result.evaluation.ips, result.evaluation.snips, result.evaluation.dr
    dr_estimate = dr.estimate if dr is not None else float("nan")
    return {
        "world_seed": result.world_seed, "world_id": result.world_id, "logging_policy": result.logging_policy,
        "temperature": result.temperature, "target_policy": result.target_policy,
        "target_task_count": result.evaluated_count, "oracle_value": result.oracle_value,
        "ips": ips.estimate, "snips": snips.estimate, "dr": dr_estimate,
        "ips_error": ips.estimate - result.oracle_value, "snips_error": snips.estimate - result.oracle_value,
        "dr_error": dr_estimate - result.oracle_value,
        "ips_abs_error": abs(ips.estimate - result.oracle_value), "snips_abs_error": abs(snips.estimate - result.oracle_value),
        "dr_abs_error": abs(dr_estimate - result.oracle_value),
        "support_rate": result.support_rate, "ess": ips.effective_sample_size, "max_weight": ips.maximum_weight,
        "mean_target_propensity": result.mean_target_propensity, "median_target_propensity": result.median_target_propensity,
    }


def heuristic_rank_diagnostic_rows(results: Mapping[Tuple[str, str], M14BConditionResult]) -> list:
    """One row per (logging_policy, target_policy, heuristic_rank_bin):
    mean target propensity, mean inverse weight, realized support, and
    evaluated-task count within that bin -- pure reshaping of already-
    computed TaskIPSEstimate fields, no new estimator logic."""
    from collections import defaultdict

    buckets = defaultdict(list)  # (logging_policy, target_policy, bin) -> list of (propensity_or_None, weight_or_None, supported)
    for (target_policy, logging_policy), result in results.items():
        for t in result.evaluation.ips.task_estimates:
            if t.target_action is None:
                continue
            h = result.per_task_heuristic_rank.get(t.task_id)
            if h is None:
                continue
            key = (logging_policy, target_policy, heuristic_rank_bin(h))
            buckets[key].append((t.propensity, t.weight, t.supported))

    rows = []
    for (logging_policy, target_policy, bin_label), entries in buckets.items():
        n = len(entries)
        supported_entries = [(p, w) for p, w, s in entries if s]
        n_supported = len(supported_entries)
        propensities = [p for p, w in supported_entries if p is not None]
        weights = [w for p, w in supported_entries if w is not None]
        rows.append({
            "logging_policy": logging_policy, "target_policy": target_policy, "heuristic_rank_bin": bin_label,
            "n_evaluated": n, "n_supported": n_supported,
            "support_rate": (n_supported / n) if n else float("nan"),
            "mean_target_propensity": float(np.mean(propensities)) if propensities else float("nan"),
            "mean_inverse_weight": float(np.mean(weights)) if weights else float("nan"),
            "max_inverse_weight": float(np.max(weights)) if weights else float("nan"),
        })
    return rows


def write_m14b_result_tables(rows: Sequence[dict], diagnostic_rows: Sequence[dict], runs_root: str = "runs") -> Tuple[Path, Path]:
    """Persist the flat M14-B seed-level table and the heuristic-rank
    diagnostic table under `<runs_root>/m14_b/`. Never overwrites
    `data/observable/*`, `data/ground_truth/*`, `data/cache/worlds/*`, or
    any other `runs/<other_label>/` directory."""
    out_dir = Path(runs_root) / "m14_b"
    out_dir.mkdir(parents=True, exist_ok=True)

    table = pd.DataFrame(rows, columns=list(RESULT_TABLE_COLUMNS))
    table_path = out_dir / "seed_level_table.csv"
    table.to_csv(table_path, index=False)

    diag_columns = ("logging_policy", "target_policy", "heuristic_rank_bin", "n_evaluated", "n_supported",
                     "support_rate", "mean_target_propensity", "mean_inverse_weight", "max_inverse_weight")
    diag_table = pd.DataFrame(diagnostic_rows, columns=list(diag_columns))
    diag_path = out_dir / "heuristic_rank_diagnostics.csv"
    diag_table.to_csv(diag_path, index=False)

    return table_path, diag_path
