"""
experiments/m15_realization_replication_experiment.py

M15: a stochastic robustness/replication analysis of M14-B -- NOT a new
logging-policy intervention. For each of the same 20 fixed worlds and the
same two M14-B logging conditions (baseline_v1 epsilon=0.15; softmax_
top1_heuristic_fill T=0.608614, UNCHANGED, never re-derived), this module
generates R=10 independent stochastic exposure/behavior REALIZATIONS per
(world, logging_policy) -- holding the hidden world, every target policy's
own ranking, and the exact analytical oracle completely fixed -- to
determine whether M14-B's single-realization-per-world result persists
under independent stochastic draws of the same world.

===============================================================================
CANONICAL REALIZATION CONTINUITY (realization_id == 1)
===============================================================================

`realization_id == 1` is NOT processed through any new M15 machinery. It
delegates directly to the EXISTING, UNMODIFIED M13-B/M14-B functions --
`experiments.m13_logging_policy_experiment.generate_epsilon_realization`
(baseline_v1) and `experiments.m14_softmax_logging_experiment.
generate_softmax_realization` (softmax) -- both of which internally call
`simulator.exposure_policy.generate_exposure`/`generate_softmax_top1_
exposure` (namespaces `(7,)`/`(9,)`, untouched) and `simulator.
behavior_model.generate_behavior` (namespace `(8,)`, untouched). This is a
HARD requirement, not an approximation: `simulator.replay.
KeyedReplayDrawSource`'s own namespace `(1000, task_id, worker_id, stage)`
is a STRUCTURALLY DIFFERENT RNG derivation from `generate_behavior`'s
sequential `(8,)`-namespace stream, so no pseudo-seed formula could ever
reproduce M14-B's own canonical numbers through the new replication
machinery below -- realization_id==1 must, and does, use the original
functions verbatim. This is verified by a dedicated test comparing
realization_id==1's own result table row against a direct, independent
call to the M14-B pipeline.

===============================================================================
REALIZATION_ID >= 2: NEW, ADDITIVE MACHINERY
===============================================================================

EXPOSURE: `simulator.exposure_policy.generate_exposure_realization`/
`generate_softmax_top1_exposure_realization` (M15, additive, new
namespaces `(10,)`/`(11,)` each further keyed by `realization_id`) --
reuse `apply_exposure_policy`/`apply_softmax_top1_heuristic_fill_policy`
per task, UNMODIFIED. Exposure randomness is INDEPENDENT between the two
logging policies and between realization IDs, always -- there is no
meaningful shared random primitive between baseline_v1's branch-selection-
then-permutation mechanism and softmax's categorical-over-heuristic-rank
mechanism, so no coupling is attempted here (M15 audit's own conclusion).

BEHAVIOR: `generate_behavior_realization` below reuses `simulator.replay.
replay_funnel`/`KeyedReplayDrawSource` and `experiments.run_single.
build_replay_hidden_state_bundle`, ALL UNMODIFIED -- no new simulator code
was needed for the behavior side at all (the M15 audit's central
cost-reduction finding). It is keyed by a realization-specific PSEUDO-SEED
(`m15_behavior_pseudo_seed`, NEVER the true `world_seed`, NEVER passed to
`acquire_world`) that depends on `(world_seed, realization_id)` ONLY --
never on logging policy. This is the deliberate, documented
COMMON-RANDOM-NUMBER coupling: `KeyedReplayDrawSource`'s own namespace
never includes rank or policy identity, so any candidate shown under BOTH
logging policies at the same realization_id draws from the IDENTICAL
underlying per-stage stream -- the same candidate's same latent conversion
propensity, queried under two different exposure contexts.

PRECISE SCOPE, VERIFIED EMPIRICALLY, INCLUDING A CASE THAT INITIALLY LOOKED
LIKE A BUG (it was not -- see below): examination/view/contact are
independent per candidate and NEVER rank-gated by competitors
(`run_cascade`'s own documented design), so a shared candidate at the SAME
rank_position under both policies is PROVEN, by direct real-world
comparison, to realize an IDENTICAL outcome THROUGH THE CONTACT STAGE
(`min(funnel_depth, 2)` -- "was this candidate examined/viewed/contacted"
-- identical in every case checked). BOOKING (funnel_depth 3+) is
DIFFERENT: it is decided in a SEPARATE, COMPETITIVE pass over contacted
candidates in ascending rank order, stopping at the first success
(`run_cascade`'s own documented design, unchanged since M9). A shared,
same-rank candidate's own contact-stage draw is guaranteed identical, but
WHETHER that candidate's booking_decision draw is even reached depends on
whether every contacted candidate ranked AHEAD of it (positions 1..r-1)
already won -- and the SET of who occupies those earlier ranks generally
DIFFERS between the two policies (only this one candidate's own rank is
matched, not the identities ranked ahead of it). So `funnel_depth` CAN
legitimately differ even for a same-rank shared candidate with an
identical own draw -- this was verified directly (a real, reproduced
`4` vs. `2` divergence on a small fixture, traced to exactly this
competitive-gating mechanism, not a bug in the pseudo-seed derivation).
The CORRECT, PROVEN claim is: identical through contact
(`min(funnel_depth, 2)`); booking-stage-and-beyond is coupled at the
per-candidate DRAW level but not guaranteed at the OUTCOME level, because
of competitive gating by (possibly different) higher-ranked contacted
competitors. A shared candidate whose rank_position DIFFERS between the
two policies will generally realize a different outcome even earlier
(examination/view probabilities are themselves rank-dependent). This must
be described as "independent exposure realizations with behavior-side
common-random-number coupling of per-candidate draws at matched
realization IDs, exact through the contact stage" -- never as fully
matched replications, and never as guaranteeing identical booking
outcomes.

===============================================================================
TARGET-POLICY FREEZING (unchanged discipline from M12-A/M13-B/M14-B)
===============================================================================

`run_m15_world` computes every target policy's `RankingResult` -- via
`_heuristic_top1_ranking_result` for `heuristic_top1`, and `run_single` +
`rank_candidates` for `b0`/`b1`/`naive_booking` -- EXACTLY ONCE per world,
strictly BEFORE the realization x logging-policy loop. `run_single`
(unmodified) trains M9 on `world.interactions` (the canonical, persisted
log -- identical to realization_id==1's own baseline_v1 exposure/
behavior). This is the ONE and ONLY place M9 is ever fit in this module;
nothing inside the realization loop can retrain it. The runtime assertion
inside that loop (mirroring M13-B's/M14-B's own oracle-invariance and
target-action-identity checks) raises `AssertionError` immediately if any
realization/logging-policy cell's `evaluation.ips.task_estimates` ever
disagrees with the frozen target-action set.

===============================================================================
ORACLE
===============================================================================

Computed exactly once per `(world, target_policy)`, via `experiments.
policy_value_oracle.rank1_target_values` (unmodified) -- reused across
every realization x logging-policy cell. Structurally cannot depend on
realization (it reads only world/ground-truth/target-action, never
exposure or interactions), verified both by construction and by a runtime
assertion plus a dedicated test.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from evaluation.funnel_metrics import load_ground_truth
from evaluation.harness import ActualExposure, RankingResult, build_evaluation_input, rank_candidates
from evaluation.ips import RewardKind, model_top1_at_rank1
from evaluation.policy_evaluation import PolicyEvaluationResult, evaluate_policy
from experiments.m12_estimator_validation import HEURISTIC_TOP1, _heuristic_top1_ranking_result
from experiments.m13_logging_policy_experiment import (
    _actual_exposures_from_generated,
    fit_epsilon_reward_model,
    generate_epsilon_realization,
)
from experiments.m14_softmax_logging_experiment import (
    BASELINE_LOGGING_POLICY,
    CANONICAL_EPSILON,
    LOGGING_POLICIES,
    SOFTMAX_LOGGING_POLICY,
    generate_softmax_realization,
    heuristic_rank_bin,
)
from experiments.policy_value_oracle import rank1_target_values
from experiments.run_multi import _interactions_by_task
from experiments.run_single import (
    ObservableWorld,
    acquire_world,
    build_replay_hidden_state_bundle,
    build_split_feature_frame,
    fit_price_fallback_state,
    run_single,
    tasks_for_split,
)
from simulator import candidate_filter
from simulator.behavior_model import INTERACTION_COLUMNS
from simulator.exposure_policy import (
    deterministic_heuristic_ranking,
    generate_exposure_realization,
    generate_softmax_top1_exposure_realization,
)
from simulator.replay import KeyedReplayDrawSource, read_suitability, replay_funnel

#: Realization IDs for the M15 design -- 1 is the canonical M14-B
#: realization (delegated, never regenerated); 2-10 are new, independent
#: draws. Never interpret any of these as a world_seed.
REALIZATION_IDS: Tuple[int, ...] = tuple(range(1, 11))

#: Never re-derived. Recorded verbatim in every result row for provenance.
CANONICAL_TEMPERATURE = 0.608614

#: Pseudo-seed family for M15's behavior-realization replication
#: (realization_id >= 2 only). Deliberately far outside the range of any
#: real world_seed ever used in this project (documented seeds are small
#: integers, e.g. 0-999-ish) so it can never collide with
#: `KeyedReplayDrawSource`'s own (1000, task_id, worker_id, stage)
#: namespace as used by any OTHER, real world's replay/DR machinery.
M15_BEHAVIOR_PSEUDO_SEED_OFFSET = 900_000_000


def m15_behavior_pseudo_seed(world_seed: int, realization_id: int) -> int:
    """
    Deterministic pseudo-seed for M15's behavior-realization replication:
    `900_000_000 + world_seed * 1000 + realization_id`. NEVER a real
    world_seed, NEVER passed to `acquire_world`. Injective in
    `(world_seed, realization_id)` for `realization_id` in a small range
    (module docstring "BEHAVIOR"), so distinct `(world_seed,
    realization_id)` pairs always get distinct pseudo-seeds, while the
    SAME pair always reproduces the identical value -- the deterministic
    identity the module docstring's "COMMON-RANDOM-NUMBER" coupling
    depends on. Depends only on `(world_seed, realization_id)`, never on
    logging policy -- this is what makes the coupling across baseline_v1
    and softmax, at a matched realization_id, exact.
    """
    if not isinstance(realization_id, int) or isinstance(realization_id, bool) or realization_id < 2:
        raise ValueError(f"m15_behavior_pseudo_seed: realization_id must be an integer >= 2, got {realization_id!r}")
    return M15_BEHAVIOR_PSEUDO_SEED_OFFSET + world_seed * 1000 + realization_id


def generate_behavior_realization(
    world_seed: int,
    realization_id: int,
    exposures_by_task: Mapping[str, ActualExposure],
    world: ObservableWorld,
    ground_truth,
    taxonomy: dict,
) -> pd.DataFrame:
    """
    Behavior realization for `realization_id >= 2` -- module docstring,
    "BEHAVIOR". Reuses `simulator.replay.replay_funnel`/
    `KeyedReplayDrawSource` and `experiments.run_single.build_replay_
    hidden_state_bundle`, ALL UNMODIFIED; no cascade/probability logic is
    reimplemented. Assembles `replay_funnel`'s per-task output into the
    exact `INTERACTION_COLUMNS` shape `simulator.behavior_model.
    generate_behavior` itself produces, mirroring that function's own
    field-by-field assembly.

    A task whose exposure realization has an empty `exposed_ranking`
    contributes no rows (mirrors `generate_behavior`'s own "only shown
    workers ever receive interaction rows" discipline).
    """
    pseudo_seed = m15_behavior_pseudo_seed(world_seed, realization_id)
    tasks_idx = world.tasks.set_index("task_id", drop=False)

    all_interactions = []
    interaction_counter = 0
    total_shown = sum(len(exp.exposed_ranking) for exp in exposures_by_task.values())
    id_width = max(6, len(str(total_shown or 1)))

    for task_id, exposure in exposures_by_task.items():
        shown_worker_ids = list(exposure.exposed_ranking)
        if not shown_worker_ids:
            continue
        task_row = tasks_idx.loc[task_id]
        bundle = build_replay_hidden_state_bundle(task_row, shown_worker_ids, world, ground_truth, taxonomy)
        rng = KeyedReplayDrawSource(pseudo_seed, task_id)
        outcome = replay_funnel(shown_worker_ids, bundle, rng)

        for row in outcome["interactions"]:
            interaction_counter += 1
            all_interactions.append({
                "interaction_id": f"m15_interaction_{interaction_counter:0{id_width}d}",
                "task_id": task_id,
                "worker_id": row["worker_id"],
                "rank_position": row["rank_position"],
                "funnel_depth": row["funnel_depth"],
                "booking_outcome": row["booking_outcome"],
                "rating": row["rating"],
                "viewed_at": row["viewed_at"],
                "contacted_at": row["contacted_at"],
                "booked_at": row["booked_at"],
                "completed_at": row["completed_at"],
                "policy_id": exposure.policy_id,
            })

    return pd.DataFrame(all_interactions, columns=INTERACTION_COLUMNS)


# ---------------------------------------------------------------------------
# Per-world orchestration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class M15ConditionResult:
    world_seed: int
    world_id: str
    realization_id: int
    logging_policy: str
    temperature: float
    target_policy: str
    oracle_value: float
    evaluated_count: int
    supported_count: int
    unsupported_count: int
    support_rate: float
    min_positive_propensity: float
    mean_target_propensity: float
    median_target_propensity: float
    per_task_heuristic_rank: Mapping[str, int]
    evaluation: PolicyEvaluationResult


def run_m15_world(
    *,
    world_seed: int,
    world_config: dict,
    taxonomy: dict,
    zones: dict,
    model_configs: Mapping[str, dict],
    top_n: int,
    temperature: float = CANONICAL_TEMPERATURE,
    ground_truth_root: str,
    observable_root: str,
    cache_root: str,
    realization_ids: Sequence[int] = REALIZATION_IDS,
) -> Mapping[Tuple[str, str, int], M15ConditionResult]:
    """
    The complete M15 pipeline for one world. World acquisition, M9's one
    fit, every target policy's ranking, and the oracle are all computed
    ONCE, strictly before the `realization_ids x LOGGING_POLICIES` loop --
    module docstring, "TARGET-POLICY FREEZING"/"ORACLE". Returns
    `{(target_policy_name, logging_policy, realization_id):
    M15ConditionResult}`.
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

    # --- Target-policy rankings: computed ONCE, realization/logging-independent ---
    rankings: Mapping[str, RankingResult] = {
        HEURISTIC_TOP1: _heuristic_top1_ranking_result(world, test_task_ids, taxonomy, zones, detour_factor, top_n),
    }
    for name, model_config in model_configs.items():
        run_result = run_single(  # <-- THE ONE PLACE M9 IS EVER FIT FOR M15
            world_seed=world_seed, world_config=world_config, taxonomy=taxonomy, zones=zones,
            model_config=model_config, ground_truth_root=ground_truth_root,
            observable_root=observable_root, cache_root=cache_root,
        )
        rankings[name] = rank_candidates(run_result.scores["test"], top_n)

    # --- Oracle: computed ONCE per (world, target_policy) ---
    target_actions_by_policy = {}
    oracle_by_policy = {}
    for policy_name, ranking in rankings.items():
        target_actions = [
            (tr.task_id, tr.full_ranking[0].worker_id) for tr in ranking.task_rankings if tr.full_ranking
        ]
        target_actions_by_policy[policy_name] = target_actions
        oracle_by_policy[policy_name] = rank1_target_values(target_actions, world, ground_truth, taxonomy)

    # heuristic rank of each target worker (diagnostic breakdown) -- computed once
    zone_centroid_map = candidate_filter.zone_centroids(zones)
    tasks_idx = world.tasks.set_index("task_id", drop=False)
    heuristic_rank_cache = {}
    heuristic_rank_by_policy_task = {}
    for policy_name, target_actions in target_actions_by_policy.items():
        per_task = {}
        for task_id, worker_id in target_actions:
            key = (task_id, worker_id)
            if key not in heuristic_rank_cache:
                task = tasks_idx.loc[task_id]
                pool = candidate_filter.compute_candidate_pool(task, world.workers, taxonomy, zone_centroid_map, detour_factor)
                heuristic = deterministic_heuristic_ranking(task, pool, taxonomy, zone_centroid_map, detour_factor)
                for w, h in zip(heuristic["worker_id"], heuristic["heuristic_rank"]):
                    heuristic_rank_cache[(task_id, w)] = int(h)
            per_task[task_id] = heuristic_rank_cache[key]
        heuristic_rank_by_policy_task[policy_name] = per_task

    results = {}
    for realization_id in realization_ids:
        for logging_policy in LOGGING_POLICIES:
            if realization_id == 1:
                if logging_policy == BASELINE_LOGGING_POLICY:
                    exposures_by_task, interactions_realization = generate_epsilon_realization(
                        world, world_seed, taxonomy, zones, detour_factor, top_n, CANONICAL_EPSILON,
                        ground_truth.hidden_workers, ground_truth.hidden_customers, suitability_df,
                    )
                else:
                    exposures_by_task, interactions_realization = generate_softmax_realization(
                        world, world_seed, taxonomy, zones, detour_factor, top_n, temperature,
                        ground_truth.hidden_workers, ground_truth.hidden_customers, suitability_df,
                    )
            else:
                if logging_policy == BASELINE_LOGGING_POLICY:
                    exposure_df = generate_exposure_realization(
                        world_seed, realization_id, world.tasks, world.workers, taxonomy, zones,
                        detour_factor, CANONICAL_EPSILON, top_n,
                    )
                    exposures_by_task = _actual_exposures_from_generated(exposure_df, BASELINE_LOGGING_POLICY)
                else:
                    exposure_df = generate_softmax_top1_exposure_realization(
                        world_seed, realization_id, world.tasks, world.workers, taxonomy, zones,
                        detour_factor, temperature, top_n,
                    )
                    exposures_by_task = _actual_exposures_from_generated(exposure_df, SOFTMAX_LOGGING_POLICY)
                interactions_realization = generate_behavior_realization(
                    world_seed, realization_id, exposures_by_task, world, ground_truth, taxonomy,
                )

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
                        f"run_m15_world: realization_id={realization_id} logging_policy={logging_policy!r} "
                        f"changed the identified target actions for policy {policy_name!r} -- target-policy "
                        "freezing requires target actions to depend only on the frozen model ranking, never "
                        "on the realization or logging condition"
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

                results[(policy_name, logging_policy, realization_id)] = M15ConditionResult(
                    world_seed=world_seed, world_id=world.world_id, realization_id=realization_id,
                    logging_policy=logging_policy, temperature=(temperature if logging_policy == SOFTMAX_LOGGING_POLICY else math.nan),
                    target_policy=policy_name, oracle_value=oracle_value,
                    evaluated_count=evaluated_count, supported_count=supported_count, unsupported_count=unsupported_count,
                    support_rate=support_rate, min_positive_propensity=min_positive_propensity,
                    mean_target_propensity=mean_target_propensity, median_target_propensity=median_target_propensity,
                    per_task_heuristic_rank=heuristic_rank_by_policy_task[policy_name],
                    evaluation=evaluation,
                )

    return results


# ---------------------------------------------------------------------------
# Result tables / persistence
# ---------------------------------------------------------------------------

RESULT_TABLE_COLUMNS = (
    "world_seed", "world_id", "realization_id", "logging_policy", "temperature", "target_policy",
    "target_rank", "reward_kind", "target_task_count", "oracle_value",
    "ips", "snips", "dr", "ips_error", "snips_error", "dr_error",
    "ips_abs_error", "snips_abs_error", "dr_abs_error",
    "support_rate", "ess", "max_weight", "mean_target_propensity", "median_target_propensity",
    "realization_provenance",
)


def _realization_provenance(logging_policy: str, realization_id: int) -> str:
    if realization_id == 1:
        return "canonical_m14b_realization (delegated to experiments.m13_logging_policy_experiment/m14_softmax_logging_experiment, unmodified)"
    namespace = "(10,realization_id)" if logging_policy == BASELINE_LOGGING_POLICY else "(11,realization_id)"
    return (
        f"m15_replication: exposure_namespace={namespace}; "
        f"behavior_pseudo_seed=900000000+world_seed*1000+realization_id (shared across logging policies at this realization_id)"
    )


def result_table_row(result: M15ConditionResult) -> dict:
    ips, snips, dr = result.evaluation.ips, result.evaluation.snips, result.evaluation.dr
    dr_estimate = dr.estimate if dr is not None else float("nan")
    return {
        "world_seed": result.world_seed, "world_id": result.world_id, "realization_id": result.realization_id,
        "logging_policy": result.logging_policy, "temperature": result.temperature, "target_policy": result.target_policy,
        "target_rank": 1, "reward_kind": "booking",
        "target_task_count": result.evaluated_count, "oracle_value": result.oracle_value,
        "ips": ips.estimate, "snips": snips.estimate, "dr": dr_estimate,
        "ips_error": ips.estimate - result.oracle_value, "snips_error": snips.estimate - result.oracle_value,
        "dr_error": dr_estimate - result.oracle_value,
        "ips_abs_error": abs(ips.estimate - result.oracle_value), "snips_abs_error": abs(snips.estimate - result.oracle_value),
        "dr_abs_error": abs(dr_estimate - result.oracle_value),
        "support_rate": result.support_rate, "ess": ips.effective_sample_size, "max_weight": ips.maximum_weight,
        "mean_target_propensity": result.mean_target_propensity, "median_target_propensity": result.median_target_propensity,
        "realization_provenance": _realization_provenance(result.logging_policy, result.realization_id),
    }


WORLD_LEVEL_TABLE_COLUMNS = (
    "world_seed", "world_id", "target_policy", "logging_policy", "n_realizations",
    "mean_ips", "sd_ips", "mean_snips", "sd_snips", "mean_dr", "sd_dr",
    "mean_ips_signed_error", "sd_ips_signed_error",
    "mean_snips_signed_error", "sd_snips_signed_error",
    "mean_dr_signed_error", "sd_dr_signed_error",
    "mean_ips_abs_error", "sd_ips_abs_error",
    "mean_snips_abs_error", "sd_snips_abs_error",
    "mean_dr_abs_error", "sd_dr_abs_error",
    "mean_support_rate", "sd_support_rate", "mean_ess", "sd_ess", "mean_max_weight", "sd_max_weight",
)


def _sample_sd(series: pd.Series) -> float:
    return float(series.std(ddof=1)) if len(series) >= 2 else float("nan")


def aggregate_world_level(rows: Sequence[dict]) -> pd.DataFrame:
    """One row per (world_seed, target_policy, logging_policy), aggregating
    across every realization -- pure reshaping of already-computed
    `result_table_row` outputs, no new estimator computation."""
    df = pd.DataFrame(rows)
    records = []
    for (world_seed, world_id, target_policy, logging_policy), g in df.groupby(
        ["world_seed", "world_id", "target_policy", "logging_policy"], sort=False,
    ):
        records.append({
            "world_seed": world_seed, "world_id": world_id, "target_policy": target_policy,
            "logging_policy": logging_policy, "n_realizations": len(g),
            "mean_ips": g["ips"].mean(), "sd_ips": _sample_sd(g["ips"]),
            "mean_snips": g["snips"].mean(), "sd_snips": _sample_sd(g["snips"]),
            "mean_dr": g["dr"].mean(), "sd_dr": _sample_sd(g["dr"]),
            "mean_ips_signed_error": g["ips_error"].mean(), "sd_ips_signed_error": _sample_sd(g["ips_error"]),
            "mean_snips_signed_error": g["snips_error"].mean(), "sd_snips_signed_error": _sample_sd(g["snips_error"]),
            "mean_dr_signed_error": g["dr_error"].mean(), "sd_dr_signed_error": _sample_sd(g["dr_error"]),
            "mean_ips_abs_error": g["ips_abs_error"].mean(), "sd_ips_abs_error": _sample_sd(g["ips_abs_error"]),
            "mean_snips_abs_error": g["snips_abs_error"].mean(), "sd_snips_abs_error": _sample_sd(g["snips_abs_error"]),
            "mean_dr_abs_error": g["dr_abs_error"].mean(), "sd_dr_abs_error": _sample_sd(g["dr_abs_error"]),
            "mean_support_rate": g["support_rate"].mean(), "sd_support_rate": _sample_sd(g["support_rate"]),
            "mean_ess": g["ess"].mean(), "sd_ess": _sample_sd(g["ess"]),
            "mean_max_weight": g["max_weight"].mean(), "sd_max_weight": _sample_sd(g["max_weight"]),
        })
    return pd.DataFrame(records, columns=WORLD_LEVEL_TABLE_COLUMNS)


def heuristic_rank_diagnostic_rows(results: Mapping[Tuple[str, str, int], M15ConditionResult]) -> list:
    """One row per (world_seed, realization_id, logging_policy, target_policy,
    heuristic_rank_bin) -- mirrors M14-B's own diagnostic exactly, extended
    by the realization dimension. Pure reshaping of already-computed
    TaskIPSEstimate fields."""
    from collections import defaultdict

    buckets = defaultdict(list)
    for (target_policy, logging_policy, realization_id), result in results.items():
        for t in result.evaluation.ips.task_estimates:
            if t.target_action is None:
                continue
            h = result.per_task_heuristic_rank.get(t.task_id)
            if h is None:
                continue
            key = (result.world_seed, realization_id, logging_policy, target_policy, heuristic_rank_bin(h))
            buckets[key].append((t.propensity, t.weight, t.supported))

    rows = []
    for (world_seed, realization_id, logging_policy, target_policy, bin_label), entries in buckets.items():
        n = len(entries)
        supported_entries = [(p, w) for p, w, s in entries if s]
        n_supported = len(supported_entries)
        propensities = [p for p, w in supported_entries if p is not None]
        weights = [w for p, w in supported_entries if w is not None]
        rows.append({
            "world_seed": world_seed, "realization_id": realization_id, "logging_policy": logging_policy,
            "target_policy": target_policy, "heuristic_rank_bin": bin_label,
            "n_evaluated": n, "n_supported": n_supported,
            "support_rate": (n_supported / n) if n else float("nan"),
            "mean_target_propensity": float(np.mean(propensities)) if propensities else float("nan"),
            "mean_inverse_weight": float(np.mean(weights)) if weights else float("nan"),
            "max_inverse_weight": float(np.max(weights)) if weights else float("nan"),
        })
    return rows


def write_m15_result_tables(
    rows: Sequence[dict], world_level_df: pd.DataFrame, diagnostic_rows: Sequence[dict], runs_root: str = "runs",
) -> Tuple[Path, Path, Path]:
    """Persist the three M15 tables under `<runs_root>/m15/`. Never
    overwrites `data/observable/*`, `data/ground_truth/*`, `data/cache/
    worlds/*`, or any other `runs/<other_label>/` directory. No raw
    exposure/interaction tables are persisted -- fully reproducible from
    `(world_seed, realization_id, logging_policy)` given the deterministic
    RNG design documented in `realization_provenance`."""
    out_dir = Path(runs_root) / "m15"
    out_dir.mkdir(parents=True, exist_ok=True)

    table = pd.DataFrame(rows, columns=list(RESULT_TABLE_COLUMNS))
    table_path = out_dir / "seed_level_table.csv"
    table.to_csv(table_path, index=False)

    world_level_path = out_dir / "world_level_table.csv"
    world_level_df.to_csv(world_level_path, index=False)

    diag_columns = ("world_seed", "realization_id", "logging_policy", "target_policy", "heuristic_rank_bin",
                     "n_evaluated", "n_supported", "support_rate", "mean_target_propensity",
                     "mean_inverse_weight", "max_inverse_weight")
    diag_df = pd.DataFrame(diagnostic_rows, columns=list(diag_columns))
    diag_path = out_dir / "heuristic_rank_diagnostics.csv"
    diag_df.to_csv(diag_path, index=False)

    return table_path, world_level_path, diag_path
