"""
experiments/heuristic_similarity.py

M9 scientific-validation follow-up: a small, DESCRIPTIVE diagnostic
answering "how similar is a model's ranking to the DETERMINISTIC portion
of baseline_v1's own heuristic ranking" -- deliberately a DIFFERENT
question from the one `evaluation.exposure_metrics.ExposureMetrics.rates.
model_shown_exposure_rate`/`.mean_rank_displacement` already answer (those
compare a model's ranking against ACTUAL, EPSILON-RANDOMIZED historical
exposure -- see "THREE DISTINCT QUANTITIES" below). The first M9 real
experiment used those two existing diagnostics as if they measured
similarity to the deterministic heuristic; they do not, and this module
exists to provide the diagnostic that actually does, without touching
either of them.

Lives in `experiments/`, not `evaluation/`, for the exact same reason
`experiments/run_single.py`'s own `compute_actual_exposure` and
`experiments/run_multi.py`'s own `compute_world_actual_exposure` do: it
needs `simulator.exposure_policy.deterministic_heuristic_ranking` and
`simulator.candidate_filter.compute_candidate_pool` directly, and
`evaluation/` is mechanically forbidden from importing either
(`tests/test_no_leakage_imports.py`'s `FORBIDDEN_FOR_EVALUATION` --
`simulator.replay` is the only sanctioned evaluation-side back-edge). This
module is pure orchestration/diagnostic, structurally mirroring
`compute_world_actual_exposure` without modifying that function or its
file at all.

===============================================================================
THREE DISTINCT QUANTITIES -- NEVER CONFLATED
===============================================================================

A. DETERMINISTIC LOGGING-POLICY RANKING -- what `baseline_v1`'s own
   `(1 - epsilon)` branch would rank, over the COMPLETE candidate pool
   W(q), computed by `simulator.exposure_policy.
   deterministic_heuristic_ranking` -- pure, no RNG parameter, structurally
   incapable of consuming randomness (module's own docstring: "no RNG
   parameter at all"). This is quantity A, and the one this module
   compares against.

B. ACTUAL HISTORICAL EXPOSURE -- what `baseline_v1` ACTUALLY showed,
   after its epsilon-uniform branch mixes in
   (`simulator.exposure_policy.apply_exposure_policy`'s own output,
   already reconstructed once per `world_seed` by
   `experiments.run_multi.compute_world_actual_exposure`).
   `ExposureMetrics.rates.model_shown_exposure_rate`/
   `.mean_rank_displacement` compare a model's ranking against THIS
   quantity, B -- not A. This module never touches B: it never reads
   `world.interactions`, never reads exposure/propensity, never
   constructs or consumes an `ActualExposure`.

C. MODEL RANKING -- what B0/B1/naive_booking would rank
   (`evaluation.harness.RankingResult`, already computed by
   `rank_candidates`).

THE DIAGNOSTIC THIS MODULE COMPUTES IS **C vs. A** -- direct similarity to
the deterministic heuristic, independent of epsilon-random exposure
entirely (A never touches epsilon or any RNG at all, so this diagnostic's
value cannot be affected by which epsilon-branch draw happened to occur
for any task). It is not a replacement for exposure_metrics' own C-vs-B
diagnostics, which remain unchanged and still answer a different,
equally legitimate question.

===============================================================================
WHAT THIS IS NOT
===============================================================================

Not a policy-value estimator: no reward, no propensity weighting, no
counterfactual anything, no IPS/SNIPS/DR involvement of any kind. Not a
causal claim. Not an inferential/significance procedure -- purely
descriptive, exactly two numbers per (model, world_seed):
`mean_kendall_tau` and `top1_agreement_rate`, computed identically for
every model. Never reads hidden state, never reads outcomes/interactions,
never touches propensity or epsilon. Not a generalized ranking-analysis
framework -- one function, two small dataclasses, nothing configurable
beyond what the comparison itself requires.
"""

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from evaluation.harness import RankingResult, TaskRanking
from experiments.run_single import ObservableWorld
from simulator import candidate_filter
from simulator.exposure_policy import deterministic_heuristic_ranking


@dataclass(frozen=True)
class TaskHeuristicSimilarity:
    """
    One task's similarity between a model's full ranking (quantity C) and
    the deterministic heuristic's full ranking (quantity A) over the
    IDENTICAL candidate population W(q). `kendall_tau`/`top1_agrees` are
    `None` exactly when undefined -- `kendall_tau` needs at least 2
    candidates to be defined at all (a single-candidate pool has no pair
    to compare); `top1_agrees` needs at least 1 -- never coerced to a
    placeholder number or a fabricated `False`.
    """

    task_id: str
    candidate_count: int
    kendall_tau: Optional[float]
    top1_agrees: Optional[bool]


@dataclass(frozen=True)
class HeuristicSimilarity:
    """
    The complete result for one model's `RankingResult` against the
    deterministic heuristic, across every task in it.

    `mean_kendall_tau` is a MACRO-average (the mean of each task's own
    tau, skipping tasks where tau is undefined) -- mirroring
    `evaluation.exposure_metrics`'s own explicit macro-average convention
    for `mean_exposure_fraction_per_task`, for the identical reason: tau
    is already a per-task-normalized quantity in [-1, 1], not a count to
    pool numerator-over-denominator style. `top1_agreement_rate` is a
    plain micro-rate: agreeing task count / `top1_evaluated_task_count`.

    `kendall_tau_evaluated_task_count` and `top1_evaluated_task_count` are
    DELIBERATELY two separate fields, never one shared `evaluated_task_
    count` -- tau needs at least 2 candidates to be defined, top-1
    agreement needs at least 1, so a single-candidate task can be
    evaluated for one metric but not the other; collapsing them into one
    count would silently misstate one metric's true population (mirrors
    `evaluation.ips`'s own deliberate `IPSEstimate.denominator` vs.
    `SNIPSEstimate.total_weight` naming split, for the identical reason).
    Both rates are `float("nan")` when their own evaluated count is 0 --
    never a misleading `0.0`.
    """

    task_count: int
    kendall_tau_evaluated_task_count: int
    top1_evaluated_task_count: int
    mean_kendall_tau: float
    top1_agreement_rate: float
    task_results: tuple


def _compare_one_task(task_ranking: TaskRanking, heuristic: pd.DataFrame) -> TaskHeuristicSimilarity:
    """
    `heuristic` is `deterministic_heuristic_ranking`'s own, unmodified
    output for this task -- `worker_id`, `heuristic_rank` columns. Raises
    `ValueError` if the model's ranking and the reconstructed heuristic
    ranking do not cover the IDENTICAL worker_id population -- both are
    built from the same `compute_candidate_pool` call over the same task/
    world/config in the normal (`run_single`/`run_multi`) pipeline, so a
    mismatch signals a caller error (e.g. a ranking built against a
    different world or feature set), never something to silently paper
    over by intersecting the two populations.
    """
    model_rank_by_worker = {c.worker_id: c.rank for c in task_ranking.full_ranking}
    heuristic_rank_by_worker = dict(zip(heuristic["worker_id"], heuristic["heuristic_rank"]))

    if set(model_rank_by_worker) != set(heuristic_rank_by_worker):
        raise ValueError(
            f"compute_heuristic_similarity: task {task_ranking.task_id!r} model ranking and "
            "reconstructed heuristic ranking do not cover the identical worker_id population -- "
            f"model only: {sorted(set(model_rank_by_worker) - set(heuristic_rank_by_worker))}, "
            f"heuristic only: {sorted(set(heuristic_rank_by_worker) - set(model_rank_by_worker))}"
        )

    worker_ids = sorted(model_rank_by_worker)
    n = len(worker_ids)
    if n == 0:
        return TaskHeuristicSimilarity(task_id=task_ranking.task_id, candidate_count=0, kendall_tau=None, top1_agrees=None)

    model_top1 = min(model_rank_by_worker, key=model_rank_by_worker.get)
    heuristic_top1 = min(heuristic_rank_by_worker, key=heuristic_rank_by_worker.get)
    top1_agrees = model_top1 == heuristic_top1

    tau = None
    if n >= 2:
        model_ranks = [model_rank_by_worker[w] for w in worker_ids]
        heuristic_ranks = [heuristic_rank_by_worker[w] for w in worker_ids]
        tau_statistic, _p_value = kendalltau(model_ranks, heuristic_ranks)
        tau = float(tau_statistic)

    return TaskHeuristicSimilarity(
        task_id=task_ranking.task_id, candidate_count=n, kendall_tau=tau, top1_agrees=top1_agrees,
    )


def compute_heuristic_similarity(
    ranking_result: RankingResult,
    world: ObservableWorld,
    taxonomy: dict,
    zones: dict,
    detour_factor: float,
) -> HeuristicSimilarity:
    """
    For every task in `ranking_result.task_rankings`: reconstruct W(q) via
    `simulator.candidate_filter.compute_candidate_pool` (the one canonical
    W(q) definition, never re-derived) and the deterministic heuristic
    ranking over it via `simulator.exposure_policy.
    deterministic_heuristic_ranking` (unmodified, no RNG) -- quantity A --
    then compare against `ranking_result`'s own `full_ranking` for that
    task -- quantity C. Never reads `world.interactions`, never reads
    exposure/propensity/hidden state.

    `ranking_result` would typically be `rank_candidates(run_result.
    scores["test"], top_n)` -- i.e. the same test-split ranking policy
    evaluation is already computed over -- but this function itself has
    no split awareness of any kind; it operates on whatever tasks
    `ranking_result` contains.
    """
    zone_centroid_map = candidate_filter.zone_centroids(zones)
    tasks_by_id = world.tasks.set_index("task_id", drop=False)

    task_results = []
    for task_ranking in ranking_result.task_rankings:
        task = tasks_by_id.loc[task_ranking.task_id]
        candidate_workers = candidate_filter.compute_candidate_pool(
            task, world.workers, taxonomy, zone_centroid_map, detour_factor,
        )
        heuristic = deterministic_heuristic_ranking(
            task, candidate_workers, taxonomy, zone_centroid_map, detour_factor,
        )
        task_results.append(_compare_one_task(task_ranking, heuristic))

    tau_values = [t.kendall_tau for t in task_results if t.kendall_tau is not None]
    agreement_values = [t.top1_agrees for t in task_results if t.top1_agrees is not None]

    return HeuristicSimilarity(
        task_count=len(task_results),
        kendall_tau_evaluated_task_count=len(tau_values),
        top1_evaluated_task_count=len(agreement_values),
        mean_kendall_tau=float(np.mean(tau_values)) if tau_values else math.nan,
        top1_agreement_rate=(sum(agreement_values) / len(agreement_values)) if agreement_values else math.nan,
        task_results=tuple(task_results),
    )
