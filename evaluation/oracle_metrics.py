"""
evaluation/oracle_metrics.py

M10: Oracle / Ground-Truth Ranking Evaluation (canonical-architecture.md
Section 21). Answers "does a model's FULL ranking over W(q) align with an
explicit, task-level ORACLE VALUE" -- never with an observed outcome (an
observed booking is one Bernoulli draw, not a ground-truth target; see
evaluation/funnel_metrics.py and experiments/dgp_feature_audit.py for that
distinction, established across M9.6-M9.9 and unchanged here).

DELIBERATELY GENERIC: every function below takes a `value_by_pair` mapping
{(task_id, worker_id): float} and never computes one itself.

  - SUITABILITY oracle values: evaluation.funnel_metrics.load_ground_truth(
    world_id).suitability_by_pair -- already evaluation-permitted (that
    module reads suitability.parquet via simulator.replay, the one
    sanctioned simulator back-edge for evaluation/; see its own docstring).
    This module never re-reads ground truth itself.

  - EXPECTED-BOOKING oracle values require simulator.behavior_model, which
    evaluation/ is mechanically forbidden from importing directly
    (tests/test_no_leakage_imports.py's FORBIDDEN_FOR_EVALUATION covers
    simulator.behavior_model; only simulator.replay is allowed). Those
    values are computed in experiments/dgp_feature_audit.py (M9.6-M9.9,
    unmodified), which already lives in the layer permitted to import
    simulator directly. The M10 experiments-layer script builds a
    value_by_pair dict from that module's existing frames and passes it
    into the SAME functions here -- this module's metric logic is
    identical regardless of which oracle objective it is scoring, and it
    never duplicates or re-derives either oracle's formula.

RANKING IS ALWAYS full_ranking, NEVER shown_ranking: oracle metrics score
the ranking POLICY over the complete candidate population W(q), not its
exposure-truncated realization (M10 Task 4). Nothing here reads exposure,
propensity, or interactions.

KENDALL-TAU SIGN CONVENTION -- reused verbatim from experiments/
heuristic_similarity.py's `_compare_one_task` (M9.7): both series passed to
`scipy.stats.kendalltau` are "ascending = worse" scales (model_rank is
already 1=best..n=worst; oracle values are negated so the most negative
number is the best). Positive tau therefore always means "the model agrees
with the oracle's ordering" for every oracle objective this module ever
scores -- the same sign convention already established for C-vs-A
(model-vs-heuristic) comparisons, extended here to C-vs-oracle.

UNDEFINED IS NEVER ZERO: Kendall tau needs >=2 candidates with variation to
be defined; normalized regret needs a nonzero within-task oracle range;
NDCG needs >=1 candidate with a non-negative gain. Every such case reports
`None`, never a fabricated 0.0 or 1.0 (mirrors heuristic_similarity.py's
own `Optional[float]`/`Optional[bool]` discipline, applied consistently
here across a larger metric set).
"""

import math
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from evaluation.harness import RankingResult, TaskRanking, ranking_worker_ids

ValueByPair = Mapping[Tuple[str, str], float]

#: k values for the small oracle top-k summary (M10 Task 8: "keep this
#: small"). NDCG is reported only at 3 and 5 (Task 2: "NDCG@3 or NDCG@5 if
#: the implementation can be kept simple") -- @1 would be a strict subset
#: of top1_agrees and adds nothing.
DEFAULT_TOP_K_VALUES: Tuple[int, ...] = (1, 3, 5)
DEFAULT_NDCG_K_VALUES: Tuple[int, ...] = (3, 5)


@dataclass(frozen=True)
class TaskOracleResult:
    """
    One task's oracle-alignment result for one model's ranking against one
    oracle objective. `candidate_count` is the number of `full_ranking`
    candidates that ALSO had an entry in `value_by_pair` -- candidates
    missing a value are dropped from this task's computation, never
    assigned a fabricated value (in practice this should be 0 for both
    oracle objectives this milestone defines, since both are built over the
    identical W(q) population the model ranking itself is built over; a
    caller that finds a persistent nonzero drop count has a population
    mismatch worth investigating, not silently absorbing).

    Every `Optional` field is `None` exactly when mathematically undefined
    for this task (see module docstring, "UNDEFINED IS NEVER ZERO").
    `ndcg_at_k`/`topk_hit`/`topk_mean_model_value`/`topk_mean_oracle_value`
    are keyed by the `k` values the caller requested; a `k` larger than
    `candidate_count` uses `candidate_count` candidates (a task cannot
    offer more top-k members than it has).
    """

    task_id: str
    candidate_count: int
    kendall_tau: Optional[float]
    top1_agrees: Optional[bool]
    model_top1_value: Optional[float]
    oracle_best_value: Optional[float]
    regret: Optional[float]
    normalized_regret: Optional[float]
    ndcg_at_k: Mapping[int, Optional[float]]
    topk_hit: Mapping[int, Optional[bool]]
    topk_mean_model_value: Mapping[int, Optional[float]]
    topk_mean_oracle_value: Mapping[int, Optional[float]]


@dataclass(frozen=True)
class OracleEvaluation:
    """
    The complete result for one model's `RankingResult` against one oracle
    objective, across every task in it. `mean_kendall_tau`/
    `top1_agreement_rate` follow the exact macro/micro-average convention
    `experiments.heuristic_similarity.HeuristicSimilarity` already
    established: tau is macro-averaged (mean of each task's own tau,
    skipping undefined tasks) since it is already a per-task-normalized
    quantity in [-1, 1]; top-1 agreement is a plain micro-rate (agreeing
    task count / evaluated task count). Both are `float("nan")`, never
    `0.0`, when their evaluated count is 0.
    """

    task_count: int
    kendall_tau_evaluated_task_count: int
    top1_evaluated_task_count: int
    mean_kendall_tau: float
    top1_agreement_rate: float
    task_results: tuple


def _gather_task_values(task_ranking: TaskRanking, value_by_pair: ValueByPair) -> Tuple[list, list]:
    """
    Ordered (model-rank-ascending) worker_ids and their oracle values, for
    exactly the candidates in `task_ranking.full_ranking` that have an
    entry in `value_by_pair`. A candidate without one is dropped, not
    defaulted.
    """
    task_id = task_ranking.task_id
    worker_ids = []
    values = []
    for worker_id in ranking_worker_ids(task_ranking.full_ranking):
        key = (task_id, worker_id)
        if key in value_by_pair:
            worker_ids.append(worker_id)
            values.append(float(value_by_pair[key]))
    return worker_ids, values


def _ndcg_at_k(values_in_model_order: Sequence[float], k: int) -> Optional[float]:
    """
    NDCG@k with the oracle value as gain, clipped at 0 for the gain
    computation only (canonical-architecture.md's suitability noise_term
    can occasionally push S slightly negative; DCG/NDCG is only defined for
    non-negative gains, and clipping is the standard, simplest fix -- this
    never mutates the value the caller supplied for any other metric here).
    `None` when there are zero candidates, or when every candidate's
    clipped gain is 0 (IDCG would be 0, an undefined denominator -- not
    treated as a perfect or a zero score).
    """
    n = len(values_in_model_order)
    if n == 0:
        return None
    k_eff = min(k, n)
    gains = [max(0.0, v) for v in values_in_model_order]

    dcg = sum(gain / math.log2(position + 2) for position, gain in enumerate(gains[:k_eff]))
    ideal_gains = sorted(gains, reverse=True)[:k_eff]
    idcg = sum(gain / math.log2(position + 2) for position, gain in enumerate(ideal_gains))

    if idcg == 0.0:
        return None
    return dcg / idcg


def _topk_metrics(
    worker_ids_in_model_order: Sequence[str],
    values_in_model_order: Sequence[float],
    k: int,
) -> Tuple[Optional[bool], Optional[float], Optional[float]]:
    """
    (topk_hit, topk_mean_model_value, topk_mean_oracle_value) for one k.
    `topk_hit`: does the model's top-k_eff contain a candidate achieving
    the task's best oracle value (ties included -- any candidate tied for
    best counts, never just the first one seen)? `None` for an empty task.
    """
    n = len(values_in_model_order)
    if n == 0:
        return None, None, None
    k_eff = min(k, n)

    model_topk_values = values_in_model_order[:k_eff]
    best_value = max(values_in_model_order)
    hit = any(v == best_value for v in model_topk_values)

    oracle_topk_values = sorted(values_in_model_order, reverse=True)[:k_eff]

    return hit, float(np.mean(model_topk_values)), float(np.mean(oracle_topk_values))


def task_oracle_result(
    task_ranking: TaskRanking,
    value_by_pair: ValueByPair,
    *,
    top_k_values: Sequence[int] = DEFAULT_TOP_K_VALUES,
    ndcg_k_values: Sequence[int] = DEFAULT_NDCG_K_VALUES,
) -> TaskOracleResult:
    """One task's complete oracle-alignment result. See dataclass docstring."""
    worker_ids, values = _gather_task_values(task_ranking, value_by_pair)
    n = len(values)

    if n == 0:
        return TaskOracleResult(
            task_id=task_ranking.task_id, candidate_count=0,
            kendall_tau=None, top1_agrees=None, model_top1_value=None, oracle_best_value=None,
            regret=None, normalized_regret=None,
            ndcg_at_k={k: None for k in ndcg_k_values},
            topk_hit={k: None for k in top_k_values},
            topk_mean_model_value={k: None for k in top_k_values},
            topk_mean_oracle_value={k: None for k in top_k_values},
        )

    model_top1_value = values[0]
    oracle_best_value = max(values)
    top1_agrees = model_top1_value == oracle_best_value
    regret = oracle_best_value - model_top1_value

    oracle_range = oracle_best_value - min(values)
    normalized_regret = (regret / oracle_range) if oracle_range > 0 else None

    tau = None
    if n >= 2:
        model_ranks = list(range(1, n + 1))
        negated_oracle_values = [-v for v in values]
        if len(set(model_ranks)) >= 2 and len(set(negated_oracle_values)) >= 2:
            tau_statistic, _p_value = kendalltau(model_ranks, negated_oracle_values)
            tau = None if (isinstance(tau_statistic, float) and math.isnan(tau_statistic)) else float(tau_statistic)

    ndcg_at_k = {k: _ndcg_at_k(values, k) for k in ndcg_k_values}

    topk_hit = {}
    topk_mean_model_value = {}
    topk_mean_oracle_value = {}
    for k in top_k_values:
        hit, mean_model, mean_oracle = _topk_metrics(worker_ids, values, k)
        topk_hit[k] = hit
        topk_mean_model_value[k] = mean_model
        topk_mean_oracle_value[k] = mean_oracle

    return TaskOracleResult(
        task_id=task_ranking.task_id, candidate_count=n,
        kendall_tau=tau, top1_agrees=top1_agrees,
        model_top1_value=model_top1_value, oracle_best_value=oracle_best_value,
        regret=regret, normalized_regret=normalized_regret,
        ndcg_at_k=ndcg_at_k, topk_hit=topk_hit,
        topk_mean_model_value=topk_mean_model_value, topk_mean_oracle_value=topk_mean_oracle_value,
    )


def evaluate_oracle_ranking(
    ranking_result: RankingResult,
    value_by_pair: ValueByPair,
    *,
    top_k_values: Sequence[int] = DEFAULT_TOP_K_VALUES,
    ndcg_k_values: Sequence[int] = DEFAULT_NDCG_K_VALUES,
) -> OracleEvaluation:
    """
    Every task in `ranking_result.task_rankings` (always `full_ranking`,
    per this module's own docstring) scored against `value_by_pair`.
    `ranking_result` would typically be `rank_candidates(run_result.
    scores["train"], top_n)` for one model -- but this function has no
    split awareness; it scores whatever tasks `ranking_result` contains.
    """
    task_results = tuple(
        task_oracle_result(task_ranking, value_by_pair, top_k_values=top_k_values, ndcg_k_values=ndcg_k_values)
        for task_ranking in ranking_result.task_rankings
    )

    tau_values = [t.kendall_tau for t in task_results if t.kendall_tau is not None]
    agreement_values = [t.top1_agrees for t in task_results if t.top1_agrees is not None]

    return OracleEvaluation(
        task_count=len(task_results),
        kendall_tau_evaluated_task_count=len(tau_values),
        top1_evaluated_task_count=len(agreement_values),
        mean_kendall_tau=float(np.mean(tau_values)) if tau_values else math.nan,
        top1_agreement_rate=(sum(agreement_values) / len(agreement_values)) if agreement_values else math.nan,
        task_results=task_results,
    )


def oracle_results_to_frame(evaluation: OracleEvaluation) -> pd.DataFrame:
    """
    Flatten `evaluation.task_results` into one row per task -- convenience
    for the experiments-layer pooling/aggregation across worlds and models
    (M10 Tasks 5/7/8/9). `ndcg_at_k`/`topk_*` mappings become one column per
    requested k (e.g. `ndcg_at_3`, `topk_hit_5`), so downstream code never
    unpacks a dict-valued cell.
    """
    rows = []
    for t in evaluation.task_results:
        row = {
            "task_id": t.task_id,
            "candidate_count": t.candidate_count,
            "kendall_tau": t.kendall_tau,
            "top1_agrees": t.top1_agrees,
            "model_top1_value": t.model_top1_value,
            "oracle_best_value": t.oracle_best_value,
            "regret": t.regret,
            "normalized_regret": t.normalized_regret,
        }
        for k, v in t.ndcg_at_k.items():
            row[f"ndcg_at_{k}"] = v
        for k, v in t.topk_hit.items():
            row[f"topk_hit_{k}"] = v
        for k, v in t.topk_mean_model_value.items():
            row[f"topk_mean_model_value_{k}"] = v
        for k, v in t.topk_mean_oracle_value.items():
            row[f"topk_mean_oracle_value_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Generic descriptive-statistics helpers (M10 Task 12: "keep task as the
# fundamental evaluation unit... report mean/std(ddof=1)/min/max/n... report
# paired per-world differences"). Pure, no model/simulator/world knowledge --
# reused identically for every metric this milestone reports across worlds,
# rather than re-deriving the same mean/std/min/max/n block per metric.
# ---------------------------------------------------------------------------

def describe_across_worlds(values: Sequence[Optional[float]]) -> dict:
    """
    mean/std(ddof=1)/min/max/n over the non-None values in `values` -- one
    value expected per world. `n` is the count actually used (None entries
    excluded, never imputed). All fields are `float("nan")` (`n=0`) when
    nothing is defined; `std` is `float("nan")` when `n < 2` (ddof=1 is
    undefined for a single observation, never silently 0.0).
    """
    clean = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(clean)
    if n == 0:
        return {"mean": math.nan, "std": math.nan, "min": math.nan, "max": math.nan, "n": 0}
    return {
        "mean": float(np.mean(clean)),
        "std": float(np.std(clean, ddof=1)) if n >= 2 else math.nan,
        "min": float(np.min(clean)),
        "max": float(np.max(clean)),
        "n": n,
    }


def paired_differences(a_by_world: Mapping, b_by_world: Mapping) -> dict:
    """
    Per-world `a - b` for every world key present (and non-None) in BOTH
    mappings -- a world missing from either side, or with a `None` value on
    either side, contributes no paired difference (never imputed as 0).
    Returns `describe_across_worlds` of the differences, plus
    `n_positive`/`n_negative`/`n_zero` counts over the same paired set.
    """
    common_worlds = sorted(set(a_by_world) & set(b_by_world))
    diffs = []
    for world in common_worlds:
        a_value, b_value = a_by_world[world], b_by_world[world]
        if a_value is None or b_value is None:
            continue
        if isinstance(a_value, float) and math.isnan(a_value):
            continue
        if isinstance(b_value, float) and math.isnan(b_value):
            continue
        diffs.append(float(a_value) - float(b_value))

    summary = describe_across_worlds(diffs)
    summary["n_positive"] = sum(1 for d in diffs if d > 0)
    summary["n_negative"] = sum(1 for d in diffs if d < 0)
    summary["n_zero"] = sum(1 for d in diffs if d == 0)
    return summary
