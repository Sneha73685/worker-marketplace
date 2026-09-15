"""
experiments/two_stage_reranking.py

T0/T1 Two-Stage Reranking milestone: a pure ranking-POLICY helper that
constructs a NEW `evaluation.harness.RankingResult` from an already-built T0
`RankingResult` plus a per-task, per-worker T1 score map -- never a new
ranking framework, never a modification to `evaluation.harness.
rank_candidates` (unmodified, still the sole place T0's and T1's own
STANDALONE rankings are built, exactly as before). This module only
reorders an ALREADY-RANKED task's candidates; it computes no feature, no
score, no propensity, no exposure, and calls no model's `fit`/`score`.

WHY THIS CAN LIVE OUTSIDE `evaluation/`: `evaluation/`'s own module
docstrings (e.g. `evaluation/harness.py`) note that canonical-architecture.md's
frozen repository tree names exactly five files under `evaluation/` --
`oracle_metrics.py`, `funnel_metrics.py`, `exposure_metrics.py`,
`significance.py`, `harness.py` -- with no room for a sixth. This module is
therefore placed in `experiments/`, the layer already established as pure
orchestration (freely allowed to import `evaluation/` types), consuming
`evaluation.harness.RankedCandidate`/`TaskRanking`/`RankingResult` directly
and producing a new, ordinary instance of the SAME types -- so every
existing consumer (`evaluation.oracle_metrics.evaluate_oracle_ranking`,
`evaluation.harness.build_evaluation_input`, `evaluation.policy_evaluation.
evaluate_policy`) accepts a reranked `RankingResult` with ZERO changes,
since none of them inspect how a `RankingResult` was constructed.

POLICY SEMANTICS (Phase 6 of the milestone brief, implemented literally):
    1. `t0_ranking` is ALREADY T0's own full ranking for a task (score DESC,
       worker_id ASC -- `evaluation.harness.rank_candidates`'s own
       convention, never re-derived here).
    2. The first `k` positions (or positions 2..k if `protect_top1=True`,
       leaving T0's own top-1 fixed at position 1) form the SHORTLIST.
    3. The shortlist is reordered by T1 score, using the IDENTICAL
       tie-break convention as T0's own ranking (score DESC, worker_id ASC,
       stable) -- never a new convention invented for this reordering.
    4. Every candidate outside the shortlist keeps EXACTLY its T0 relative
       order and position -- T1 never touches them, and T0 is never
       recomputed after reranking.

`RankedCandidate.score` for a REORDERED (shortlist) candidate is set to its
T1 score (the score that actually determined its new position); for an
UNTOUCHED candidate it remains T0's own original score. This is PURELY
DIAGNOSTIC PROVENANCE -- no downstream consumer in this codebase reads
`.score`'s numeric value for anything but human/debugging inspection
(`evaluation.oracle_metrics._gather_task_values` reads only `ranking_
worker_ids(...)`'s ORDER; `evaluation.harness.CandidateEvaluationRow.
model_score` is likewise never consulted by any target-policy function --
see `evaluation/ips.py`'s own module docstring, section 2). Changing which
score is attached therefore cannot silently affect any metric.

NO RANDOMNESS, NO FILESYSTEM ACCESS, NO SIMULATOR/MODEL/FEATURE IMPORT: this
module imports only `evaluation.harness` (for the plain dataclasses/helper
it reuses) and Python's standard library. It is deterministic given its
inputs -- the SAME `(t0_ranking, t1_scores_by_task, k, protect_top1)`
always produces the SAME `RankingResult`, byte for byte.
"""

from typing import Mapping

from evaluation.harness import RankedCandidate, RankingResult, TaskRanking, ranking_worker_ids


def _rerank_task(
    task_ranking: TaskRanking,
    t1_scores: Mapping[str, float],
    k: int,
    *,
    protect_top1: bool,
) -> TaskRanking:
    """
    One task's reranked `TaskRanking` -- see module docstring for the full
    policy semantics. `task_ranking` must be T0's OWN ranking for this task
    (its `full_ranking` is read as-is, never re-sorted by this function
    before slicing). `t1_scores` must contain an entry for every worker_id
    in the shortlist positions (`KeyError` otherwise -- never a silent
    fallback score).

    `k` is clamped to the pool size (`min(k, len(full_ranking))`) -- a `k`
    larger than the pool is handled by reranking the entire pool, exactly
    like `evaluation.harness.rank_candidates`'s own `top_n` truncation
    already tolerates a `top_n` larger than a task's candidate count via
    slicing (`full_ranking[:top_n]`), never an error.

    `protect_top1=True` additionally excludes position 1 (T0's own top
    candidate) from the shortlist entirely -- it is never scored by T1,
    never reordered, and always remains at position 1.
    """
    full = task_ranking.full_ranking
    n = len(full)
    k_eff = min(k, n)

    # `full[shortlist_start:k_eff]` is already empty whenever `shortlist_start
    # >= k_eff` (e.g. k=1 with protect_top1=True, or an empty/singleton
    # pool) -- Python slicing needs no explicit clamping for that case; the
    # "untouched" prefix/suffix below then reproduce T0's own ranking exactly.
    shortlist_start = 1 if protect_top1 else 0
    protected_prefix = full[:shortlist_start]
    shortlist = full[shortlist_start:k_eff]
    untouched_suffix = full[k_eff:]

    reranked_shortlist = sorted(
        shortlist,
        key=lambda candidate: (-t1_scores[candidate.worker_id], candidate.worker_id),
    )

    new_order = []
    for candidate in protected_prefix:
        new_order.append(candidate)  # T0's own score, T0's own position -- untouched
    for candidate in reranked_shortlist:
        new_order.append(RankedCandidate(worker_id=candidate.worker_id, score=t1_scores[candidate.worker_id], rank=0))
    for candidate in untouched_suffix:
        new_order.append(candidate)  # T0's own score, T0's own relative order -- untouched

    full_ranking = tuple(
        RankedCandidate(worker_id=c.worker_id, score=c.score, rank=position)
        for position, c in enumerate(new_order, start=1)
    )
    return TaskRanking(
        task_id=task_ranking.task_id,
        full_ranking=full_ranking,
        shown_ranking=full_ranking[: len(task_ranking.shown_ranking)],
    )


def rerank_top_k(
    t0_ranking: RankingResult,
    t1_scores_by_task: Mapping[str, Mapping[str, float]],
    k: int,
    *,
    protect_top1: bool = False,
) -> RankingResult:
    """
    The T0-shortlist / T1-rerank policy (P2, or P3 when `protect_top1=True`)
    applied to every task in `t0_ranking` -- module docstring for the full
    semantics. `t0_ranking` is never mutated or recomputed; a brand new
    `RankingResult` is returned. `t1_scores_by_task[task_id]` must map every
    worker_id that ends up in that task's shortlist to a T1 score -- raises
    `KeyError` (never a fabricated default) if one is missing.

    `k` must be a positive integer (`ValueError` otherwise, mirroring
    `evaluation.harness.rank_candidates`'s own `top_n` validation
    discipline for the identical reason: a silently-accepted `k=0` or
    negative `k` would produce a confusing, hard-to-debug ranking rather
    than an immediate, clear failure).
    """
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        raise ValueError(f"rerank_top_k: k must be a positive integer, got {k!r}")

    task_rankings = tuple(
        _rerank_task(task_ranking, t1_scores_by_task[task_ranking.task_id], k, protect_top1=protect_top1)
        for task_ranking in t0_ranking.task_rankings
    )
    return RankingResult(top_n=t0_ranking.top_n, task_rankings=task_rankings)


# ---------------------------------------------------------------------------
# Policy-behavior diagnostics (Phase 11/12 of the milestone brief) -- pure
# functions over two already-built RankingResults, never a metric
# themselves (that remains evaluation.oracle_metrics's job).
# ---------------------------------------------------------------------------

def kendall_tau_between_rankings(a: TaskRanking, b: TaskRanking) -> "float | None":
    """
    Kendall tau-b between two FULL rankings of the SAME candidate set
    (`a`/`b` must contain exactly the same worker_ids -- `ValueError`
    otherwise). `None` when undefined (fewer than 2 candidates, or one
    ranking has zero rank variation -- mirrors `evaluation.oracle_metrics`'s
    own "undefined is never zero" discipline). Uses `scipy.stats.kendalltau`
    over each worker's RANK in `a` vs its rank in `b` -- a plain ranking-
    agreement diagnostic, never an oracle-value comparison (that remains
    `evaluation.oracle_metrics`'s own, separate concern).
    """
    import math

    from scipy.stats import kendalltau

    a_ids = ranking_worker_ids(a.full_ranking)
    b_ids = ranking_worker_ids(b.full_ranking)
    if set(a_ids) != set(b_ids):
        raise ValueError("kendall_tau_between_rankings: a and b must rank exactly the same candidate set")

    n = len(a_ids)
    if n < 2:
        return None

    b_rank_by_worker = {worker_id: position for position, worker_id in enumerate(b_ids, start=1)}
    a_ranks = list(range(1, n + 1))
    b_ranks = [b_rank_by_worker[worker_id] for worker_id in a_ids]

    if len(set(a_ranks)) < 2 or len(set(b_ranks)) < 2:
        return None
    tau, _p = kendalltau(a_ranks, b_ranks)
    return None if (isinstance(tau, float) and math.isnan(tau)) else float(tau)


def positions_changed(a: TaskRanking, b: TaskRanking) -> int:
    """Count of positions where `a`'s and `b`'s worker_id differ, position
    by position (both must have the same length -- ValueError otherwise)."""
    a_ids = ranking_worker_ids(a.full_ranking)
    b_ids = ranking_worker_ids(b.full_ranking)
    if len(a_ids) != len(b_ids):
        raise ValueError("positions_changed: a and b must have the same candidate count")
    return sum(1 for x, y in zip(a_ids, b_ids) if x != y)


def top1_preserved(a: TaskRanking, b: TaskRanking) -> "bool | None":
    """True iff `a` and `b` share the same #1 candidate. `None` for an
    empty ranking (no top-1 to compare)."""
    a_ids = ranking_worker_ids(a.full_ranking)
    b_ids = ranking_worker_ids(b.full_ranking)
    if not a_ids or not b_ids:
        return None
    return a_ids[0] == b_ids[0]
