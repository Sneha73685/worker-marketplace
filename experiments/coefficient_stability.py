"""
experiments/coefficient_stability.py

M9.8: does M9.5's coefficient instability for `years_experience`/
`price_fit` (14/20 and 16/20 positive signs, respectively) reflect
genuinely unstable underlying ranking signal, or is it primarily an
artifact of the two features' shared (correlated, M9.6: r ≈ -0.302)
information being allocated differently across independently-fit worlds
-- while their JOINT contribution to the learned ranking stays
comparatively stable?

A narrowly scoped, SEPARATE module from `experiments/dgp_feature_audit.py`
(which stays coherent around DGP-vs-logged booking relationships): this
module is coherent around one different question -- learned-coefficient
stability and joint-vs-individual signal allocation for exactly one
feature pair. It reuses, unmodified:

  - `experiments.interpretability`'s coefficient-extraction/standardized-
    effect/restricted-scoring machinery (M9.5) -- `get_fitted_coefficients`,
    `design_matrix_frame`, `standardized_effects`, `restricted_linear_score`.
  - `experiments.heuristic_similarity`'s per-task ranking-comparison
    primitive (M9.7's own `_compare_one_task`) -- reframed here to compare
    two ARBITRARY model-ranking restrictions of the SAME fitted model
    against each other, rather than against the deterministic heuristic.
    The comparison algorithm itself is unchanged and heuristic-agnostic;
    only which ranking is treated as the "reference" differs.

No new probability formula, no new ranking algorithm, no retraining beyond
the SAME deterministic refit process M9.5 already established (the
cached world + the exact `model_config`/`model_seed` M9 always used).

===============================================================================
PARTIAL CORRELATION -- THE ONE NEW ARITHMETIC IN THIS MODULE
===============================================================================

`partial_correlation` is the standard, closed-form partial-correlation
formula, given the three pairwise Pearson correlations:

    r_xy.z = (r_xy - r_xz * r_zy) / sqrt((1 - r_xz^2) * (1 - r_zy^2))

A well-known, deterministic statistical identity -- not a new causal
model, not a regression fit of any kind, and not a new dependency (pure
arithmetic over three already-computed `pandas.Series.corr()` values).
"""

import math
from typing import Sequence

import numpy as np
import pandas as pd

from evaluation.harness import RankingResult
from experiments.heuristic_similarity import HeuristicSimilarity, _compare_one_task
from experiments.interpretability import restricted_linear_score

#: The two features this milestone investigates jointly -- deliberately
#: narrow (M9.8 constraint 10: "keep this milestone narrowly scoped").
JOINT_FEATURES = ("years_experience", "price_fit")


def joint_contribution(candidate_features: pd.DataFrame, coefficients, feature_subset: Sequence[str] = JOINT_FEATURES) -> np.ndarray:
    """
    `sum_{j in feature_subset} coefficients[j] * x_j` for each candidate
    row -- a thin, explicitly-named call-through to `experiments.
    interpretability.restricted_linear_score` (M9.5's own already-tested,
    already-exact restricted-scoring function), never a new formula.
    Named for this milestone's own "joint contribution" concept purely for
    readability; `feature_subset=("years_experience",)` or
    `("price_fit",)` gives the corresponding INDIVIDUAL contribution
    through the identical call.
    """
    return restricted_linear_score(candidate_features, coefficients, feature_subset)


def partial_correlation(r_xy: float, r_xz: float, r_zy: float) -> float:
    """Module docstring's closed-form partial correlation of x and y
    controlling for z. `float("nan")` if the denominator is zero (a
    degenerate case -- e.g. one variable has zero variance -- never a
    misleading number)."""
    denominator = np.sqrt((1 - r_xz ** 2) * (1 - r_zy ** 2))
    if denominator == 0 or np.isnan(denominator):
        return float("nan")
    return (r_xy - r_xz * r_zy) / denominator


def ranking_agreement(ranking_a: RankingResult, ranking_b: RankingResult) -> HeuristicSimilarity:
    """
    Kendall-tau + top-1 agreement between two ARBITRARY `RankingResult`s
    (M9.8 Task 5: e.g. a single-feature or two-feature scoring restriction
    of the SAME fitted `naive_booking` model, compared against its own
    full 7-feature ranking) -- reuses `experiments.heuristic_similarity.
    _compare_one_task` verbatim (module docstring): that function's own
    comparison logic never actually depended on its second argument being
    the DETERMINISTIC HEURISTIC specifically -- it only ever needs a
    `(worker_id, heuristic_rank)`-shaped reference ranking for the same
    task, which `ranking_b`'s own `full_ranking` already is. Only tasks
    present in BOTH `ranking_a` and `ranking_b` are compared (never a
    partial/fabricated task result for one missing from the other).
    """
    rankings_a_by_task = {tr.task_id: tr for tr in ranking_a.task_rankings}
    rankings_b_by_task = {tr.task_id: tr for tr in ranking_b.task_rankings}
    common_task_ids = sorted(set(rankings_a_by_task) & set(rankings_b_by_task))

    task_results = []
    for task_id in common_task_ids:
        task_ranking_a = rankings_a_by_task[task_id]
        reference = pd.DataFrame({
            "worker_id": [c.worker_id for c in rankings_b_by_task[task_id].full_ranking],
            "heuristic_rank": [c.rank for c in rankings_b_by_task[task_id].full_ranking],
        })
        task_results.append(_compare_one_task(task_ranking_a, reference))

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
