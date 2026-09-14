"""
experiments/interpretability.py

M9.5: read-only interpretability analysis of an already-fitted
`NaiveBookingRanker` -- explains WHY it diverges from the deterministic
logging heuristic (`experiments.heuristic_similarity`'s own C-vs-A
diagnostic). Never changes `NaiveBookingRanker`'s or `BookingRewardModel`'s
training/scoring behavior, never retrains anything, never persists
anything into experiment artifacts.

READS a "private" attribute (`NaiveBookingRanker._model._model`, the
underlying already-fitted `sklearn.linear_model.LogisticRegression`)
directly, from outside those classes -- deliberately NOT promoted to a
public property on either class: this module exists specifically for
one-off interpretability analysis, not as a permanent capability every
caller of `NaiveBookingRanker` should carry (M9.5 brief, Task 9: "If a
production change is not necessary, don't make one" -- it genuinely
isn't; Python's attribute access already makes this analysis possible
without touching either class).

===============================================================================
FEATURE GEOMETRY (Task 7)
===============================================================================

The fitted estimator's score is `sigmoid(intercept + sum_j coef_j * x_j)`.
Sigmoid is strictly monotonic, so ranking by `predict_proba` is EXACTLY
equivalent to ranking by the linear score `intercept + sum_j coef_j * x_j`
-- the intercept is a per-candidate CONSTANT within one task and therefore
never affects within-task ranking. `restricted_linear_score` below never
includes the intercept in its retained-feature sum for exactly this
reason: including or excluding a constant term changes nothing about the
resulting ranking, so it is dropped for clarity, not approximated away.
The identical argument justifies dropping the five non-retained features'
terms entirely (rather than "holding them at a baseline value," which the
M9.5 brief flags as potentially problematic): for a WITHIN-TASK ranking
comparison, any single constant substituted for a feature contributes
identically to every candidate in that task, so its term drops out of the
relative ordering regardless of which constant is chosen. Dropping the
term outright is therefore mathematically EXACT for ranking purposes, not
an approximation, and requires no baseline-value decision at all.

===============================================================================
WHAT THIS MODULE DOES NOT DO
===============================================================================

No SHAP, no generic feature-attribution framework, no new ML dependency.
No hidden-state, suitability, or interaction/outcome access of any kind --
every function here operates only on an already-fitted `NaiveBookingRanker`
and an already-built, already-PIT-safe feature frame (the same B1-shaped
frame every other consumer in this codebase already uses). No retraining:
`get_fitted_coefficients` reads an existing fit; `restricted_linear_score`
recombines those SAME coefficients over a subset of columns, never refits
anything.
"""

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from evaluation.harness import rank_candidates
from experiments.heuristic_similarity import compute_heuristic_similarity
from experiments.run_single import ObservableWorld
from models.naive_booking_ranker import NaiveBookingRanker
from models.reward_booking import REWARD_FEATURE_NAMES

#: The two features `simulator.exposure_policy.deterministic_heuristic_
#: ranking` actually uses (category-match, then distance) -- the only
#: subset this module's ablation retains.
HEURISTIC_FEATURES = ("distance_ratio", "category_match")

#: B1Weighted.score's own documented formula (models/b1_weighted.py):
#: `w[distance_ratio] * (-distance_ratio)` -- negated, since ascending
#: distance must score descending -- while every OTHER feature adds
#: `w[name] * feature` directly. Copied here as a plain constant mapping
#: (never re-derived from B1Weighted, which has no "give me my effective
#: per-feature multiplier" API and should not gain one for a one-off
#: analysis) so B1's hand-set weights can be placed on the identical
#: standardized-effect scale as NaiveBookingRanker's fitted coefficients
#: -- for STRUCTURAL comparison only, never presented as a fitted
#: statistical quantity.
B1_EFFECTIVE_SIGN: Mapping[str, float] = {
    "distance_ratio": -1.0, "category_match": 1.0, "lexical_overlap": 1.0,
    "years_experience": 1.0, "price_fit": 1.0, "verification_flag": 1.0, "smoothed_reputation": 1.0,
}


def get_fitted_coefficients(ranker: NaiveBookingRanker) -> dict:
    """
    `{feature_name: coefficient}`, in `REWARD_FEATURE_NAMES` order, read
    directly off the already-fitted `sklearn.linear_model.LogisticRegression`
    inside `ranker._model._model` -- no refitting, no change to `ranker`.

    Raises `RuntimeError` if the ranker's underlying `BookingRewardModel`
    took the single-class constant-prediction fallback (models/
    reward_booking.py's own documented behavior, inherited unchanged by
    `NaiveBookingRanker`) -- there is no coefficient vector in that case,
    and this function refuses to fabricate one.
    """
    reward_model = ranker._model
    if reward_model._model is None:
        raise RuntimeError(
            "get_fitted_coefficients: this ranker's underlying BookingRewardModel used the "
            "single-class constant-prediction fallback (no LogisticRegression was fit) -- "
            "there is no coefficient vector to extract"
        )
    coefficients = reward_model._model.coef_[0]
    return dict(zip(REWARD_FEATURE_NAMES, coefficients))


def get_fitted_intercept(ranker: NaiveBookingRanker) -> float:
    """The fitted intercept -- included for completeness/audit only; per
    the module docstring's feature-geometry note, it never affects
    within-task ranking and is never used by `restricted_linear_score`."""
    reward_model = ranker._model
    if reward_model._model is None:
        raise RuntimeError("get_fitted_intercept: single-class fallback -- no intercept to extract")
    return float(reward_model._model.intercept_[0])


def design_matrix_frame(features: pd.DataFrame) -> pd.DataFrame:
    """
    Reconstructs exactly the numeric frame `models.reward_booking.
    BookingRewardModel`'s own (private) `_design_matrix` builds internally
    -- `category_match`'s NaN filled to 0.0, `verification_flag` cast to
    float -- so a caller can compute feature standard deviations against
    the SAME representation the coefficients were actually fit against,
    never the raw (pre-fold) feature values. The folding RULES are copied
    verbatim from that module's own documented, tested behavior (never
    re-derived independently); `_design_matrix` itself returns a bare,
    unlabeled numpy array, which this module cannot use directly for
    per-feature statistics -- hence this thin, labeled reconstruction.
    """
    frame = features[list(REWARD_FEATURE_NAMES)].copy()
    frame["category_match"] = frame["category_match"].fillna(0.0)
    frame["verification_flag"] = frame["verification_flag"].astype(float)
    return frame


def standardized_effects(coefficients: Mapping[str, float], design_matrix: pd.DataFrame) -> dict:
    """
    `{feature_name: coefficient * std(design_matrix[feature], ddof=1)}` --
    the log-odds change per one-standard-deviation change in that feature,
    holding the others fixed (M9.5 brief's own chosen definition:
    `standardized_effect = coefficient x train_feature_std`). Computed
    against the SAME population the coefficient was fit on (the reward-
    training frame's TRAIN rows) -- never test-split or population-wide
    statistics.
    """
    return {
        name: coefficients[name] * float(design_matrix[name].std(ddof=1))
        for name in REWARD_FEATURE_NAMES
    }


def b1_standardized_effects(b1_weights: Mapping[str, float], design_matrix: pd.DataFrame) -> dict:
    """B1's hand-set weights placed on the IDENTICAL standardized-effect
    scale as `standardized_effects` -- `B1_EFFECTIVE_SIGN[name] *
    b1_weights[name] * std(design_matrix[name])` -- for structural
    comparison only."""
    return {
        name: B1_EFFECTIVE_SIGN[name] * b1_weights[name] * float(design_matrix[name].std(ddof=1))
        for name in REWARD_FEATURE_NAMES
    }


def restricted_linear_score(
    candidate_features: pd.DataFrame,
    coefficients: Mapping[str, float],
    feature_subset: Sequence[str] = HEURISTIC_FEATURES,
) -> np.ndarray:
    """
    `sum_{j in feature_subset} coefficients[j] * x_j` -- the SAME already-
    fitted coefficients `get_fitted_coefficients` returns, restricted to
    `feature_subset`. The intercept and every feature NOT in
    `feature_subset` are dropped entirely, never held at a substituted
    baseline value -- module docstring's "FEATURE GEOMETRY" section. No
    refitting occurs anywhere in this function.
    """
    frame = design_matrix_frame(candidate_features)
    score = np.zeros(len(frame))
    for name in feature_subset:
        score = score + coefficients[name] * frame[name].to_numpy()
    return score


def _score_frame(feature_frame: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    result = feature_frame[["task_id", "worker_id"]].copy()
    result["score"] = scores
    return result


def compute_ablation_similarity(
    ranker: NaiveBookingRanker,
    candidate_features: pd.DataFrame,
    world: ObservableWorld,
    taxonomy: dict,
    zones: dict,
    detour_factor: float,
    top_n: int,
    feature_subset: Sequence[str] = HEURISTIC_FEATURES,
) -> tuple:
    """
    Returns `(full_similarity, ablated_similarity)` -- each a
    `experiments.heuristic_similarity.HeuristicSimilarity`, computed
    against the IDENTICAL deterministic-heuristic reconstruction
    (`compute_heuristic_similarity`, unmodified). `full_similarity` uses
    `ranker.score(candidate_features)` directly -- exactly production
    behavior, never re-derived. `ablated_similarity` uses
    `restricted_linear_score(candidate_features, coefficients,
    feature_subset)` -- the model's own fitted coefficients, restricted to
    `feature_subset`, never a refit model. Both are ranked via
    `evaluation.harness.rank_candidates`, unmodified, with the identical
    `top_n`.
    """
    coefficients = get_fitted_coefficients(ranker)

    full_scores = ranker.score(candidate_features)
    ablated_scores = restricted_linear_score(candidate_features, coefficients, feature_subset)

    full_ranking = rank_candidates(_score_frame(candidate_features, full_scores), top_n=top_n)
    ablated_ranking = rank_candidates(_score_frame(candidate_features, ablated_scores), top_n=top_n)

    full_similarity = compute_heuristic_similarity(full_ranking, world, taxonomy, zones, detour_factor)
    ablated_similarity = compute_heuristic_similarity(ablated_ranking, world, taxonomy, zones, detour_factor)
    return full_similarity, ablated_similarity
