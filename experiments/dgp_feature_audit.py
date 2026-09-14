"""
experiments/dgp_feature_audit.py

M9.6: read-only audit of the relationship between observable candidate
features and the synthetic world's own booking-generating process, in TWO
populations -- the FULL candidate population (before any exposure
selection) and the EXPOSURE-SELECTED logged population `naive_booking`
actually trained on -- to determine whether a feature's apparent
relationship to booking in the logged data reflects the underlying DGP or
is an artifact of exposure selection.

Never modifies `simulator/`, `models/`, `evaluation/`, `experiments/
run_single.py`, `experiments/run_multi.py`, or `experiments/
reward_training_data.py`. Every function here either calls those modules'
own existing, unmodified functions, or reads their already-persisted
ground-truth tables.

===============================================================================
THREE POPULATIONS -- NEVER CONFLATED (M9.6 Task 11)
===============================================================================

1. FULL CANDIDATE POPULATION: every (task_id, worker_id) pair in W(q),
   before any exposure decision. `ground_truth_booking_probability_frame`
   below reads this directly off `suitability.parquet` (via
   `evaluation.funnel_metrics.GroundTruth.suitability_by_pair`) --
   canonical-architecture.md Section 9's own "suitability.parquet's row
   set IS W(q) at generation time" -- never recomputed via
   `candidate_filter.compute_candidate_pool` a second time.

2. ACTUALLY EXPOSED POPULATION: candidates `baseline_v1` actually showed
   -- i.e. `world.interactions`'s own row set for the tasks in scope.

3. REWARD-TRAINING POPULATION: rows `experiments.reward_training_data.
   build_reward_training_frame` retains -- for a TRAIN-split scope (what
   `naive_booking` was actually fit on), this coincides EXACTLY with
   population 2 restricted to train-split tasks, since that function's
   only filtering beyond W(q) is its inner join against `world.
   interactions`. This module calls `build_reward_training_frame` itself
   (unmodified) to obtain population 3/2 rather than re-deriving the join.

===============================================================================
GROUND-TRUTH BOOKING PROBABILITY -- WHAT IT IS AND IS NOT
===============================================================================

`ground_truth_booking_probability_frame` computes, for EVERY W(q) member
(exposed or not): `examination_probability * view_probability *
contact_probability * booking_probability`, using
`simulator.behavior_model`'s own, unmodified, pure probability functions,
with `rank_position` FIXED AT 1 for every candidate. This deliberately
removes the exposure-RANK confound: a candidate's actual exposure rank is
itself a product of the selection mechanism this audit investigates, not
an intrinsic candidate property, so holding it fixed (identically, for
every candidate) isolates each candidate's OWN observable+hidden
attributes' contribution to the booking-generating process.

This is an EXACT PROBABILITY (an expectation under the simulator's own
designed formulas), never a sampled/stochastic outcome -- no RNG is used
anywhere in this module, and no new probability formula is introduced:
every number returned is the direct output of an existing, unmodified
`simulator.behavior_model` function. It answers "would this candidate,
given full attention, tend to reach booking" -- not "did this candidate
actually book" (only observed for the exposed subset) and not a causal
claim about what WOULD happen under some hypothetical intervention beyond
the rank-holding already described.

`category_match_score`/`price_fit` are computed via
`simulator.behavior_model`'s OWN internal helpers (`_category_match_score`/
`_price_fit`) -- not `features.point_in_time`'s versions -- because this
module is asking what actually drove the REAL behavior cascade's
probabilities, and those are the exact (private, but unmodified) functions
`run_cascade` itself calls internally (via `view_probability`/
`contact_probability`/`booking_probability`). `features.point_in_time.
price_fit`'s train-split category-median fallback is a MODEL-INPUT-SIDE
convention `naive_booking` actually sees as a feature; it can differ
slightly from `behavior_model._price_fit`'s simpler missing-budget
fallback (1.0) -- both are read from their own existing, unmodified
source, never reconciled into a third value.
"""

from typing import Mapping

import numpy as np
import pandas as pd

from evaluation.funnel_metrics import GroundTruth
from evaluation.ips import RewardKind, extract_reward
from experiments.run_single import ObservableWorld
from simulator.behavior_model import (
    _bridge_grants,
    _category_match_score,
    _price_fit,
    booking_probability,
    contact_probability,
    examination_probability,
    view_probability,
)

#: Fixed for every candidate in ground_truth_booking_probability_frame --
#: see module docstring. Not a claim about typical exposure; a deliberate
#: control to remove the rank confound.
GROUND_TRUTH_RANK_POSITION = 1


def ground_truth_booking_probability_frame(
    world: ObservableWorld,
    ground_truth: GroundTruth,
    taxonomy: dict,
    split_tasks: pd.DataFrame,
) -> pd.DataFrame:
    """
    One row per (task_id, worker_id) pair in `ground_truth.
    suitability_by_pair` whose `task_id` is in `split_tasks` -- the FULL
    candidate population W(q), before any exposure selection (module
    docstring, population 1). See module docstring for the exact
    probability definition and the rank_position=1 control.

    Columns: task_id, worker_id, verification_flag, years_experience
    (raw, not PIT/log1p-transformed), category_match_score, price_fit
    (`behavior_model._price_fit`'s own definition), S (ground-truth
    suitability), ground_truth_booking_probability.
    """
    bridge_grants = _bridge_grants(taxonomy)
    tasks_idx = world.tasks.set_index("task_id", drop=False)
    workers_idx = world.workers.set_index("worker_id", drop=False)
    customers_idx = ground_truth.hidden_customers.set_index("customer_id", drop=False)
    split_task_ids = set(split_tasks["task_id"])

    rows = []
    for (task_id, worker_id), S in ground_truth.suitability_by_pair.items():
        if task_id not in split_task_ids:
            continue
        task = tasks_idx.loc[task_id]
        worker = workers_idx.loc[worker_id]
        customer = customers_idx.loc[task["customer_id"]]

        category_match_score = _category_match_score(
            task["declared_category"], worker["declared_category"], worker["declared_subskill_tags"], bridge_grants,
        )
        price_fit = _price_fit(worker["declared_price"], task["budget"])
        verification_flag = bool(worker["verification_flag"])

        exam_p = examination_probability(GROUND_TRUTH_RANK_POSITION, customer["comparison_thoroughness"], task["urgency"])
        view_p = view_probability(category_match_score, verification_flag, price_fit, GROUND_TRUTH_RANK_POSITION)
        contact_p = contact_probability(
            S, customer["price_sensitivity"], customer["trust_sensitivity"], price_fit, category_match_score, verification_flag,
        )
        book_p = booking_probability(
            S, customer["price_sensitivity"], customer["trust_sensitivity"], price_fit, verification_flag, customer["customer_type"],
        )

        rows.append({
            "task_id": task_id,
            "worker_id": worker_id,
            "verification_flag": verification_flag,
            "years_experience": worker["years_experience"],
            "category_match_score": category_match_score,
            "price_fit": price_fit,
            "S": S,
            "ground_truth_booking_probability": exam_p * view_p * contact_p * book_p,
        })

    return pd.DataFrame(rows)


def group_outcome_rates(frame: pd.DataFrame, feature: str, outcome_column: str) -> dict:
    """
    Descriptive booking-rate summary for `feature`'s two groups (0/False
    and 1/True) over `frame` -- reused identically for BOTH the
    ground-truth and logged populations, never a separate implementation
    per population. `outcome_column` may be a real 0.0/1.0 outcome
    (`booking_reward`) or a continuous probability
    (`ground_truth_booking_probability`) -- the mean is the "rate" either
    way (a probability's mean IS its expected rate).

    Returns `{group_value: {"count", "mean_outcome"}}` plus
    `"absolute_difference"` (group `True` mean minus group `False` mean)
    and `"relative_difference"` (`absolute_difference / group False mean`,
    `float("nan")` if the False-group mean is 0 -- never a misleading
    0.0, matching this project's uniform zero-denominator convention).
    """
    result = {}
    for value in (False, True):
        subset = frame[frame[feature] == value]
        result[value] = {
            "count": int(len(subset)),
            "mean_outcome": float(subset[outcome_column].mean()) if len(subset) > 0 else float("nan"),
        }
    absolute_difference = result[True]["mean_outcome"] - result[False]["mean_outcome"]
    denominator = result[False]["mean_outcome"]
    relative_difference = absolute_difference / denominator if denominator not in (0, 0.0) and not np.isnan(denominator) else float("nan")
    result["absolute_difference"] = absolute_difference
    result["relative_difference"] = relative_difference
    return result


def selection_distortion(ground_truth_rates: Mapping, logged_rates: Mapping) -> dict:
    """
    `{"delta_ground_truth", "delta_logged", "distortion"}` --
    `distortion = delta_logged - delta_ground_truth`. Purely descriptive:
    a positive distortion means the logged data shows a LARGER
    True-vs-False gap than the full candidate population does (exposure
    selection would then be AMPLIFYING the apparent relationship); a
    negative distortion means the opposite (ATTENUATING it); near zero
    means the two populations show a similar gap. No causal claim of any
    kind is made or implied by this number alone.
    """
    delta_ground_truth = ground_truth_rates["absolute_difference"]
    delta_logged = logged_rates["absolute_difference"]
    return {
        "delta_ground_truth": delta_ground_truth,
        "delta_logged": delta_logged,
        "distortion": delta_logged - delta_ground_truth,
    }


def exposure_composition(candidate_frame: pd.DataFrame, exposed_frame: pd.DataFrame, feature: str = "verification_flag") -> dict:
    """
    Descriptive exposure-composition summary for `feature` (module
    docstring / M9.6 Task 5): `P(feature=1 | candidate population)`,
    `P(feature=1 | exposed population)`, `P(exposed | feature=1)`,
    `P(exposed | feature=0)`. `candidate_frame` and `exposed_frame` must
    both carry a `feature` column and a `(task_id, worker_id)` key --
    `exposed_frame` is expected to be a subset of `candidate_frame`'s own
    (task_id, worker_id) population (never a separately, independently
    built population). No causal claim is made by this function; it
    describes a marginal association only.
    """
    p_feature_given_candidate = float(candidate_frame[feature].mean())
    p_feature_given_exposed = float(exposed_frame[feature].mean()) if len(exposed_frame) > 0 else float("nan")

    exposed_keys = set(zip(exposed_frame["task_id"], exposed_frame["worker_id"]))
    is_exposed = [
        (t, w) in exposed_keys for t, w in zip(candidate_frame["task_id"], candidate_frame["worker_id"])
    ]
    candidate_with_exposure = candidate_frame.assign(_exposed=is_exposed)

    p_exposed_given_feature_true = float(candidate_with_exposure.loc[candidate_with_exposure[feature], "_exposed"].mean())
    p_exposed_given_feature_false = float(candidate_with_exposure.loc[~candidate_with_exposure[feature], "_exposed"].mean())

    return {
        "p_feature_given_candidate": p_feature_given_candidate,
        "p_feature_given_exposed": p_feature_given_exposed,
        "p_exposed_given_feature_true": p_exposed_given_feature_true,
        "p_exposed_given_feature_false": p_exposed_given_feature_false,
    }


# ===========================================================================
# M9.7: rank-conditioned diagnostic
#
# M9.6's ground_truth_booking_probability_frame deliberately fixes
# rank_position=1 for EVERY W(q) candidate (removing the rank confound by
# construction) and compares it against the LOGGED population's REALIZED
# outcomes under a MIX of actual exposure ranks -- so the M9.6 "distortion"
# number necessarily blends two different effects: (a) the rank-1-vs-
# actual-rank baseline difference, and (b) any genuine selection effect.
# M9.7 isolates (a) by evaluating the IDENTICAL simulator probability
# functions at each EXPOSED candidate's OWN ACTUAL rank_position (read
# directly off world.interactions -- the authoritative exposure
# realization, one row per exposed worker, unambiguous by (task_id,
# worker_id): confirmed empirically, max 1 row per pair) instead of a
# fixed rank_position=1.
#
# CASCADE SEMANTICS PRESERVED EXACTLY: of the four stage functions,
# `contact_probability`/`booking_probability` take NO rank_position
# parameter at all (verified directly against their signatures) -- only
# `examination_probability`/`view_probability` depend on rank. Evaluating
# at the actual rank therefore changes ONLY those two terms; contact/
# booking probability are computed IDENTICALLY to M9.6's rank-1
# calculation for the same (S, price_fit, category_match_score,
# verification_flag, customer traits). No new probability formula is
# introduced anywhere in this section -- every number is still the direct
# product of the same four unmodified simulator.behavior_model functions.
# ===========================================================================


def actual_rank_expected_booking_frame(
    world: ObservableWorld,
    ground_truth: GroundTruth,
    taxonomy: dict,
    split_tasks: pd.DataFrame,
) -> pd.DataFrame:
    """
    One row per ACTUALLY EXPOSED (task_id, worker_id) pair for
    `split_tasks` -- i.e. exactly `world.interactions`'s own row set
    restricted to `split_tasks` -- NEVER the full W(q) population (M9.7
    Task 2: this is a deliberately NARROWER population than
    `ground_truth_booking_probability_frame`'s, chosen specifically for an
    apples-to-apples comparison between "what the simulator says should
    happen to these exact candidates at the rank they actually received"
    and "what actually happened to them").

    `expected_booking_probability_at_actual_rank` = `examination_probability
    (actual_rank, ...) * view_probability(..., actual_rank) *
    contact_probability(...) * booking_probability(...)` -- module
    docstring above for the exact cascade-semantics argument. `booking_
    reward` is the REAL, REALIZED outcome for this exposed candidate, via
    `evaluation.ips.extract_reward`'s existing `RewardKind.BOOKING`
    definition (`funnel_depth >= 3`) -- reused verbatim, never a second
    label definition; an interaction row always has a real, non-missing
    `funnel_depth`, so this is always defined here (unlike RATING).
    """
    bridge_grants = _bridge_grants(taxonomy)
    tasks_idx = world.tasks.set_index("task_id", drop=False)
    workers_idx = world.workers.set_index("worker_id", drop=False)
    customers_idx = ground_truth.hidden_customers.set_index("customer_id", drop=False)
    split_task_ids = set(split_tasks["task_id"])

    interactions = world.interactions[world.interactions["task_id"].isin(split_task_ids)]

    rows = []
    for interaction in interactions.to_dict("records"):
        task_id = interaction["task_id"]
        worker_id = interaction["worker_id"]
        rank_position = int(interaction["rank_position"])

        task = tasks_idx.loc[task_id]
        worker = workers_idx.loc[worker_id]
        customer = customers_idx.loc[task["customer_id"]]
        S = ground_truth.suitability_by_pair[(task_id, worker_id)]

        category_match_score = _category_match_score(
            task["declared_category"], worker["declared_category"], worker["declared_subskill_tags"], bridge_grants,
        )
        price_fit = _price_fit(worker["declared_price"], task["budget"])
        verification_flag = bool(worker["verification_flag"])

        exam_p = examination_probability(rank_position, customer["comparison_thoroughness"], task["urgency"])
        view_p = view_probability(category_match_score, verification_flag, price_fit, rank_position)
        contact_p = contact_probability(
            S, customer["price_sensitivity"], customer["trust_sensitivity"], price_fit, category_match_score, verification_flag,
        )
        book_p = booking_probability(
            S, customer["price_sensitivity"], customer["trust_sensitivity"], price_fit, verification_flag, customer["customer_type"],
        )

        booking_reward = extract_reward(
            {"funnel_depth": interaction["funnel_depth"], "booking_outcome": interaction["booking_outcome"], "rating": interaction["rating"]},
            RewardKind.BOOKING,
        )

        rows.append({
            "task_id": task_id,
            "worker_id": worker_id,
            "rank_position": rank_position,
            "verification_flag": verification_flag,
            "years_experience": worker["years_experience"],
            "category_match_score": category_match_score,
            "price_fit": price_fit,
            "S": S,
            "expected_booking_probability_at_actual_rank": exam_p * view_p * contact_p * book_p,
            "booking_reward": booking_reward,
        })

    return pd.DataFrame(rows)


def rank_distribution_by_feature(frame: pd.DataFrame, feature: str, top_n_share_cutoff: int = 3) -> dict:
    """
    Descriptive exposure-rank distribution for `feature`'s two groups
    (M9.7 Task 7) over an ALREADY-EXPOSED `frame` (e.g. `actual_rank_
    expected_booking_frame`'s own output) -- `rank_position` must be a
    column. `top_n_share_cutoff` names what "top-N share" means here
    (default 3): since every row is already within the exposure policy's
    own top-N boundary by definition of being exposed at all, "top-N
    share" is reported against this SMALLER, explicit cutoff (rank <=
    `top_n_share_cutoff`) rather than the exposure boundary itself, which
    every row trivially satisfies.

    Returns `{group_value: {"count", "mean_rank", "median_rank",
    "top1_share", "topN_share", "rank_counts"}}` -- `rank_counts` is a
    plain `{rank: count}` mapping (never silently dropped), so a caller
    can see the full distribution, not just its summary statistics.
    """
    result = {}
    for value in (False, True):
        subset = frame[frame[feature] == value]
        n = len(subset)
        rank_counts = subset["rank_position"].value_counts().sort_index().to_dict()
        result[value] = {
            "count": n,
            "mean_rank": float(subset["rank_position"].mean()) if n > 0 else float("nan"),
            "median_rank": float(subset["rank_position"].median()) if n > 0 else float("nan"),
            "top1_share": float((subset["rank_position"] == 1).mean()) if n > 0 else float("nan"),
            "topN_share": float((subset["rank_position"] <= top_n_share_cutoff).mean()) if n > 0 else float("nan"),
            "rank_counts": {int(k): int(v) for k, v in rank_counts.items()},
        }
    return result


def rank_conditioned_feature_outcome(
    frame: pd.DataFrame, feature: str, outcome_column: str, min_support: int = 5,
) -> pd.DataFrame:
    """
    Within-rank comparison (M9.7 Task 5): for every `rank_position` value
    present in `frame`, the mean `outcome_column` for `feature`=False vs.
    True, PLUS their difference -- but ONLY for ranks where BOTH groups
    have at least `min_support` rows; a rank failing that threshold gets
    `NaN` for its difference and an explicit `insufficient_support=True`
    flag rather than being silently dropped or forced into an unreliable
    estimate.

    Returns one row per rank_position, columns: rank_position,
    count_false, count_true, mean_false, mean_true, difference,
    insufficient_support.
    """
    rows = []
    for rank_position, group in frame.groupby("rank_position"):
        false_group = group[~group[feature]]
        true_group = group[group[feature]]
        count_false, count_true = len(false_group), len(true_group)
        insufficient = count_false < min_support or count_true < min_support

        mean_false = float(false_group[outcome_column].mean()) if count_false > 0 else float("nan")
        mean_true = float(true_group[outcome_column].mean()) if count_true > 0 else float("nan")
        difference = float("nan") if insufficient else (mean_true - mean_false)

        rows.append({
            "rank_position": int(rank_position),
            "count_false": count_false,
            "count_true": count_true,
            "mean_false": mean_false,
            "mean_true": mean_true,
            "difference": difference,
            "insufficient_support": insufficient,
        })

    return pd.DataFrame(rows).sort_values("rank_position").reset_index(drop=True)


def rank_conditioned_diagnostic(
    rank1_rates: Mapping, actual_rank_rates: Mapping, observed_rates: Mapping,
) -> dict:
    """
    The M9.7 Task 8 three-way, purely DESCRIPTIVE decomposition -- no
    causal claim of any kind. All three `*_rates` arguments are
    `group_outcome_rates`-shaped mappings computed over the SAME exposed
    population (only the outcome column differs: rank-1 expected
    probability, actual-rank expected probability, or the real observed
    `booking_reward`), so only the quantity being averaged changes between
    them, never the underlying candidates.

    `rank_effect_on_gap = gap_actual_rank - gap_rank1` isolates the
    portion of the gap attributable to evaluating at each candidate's real
    rank instead of a fixed rank 1, holding the population fixed.
    `expectation_to_observation_gap = gap_observed - gap_actual_rank`
    isolates whatever remains between the DGP's own deterministic
    probability at the real rank and the actual stochastic realization --
    this can reflect ordinary sampling variance AND the cascade's own
    "at most one worker booked per task" competition dynamic (canonical
    architecture's own locked rule), which the independent per-candidate
    probability product does not model -- never assumed to be a residual
    "selection effect" without further evidence.
    """
    gap_rank1 = rank1_rates["absolute_difference"]
    gap_actual_rank = actual_rank_rates["absolute_difference"]
    gap_observed = observed_rates["absolute_difference"]
    return {
        "gap_rank1": gap_rank1,
        "gap_actual_rank": gap_actual_rank,
        "gap_observed": gap_observed,
        "rank_effect_on_gap": gap_actual_rank - gap_rank1,
        "expectation_to_observation_gap": gap_observed - gap_actual_rank,
    }


# ===========================================================================
# M9.9: continuous-feature binned analysis (years_experience, price_fit)
#
# The M9.6/M9.7 functions above group by a BOOLEAN feature
# (verification_flag). years_experience and price_fit are continuous, so
# this section adds three small, generic, reused-everywhere binning
# helpers -- quantile bins (never an invented arbitrary threshold; fewer
# bins are used automatically, via pandas' own `duplicates="drop"`, when
# a feature's value distribution does not support the requested count).
# Each helper works on WHATEVER frame/outcome column the caller supplies
# -- ground_truth_booking_probability_frame's rank-1 probability,
# actual_rank_expected_booking_frame's actual-rank probability, or
# real observed booking_reward -- so the SAME three functions serve every
# comparison this milestone needs, never a separate implementation per
# case.
# ===========================================================================


def _add_quantile_bin(frame: pd.DataFrame, feature: str, n_bins: int) -> pd.DataFrame:
    working = frame.copy()
    working["_bin"] = pd.qcut(working[feature], n_bins, duplicates="drop")
    return working


def _bin_boundaries(grouped_index) -> pd.DataFrame:
    return pd.DataFrame({
        "bin_left": [float(i.left) for i in grouped_index],
        "bin_right": [float(i.right) for i in grouped_index],
    })


def feature_binned_outcome_curve(frame: pd.DataFrame, feature: str, outcome_column: str, n_bins: int = 4) -> pd.DataFrame:
    """
    Quantile-bins `frame[feature]` into up to `n_bins` bins (`pandas.qcut`,
    `duplicates="drop"` -- fewer bins are used automatically if the
    feature's own distribution does not support that many distinct
    quantile boundaries; never a forced or arbitrary threshold) and
    reports, per bin, in ascending feature-value order: candidate count,
    mean feature value, mean `outcome_column`. Monotonicity is read
    directly off the `mean_outcome` column's own row order -- no
    additional test/statistic is computed here.
    """
    working = _add_quantile_bin(frame, feature, n_bins)
    grouped = working.groupby("_bin", observed=True)
    result = grouped.agg(count=(feature, "size"), mean_feature=(feature, "mean"), mean_outcome=(outcome_column, "mean"))
    result = pd.concat([_bin_boundaries(result.index).set_index(result.index), result], axis=1).reset_index(drop=True)
    return result.sort_values("bin_left").reset_index(drop=True)


def exposure_rate_by_feature_bin(candidate_frame: pd.DataFrame, exposed_frame: pd.DataFrame, feature: str, n_bins: int = 4) -> pd.DataFrame:
    """
    Bins the FULL candidate population (never the exposed population's own
    quantiles, so bin boundaries reflect the true candidate distribution)
    by `feature` and reports, per bin: candidate count, mean feature
    value, and `exposure_rate` (the fraction of that bin's candidates
    present in `exposed_frame`, matched by `(task_id, worker_id)` --
    mirrors `exposure_composition`'s own matching discipline, generalized
    from a boolean feature to a continuous one)."""
    working = _add_quantile_bin(candidate_frame, feature, n_bins)
    exposed_keys = set(zip(exposed_frame["task_id"], exposed_frame["worker_id"]))
    working["_exposed"] = [
        (t, w) in exposed_keys for t, w in zip(working["task_id"], working["worker_id"])
    ]
    grouped = working.groupby("_bin", observed=True)
    result = grouped.agg(count=(feature, "size"), mean_feature=(feature, "mean"), exposure_rate=("_exposed", "mean"))
    result = pd.concat([_bin_boundaries(result.index).set_index(result.index), result], axis=1).reset_index(drop=True)
    return result.sort_values("bin_left").reset_index(drop=True)


def observed_expected_residual(frame: pd.DataFrame, feature: str, observed_column: str, expected_column: str, n_bins: int = 4) -> pd.DataFrame:
    """
    Per feature-quantile-bin: mean and std of `(observed_column -
    expected_column)` -- a plain DESCRIPTIVE residual (a candidate's real,
    realized outcome minus the simulator's own deterministic expected
    probability under that SAME candidate's actual conditions), never a
    fitted or causal residual model. Centered near zero across every bin
    means the simulator's own expectation already explains the realized
    rate well at every feature level; a systematic non-zero pattern in one
    bin flags a feature region the expected-probability calculation
    under/over-predicts for, without asserting why.
    """
    working = frame[[feature, observed_column, expected_column]].copy()
    working["_residual"] = working[observed_column] - working[expected_column]
    working = _add_quantile_bin(working, feature, n_bins)
    grouped = working.groupby("_bin", observed=True)
    result = grouped.agg(
        count=(feature, "size"), mean_feature=(feature, "mean"),
        mean_residual=("_residual", "mean"), std_residual=("_residual", "std"),
    )
    result = pd.concat([_bin_boundaries(result.index).set_index(result.index), result], axis=1).reset_index(drop=True)
    return result.sort_values("bin_left").reset_index(drop=True)
