"""
experiments/policy_value_oracle.py

M12-A: exact, log-independent ground-truth value for a RANK-1 TARGET
ACTION -- (task_id, worker_id=w*, target_rank=1). For a nominated
candidate w* on task q, placed at a CONTROLLED rank_position=1, the
simulator's own cascade structure makes the candidate's booking
probability an EXACT, closed-form expectation, never a sampled/stochastic
realization:

    V_booking(w*, q) = examination_probability(1, ...) * view_probability(...)
                        * contact_probability(...) * booking_probability(...)

    V_completion(w*, q) = V_booking(w*, q) * completion_probability(...)

WHY THIS IS EXACT AT RANK=1 (M12 design memo Sections 2-3, 8-9):
`simulator/behavior_model.py:run_cascade`'s own docstring: booking is
decided in a SEPARATE pass over exactly the CONTACTED workers, in
ASCENDING rank order, stopping at the first success. A candidate placed at
rank_position=1 can therefore never be preempted -- there is no candidate
ranked ahead of them to "win" the booking pass first. This is the one
target rank at which the marginal, no-competition probability above IS
the task's true conditional booking probability for that candidate,
exactly -- not an approximation, and not a claim that generalizes to any
other rank (M12 design memo Section 8: for target_rank > 1 this identity
does NOT hold, which is exactly why M12-A restricts itself to rank=1).

FORMULAS ARE NEVER REWRITTEN FROM MEMORY: every probability comes from
`simulator.behavior_model`'s existing, unmodified public functions
(`examination_probability`, `view_probability`, `contact_probability`,
`booking_probability`, `completion_probability`) and its existing,
unmodified private helpers (`_bridge_grants`, `_category_match_score`,
`_price_fit`) -- the SAME functions `experiments/dgp_feature_audit.py`'s
`ground_truth_booking_probability_frame` (M9.6) already reuses for the
identical rank=1 marginal quantity over the WHOLE W(q) population. This
module does not call that function (see "INDEPENDENCE" below for why) but
computes the mathematically IDENTICAL quantity, scoped to a caller-
supplied set of (task_id, worker_id) target actions rather than the whole
population -- appropriate for M12-A, which only ever needs a handful of
nominated candidates (one per task per target policy) rather than every
W(q) member.

===============================================================================
INDEPENDENCE (M12-A non-negotiable)
===============================================================================

This module NEVER reads `world.interactions` (the observed log), NEVER
reads a propensity, NEVER calls `simulator.replay`, NEVER consumes an RNG,
and NEVER imports `evaluation.ips` / `evaluation.dr` /
`evaluation.policy_evaluation` (its own import list below contains none of
them). It reads only: `world.tasks`, `world.workers` (both observable,
already-acquired) and `GroundTruth.hidden_workers` / `.hidden_customers` /
`.suitability_by_pair` (ground truth, loaded once via
`evaluation.funnel_metrics.load_ground_truth`, unmodified). Given the
identical inputs, the result is always identical -- no hidden-state
mutation, no caching side effect, no randomness of any kind. Deliberately
does NOT import `experiments.dgp_feature_audit` (whose module-level
import list pulls in `evaluation.ips` for an unrelated function this
module never calls) -- kept fully separate so this module's own direct
import graph is unambiguous evidence of estimator-independence, not merely
an unused transitive relationship.
"""

from typing import Dict, Iterable, Tuple

import pandas as pd

from evaluation.funnel_metrics import GroundTruth
from experiments.run_single import ObservableWorld
from simulator.behavior_model import (
    _bridge_grants,
    _category_match_score,
    _price_fit,
    booking_probability,
    completion_probability,
    contact_probability,
    examination_probability,
    view_probability,
)

#: The controlled rank -- see module docstring's "WHY THIS IS EXACT AT
#: RANK=1". Deliberately an independent literal here (never imported from
#: experiments/dgp_feature_audit.py's own GROUND_TRUTH_RANK_POSITION),
#: precisely to keep this module's import graph free of any evaluation.ips
#: transitive dependency -- see module docstring "INDEPENDENCE".
TARGET_RANK_POSITION = 1

TargetActionKey = Tuple[str, str]  # (task_id, worker_id)


def rank1_target_values(
    target_actions: Iterable[TargetActionKey],
    world: ObservableWorld,
    ground_truth: GroundTruth,
    taxonomy: dict,
) -> Dict[TargetActionKey, dict]:
    """
    `{(task_id, worker_id): {"booking": V_booking, "completion":
    V_completion}}` for exactly the requested (task_id, worker_id) pairs --
    never the whole W(q) population, and never any pair not explicitly
    requested. Each pair is computed independently: this function never
    inspects any OTHER candidate on the same task (module docstring's
    "no-preemption" argument requires exactly this -- a rank-1 candidate's
    value must not depend on who else exists), so calling this with an
    additional, unrelated target action can never change an already-
    requested pair's own value.

    Raises `KeyError` if a requested pair is not a genuine W(q) member
    (missing from `ground_truth.suitability_by_pair`) -- never a
    fabricated value for a candidate outside the true candidate pool.
    """
    bridge_grants = _bridge_grants(taxonomy)
    tasks_idx = world.tasks.set_index("task_id", drop=False)
    workers_idx = world.workers.set_index("worker_id", drop=False)
    customers_idx = ground_truth.hidden_customers.set_index("customer_id", drop=False)
    hidden_workers_idx = ground_truth.hidden_workers.set_index("worker_id", drop=False)

    result: Dict[TargetActionKey, dict] = {}
    for task_id, worker_id in target_actions:
        key = (task_id, worker_id)
        if key in result:
            continue
        if key not in ground_truth.suitability_by_pair:
            raise KeyError(
                f"rank1_target_values: (task_id={task_id!r}, worker_id={worker_id!r}) is not a member of "
                "W(q) -- missing from ground_truth.suitability_by_pair"
            )

        S = ground_truth.suitability_by_pair[key]
        task = tasks_idx.loc[task_id]
        worker = workers_idx.loc[worker_id]
        customer = customers_idx.loc[task["customer_id"]]

        category_match_score = _category_match_score(
            task["declared_category"], worker["declared_category"], worker["declared_subskill_tags"], bridge_grants,
        )
        price_fit = _price_fit(worker["declared_price"], task["budget"])
        verification_flag = bool(worker["verification_flag"])

        exam_p = examination_probability(TARGET_RANK_POSITION, customer["comparison_thoroughness"], task["urgency"])
        view_p = view_probability(category_match_score, verification_flag, price_fit, TARGET_RANK_POSITION)
        contact_p = contact_probability(
            S, customer["price_sensitivity"], customer["trust_sensitivity"], price_fit, category_match_score, verification_flag,
        )
        book_p = booking_probability(
            S, customer["price_sensitivity"], customer["trust_sensitivity"], price_fit, verification_flag, customer["customer_type"],
        )
        v_booking = exam_p * view_p * contact_p * book_p

        true_reliability = float(hidden_workers_idx.loc[worker_id, "true_reliability"])
        v_completion = v_booking * completion_probability(true_reliability, S)

        result[key] = {"booking": v_booking, "completion": v_completion}

    return result


def rank1_booking_value_by_pair(
    target_actions: Iterable[TargetActionKey], world: ObservableWorld, ground_truth: GroundTruth, taxonomy: dict,
) -> Dict[TargetActionKey, float]:
    """`{(task_id, worker_id): V_booking}` -- BOOKING projection of `rank1_target_values`."""
    return {k: v["booking"] for k, v in rank1_target_values(target_actions, world, ground_truth, taxonomy).items()}


def rank1_completion_value_by_pair(
    target_actions: Iterable[TargetActionKey], world: ObservableWorld, ground_truth: GroundTruth, taxonomy: dict,
) -> Dict[TargetActionKey, float]:
    """`{(task_id, worker_id): V_completion}` -- COMPLETION projection of `rank1_target_values`."""
    return {k: v["completion"] for k, v in rank1_target_values(target_actions, world, ground_truth, taxonomy).items()}
