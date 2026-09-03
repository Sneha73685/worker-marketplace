"""
evaluation/ips.py

===============================================================================
SCOPE (Inverse Propensity Scoring milestone) -- read this before anything else
===============================================================================

Implements ORDINARY (population-normalized) Inverse Propensity Scoring for
ONE specific, carefully-derived estimand -- not the general "IPS formula"
applied indiscriminately to every exposed candidate. See "WHY THIS ESTIMAND"
below for the reasoning that ruled out the more naive alternatives.

NOT implemented here, deliberately, deferred to future milestones: SNIPS
(self-normalized IPS), doubly robust estimation, the direct method, any
model-based reward estimation, counterfactual simulation, policy-value
confidence intervals, significance/hypothesis testing, or bootstrap
inference. `total_weight`/`maximum_weight`/`effective_sample_size` are
exposed purely as DIAGNOSTICS (e.g. so a later SNIPS milestone need not
recompute them); this module never divides `numerator` by `total_weight` to
produce `estimate` -- that would be SNIPS, not IPS.

===============================================================================
1. EVALUATION UNIT: ONE TASK, AT MOST ONE OBSERVATION EACH
===============================================================================

Each TASK (not each exposed candidate) contributes at most one IPS
observation. This is a deliberate, load-bearing design choice, not an
oversight -- see "WHY THIS ESTIMAND" below. A task with N exposed
candidates is NOT treated as N independent contextual-bandit draws; every
candidate on the task other than the one, single candidate the target
policy nominates is never even inspected past its worker_id (module
docstring, "SLATE WARNING", below). This sidesteps the double-counting and
within-task-dependence problems entirely, by construction, rather than by
a downstream correction.

===============================================================================
2. TARGET POLICY: A SINGLE (worker, target_rank) ACTION PER TASK, FROM MODEL
   RANK ONLY
===============================================================================

A `TargetPolicy` is `Callable[[TaskEvaluationRecord], TargetAction | None]`,
where `TargetAction(worker_id, target_rank)` names exactly one candidate and
exactly one rank. The default, `model_top1_at_rank1`, asks: "would the
logging/exposure policy's rank-1 slot have gone to the same worker the
model itself ranks #1?" -- built via the general `model_rank_at_target_rank
(model_rank, target_rank)` factory, which nominates whichever candidate the
MODEL placed at `model_rank`, as the target for logging rank `target_rank`.

Every target-policy function here reads ONLY `CandidateEvaluationRow.
model_rank`/`.worker_id` -- never `.exposed`, `.exposure_rank`, `.propensity`,
or `.interaction` -- so the target action is always determined BEFORE, and
independently of, both the actual logging outcome and the observed reward
(module docstring points 6/7/16/17 in the milestone brief; proven directly
by `tests/test_ips.py`'s source-inspection test on these exact functions,
mirroring `evaluation/exposure_metrics.py`'s own "no propensity
recomputation" source-inspection convention).

WHY A SINGLE (worker, target_rank) PAIR, NOT "worker w, any rank": the
logged propensity `pi(w, r | q) = (1-epsilon)*1[r=heuristic_rank(w,q)] +
epsilon/|W(q)|` (simulator/exposure_policy.py, canonical-architecture.md
Section 12) is an EXACT-RANK propensity -- the probability the logging
policy assigns worker w to the SPECIFIC rank r, not the probability w is
shown at ANY rank. canonical-architecture.md Section 12 says this
explicitly: "P(worker appears in top-N) = Sum_{r=1}^{N} pi(w,r|q) is a
DISTINCT, MARGINAL quantity -- M4 does not use it." Reconstructing that sum
would require `heuristic_rank(w,q)` for every candidate, which
`CandidateEvaluationRow` does not carry and this module is FORBIDDEN from
recomputing (see "NO PROPENSITY RECOMPUTATION" below). So a target action
of "worker w, unspecified rank" cannot be identified from `EvaluationInput`
without either fabricating a marginal probability or recomputing the
logging policy -- both forbidden. A target action of "worker w AT rank r"
CAN be identified: it is exactly `pi(w, r | q)` at the one value of r the
target policy names, and that is precisely what
`CandidateEvaluationRow.propensity` already records whenever the observed
logging action happens to equal the target action (see point 5 below).

WHY THIS ESTIMAND (over the alternatives the milestone brief explicitly
asks to have been ruled out):
  - "target = model's top-N SET, as a single joint slate action": REJECTED.
    The mixture policy's (1-epsilon) branch is a single fixed permutation of
    the FULL pool and its epsilon branch is a uniformly random permutation
    of the FULL pool -- ranks are jointly dependent across workers, so the
    slate-level probability of one specific observed top-N ORDERING is not
    the product of the per-worker marginals and is not recoverable from
    `pi(w, r_observed | q)` values alone. No slate propensity is stored
    anywhere. See "SLATE WARNING" below.
  - "candidate-level: every exposed candidate is its own bandit
    observation": REJECTED as the estimand actually computed here (though
    the module remains candidate-level in the sense that its one action per
    task IS a single-candidate action). Treating all N exposed candidates
    of one task as N independent draws would (a) double-count one task's
    outcome up to N times, and (b) require a target policy that names a
    DIFFERENT target action per candidate examined, which is incoherent --
    a policy names ONE action per context. The brief's own "CANDIDATE-LEVEL
    IPS" section requires exactly this choice to be made explicitly and
    non-mixed; this module makes it: the unit is the TASK, and the task's
    single target action happens to be a candidate-level action.

===============================================================================
3. LOGGING ACTION / MATCH ("SUPPORTED")
===============================================================================

For task q with target action (w*, r*): let `candidate` be q's own
`CandidateEvaluationRow` for worker_id == w* (found directly on the SAME
row the target policy read `model_rank` off of -- never a second worker-id
join against a different collection, so a "model-vs-exposure comparison
with mismatched worker IDs" is structurally unreachable here, exactly as in
evaluation/exposure_metrics.py). The task is SUPPORTED
(`TaskIPSEstimate.supported = True`) iff `candidate.exposed` is True AND
`candidate.exposure_rank == r*` -- i.e. the logging policy's ACTUAL,
OBSERVED action for this task was exactly the target action. This is a
genuine equality check on the recorded exposure outcome; it is never
inferred from the observed interaction/reward.

A task can be UNSUPPORTED (target action not the one the logging policy
actually took) for a target policy whose target action nonetheless
frequently IS what gets logged in OTHER tasks -- "actual exposure !=
target policy" for one task does not mean the target policy is invalid; it
means that task's indicator is 0 and it contributes exactly 0 to the
numerator (module docstring point in "IMPORTANT SCIENTIFIC TEST",
tests/test_ips.py::test_unsupported_task_contributes_zero_and_supported_task_still_uses_its_own_logged_propensity).

===============================================================================
4. REWARD
===============================================================================

`RewardKind.BOOKING` / `.COMPLETION`: binary 0.0/1.0, read directly from
`interaction["funnel_depth"]` (simulator/behavior_model.py's canonical
0=impression/1=viewed/2=contacted/3=booked/4=completed cascade,
canonical-architecture.md Section 5) -- BOOKING is 1.0 iff funnel_depth >=
3, COMPLETION is 1.0 iff funnel_depth >= 4. Both are well-defined (never
`None`) for ANY present `interaction` mapping, since `funnel_depth` is
always populated for a real shown-worker interaction row -- there is no
missingness problem for these two reward kinds under the actual simulator
pipeline (`interaction is None` for a supported/matched candidate can only
happen for an incomplete `EvaluationInput` a caller assembled by hand,
never from `simulator.behavior_model.run_cascade`'s own output, which emits
exactly one row per shown worker).

`RewardKind.RATING`: the observed `interaction["rating"]`, defined ONLY
when `interaction["booking_outcome"] == "completed"` AND a rating value is
actually present (canonical-architecture.md Section 5: "rating... null
unless booking_outcome=completed" -- the converse is not guaranteed, see
evaluation/funnel_metrics.py's own `test_completion_without_rating_is_
allowed`). Rating is therefore UNDEFINED, not zero, for the (typically
large) majority of tasks where the target action was supported but the
resulting booking never completed with a rating. `extract_reward` returns
`None` for "undefined," never `0.0` or `nan` -- this module never treats a
missing rating (or a missing interaction row) as a zero reward (module
docstring point 7 / "Do not silently treat missing rating as zero").

WHAT "REWARD UNDEFINED" DOES TO THE ESTIMATE: a task that is SUPPORTED but
whose reward is undefined for the requested `reward_kind` cannot honestly
be assigned either a valid weighted term (we do not know the reward) or a
0 contribution (0 would be a real, different outcome -- "not booked" is a
genuine 0 for BOOKING, but "no rating recorded" is not a genuine 0 for
RATING). Such tasks are therefore excluded from BOTH the numerator and the
denominator entirely (`TaskIPSEstimate.included_in_denominator = False`,
counted separately in `IPSEstimate.reward_undefined_count`) -- never
folded in as an implicit zero. For BOOKING/COMPLETION this exclusion is
expected to be empty in practice (see above); for RATING it will typically
be the majority of supported tasks, and `IPSEstimate.reward_undefined_count`
makes that explicit rather than silently shrinking the population. This
means a RATING-reward `IPSEstimate.denominator` is smaller, and describes a
narrower population ("supported AND resulted in a rated completion, or
unsupported"), than a BOOKING/COMPLETION estimate over the identical
`EvaluationInput` would -- `IPSEstimate` reports every count needed to see
this, and callers must not compare `estimate` values across reward kinds
as if they shared one denominator.

===============================================================================
5. PROPENSITY: CONSUMED, NEVER RECOMPUTED
===============================================================================

The only propensity this module ever reads is
`CandidateEvaluationRow.propensity` for the ONE matched (supported)
candidate per task -- copied verbatim, by `evaluation.harness.
build_task_evaluation_record`, from `simulator.exposure_policy.
apply_exposure_policy`'s own `compute_rank_propensity` output (itself
`pi(w, r | q)` evaluated at the worker's actual logged rank). This module
never imports `simulator.exposure_policy` or any other `simulator` module,
never calls `compute_rank_propensity`/`apply_exposure_policy`/
`generate_exposure`, and never reconstructs epsilon, `heuristic_rank`, or
pool size from anything -- enforced by
`tests/test_ips.py::test_ips_imports_no_forbidden_modules` (an AST import
scan) and `test_ips_never_recomputes_propensity_or_target_policy_from_
observed_data` (a source-inspection check on the actual function bodies,
mirroring `evaluation/exposure_metrics.py`'s own precedent).

Because the target action's exposure_rank equals `r*` by the definition of
"supported" (point 3 above), the recorded `candidate.propensity` for a
supported task IS `pi(w*, r* | q)` exactly -- the correct denominator for
this task's IPS term, already computed once, by the logging policy itself,
at generation time.

===============================================================================
6. SLATE WARNING: CANDIDATE PROPENSITY IS NOT SLATE PROPENSITY
===============================================================================

`candidate.propensity` describes the marginal event "worker w* lands at
rank r*" -- it says NOTHING about which other workers filled the remaining
shown slots, and this module never asks. Two tasks whose target candidate
has the identical worker/rank/propensity can have completely different
OTHER shown candidates; `compute_task_ips` produces the identical
`TaskIPSEstimate` for the target candidate in both cases
(tests/test_ips.py::test_propensity_is_per_candidate_not_per_slate proves
this directly, by construction, not by assertion on a derived number). This
module implements ONLY the candidate-level (single-worker, single-rank)
IPS estimand; it does NOT implement, and cannot correctly derive from the
current schema, a whole-top-N-slate value estimator. A future slate-level
estimator would need the logging policy to record (or make reconstructible)
a genuine joint slate probability -- e.g. the full-pool permutation
probability of the observed ordering -- which the current
`EXPOSURE_COLUMNS` schema (task_id, worker_id, rank_position, propensity,
policy_id) does not carry and this module does not fabricate.

===============================================================================
7. NORMALIZATION -- ORDINARY (POPULATION-NORMALIZED) IPS, NOT SNIPS
===============================================================================

    estimate = numerator / denominator
             = ( Sum_i  I_i * r_i / pi_i )  /  N

where the sum runs over every task with an identifiable target action
(`evaluated_count`), `I_i` is 1 iff that task was supported (point 3), and
`N = denominator = evaluated_count - reward_undefined_count` (point 4).
This is population-normalized IPS: the denominator is the (reward-
definable) population size, fixed independent of the realized weights --
NEVER `Sum_i I_i / pi_i` (the sum of weights), which would be SNIPS. This
module never computes that ratio as `estimate`; `total_weight` is exposed
only as a diagnostic (point on scope, above).

===============================================================================
8. POSITIVITY
===============================================================================

A supported task's `candidate.propensity` must be present, finite, and in
`(0, 1]` (matching evaluation/exposure_metrics.py's own validation
convention for the same recorded field) -- violated exactly when the input
is malformed (never possible from the real epsilon-mixture policy's own
output, which is provably in `(0, 1]` for every exposed worker). Violation
raises `ValueError` immediately (module docstring, "fail loudly," never a
silent drop or an epsilon-smoothed substitute -- no propensity is ever
replaced or smoothed by this module). `IPSEstimate.zero_or_missing_
propensity_count` is therefore always 0 in any successfully-returned
result and `positive_propensity_count` always equals `supported_count` --
kept as explicit fields (rather than omitted) purely so this module's
return schema is self-describing, matching evaluation/exposure_metrics.py's
identical `zero_propensity_count`/`invalid_propensity_count` precedent.

===============================================================================
9. MULTIPLE CANDIDATES PER TASK / DEPENDENCE
===============================================================================

Because the evaluation unit is the TASK (point 1), a task's other exposed
candidates never enter the computation, so within-task dependence among
candidates (they all arise from ONE customer's single funnel walk) is not
an issue for this estimator -- it never treats them as separate
observations to begin with. Across TASKS, observations are still not
proven independent (shared customers, shared workers, shared world state)
-- this module makes a POINT estimate only; no standard errors, confidence
intervals, or significance tests are computed or implied (future
milestone, evaluation/significance.py).

===============================================================================
10. UNDEFINED ESTIMATE CONVENTION
===============================================================================

`denominator == 0` (no reward-definable evaluated population -- e.g. an
empty `EvaluationInput`, or every task's target action absent/reward-
undefined) yields `estimate = float("nan")`, matching every other NaN-on-
zero-denominator convention already established in
evaluation/funnel_metrics.py and evaluation/exposure_metrics.py. This
module never returns a plausible-looking number (e.g. 0.0) when the
estimator is actually unidentified from the data given.
"""

import math
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from evaluation.harness import CandidateEvaluationRow, EvaluationInput, TaskEvaluationRecord


def _safe_rate(numerator: float, denominator: float) -> float:
    """numerator / denominator, or `float("nan")` when denominator is 0 --
    this module's zero-denominator policy, matching evaluation/
    funnel_metrics.py and evaluation/exposure_metrics.py."""
    if denominator == 0:
        return math.nan
    return numerator / denominator


# ---------------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------------


class RewardKind(Enum):
    """See module docstring section 4. BOOKING/COMPLETION are always
    defined for any present interaction row; RATING is defined only for a
    rated, completed booking -- see `extract_reward` and the module
    docstring's "WHAT REWARD UNDEFINED DOES TO THE ESTIMATE"."""

    BOOKING = "booking"
    COMPLETION = "completion"
    RATING = "rating"


def extract_reward(interaction, reward_kind: RewardKind):
    """
    Deterministic reward extraction from ONE candidate's observed
    `interaction` mapping (or `None`) -- reads only `funnel_depth`/
    `booking_outcome`/`rating`, the observable interaction fields already
    established by simulator/behavior_model.py's INTERACTION_COLUMNS.
    Never touches hidden state, suitability, or any field not already
    present on the interaction row. Returns `None` (never `0.0`) when the
    reward is genuinely undefined for `reward_kind` -- see module docstring
    section 4.
    """
    if interaction is None:
        return None

    if reward_kind is RewardKind.BOOKING:
        funnel_depth = interaction.get("funnel_depth")
        return 1.0 if funnel_depth is not None and funnel_depth >= 3 else 0.0

    if reward_kind is RewardKind.COMPLETION:
        funnel_depth = interaction.get("funnel_depth")
        return 1.0 if funnel_depth is not None and funnel_depth >= 4 else 0.0

    if reward_kind is RewardKind.RATING:
        if interaction.get("booking_outcome") != "completed":
            return None
        rating = interaction.get("rating")
        if rating is None or (isinstance(rating, float) and math.isnan(rating)):
            return None
        return float(rating)

    raise ValueError(f"extract_reward: unknown reward_kind {reward_kind!r}")


# ---------------------------------------------------------------------------
# Target policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetAction:
    """A single-candidate, single-rank action: 'the target policy wants
    worker_id shown at logging rank target_rank.' Never a set/slate of
    multiple workers -- see module docstring section 6."""

    worker_id: str
    target_rank: int


TargetPolicy = Callable[[TaskEvaluationRecord], "TargetAction | None"]


def model_rank_at_target_rank(model_rank: int, target_rank: int) -> TargetPolicy:
    """
    Build a `TargetPolicy` that nominates whichever candidate the MODEL
    placed at `model_rank` (reading only `CandidateEvaluationRow.
    model_rank`/`.worker_id` -- never `.exposed`/`.exposure_rank`/
    `.propensity`/`.interaction`, module docstring section 2), as the
    target for logging rank `target_rank`. Returns `None` for a task with
    zero candidates (no target action identifiable). Raises `ValueError` if
    a non-empty task does not have EXACTLY one candidate at `model_rank`
    (a malformed ranking -- `evaluation.harness.rank_candidates`'s own
    output never produces this, so this only ever fires on a hand-built,
    malformed `TaskEvaluationRecord`).
    """
    if not isinstance(model_rank, int) or isinstance(model_rank, bool) or model_rank < 1:
        raise ValueError(f"model_rank_at_target_rank: model_rank must be a positive integer, got {model_rank!r}")
    if not isinstance(target_rank, int) or isinstance(target_rank, bool) or target_rank < 1:
        raise ValueError(f"model_rank_at_target_rank: target_rank must be a positive integer, got {target_rank!r}")

    def _policy(task_record: TaskEvaluationRecord):
        if not task_record.candidates:
            return None
        matches = [c.worker_id for c in task_record.candidates if c.model_rank == model_rank]
        if len(matches) != 1:
            raise ValueError(
                f"model_rank_at_target_rank({model_rank}, {target_rank}): task {task_record.task_id!r} has "
                f"{len(matches)} candidate(s) at model_rank {model_rank}, expected exactly 1"
            )
        return TargetAction(worker_id=matches[0], target_rank=target_rank)

    return _policy


#: Default target policy: "would the logging policy's rank-1 slot have
#: gone to the model's own top-1 pick?" -- module docstring section 2.
model_top1_at_rank1: TargetPolicy = model_rank_at_target_rank(1, 1)


# ---------------------------------------------------------------------------
# Per-task IPS
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskIPSEstimate:
    """
    One task's contribution to the IPS estimate. `target_action is None`
    means no target action was identifiable (empty candidate pool) -- the
    task is excluded from every count. Otherwise `supported` records
    whether the logging policy's OBSERVED action matched the target action
    exactly (point 3); `reward`/`propensity`/`weight`/`weighted_reward` are
    all `None` unless `supported` AND the reward is defined (point 4) --
    `included_in_denominator` is true exactly in that case, or when the
    task is a genuine 0-contribution (`target_action` identified but not
    `supported`).
    """

    task_id: str
    policy_id: str | None
    target_action: TargetAction | None
    supported: bool
    reward: float | None
    propensity: float | None
    weight: float | None
    weighted_reward: float | None
    included_in_denominator: bool


def _find_candidate(task_record: TaskEvaluationRecord, worker_id: str) -> CandidateEvaluationRow:
    matches = [c for c in task_record.candidates if c.worker_id == worker_id]
    if len(matches) != 1:
        raise ValueError(
            f"compute_task_ips: task {task_record.task_id!r} has {len(matches)} candidate(s) with "
            f"worker_id {worker_id!r}, expected exactly 1"
        )
    return matches[0]


def _validate_propensity(task_id: str, worker_id: str, propensity) -> None:
    if propensity is None:
        raise ValueError(
            f"compute_task_ips: task {task_id!r} worker {worker_id!r} is exposed at the target rank but "
            "has no propensity recorded"
        )
    if not isinstance(propensity, (int, float)) or isinstance(propensity, bool) or not math.isfinite(propensity):
        raise ValueError(
            f"compute_task_ips: task {task_id!r} worker {worker_id!r} has non-finite propensity {propensity!r}"
        )
    if not (0 < propensity <= 1):
        raise ValueError(
            f"compute_task_ips: task {task_id!r} worker {worker_id!r} has propensity {propensity!r} "
            "outside the valid range (0, 1]"
        )


def compute_task_ips(
    task_record: TaskEvaluationRecord,
    reward_kind: RewardKind = RewardKind.BOOKING,
    target_policy: TargetPolicy = model_top1_at_rank1,
) -> TaskIPSEstimate:
    """
    Compute one task's `TaskIPSEstimate` -- see module docstring sections
    1-4 for the full estimand definition. `target_policy` is called first,
    on `task_record` alone, before any exposure/interaction/reward data is
    consulted (module docstring point 2). Raises `ValueError` on a
    malformed target action (see `model_rank_at_target_rank`) or an
    invalid propensity on a supported task (module docstring section 8).
    """
    target_action = target_policy(task_record)
    if target_action is None:
        return TaskIPSEstimate(
            task_id=task_record.task_id, policy_id=task_record.policy_id, target_action=None,
            supported=False, reward=None, propensity=None, weight=None, weighted_reward=None,
            included_in_denominator=False,
        )

    candidate = _find_candidate(task_record, target_action.worker_id)
    supported = candidate.exposed and candidate.exposure_rank == target_action.target_rank

    if not supported:
        return TaskIPSEstimate(
            task_id=task_record.task_id, policy_id=task_record.policy_id, target_action=target_action,
            supported=False, reward=None, propensity=None, weight=None, weighted_reward=None,
            included_in_denominator=True,
        )

    _validate_propensity(task_record.task_id, candidate.worker_id, candidate.propensity)
    propensity = float(candidate.propensity)

    reward = extract_reward(candidate.interaction, reward_kind)
    if reward is None:
        return TaskIPSEstimate(
            task_id=task_record.task_id, policy_id=task_record.policy_id, target_action=target_action,
            supported=True, reward=None, propensity=propensity, weight=None, weighted_reward=None,
            included_in_denominator=False,
        )

    weight = 1.0 / propensity
    return TaskIPSEstimate(
        task_id=task_record.task_id, policy_id=task_record.policy_id, target_action=target_action,
        supported=True, reward=reward, propensity=propensity, weight=weight,
        weighted_reward=reward * weight, included_in_denominator=True,
    )


# ---------------------------------------------------------------------------
# Aggregate IPS
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IPSEstimate:
    """
    The complete ordinary-IPS result for one `EvaluationInput` and one
    `(reward_kind, target_policy)` pair -- see module docstring section 7
    for the exact normalization. `estimate = numerator / denominator`,
    NaN when `denominator == 0` (section 10). `evaluated_count` is the raw
    population of tasks with an identifiable target action; `denominator`
    is `evaluated_count - reward_undefined_count` (section 4).
    `positive_propensity_count`/`zero_or_missing_propensity_count` describe
    the propensity validity of `supported_count` tasks and are always
    `(supported_count, 0)` in a successfully-returned result (section 8).
    `total_weight`/`maximum_weight`/`effective_sample_size` are diagnostics
    over the tasks actually contributing to `numerator` -- NEVER used to
    compute `estimate` (that would be SNIPS; see the module-level scope
    banner).
    """

    reward_kind: RewardKind
    estimate: float
    numerator: float
    denominator: int

    evaluated_count: int
    supported_count: int
    unsupported_count: int
    reward_undefined_count: int

    positive_propensity_count: int
    zero_or_missing_propensity_count: int

    total_weight: float
    maximum_weight: float
    effective_sample_size: float

    task_estimates: tuple


def compute_ips(
    evaluation_input: EvaluationInput,
    reward_kind: RewardKind = RewardKind.BOOKING,
    target_policy: TargetPolicy = model_top1_at_rank1,
) -> IPSEstimate:
    """
    Compute the complete ordinary-IPS result for `evaluation_input`: every
    task's `TaskIPSEstimate` (via `compute_task_ips`, unchanged) plus the
    pooled counts/estimate across all of them (module docstring section 7).

    An empty `EvaluationInput` (`task_records == ()`) is valid and returns
    `IPSEstimate(estimate=nan, numerator=0.0, denominator=0,
    evaluated_count=0, ..., task_estimates=())` -- see section 10.
    """
    task_estimates = tuple(
        compute_task_ips(task_record, reward_kind=reward_kind, target_policy=target_policy)
        for task_record in evaluation_input.task_records
    )

    evaluated = [t for t in task_estimates if t.target_action is not None]
    evaluated_count = len(evaluated)
    supported = [t for t in evaluated if t.supported]
    supported_count = len(supported)
    unsupported_count = evaluated_count - supported_count
    reward_undefined = [t for t in supported if t.reward is None]
    reward_undefined_count = len(reward_undefined)
    denominator = evaluated_count - reward_undefined_count

    contributing = [t for t in supported if t.reward is not None]
    numerator = sum(t.weighted_reward for t in contributing)
    weights = [t.weight for t in contributing]
    total_weight = sum(weights) if weights else 0.0
    maximum_weight = max(weights) if weights else math.nan
    sum_w_sq = sum(w * w for w in weights)
    effective_sample_size = _safe_rate(total_weight ** 2, sum_w_sq) if weights else math.nan

    return IPSEstimate(
        reward_kind=reward_kind,
        estimate=_safe_rate(numerator, denominator),
        numerator=numerator,
        denominator=denominator,
        evaluated_count=evaluated_count,
        supported_count=supported_count,
        unsupported_count=unsupported_count,
        reward_undefined_count=reward_undefined_count,
        positive_propensity_count=supported_count,
        zero_or_missing_propensity_count=0,
        total_weight=total_weight,
        maximum_weight=maximum_weight,
        effective_sample_size=effective_sample_size,
        task_estimates=task_estimates,
    )
