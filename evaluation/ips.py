"""
evaluation/ips.py

===============================================================================
SCOPE (Inverse Propensity Scoring milestone) -- read this before anything else
===============================================================================

Implements ORDINARY (population-normalized) Inverse Propensity Scoring
(`compute_ips`/`IPSEstimate`) AND Self-Normalized Inverse Propensity Scoring
(`compute_snips`/`SNIPSEstimate`) for ONE specific, carefully-derived
estimand -- not the general "IPS formula" applied indiscriminately to every
exposed candidate. See "WHY THIS ESTIMAND" below for the reasoning that
ruled out the more naive alternatives, and section 11 ("SNIPS") for exactly
how SNIPS differs from IPS -- normalization ONLY; the evaluation unit,
target policy, reward semantics, logging-action/support rule, propensity
semantics, and positivity rule below are IDENTICAL for both estimators,
enforced by both calling the exact same `compute_task_ips` per task.

NOT implemented here, deliberately, deferred to future milestones: doubly
robust estimation, the direct method, any model-based reward estimation,
counterfactual simulation, policy-value confidence intervals,
significance/hypothesis testing, or bootstrap inference. Also NOT
implemented: any candidate-level or slate-level SNIPS/IPS -- both
estimators remain task-level (section 1) for the identical reasons.
`maximum_weight`/`effective_sample_size` are exposed purely as
DIAGNOSTICS on both `IPSEstimate` and `SNIPSEstimate`; `IPSEstimate` never
divides `numerator` by `total_weight` to produce its `estimate` (that is
exactly what `compute_snips` does instead -- see section 11).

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
NEVER `Sum_i I_i / pi_i` (the sum of weights), which is SNIPS's denominator,
not IPS's (section 11). `IPSEstimate.estimate` is always `numerator /
denominator` as defined here; `IPSEstimate.total_weight` is exposed only as
a diagnostic and is never divided into `numerator` to produce
`IPSEstimate.estimate` (that division is exactly `SNIPSEstimate.estimate`
instead -- a genuinely different number, computed by the genuinely
different `compute_snips`, from the identical per-task contributions).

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

===============================================================================
11. SNIPS: SELF-NORMALIZED IPS -- THE ONLY DIFFERENCE FROM IPS IS THE
    DENOMINATOR
===============================================================================

`compute_snips`/`SNIPSEstimate` reuse EVERY estimand decision above
UNCHANGED -- evaluation unit (section 1), target policy (section 2),
logging-action/support rule (section 3), reward semantics (section 4),
propensity semantics (section 5), the slate limitation (section 6), and
positivity (section 8). Concretely: `compute_snips` calls the exact same
`compute_task_ips` per task, with the exact same `target_policy`/
`reward_kind` parameters, and only the AGGREGATION across tasks differs.
This is enforced by construction, not merely documented: both `compute_ips`
and `compute_snips` build their per-task `TaskIPSEstimate` tuple by calling
`compute_task_ips` and then pool it through the shared, private
`_pool_task_estimates` helper -- there is exactly one implementation of
"which tasks are evaluated/supported/reward-defined" and "what a
contributing task's weight/weighted_reward is" in this entire module.

    IPS:      Sum_q  I_q * r_q / pi_q               SNIPS:    Sum_q  I_q * r_q / pi_q
              -------------------------                       -------------------------
                        N                                       Sum_q  I_q / pi_q

(`q` indexes tasks; each task contributes AT MOST one target action, exactly
as in every section above.) The NUMERATOR (`Sum_q I_q r_q / pi_q`) is
IDENTICAL between the two estimators -- `IPSEstimate.numerator ==
SNIPSEstimate.numerator` for the same `(evaluation_input, reward_kind,
target_policy)` always holds exactly, not approximately. The DENOMINATOR is
NOT: `IPSEstimate.estimate = numerator / IPSEstimate.denominator` (the
reward-definable POPULATION SIZE, `evaluated_count - reward_undefined_
count` -- a plain count, independent of the realized propensity values).
`SNIPSEstimate.estimate = numerator / SNIPSEstimate.total_weight`, where
`total_weight = Sum_q I_q / pi_q` is the SUM OF INVERSE-PROPENSITY WEIGHTS
over exactly the supported, reward-defined tasks that contribute to the
numerator -- NEVER the task count, candidate count, exposure count, or
`IPSEstimate.denominator`. `SNIPSEstimate` deliberately has NO field named
`denominator`, precisely so "the IPS denominator" and "the SNIPS
denominator" can never be confused by name -- its own denominator is named
`total_weight` (the mathematical formula above is what "denominator" means;
the field name is unambiguous about which quantity it is).

SCIENTIFIC INTERPRETATION (do not overclaim past this):
  - IPS is population-normalized: unbiased for the target policy's value
    under standard IPS assumptions (correct/positive logging propensities
    for the target action, which section 8's validation enforces) -- but
    can have HIGH VARIANCE when weights are large (section on "POSITIVITY"
    diagnostics; `maximum_weight`/`effective_sample_size` size this up).
  - SNIPS is self-normalized: dividing by the realized `total_weight`
    instead of a fixed population size GENERALLY REDUCES VARIANCE IN
    PRACTICE (the classic motivation for self-normalized importance
    sampling), but this module makes NO stronger claim than that. SNIPS is
    NOT claimed to be unbiased -- self-normalization introduces a genuine
    FINITE-SAMPLE BIAS (the ratio of two random sums is not, in general, an
    unbiased estimator of the ratio of their expectations), which
    shrinks only asymptotically as the supported, reward-defined sample
    grows. SNIPS does NOT solve positivity violations: it still requires
    genuine target-action support (`total_weight == 0` -- no supported,
    reward-defined task -- yields `estimate = NaN`, exactly like IPS, never
    a smoothed or substituted number) and still uses the IDENTICAL
    positivity-validated propensities as IPS (section 8) -- self-
    normalizing the denominator does not relax what counts as a valid
    propensity, and does not rescue an estimate from a genuinely
    unsupported target policy. Neither estimator is claimed to identify a
    causal effect beyond the standard off-policy-evaluation assumptions
    already spelled out above (correct target-action determination,
    correct logged propensities, no unmeasured confounding beyond what the
    logging policy's own randomization already accounts for).

REWARD-UNDEFINED / SUPPORT SEMANTICS ARE IDENTICAL TO IPS: a task that is
supported but reward-undefined for `reward_kind` is excluded from BOTH
`total_weight` and `numerator` (never folded in as an implicit zero-reward
or a zero-weight term) -- the exact same exclusion rule as section 4,
applied by the exact same shared pooling code. An unsupported task
contributes literally nothing to `total_weight` either (there is no `I_q *
1/pi_q` term to add when `I_q = 0` -- unlike `IPSEstimate.denominator`,
which DOES count an unsupported task, `SNIPSEstimate.total_weight` never
does, since `total_weight` sums weights only over CONTRIBUTING tasks).

UNDEFINED ESTIMATE: `SNIPSEstimate.estimate` is `float("nan")` whenever
`total_weight == 0` -- covering all three of: (a) zero evaluated tasks
(empty `EvaluationInput`), (b) evaluated tasks with zero SUPPORTED target
actions (`Sum_q I_q / pi_q` has no terms at all), and (c) supported tasks
whose rewards are all undefined (excluded from `total_weight`, per above,
leaving no terms). No artificial smoothing, clipping, or tiny-denominator
substitution is ever applied -- identical to IPS's own convention
(section 10).

SLATE LIMITATION: identical to section 6 -- `compute_snips` reads the
exact same per-task `candidate.propensity` (an exact-rank marginal,
`pi(w,r|q)`), never a joint slate probability. SNIPS does not, and cannot
from the current schema, average over top-N SLATES; it self-normalizes
over the same population of single (worker, target_rank) actions IPS uses.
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


def ips_task_contribution(task_estimate: TaskIPSEstimate) -> float | None:
    """
    The per-task numerator term contributing to IPS's own population-
    normalized mean (`IPSEstimate.estimate = numerator / denominator`,
    module docstring section 7) -- i.e. `I_t * r_t / pi_t`, aligned EXACTLY
    with `IPSEstimate.denominator`'s own membership rule
    (`evaluated_count - reward_undefined_count`):

      - `None` when the task has no identifiable target action
        (`target_action is None`) -- excluded from `IPSEstimate.
        denominator` entirely, so excluded here too.
      - `None` when the task is supported but its reward is undefined
        (`supported and reward is None`) -- ALSO excluded from
        `IPSEstimate.denominator` (module docstring section 4), so
        excluded here too. This is the one case `None` does NOT mean
        "no target action."
      - `0.0` for an unsupported task -- INCLUDED in `IPSEstimate.
        denominator` (it counts toward N) but contributes zero to the
        numerator (section 3).
      - `task_estimate.weighted_reward` for a supported, reward-defined
        task.

    `mean(c for t in task_estimates if (c := ips_task_contribution(t)) is
    not None)` reproduces `IPSEstimate.estimate` exactly for the identical
    `task_estimates` tuple -- this is the single source of truth
    `evaluation/significance.py`'s paired IPS comparison reuses, rather
    than re-deriving IPS's membership rule a second time.
    """
    if task_estimate.target_action is None:
        return None
    if task_estimate.supported and task_estimate.reward is None:
        return None
    if not task_estimate.supported:
        return 0.0
    return task_estimate.weighted_reward


def snips_task_terms(task_estimate: TaskIPSEstimate) -> tuple[float, float] | None:
    """
    The per-task `(numerator_term, weight_term)` pair contributing to
    SNIPS's ratio-of-sums estimate (`SNIPSEstimate.estimate = numerator /
    total_weight`, module docstring section 11) -- DELIBERATELY a
    different membership rule from `ips_task_contribution` above, because
    SNIPS's denominator is a SUM OF WEIGHTS, not a task COUNT:

      - `None` when the task has no identifiable target action
        (`target_action is None`) -- excluded from SNIPS's population
        entirely.
      - `(0.0, 0.0)` for a task that contributes NOTHING to either sum --
        covers BOTH the unsupported case AND the reward-undefined case
        (unlike `ips_task_contribution`, which treats those two cases
        differently). Adding `(0.0, 0.0)` to a running sum is
        mathematically identical to omitting the task, so this is not an
        approximation -- it is the exact same computation
        `_pool_task_estimates` already performs via its own `contributing`
        list, expressed per-task instead of pre-aggregated.
      - `(task_estimate.weighted_reward, task_estimate.weight)` for a
        supported, reward-defined task.

    Summing the first element of every non-`None` result over
    `task_estimates` reproduces `SNIPSEstimate.numerator`
    (== `IPSEstimate.numerator`) exactly; summing the second element
    reproduces `SNIPSEstimate.total_weight` exactly -- `_pool_task_
    estimates` below is written IN TERMS OF this function precisely so
    there is exactly one implementation of SNIPS's per-task membership
    rule, reused unchanged by `evaluation/significance.py`'s paired SNIPS
    bootstrap (which needs the raw per-task pairs, not just their sums, to
    correctly resample and recompute the ratio per replicate).
    """
    if task_estimate.target_action is None:
        return None
    if task_estimate.supported and task_estimate.reward is not None:
        return (task_estimate.weighted_reward, task_estimate.weight)
    return (0.0, 0.0)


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


@dataclass(frozen=True)
class _PooledTaskContributions:
    """
    Private, shared aggregation over a tuple of `TaskIPSEstimate` --
    everything `compute_ips` and `compute_snips` both need, computed
    exactly once so there is a single implementation of "which tasks are
    evaluated/supported/reward-defined" and "what a contributing task's
    weight/weighted_reward is" (module docstring section 11). `compute_ips`
    and `compute_snips` differ ONLY in which of these fields they divide by
    to produce `estimate` -- `evaluated_count - reward_undefined_count`
    (IPS) vs. `total_weight` (SNIPS).
    """

    evaluated_count: int
    supported_count: int
    unsupported_count: int
    reward_undefined_count: int
    numerator: float
    total_weight: float
    maximum_weight: float
    effective_sample_size: float


def _pool_task_estimates(task_estimates: tuple) -> _PooledTaskContributions:
    evaluated = [t for t in task_estimates if t.target_action is not None]
    evaluated_count = len(evaluated)
    supported = [t for t in evaluated if t.supported]
    supported_count = len(supported)
    unsupported_count = evaluated_count - supported_count
    reward_undefined_count = sum(1 for t in supported if t.reward is None)

    # numerator/total_weight computed via snips_task_terms -- the single
    # shared per-task membership rule (0.0, 0.0) for a non-contributing
    # task, the real pair for a contributing one -- rather than a second,
    # locally re-derived "contributing" filter (module docstring section
    # 11 / evaluation/significance.py's own reuse of this exact function).
    pairs = [snips_task_terms(t) for t in evaluated]
    numerator = sum(pair[0] for pair in pairs)
    weights = [pair[1] for pair in pairs if pair[1] > 0.0]
    total_weight = sum(pair[1] for pair in pairs)
    maximum_weight = max(weights) if weights else math.nan
    sum_w_sq = sum(w * w for w in weights)
    effective_sample_size = _safe_rate(total_weight ** 2, sum_w_sq) if weights else math.nan

    return _PooledTaskContributions(
        evaluated_count=evaluated_count,
        supported_count=supported_count,
        unsupported_count=unsupported_count,
        reward_undefined_count=reward_undefined_count,
        numerator=numerator,
        total_weight=total_weight,
        maximum_weight=maximum_weight,
        effective_sample_size=effective_sample_size,
    )


def _task_estimates(
    evaluation_input: EvaluationInput, reward_kind: RewardKind, target_policy: TargetPolicy,
) -> tuple:
    return tuple(
        compute_task_ips(task_record, reward_kind=reward_kind, target_policy=target_policy)
        for task_record in evaluation_input.task_records
    )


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
    task_estimates = _task_estimates(evaluation_input, reward_kind, target_policy)
    pooled = _pool_task_estimates(task_estimates)
    denominator = pooled.evaluated_count - pooled.reward_undefined_count

    return IPSEstimate(
        reward_kind=reward_kind,
        estimate=_safe_rate(pooled.numerator, denominator),
        numerator=pooled.numerator,
        denominator=denominator,
        evaluated_count=pooled.evaluated_count,
        supported_count=pooled.supported_count,
        unsupported_count=pooled.unsupported_count,
        reward_undefined_count=pooled.reward_undefined_count,
        positive_propensity_count=pooled.supported_count,
        zero_or_missing_propensity_count=0,
        total_weight=pooled.total_weight,
        maximum_weight=pooled.maximum_weight,
        effective_sample_size=pooled.effective_sample_size,
        task_estimates=task_estimates,
    )


# ---------------------------------------------------------------------------
# Aggregate SNIPS (module docstring section 11)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SNIPSEstimate:
    """
    The complete self-normalized-IPS result for one `EvaluationInput` and
    one `(reward_kind, target_policy)` pair -- module docstring section 11.
    `estimate = numerator / total_weight`, NaN when `total_weight == 0`.

    Deliberately has NO field named `denominator`: `total_weight` (`Sum_q
    I_q / pi_q` over supported, reward-defined tasks) IS the SNIPS
    denominator, and naming it explicitly (rather than a generic
    `denominator`) makes it impossible to confuse with `IPSEstimate.
    denominator` (a plain count), even though both dataclasses are
    produced from the identical `task_estimates`. `numerator` is exactly
    `IPSEstimate.numerator` for the same inputs (module docstring section
    11) -- normalization is the only difference between the two result
    types, matching the only difference between the two estimators.
    """

    reward_kind: RewardKind
    estimate: float
    numerator: float
    total_weight: float

    evaluated_count: int
    supported_count: int
    unsupported_count: int
    reward_undefined_count: int

    positive_propensity_count: int
    zero_or_missing_propensity_count: int

    maximum_weight: float
    effective_sample_size: float

    task_estimates: tuple


def compute_snips(
    evaluation_input: EvaluationInput,
    reward_kind: RewardKind = RewardKind.BOOKING,
    target_policy: TargetPolicy = model_top1_at_rank1,
) -> SNIPSEstimate:
    """
    Compute the complete self-normalized-IPS result for `evaluation_input`
    -- module docstring section 11. Uses the IDENTICAL per-task
    `TaskIPSEstimate`s `compute_ips` would produce for the same
    `(reward_kind, target_policy)` (both call `compute_task_ips`, and both
    pool through `_pool_task_estimates`); the only difference is dividing
    `numerator` by `total_weight` (`Sum_q I_q / pi_q`) rather than by the
    population count `IPSEstimate.denominator`.

    An empty `EvaluationInput`, an `evaluation_input` with zero supported
    target actions, or one where every supported task's reward is
    undefined all yield `total_weight == 0` and hence
    `SNIPSEstimate(estimate=nan, ...)` -- see section 11's "UNDEFINED
    ESTIMATE".
    """
    task_estimates = _task_estimates(evaluation_input, reward_kind, target_policy)
    pooled = _pool_task_estimates(task_estimates)

    return SNIPSEstimate(
        reward_kind=reward_kind,
        estimate=_safe_rate(pooled.numerator, pooled.total_weight),
        numerator=pooled.numerator,
        total_weight=pooled.total_weight,
        evaluated_count=pooled.evaluated_count,
        supported_count=pooled.supported_count,
        unsupported_count=pooled.unsupported_count,
        reward_undefined_count=pooled.reward_undefined_count,
        positive_propensity_count=pooled.supported_count,
        zero_or_missing_propensity_count=0,
        maximum_weight=pooled.maximum_weight,
        effective_sample_size=pooled.effective_sample_size,
        task_estimates=task_estimates,
    )
