"""
evaluation/dr.py

===============================================================================
SCOPE (Doubly Robust Evaluation milestone)
===============================================================================

Implements ORDINARY, TASK-LEVEL Doubly Robust (DR) policy-value estimation
for the SAME estimand IPS/SNIPS already evaluate (`evaluation/ips.py`) --
reusing that module's target-policy, reward, support, and propensity
machinery UNCHANGED (`TargetAction`/`TargetPolicy`/`model_top1_at_rank1`/
`model_rank_at_target_rank`, `RewardKind`/`extract_reward`,
`_validate_propensity`, `_safe_rate` -- all imported from `evaluation.ips`,
never reimplemented here). The ONLY new ingredient DR adds beyond IPS is a
fitted, pre-task-observable-feature-based OUTCOME MODEL (`models.base.
RewardModel`, e.g. `models.reward_booking.BookingRewardModel`) supplying a
baseline prediction `r_hat` for the target action, whether or not that
action was actually logged.

    V_DR = (1/N) * Sum_q  contribution_q

    contribution_q =
        r_hat_q + (1/pi_q) * (r_q - r_hat_q)   if the target action WAS the
                                                 observed logging action
                                                 (supported) AND r_q is
                                                 observed
        r_hat_q                                 otherwise (unsupported, OR
                                                 supported but r_q could not
                                                 be observed -- see "REWARD-
                                                 UNDEFINED" below)

(`q` indexes tasks -- IDENTICAL evaluation unit to IPS/SNIPS: each task
contributes AT MOST one target action, never one term per exposed
candidate.) `N = denominator` is the plain COUNT of tasks with an
identifiable target action (`evaluated_count`) -- ORDINARY, population-
normalized aggregation, exactly matching `evaluation.ips.compute_ips`'s own
normalization (module docstring section 12/7 there). This module does
NOT implement, and must never be confused with, SNIPS-style normalization
(dividing by a sum of inverse-propensity weights) -- there is no
`total_weight`-as-denominator anywhere in `compute_dr`.

REWARD: fixed to `RewardKind.BOOKING` this milestone (`extract_reward`'s
existing `funnel_depth >= 3` definition, unchanged) -- `compute_task_dr`/
`compute_dr` take no `reward_kind` parameter. Extending DR to COMPLETION/
RATING would require a matching reward MODEL trained on that outcome
(`models.reward_booking.BookingRewardModel` is a plain generic binary
classifier and could in principle be retrained on a different label, but
wiring a `reward_kind` parameter through this estimator without a
corresponding, validated reward-model training path for it is exactly the
kind of unjustified generalization this milestone's brief warns against --
left for a future milestone if ever pursued.

===============================================================================
1-9. EVERYTHING IPS ALREADY ESTABLISHES, REUSED VERBATIM
===============================================================================

Evaluation unit (one task, at most one target action), target-policy
determination (derived ONLY from `CandidateEvaluationRow.model_rank`,
determined BEFORE and independently of exposure/reward), the "supported"
match rule (`candidate.exposed and candidate.exposure_rank ==
target_action.target_rank`, read off the SAME row the target policy read
`model_rank` from -- no worker-id join that could mismatch), propensity
consumption (verbatim from `CandidateEvaluationRow.propensity`, NEVER
recomputed -- this module never imports `simulator.exposure_policy` and
never calls `compute_rank_propensity`/`apply_exposure_policy`/
`generate_exposure`), positivity validation (finite, in `(0, 1]`, else
`ValueError` -- via `evaluation.ips._validate_propensity`, reused, not
duplicated), and the exact-rank-propensity-is-not-a-slate-propensity
limitation (`candidate.propensity` describes ONE worker at ONE rank; DR
below NEVER implements or approximates a joint slate value, for the
IDENTICAL reason `evaluation/ips.py`'s own module docstring section 6
gives) are ALL inherited, unmodified, from `evaluation/ips.py`. See that
module's own docstring for the full reasoning; it is not repeated in full
here.

===============================================================================
10. THE OUTCOME MODEL: r_hat, ITS FEATURES, AND WHERE THEY COME FROM
===============================================================================

`r_hat_q = reward_model.predict_proba(target_features)[0]`, where
`reward_model` satisfies `models.base.RewardModel` (`fit`/`predict_proba`)
and `target_features` is looked up -- NEVER RECOMPUTED -- from a caller-
supplied `feature_frame` (a plain `pd.DataFrame` shaped exactly like
`experiments.run_single.build_split_feature_frame`'s own output: `task_id,
worker_id, <feature columns>`, one row per candidate). This module performs
NO feature computation and NO candidate-pool (W(q)) computation of any
kind -- it cannot: `evaluation/` is mechanically forbidden from importing
`simulator.candidate_filter` (the only place W(q) is computed) and does not
import `features.feature_sets` either, precisely so there is no second,
evaluation-layer-local feature-construction path that could silently drift
from the one canonical pipeline `features/` + `experiments/run_single.py`
already own. `_lookup_target_features` below is a plain boolean-mask row
lookup on an ALREADY-BUILT frame -- the exact same "consume, never compute"
discipline `evaluation.ips._find_candidate` already applies to
`EvaluationInput` itself, applied here to the feature frame instead.

PRACTICAL CONSEQUENCE: the target worker for every evaluated task MUST have
a row in `feature_frame`. Since every candidate `EvaluationInput` carries is,
by construction, a member of the model's own scored candidate population
(`TaskRanking.full_ranking`, itself built from a score frame covering
exactly W(q) -- `evaluation.harness.rank_candidates`'s own contract), the
SAME `feature_frame` a caller already built to SCORE that split's model
(e.g. `experiments.run_single.ExperimentRunResult.feature_frames["test"]`)
already covers every target worker `compute_dr` will ever need to look up --
no separate feature-frame construction is required for DR specifically. If
a target worker's row is genuinely absent (a caller error -- e.g. passing
the wrong split's frame), `_lookup_target_features` raises `ValueError`
rather than silently predicting on missing/wrong data.

`r_hat_q` is computed for EVERY evaluated task, supported or not -- this is
the one thing IPS/SNIPS structurally cannot do (they only ever look at a
supported task's own logged data) and is exactly what makes DR's
"unsupported" branch meaningful instead of a forced 0 (module docstring,
NORMALIZATION section above).

===============================================================================
11. REWARD-MODEL TRAINING DATA IS EXPOSURE-SELECTED -- DR DOES NOT MAGICALLY
    REMOVE THIS
===============================================================================

`reward_model` is assumed to have been fit (by the caller, e.g.
`experiments.reward_training_data.build_reward_training_frame` +
`models.reward_booking.BookingRewardModel.fit`) on OBSERVATIONAL data:
booking outcomes are only ever recorded for candidates the LOGGING policy
actually exposed. `r_hat` is therefore an estimate of `P(booking | features,
exposed by the logging policy)`, not a corrected estimate of what an
unconditional oracle reward model would predict. `compute_dr` performs NO
correction for this selection in the outcome model itself -- the ONLY
correction this module applies is the standard DR residual term
`(1/pi_q)(r_q - r_hat_q)` for SUPPORTED tasks, which corrects for exposure
bias in the EVALUATION population, not in the reward model's own training
distribution. For an UNSUPPORTED task, the contribution is `r_hat_q` alone,
with NO propensity correction available (there is no observed target-
action outcome to correct with) -- DR's identification for that task rests
ENTIRELY on the reward model's own (uncorrected, exposure-selected-training)
prediction. This module never claims otherwise; see "SCIENTIFIC LIMITATIONS"
below.

===============================================================================
12. REWARD-UNDEFINED (SUPPORTED, BUT NO OBSERVABLE OUTCOME)
===============================================================================

A supported task whose matched candidate's `interaction` is `None` (an
anomalous, incomplete-`EvaluationInput` state -- `simulator.behavior_model.
run_cascade` always emits one interaction row per shown worker, so this
should not occur from the real pipeline; see `evaluation.ips`'s own
identical caveat) has `extract_reward(...)` return `None`: no observed
residual is computable. Rather than inventing one, `TaskDREstimate.
reward_undefined` is set `True` and the contribution falls back to `r_hat`
alone -- the SAME formula as the unsupported case (module docstring,
NORMALIZATION section) -- never a fabricated `0` reward, and never a
silent exclusion from `N` (unlike `evaluation.ips.compute_ips`, which DOES
exclude a reward-undefined SUPPORTED task from its own denominator -- DR's
`N` counts every task with an identifiable target action, full stop, since
`r_hat` is always available as a fallback contribution regardless of reward
observability).

===============================================================================
13. SCIENTIFIC LIMITATIONS (do not overclaim past this)
===============================================================================

  1. DR here is task-level, exactly like IPS/SNIPS -- one target action per
     task, never one term per exposed candidate.
  2. The reward model predicts booking probability from PRE-TASK
     observable features only (see `experiments/reward_training_data.py`
     and `features/point_in_time.py`'s own point-in-time discipline).
  3. Reward-model training data are exposure-selected (section 11 above) --
     this is not corrected by DR's own residual term for unsupported tasks.
  4. DR combines that outcome model with the SAME logged-propensity
     correction IPS uses -- it does not invent a new propensity concept.
  5. DR still requires genuine logging support for its residual-correction
     term; positivity is not relaxed or smoothed in any way.
  6. Unsupported target actions rely ENTIRELY on the reward model -- if
     the reward model is poorly calibrated for that action, so is DR's
     contribution for that task, with no propensity-based safety net.
  7. No slate-level DR is implemented, and none is implied by anything
     here (section 6 inheritance from `evaluation/ips.py`).
  8. The recorded propensity remains an exact-rank marginal, `pi(w,r|q)`,
     never a slate/joint probability.
  9. No significance/confidence-interval/bootstrap inference is
     implemented or implied by any field this module returns -- every
     result is a POINT estimate.
  10. Multiple candidates within one task are never treated as independent
      observations (section 1 inheritance).
  11. The reward model is a plain supervised classifier, not a causal
      oracle -- its predictions are correlational, conditioned on
      observed, exposure-selected features and outcomes.
  12. A reward model's predictive accuracy (log loss, Brier score --
      `models.reward_booking.RewardModelDiagnostics`) says nothing by
      itself about the CAUSAL validity of using it as DR's baseline; the
      two are inspected separately and must not be conflated.
"""

import math
from dataclasses import dataclass

import pandas as pd

from evaluation.harness import EvaluationInput, TaskEvaluationRecord
from evaluation.ips import (
    RewardKind,
    TargetAction,
    TargetPolicy,
    _find_candidate,
    _safe_rate,
    _validate_propensity,
    extract_reward,
    model_top1_at_rank1,
)
from models.base import RewardModel


def _lookup_target_features(feature_frame: pd.DataFrame, task_id: str, worker_id: str) -> pd.DataFrame:
    """
    Plain row lookup -- NEVER a feature computation (module docstring
    section 10). Returns the single-row slice of `feature_frame` for this
    exact (task_id, worker_id) pair, ready to pass to `RewardModel.
    predict_proba` unchanged. Raises `ValueError` if it is not present
    exactly once -- a caller-contract violation (the target worker's
    features must already be in the supplied frame), never silently
    predicted from missing or ambiguous data.
    """
    matches = feature_frame.loc[
        (feature_frame["task_id"] == task_id) & (feature_frame["worker_id"] == worker_id)
    ]
    if len(matches) != 1:
        raise ValueError(
            f"compute_task_dr: expected exactly one feature_frame row for task_id={task_id!r}, "
            f"worker_id={worker_id!r}, found {len(matches)} -- the target worker's pre-task features "
            "must already be present in the supplied feature_frame"
        )
    return matches


@dataclass(frozen=True)
class TaskDREstimate:
    """
    One task's DR contribution, fully decomposed for audit (milestone
    Part 15: "the result must make the DR decomposition auditable"; "do
    not hide everything behind a single float"). `target_action is None`
    means no target action was identifiable (empty candidate pool) -- the
    task is excluded from every count, exactly like
    `evaluation.ips.TaskIPSEstimate`. Otherwise `model_reward` (`r_hat`) is
    ALWAYS populated (module docstring section 10); `propensity`/
    `observed_reward`/`correction` are `None` unless `supported` (and,
    for `observed_reward`/`correction`, unless the reward is also defined
    -- see `reward_undefined`). `contribution` is ALWAYS populated
    whenever `target_action` is not `None` -- `model_reward` alone
    (unsupported or reward-undefined) or `model_reward + correction`
    (supported, reward observed).
    """

    task_id: str
    policy_id: str | None
    target_action: TargetAction | None
    model_reward: float | None
    supported: bool
    propensity: float | None
    observed_reward: float | None
    reward_undefined: bool
    correction: float | None
    contribution: float | None


def compute_task_dr(
    task_record: TaskEvaluationRecord,
    reward_model: RewardModel,
    feature_frame: pd.DataFrame,
    target_policy: TargetPolicy = model_top1_at_rank1,
) -> TaskDREstimate:
    """
    Compute one task's `TaskDREstimate` -- module docstring for the full
    formula. `target_policy` is called first, on `task_record` alone,
    before any exposure/interaction/reward/feature data is consulted
    (identical discipline to `evaluation.ips.compute_task_ips`). Raises
    `ValueError` on a malformed target action, a missing feature_frame row
    for the target worker (`_lookup_target_features`), or an invalid
    propensity on a supported task (`evaluation.ips._validate_propensity`).
    """
    target_action = target_policy(task_record)
    if target_action is None:
        return TaskDREstimate(
            task_id=task_record.task_id, policy_id=task_record.policy_id, target_action=None,
            model_reward=None, supported=False, propensity=None, observed_reward=None,
            reward_undefined=False, correction=None, contribution=None,
        )

    candidate = _find_candidate(task_record, target_action.worker_id)
    target_features = _lookup_target_features(feature_frame, task_record.task_id, target_action.worker_id)
    model_reward = float(reward_model.predict_proba(target_features)[0])

    supported = candidate.exposed and candidate.exposure_rank == target_action.target_rank

    if not supported:
        return TaskDREstimate(
            task_id=task_record.task_id, policy_id=task_record.policy_id, target_action=target_action,
            model_reward=model_reward, supported=False, propensity=None, observed_reward=None,
            reward_undefined=False, correction=None, contribution=model_reward,
        )

    _validate_propensity(task_record.task_id, candidate.worker_id, candidate.propensity)
    propensity = float(candidate.propensity)

    observed_reward = extract_reward(candidate.interaction, RewardKind.BOOKING)
    if observed_reward is None:
        return TaskDREstimate(
            task_id=task_record.task_id, policy_id=task_record.policy_id, target_action=target_action,
            model_reward=model_reward, supported=True, propensity=propensity, observed_reward=None,
            reward_undefined=True, correction=None, contribution=model_reward,
        )

    correction = (1.0 / propensity) * (observed_reward - model_reward)
    return TaskDREstimate(
        task_id=task_record.task_id, policy_id=task_record.policy_id, target_action=target_action,
        model_reward=model_reward, supported=True, propensity=propensity, observed_reward=observed_reward,
        reward_undefined=False, correction=correction, contribution=model_reward + correction,
    )


@dataclass(frozen=True)
class DREstimate:
    """
    The complete ordinary, task-level DR result for one `EvaluationInput`
    -- module docstring for the exact normalization (`estimate = numerator
    / denominator`, `denominator = evaluated_count`, NEVER a SNIPS-style
    `total_weight` denominator). `reward_model_prediction_mean` is the mean
    `model_reward` across every EVALUATED task (supported or not) -- a
    reward-model diagnostic, distinct from (and not a substitute for)
    `models.reward_booking.RewardModelDiagnostics`'s own training/
    validation-population metrics. `maximum_weight`/`effective_sample_size`
    describe ONLY the inverse-propensity weights actually used in a
    residual-correction term (supported AND reward-defined tasks) -- the
    identical population/diagnostic convention `evaluation.ips.IPSEstimate`
    already uses for its own weights.
    """

    estimate: float
    numerator: float
    denominator: int

    evaluated_count: int
    supported_count: int
    unsupported_count: int
    reward_undefined_count: int

    reward_model_prediction_mean: float

    positive_propensity_count: int
    zero_or_missing_propensity_count: int

    maximum_weight: float
    effective_sample_size: float

    task_estimates: tuple


def compute_dr(
    evaluation_input: EvaluationInput,
    reward_model: RewardModel,
    feature_frame: pd.DataFrame,
    target_policy: TargetPolicy = model_top1_at_rank1,
) -> DREstimate:
    """
    Compute the complete ordinary, task-level DR result for
    `evaluation_input` -- module docstring. `denominator = evaluated_count`
    (EVERY task with an identifiable target action -- unlike IPS, a
    reward-undefined SUPPORTED task is still counted here, since its
    contribution still exists: `r_hat` alone, module docstring section 12).

    An empty `EvaluationInput` (`task_records == ()`) is valid and returns
    `DREstimate(estimate=nan, numerator=0.0, denominator=0,
    evaluated_count=0, ..., task_estimates=())`.
    """
    task_estimates = tuple(
        compute_task_dr(task_record, reward_model, feature_frame, target_policy)
        for task_record in evaluation_input.task_records
    )

    evaluated = [t for t in task_estimates if t.target_action is not None]
    evaluated_count = len(evaluated)
    supported = [t for t in evaluated if t.supported]
    supported_count = len(supported)
    unsupported_count = evaluated_count - supported_count
    reward_undefined_count = sum(1 for t in evaluated if t.reward_undefined)

    numerator = sum(t.contribution for t in evaluated)
    denominator = evaluated_count

    weights = [1.0 / t.propensity for t in supported if not t.reward_undefined]
    total_weight = sum(weights) if weights else 0.0
    maximum_weight = max(weights) if weights else math.nan
    sum_w_sq = sum(w * w for w in weights)
    effective_sample_size = _safe_rate(total_weight ** 2, sum_w_sq) if weights else math.nan

    reward_model_prediction_mean = (
        sum(t.model_reward for t in evaluated) / evaluated_count if evaluated_count else math.nan
    )

    return DREstimate(
        estimate=_safe_rate(numerator, denominator),
        numerator=numerator,
        denominator=denominator,
        evaluated_count=evaluated_count,
        supported_count=supported_count,
        unsupported_count=unsupported_count,
        reward_undefined_count=reward_undefined_count,
        reward_model_prediction_mean=reward_model_prediction_mean,
        positive_propensity_count=supported_count,
        zero_or_missing_propensity_count=0,
        maximum_weight=maximum_weight,
        effective_sample_size=effective_sample_size,
        task_estimates=task_estimates,
    )
