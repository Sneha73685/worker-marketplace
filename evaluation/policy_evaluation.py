"""
evaluation/policy_evaluation.py

===============================================================================
SCOPE (Comparative Policy Evaluation Harness milestone)
===============================================================================

This module is ORCHESTRATION ONLY. It computes NO metric, NO estimate, NO
statistic of its own -- it calls `evaluation.funnel_metrics.
compute_observed_funnel_metrics`, `evaluation.exposure_metrics.
compute_exposure_metrics`, `evaluation.ips.compute_ips`/`compute_snips`, and
`evaluation.dr.compute_dr` (all UNCHANGED, unmodified by this milestone) and
assembles their results into one auditable, structured comparison. There is
no second implementation of IPS/SNIPS/DR/funnel/exposure logic anywhere in
this file.

THE ONE THING THIS MODULE GUARANTEES THAT CALLING THE FIVE FUNCTIONS
SEPARATELY DOES NOT: every estimator that looks at a target action
(`compute_ips`, `compute_snips`, `compute_dr`) receives the EXACT SAME
`evaluation_input`, the EXACT SAME `target_policy` object, and the EXACT
SAME `reward_kind` -- by construction (one Python object, passed to all
three calls), not by convention a caller could accidentally violate by
calling them separately with slightly different arguments.

===============================================================================
1. TARGET POLICY vs. LOGGING POLICY -- NEVER CONFLATED
===============================================================================

`target_policy` (an `evaluation.ips.TargetPolicy` callable, e.g.
`evaluation.ips.model_top1_at_rank1`) is the policy being EVALUATED --
"what would happen if the marketplace always showed this policy's pick."
It has no name of its own (it is a plain Python callable, possibly an
anonymous closure from `evaluation.ips.model_rank_at_target_rank`), so
`PolicyEvaluationResult.target_policy_name` carries an explicit, caller-
supplied (or best-effort `__name__`-derived) label -- this is the ONLY
place in this module anything is called a "policy name," and it never
touches `TaskEvaluationRecord.policy_id`.

`TaskEvaluationRecord.policy_id` (surfaced here, unchanged, as
`PolicyEvaluationResult.logging_policy_ids`, a `frozenset[str]` over every
task in `evaluation_input`) identifies the LOGGING/EXPOSURE policy that
actually generated the observed data -- e.g. `"baseline_v1"`
(`simulator.exposure_policy.DEFAULT_POLICY_ID`). A `frozenset`, not a single
string, because nothing here assumes every task in one `EvaluationInput`
was logged under the identical policy_id -- if a caller mixes tasks from
different logging policies, that is surfaced explicitly rather than
silently collapsed to "the first one seen."

These two identities are answers to two different questions ("what policy
are we evaluating" vs. "what policy generated the data we're evaluating it
against") and this module never merges them into one field.

===============================================================================
2. REWARD MODEL: SUPPLIED, NEVER TRAINED HERE
===============================================================================

`reward_model` (a `models.base.RewardModel`, e.g. an already-fitted
`models.reward_booking.BookingRewardModel`) must already be FIT by the
caller -- this module calls `.predict_proba` (via `evaluation.dr.
compute_dr`) and NOTHING else on it; it never calls `.fit`, never touches
`experiments.reward_training_data.build_reward_training_frame`, and never
imports `experiments/` at all. Train/test separation (milestone Part 6) is
therefore structural, not a runtime check this module performs: the
reward model arrives here already trained on whatever population the
caller chose (expected to be TRAIN-split data, per `evaluation/dr.py`'s own
"REWARD-MODEL TRAINING DATA IS EXPOSURE-SELECTED" caveat), and this module
only ever evaluates it against `evaluation_input`'s own (expected TEST-
split) tasks.

If `reward_model is None`, DR is not computed at all --
`PolicyEvaluationResult.dr is None` -- observed/exposure/IPS/SNIPS are
still computed normally (milestone Part 5: "observed metrics, exposure
metrics, IPS, SNIPS should still work").

DR CURRENTLY SUPPORTS ONLY `RewardKind.BOOKING` (`evaluation.dr.compute_dr`
takes no `reward_kind` parameter at all -- it is hard-coded to
`RewardKind.BOOKING` internally, unchanged by this milestone). If a caller
supplies BOTH a `reward_model` AND a non-BOOKING `reward_kind`, this
function raises `ValueError` rather than silently computing an IPS/SNIPS
comparison under one reward and a DR estimate under a mismatched one
(milestone Part 5/10/19: "Do not allow DR to use a different reward
definition"). `reward_model_feature_frame` (the already-built,
already-point-in-time-safe candidate feature frame `evaluation.dr.
compute_dr`'s own `feature_frame` parameter expects -- e.g.
`experiments.run_single.ExperimentRunResult.feature_frames["test"]`, or any
frame built the same way) must be supplied whenever `reward_model` is;
supplying one without the other raises `ValueError` immediately. This
module builds NO feature frame itself -- it cannot: `evaluation/` has no
access to `simulator.candidate_filter` (the only place W(q) is computed)
and this module does not import `features.feature_sets` either, so there
is no second feature-construction path to drift from the one canonical
pipeline.

===============================================================================
3. OBSERVED METRICS: SAME EvaluationInput, NEVER RECONSTRUCTED
===============================================================================

`compute_observed_funnel_metrics(evaluation_input)` and
`compute_exposure_metrics(evaluation_input, propensity_floor=...,
inverse_propensity_ceiling=...)` are both called on the IDENTICAL
`evaluation_input` object passed to IPS/SNIPS/DR -- never a separately
reconstructed one, never a re-derivation from raw simulator tables (this
module has no access to those tables at all -- see IMPORT BOUNDARY below).
This is what makes "observed vs. IPS vs. SNIPS vs. DR" an internally
consistent comparison rather than four numbers computed from four
possibly-different populations.

`evaluation_input` itself is never mutated -- every function this module
calls is already pure with respect to its input (unchanged, pre-existing
behavior), and this module adds no mutation of its own; `EvaluationInput`/
`TaskEvaluationRecord`/`CandidateEvaluationRow` are frozen dataclasses, so
mutation is structurally impossible in the first place, not merely a
discipline this module follows.

===============================================================================
4. ESTIMATOR-DIFFERENCE SUMMARY (this module states it; it does not RE-
   DERIVE it -- see evaluation/ips.py and evaluation/dr.py's own module
   docstrings for the actual math)
===============================================================================

    observed funnel / exposure  -- purely descriptive, no target-policy
                                    concept at all (every candidate/task in
                                    the population, regardless of any
                                    target action)
    IPS      -- population-normalized:      numerator / evaluated_count
    SNIPS    -- self-normalized:            numerator / total_weight
    DR       -- outcome-model baseline + inverse-propensity-weighted
                residual correction, population-normalized like IPS

IPS/SNIPS/DR share the identical numerator-defining ingredients (target
action, observed reward, recorded propensity, support rule) -- see
`evaluation/ips.py`'s and `evaluation/dr.py`'s own module docstrings for
the full definitions, not repeated here.

===============================================================================
5. IMPORT BOUNDARY
===============================================================================

This module imports ONLY: the standard library, `evaluation.harness`,
`evaluation.funnel_metrics`, `evaluation.exposure_metrics`, `evaluation.ips`,
`evaluation.dr`, and `models.base` (the `RewardModel` PROTOCOL/type only --
never a concrete model implementation, never `models.b0_nearest`/
`models.b1_weighted`). It imports NO `simulator` module (not even
`simulator.replay`, the one back-edge `evaluation.funnel_metrics` itself
uses -- this module has no ground-truth need at all), and no
`experiments.run_single` (train/test separation is preserved by NEVER
importing the training-orchestration layer in the first place -- see
section 2 above). Enforced by `tests/test_policy_evaluation.py`'s own AST
import-boundary test.

===============================================================================
6. ORACLE POLICY VALUE -- INVESTIGATED, DEFERRED (NOT IMPLEMENTED THIS
   MILESTONE)
===============================================================================

The milestone brief asks whether a TRUE, ground-truth-based counterfactual
policy value is currently reproducible for a deterministic target action,
without using the logging policy. Short answer: the underlying MECHANISM
already exists and needs no change -- `simulator.replay.replay_funnel`
already accepts an ARBITRARY candidate ranking (not necessarily the actual
logged exposure) and replays it through the exact same `run_cascade` the
logging policy itself uses, drawing from the model-identity-independent
`KeyedReplayDrawSource(world_seed, task_id)` namespace (canonical-
architecture.md Section 13: "replaying the same task under different
rankings all draw from an identical stream"). In principle, an ORACLE value
for a deterministic target action `(w*, r*)` could be computed by replaying
a ranking that places `w*` at `r*` (or simply `[w*]`, since `run_cascade`
only needs a shown list) through THIS SAME mechanism and reading off the
resulting reward -- no change to `replay.py`'s contract, no new RNG
namespace, no violation of the canonical architecture would be required in
principle.

THIS MILESTONE DOES NOT IMPLEMENT IT, for two concrete, non-hand-wavy
reasons, not merely caution:

  1. IMPORT BOUNDARY CONFLICT: doing this INSIDE `evaluation/` would
     require importing `simulator.replay` (to call `replay_funnel`) AND
     reading hidden ground truth (`evaluation.funnel_metrics.GroundTruth`/
     `load_ground_truth`, itself already gated behind `simulator.replay`'s
     re-exports) -- but section 5's import boundary, explicitly required by
     this milestone's own brief (Part 15), forbids `simulator.replay` for
     THIS comparative harness specifically. Oracle computation belongs in a
     DIFFERENT module (most naturally alongside, or built on top of, the
     existing `evaluation.funnel_metrics.GroundTruth`/`load_ground_truth`
     machinery), not bolted onto this one without violating a boundary this
     same milestone brief sets.
  2. MISSING PLUMBING, NOT MISSING PERMISSION: `EvaluationInput`/
     `TaskEvaluationRecord`/`CandidateEvaluationRow` (the ONLY objects this
     harness or `evaluation.ips`/`evaluation.dr` ever see) carry NO
     `world_seed` field anywhere -- `KeyedReplayDrawSource` requires it,
     and `replay_funnel`'s `hidden_state_bundle` argument requires an
     already-assembled bundle (`simulator.replay.build_task_hidden_state_
     bundle`, which itself needs `GroundTruth` plus the raw observable
     `workers`/`tasks` tables -- none of which `EvaluationInput` carries
     either). None of this is a "just wire it up" gap: it is a genuine,
     currently-absent plumbing path from "a target action for one task" to
     "a replayable hidden-state bundle for that exact task," and inventing
     that plumbing under this milestone's own explicit import-boundary
     constraint (no `simulator.replay`, no `simulator.persistence`, no
     hidden-state access -- Part 15) is not possible without either
     violating that boundary or fabricating a second, competing bundle-
     assembly path outside `simulator.replay`'s own canonical one (itself
     forbidden by canonical-architecture.md Section 4).

CONSEQUENTLY: oracle policy value is architecturally REPRODUCIBLE (the
replay contract needs no change) but not currently WIRED, and this
milestone deliberately does not wire it, per its own stated stop
condition ("oracle value cannot be reproduced without changing replay
semantics" is NOT the actual blocker here -- the blocker is that doing so
correctly is a separate, import-boundary-crossing piece of orchestration
work, not a small addition to this harness). A FUTURE milestone should add
an oracle-evaluation function in a module permitted to import
`simulator.replay` (e.g. extending `evaluation/funnel_metrics.py`'s
existing `GroundTruth` boundary, or a new `evaluation/oracle_policy_value.
py`), taking `(evaluation_input, target_policy, world_seed, ground_truth,
observable tables)` and replaying each task's target action via
`replay_funnel` + the existing `RewardKind`/`extract_reward` machinery --
never a second reward/target-policy definition. Once that function exists,
`PolicyEvaluationResult` can gain an `oracle: OracleValueEstimate | None`
field alongside `dr`, following the exact same "supplied, never computed
inline" discipline this module already uses for `reward_model`. This
future comparison (observed/IPS/SNIPS/DR vs. oracle) is the intended
foundation for measuring estimator bias, variance, positivity failure
modes, and reward-model misspecification (milestone Part 18) -- NONE of
that experimentation is implemented here.

===============================================================================
7. SCIENTIFIC SAFETY (milestone Part 19 -- what this module does NOT claim)
===============================================================================

This module is an orchestration layer, not a statistical inference layer.
It does not claim: that IPS is ground truth; that SNIPS is unbiased (self-
normalization trades bias for variance -- see `evaluation/ips.py` section
11); that DR is always better than IPS/SNIPS, or unbiased without target-
action support (`evaluation/dr.py` sections 11-12); that the reward model
is causal; that candidate-level propensity is slate propensity
(`evaluation/ips.py`/`evaluation/dr.py` section 6); or that tasks or
candidates within a task are independent observations. Every one of these
caveats already lives in `evaluation/ips.py`'s and `evaluation/dr.py`'s own
module docstrings; this module repeats none of the underlying math and
invents no new claim.
"""

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from evaluation.exposure_metrics import (
    DEFAULT_INVERSE_PROPENSITY_CEILING,
    DEFAULT_PROPENSITY_FLOOR,
    ExposureMetrics,
    compute_exposure_metrics,
)
from evaluation.funnel_metrics import FunnelMetrics, compute_observed_funnel_metrics
from evaluation.harness import EvaluationInput
from evaluation.ips import (
    IPSEstimate,
    RewardKind,
    SNIPSEstimate,
    TargetPolicy,
    compute_ips,
    compute_snips,
    model_top1_at_rank1,
)
from evaluation.dr import DREstimate, compute_dr
from models.base import RewardModel


def _target_policy_label(target_policy: TargetPolicy, target_policy_name: Optional[str]) -> str:
    """Best-effort label for an anonymous `TargetPolicy` callable -- module
    docstring section 1. `evaluation.ips.model_top1_at_rank1` is itself a
    closure built by `model_rank_at_target_rank(1, 1)`, so its own
    `__name__` is the unhelpful, shared `"_policy"` (every closure that
    factory returns is named identically) -- special-cased here, by
    identity, to the descriptive module-level name it is actually bound to,
    without touching `evaluation/ips.py` at all. Any OTHER closure from
    that same factory (e.g. `model_rank_at_target_rank(2, 1)`) has no
    useful name to fall back to, so a caller SHOULD supply
    `target_policy_name` explicitly in that case -- this function never
    raises for a missing name, it only ever falls back to something less
    useful, never something wrong."""
    if target_policy_name is not None:
        return target_policy_name
    if target_policy is model_top1_at_rank1:
        return "model_top1_at_rank1"
    return getattr(target_policy, "__name__", repr(target_policy))


def _logging_policy_ids(evaluation_input: EvaluationInput) -> frozenset:
    """The distinct set of `TaskEvaluationRecord.policy_id` values present
    -- module docstring section 1. A `frozenset`, never collapsed to a
    single string, so a caller who mixed logging policies across tasks
    sees that explicitly rather than silently losing the distinction."""
    return frozenset(task_record.policy_id for task_record in evaluation_input.task_records)


@dataclass(frozen=True)
class PolicyEvaluationResult:
    """
    The complete comparative result for one `evaluation_input` under one
    `(target_policy, reward_kind)` pair. Every field is a FULL underlying
    estimator result object (never reduced to a bare float) -- module
    docstring, "auditability." `dr` is `None` exactly when no `reward_model`
    was supplied to `evaluate_policy` (module docstring section 2).
    """

    target_policy_name: str
    reward_kind: RewardKind
    logging_policy_ids: frozenset
    task_count: int

    observed_funnel: FunnelMetrics
    exposure_metrics: ExposureMetrics
    ips: IPSEstimate
    snips: SNIPSEstimate
    dr: Optional[DREstimate]


def evaluate_policy(
    evaluation_input: EvaluationInput,
    *,
    target_policy: TargetPolicy = model_top1_at_rank1,
    target_policy_name: Optional[str] = None,
    reward_kind: RewardKind = RewardKind.BOOKING,
    reward_model: Optional[RewardModel] = None,
    reward_model_feature_frame: Optional[pd.DataFrame] = None,
    propensity_floor: float = DEFAULT_PROPENSITY_FLOOR,
    inverse_propensity_ceiling: float = DEFAULT_INVERSE_PROPENSITY_CEILING,
) -> PolicyEvaluationResult:
    """
    Compute the complete comparative evaluation for `evaluation_input`
    under `target_policy`/`reward_kind` -- module docstring for the full
    contract. Every sub-estimator receives the IDENTICAL
    `evaluation_input`/`target_policy`/`reward_kind` (module docstring,
    top banner).

    Parameters
    ----------
    evaluation_input : EvaluationInput
        Never mutated (module docstring section 3).
    target_policy : TargetPolicy
        Passed unchanged to `compute_ips`/`compute_snips`/`compute_dr`.
    target_policy_name : str, optional
        Explicit audit label -- see `_target_policy_label`. Falls back to
        `target_policy.__name__` (or `repr`) when omitted.
    reward_kind : RewardKind
        Passed unchanged to `compute_ips`/`compute_snips`. `compute_dr`
        does not take a `reward_kind` parameter at all -- it is fixed to
        `RewardKind.BOOKING` (module docstring section 2) -- so supplying
        both `reward_model` and a non-BOOKING `reward_kind` raises
        `ValueError` rather than silently computing a mismatched DR
        estimate.
    reward_model : RewardModel, optional
        Already FIT by the caller (module docstring section 2) -- this
        function never calls `.fit`. `None` (the default) means DR is not
        computed; `PolicyEvaluationResult.dr` is then `None`.
    reward_model_feature_frame : pd.DataFrame, optional
        Passed unchanged to `compute_dr`'s own `feature_frame` parameter --
        must already cover every evaluated task's target-action candidate
        (module docstring section 2/5). Required whenever `reward_model`
        is supplied; supplying only one of the two raises `ValueError`.
    propensity_floor, inverse_propensity_ceiling : float
        Passed unchanged to `compute_exposure_metrics` -- see that
        function's own docstring for their meaning; unrelated to IPS/
        SNIPS/DR's own (separate, non-configurable-here) positivity
        validation.

    Raises
    ------
    ValueError
        If exactly one of `reward_model`/`reward_model_feature_frame` is
        supplied without the other, or if `reward_model` is supplied
        together with a `reward_kind` other than `RewardKind.BOOKING`.
        Any error `compute_observed_funnel_metrics`/`compute_exposure_
        metrics`/`compute_ips`/`compute_snips`/`compute_dr` themselves
        raise (e.g. an invalid propensity) propagates unchanged -- this
        function adds no new validation of `evaluation_input`'s own
        internal consistency beyond what those functions already enforce.
    """
    if (reward_model is None) != (reward_model_feature_frame is None):
        raise ValueError(
            "evaluate_policy: reward_model and reward_model_feature_frame must be supplied together "
            "(both None to skip DR, or both provided to compute it) -- got "
            f"reward_model={'set' if reward_model is not None else 'None'}, "
            f"reward_model_feature_frame={'set' if reward_model_feature_frame is not None else 'None'}"
        )
    if reward_model is not None and reward_kind is not RewardKind.BOOKING:
        raise ValueError(
            "evaluate_policy: a reward_model was supplied but reward_kind is "
            f"{reward_kind!r} -- evaluation.dr.compute_dr currently supports only "
            "RewardKind.BOOKING, and this function refuses to compute IPS/SNIPS under one reward "
            "while silently computing DR under a different one"
        )

    observed_funnel = compute_observed_funnel_metrics(evaluation_input)
    exposure_metrics = compute_exposure_metrics(
        evaluation_input, propensity_floor=propensity_floor, inverse_propensity_ceiling=inverse_propensity_ceiling,
    )
    ips = compute_ips(evaluation_input, reward_kind=reward_kind, target_policy=target_policy)
    snips = compute_snips(evaluation_input, reward_kind=reward_kind, target_policy=target_policy)

    dr = None
    if reward_model is not None:
        dr = compute_dr(evaluation_input, reward_model, reward_model_feature_frame, target_policy=target_policy)

    return PolicyEvaluationResult(
        target_policy_name=_target_policy_label(target_policy, target_policy_name),
        reward_kind=reward_kind,
        logging_policy_ids=_logging_policy_ids(evaluation_input),
        task_count=len(evaluation_input.task_records),
        observed_funnel=observed_funnel,
        exposure_metrics=exposure_metrics,
        ips=ips,
        snips=snips,
        dr=dr,
    )
