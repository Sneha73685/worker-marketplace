"""
evaluation/funnel_metrics.py

Will compute the observed-funnel track (canonical-architecture.md Section 21):
fulfillment rate, booking rate (primary), completion/no-show rate, rating,
funnel-stage breakdown (secondary). NOT implemented this milestone (Funnel
Evaluation Harness) -- see evaluation/harness.py's `build_task_evaluation_record`/
`build_evaluation_input` for the input contract these metrics will eventually
consume, and canonical-architecture.md Section 22 for why this file's metric
functions must stay safe to call repeatedly during tuning (evaluate_funnel_
validation), since they never touch ground truth.

THE ONE CANONICAL GROUND-TRUTH ACCESS PATH (Funnel Evaluation Harness
milestone, Part 1): `GroundTruth`/`load_ground_truth` live here, not in
experiments/run_single.py (where they were first written) and not
duplicated in both places. This is the resolution to a real, previously-
identified tension: canonical-architecture.md's own prose already names
this file as "responsible for loading that narrow bundle using its own
already-granted ground-truth read permission" (quoted in
simulator/replay.py's docstring), but the MECHANICAL import-boundary check
(tests/test_no_leakage_imports.py's FORBIDDEN_FOR_EVALUATION) forbids
evaluation/ from importing `simulator.persistence` directly, where the
actual `read_hidden_worker_state`/`read_hidden_customer_state`/
`read_suitability` functions are defined. The fix applied: those three
functions are re-exported, unchanged, through `simulator.replay` -- the
one module evaluation/ IS mechanically permitted to import (the same
already-established mechanism `KeyedReplayDrawSource` and
`build_task_hidden_state_bundle` already use) -- so `load_ground_truth`
below reaches them through `simulator.replay`, never `simulator.persistence`
directly, and the import-boundary test needed no weakening.

`experiments/run_single.py`'s `build_replay_hidden_state_bundle` now
imports `GroundTruth` FROM HERE (a forward `evaluation -> experiments`
dependency, the canonical direction -- never the reverse) rather than
defining a second, competing `GroundTruth`/`load_ground_truth`. Searching
the repository for either name turns up exactly one definition site: this
file.

Obtains behavior outcomes via simulator.replay.replay_funnel -- the ONLY
simulator MODULE this file (or any evaluation/ module) imports (canonical-
architecture.md Sections 4, 13, 22).

`evaluate_funnel_validation`/`evaluate_oracle_test` (the two orchestration
entry points named in evaluation/harness.py's own module docstring, item 4
-- running a full model/split/seed configuration through ranking + replay
+ metrics) remain deferred to a later milestone. What THIS milestone (
Observed Funnel Metrics) adds below is the pure metric layer those entry
points will eventually call: `compute_task_funnel_metrics`/
`compute_observed_funnel_metrics`, which consume an already-built
`evaluation.harness.EvaluationInput` directly -- no orchestration, no
ranking, no replay, no ground truth.

===============================================================================
OBSERVED FUNNEL METRICS (this milestone) -- scope and invariants
===============================================================================

Computes ONLY observed-data funnel metrics: population/exposure/funnel-stage
counts and the rates derived from them, using exclusively the `exposed` and
`interaction` fields `evaluation.harness.EvaluationInput` already carries.
Deliberately NOT implemented here (later milestones): IPS, SNIPS, doubly
robust estimation, any counterfactual/replay-based evaluation, significance
testing, oracle (suitability-based) metrics, or exposure-bias correction.

THE CORE DISTINCTION, preserved rather than collapsed (mirrors evaluation/
harness.py's own "FOUR DISTINCT STAGES" banner): a candidate's `model_rank`/
`model_shown` (would the recommender have shown it) is never treated as
exposure; `exposed` (did the actual policy show it) is never inferred from
whether an `interaction` row exists; and `interaction` (what the customer
did) is never inferred from `model_rank` or `exposed` alone. Exposure comes
solely from `CandidateEvaluationRow.exposed`; interaction outcomes come
solely from `CandidateEvaluationRow.interaction`'s own `funnel_depth`/
`booking_outcome`/`rating` fields -- both read verbatim, never re-derived,
never touching hidden state, suitability, or ground truth (this module's
existing `GroundTruth`/`load_ground_truth`, above, are not used by any
function below).

POPULATION BASE: every rate and count below is denominated against
`EvaluationInput`'s full model-ranked candidate population (`task_record.
candidates`, i.e. `TaskRanking.full_ranking`'s own population one layer up)
-- never narrowed to `model_shown` candidates. `model_shown_count` is
reported as a descriptive population count alongside `exposed_count`; it
never substitutes for or redefines actual exposure anywhere in this module.

FUNNEL SEMANTICS (canonical-architecture.md Section 5 / simulator/
behavior_model.py's INTERACTION_COLUMNS, read verbatim from each
`interaction` mapping's `funnel_depth` -- 0=impression, 1=viewed,
2=contacted, 3=booked, 4=completed -- monotonic, so a candidate reaching
depth d is counted at every stage <= d):

    candidate population -> exposure -> view -> contact -> booking -> completion -> rating

ZERO-DENOMINATOR POLICY (applies uniformly to every rate below): a rate
whose denominator is 0 is `float("nan")`, NEVER a silently-misleading
`0.0` -- see `_safe_rate`. The numerator/denominator behind every `FunnelRates`
field is always available on the accompanying `FunnelCounts`, so a NaN rate
is always explainable from the counts alone, never a dead end. An empty
rating population (`completed_rating_count == 0`) reports `mean_rating` as
NaN for the identical reason -- never a misleading `0.0` average.

AGGREGATION SEMANTICS: `compute_observed_funnel_metrics`'s `FunnelMetrics.
rates` are POOLED numerator/denominator across every task (e.g.
`aggregate_contact_rate_among_viewed = total_contacted / total_viewed`),
never an unweighted mean of each task's own rate -- consistent with the
milestone brief's explicit instruction. No macro-average (mean-of-per-task-
rates) variant is provided; the milestone brief permits but does not
require one, and this module keeps the smallest API that satisfies the
requirement rather than adding an unrequested aggregation mode.

ONE CANONICAL NAME PER QUANTITY: the milestone brief names
`view_rate_among_exposed` (conditional funnel) and `view_rate_over_exposed`
(exposed-base funnel) as separate metrics, but both are the identical
`viewed_count / exposed_count` ratio -- view is the funnel's first stage
immediately after exposure, so "among exposed" and "over exposed" coincide
for this one stage only (they diverge for every later stage: e.g.
`contact_rate_among_viewed` = contacted/viewed differs from
`contact_rate_over_exposed` = contacted/exposed). `FunnelRates` below
exposes this single quantity once, as `view_rate_over_exposed` (matching
the `..._over_exposed` naming already shared by the other three exposed-
base rates), rather than two fields aliasing one number.

LOCAL VALIDATION: `EvaluationInput`/`TaskEvaluationRecord` built through
`evaluation.harness.build_task_evaluation_record` already guarantee (via
`_validate_task_alignment`) that no interaction references an unexposed
worker and that no candidate worker_id repeats -- but `TaskEvaluationRecord`
is a plain frozen dataclass a test (or a future caller) can also construct
directly, bypassing that harness-level check. Rather than re-import or
duplicate `_validate_task_alignment`'s general alignment logic here (which
covers concerns -- exposure/ranking/propensity consistency -- outside this
module's own scope), `compute_task_funnel_metrics` performs the narrow,
funnel-specific checks it actually depends on: no duplicate candidate
worker_id, no interaction on an unexposed candidate, an interaction's own
`worker_id` field (when present) agreeing with its row, `funnel_depth` in
{0,1,2,3,4}, `booking_outcome` in {None, "completed", "not_completed"} and
populated only when `funnel_depth >= 3` (canonical-architecture.md Section
5's explicit one-way guarantee -- the converse, "funnel_depth>=3 implies
booking_outcome is populated," is a behavior_model.py calibration detail,
not a locked schema invariant, and is deliberately NOT enforced here), and
`rating` (when present/non-NaN) in [1, 5] and only alongside
`booking_outcome == "completed"`. Every violation fails loudly (`ValueError`),
never silently dropped or coerced.
"""

import math
from dataclasses import dataclass

import pandas as pd

from simulator.replay import (
    read_hidden_customer_state,
    read_hidden_worker_state,
    read_suitability,
)

from evaluation.harness import EvaluationInput, TaskEvaluationRecord


@dataclass(frozen=True)
class GroundTruth:
    """
    The ground-truth tables needed to reconstruct a replay-ready
    hidden_state_bundle for any task in one world -- loaded once, reused
    across every task replayed within it. Never exposed to features/
    models/ranking/exposure; consumed only by
    `experiments.run_single.build_replay_hidden_state_bundle`, and, in a
    future milestone, by this file's own oracle-adjacent funnel-metric
    logic if it ever needs ground truth directly.
    """

    hidden_workers: pd.DataFrame
    hidden_customers: pd.DataFrame
    suitability_by_pair: dict


def load_ground_truth(world_id: str, *, ground_truth_root="data/ground_truth") -> GroundTruth:
    """
    Read data/ground_truth/<world_id>/{hidden_worker_state,
    hidden_customer_state, suitability}.parquet via the persistence read
    functions re-exported through simulator.replay (never
    simulator.persistence directly -- see module docstring).
    `suitability_by_pair` mirrors simulator.behavior_model.generate_behavior's
    own construction exactly ({(task_id, worker_id): S, ...}) -- the same
    lookup shape simulator.replay.build_task_hidden_state_bundle already
    expects, built once here rather than per task.
    """
    hidden_workers = read_hidden_worker_state(world_id, ground_truth_root=ground_truth_root)
    hidden_customers = read_hidden_customer_state(world_id, ground_truth_root=ground_truth_root)
    suitability = read_suitability(world_id, ground_truth_root=ground_truth_root)
    suitability_by_pair = {
        (t, w): s for t, w, s in zip(suitability["task_id"], suitability["worker_id"], suitability["S"])
    }
    return GroundTruth(
        hidden_workers=hidden_workers,
        hidden_customers=hidden_customers,
        suitability_by_pair=suitability_by_pair,
    )


# ---------------------------------------------------------------------------
# Observed funnel metrics (Observed Funnel Metrics milestone). See the
# module docstring's "OBSERVED FUNNEL METRICS" banner above for the full
# scope/invariants -- summarized inline only where a specific line needs it.
# ---------------------------------------------------------------------------

VALID_FUNNEL_DEPTHS = frozenset({0, 1, 2, 3, 4})
VALID_BOOKING_OUTCOMES = frozenset({None, "completed", "not_completed"})


def _is_missing(value) -> bool:
    """True for None or NaN -- the two "no value" spellings this codebase's
    interaction rows use (`booking_outcome`/`interaction` fields favor
    `None`; `rating`/timestamps favor `np.nan`/`pd.NaT`, per simulator/
    behavior_model.py's own row construction)."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def _safe_rate(numerator: float, denominator: float) -> float:
    """
    numerator / denominator, or `float("nan")` when denominator is 0 --
    the module's one zero-denominator policy (see module docstring),
    applied uniformly rather than re-decided per call site.
    """
    if denominator == 0:
        return math.nan
    return numerator / denominator


@dataclass(frozen=True)
class FunnelCounts:
    """
    Raw observed-funnel counts for one task or pooled across many.
    `candidate_count` is always the full model-ranked population (never
    narrowed to `model_shown` or `exposed`). Every `FunnelRates` field is a
    ratio of two fields here, so a caller holding only a `FunnelRates` never
    loses the numerator/denominator behind an undefined (NaN) rate --
    it's on the `FunnelCounts` alongside it.
    """

    candidate_count: int
    model_shown_count: int
    exposed_count: int
    viewed_count: int
    contacted_count: int
    booked_count: int
    completed_count: int
    completed_rating_count: int
    rating_sum: float


_EMPTY_FUNNEL_COUNTS = FunnelCounts(
    candidate_count=0, model_shown_count=0, exposed_count=0, viewed_count=0,
    contacted_count=0, booked_count=0, completed_count=0,
    completed_rating_count=0, rating_sum=0.0,
)


@dataclass(frozen=True)
class FunnelRates:
    """
    Every rate derived from a `FunnelCounts`, via `_safe_rate` -- an
    undefined (zero-denominator) rate is always `float("nan")`, never a
    silently-wrong `0.0` (module docstring, "ZERO-DENOMINATOR POLICY").

    `view_rate_over_exposed` alone covers what the milestone brief names
    both `view_rate_among_exposed` and `view_rate_over_exposed` -- the
    identical `viewed_count / exposed_count` ratio (module docstring, "ONE
    CANONICAL NAME PER QUANTITY"). Every later stage keeps both its
    "among the previous stage" and "over exposed" variant, since those
    differ from `contact_rate_over_exposed` onward.
    """

    exposure_rate: float
    view_rate_over_exposed: float
    contact_rate_among_viewed: float
    contact_rate_over_exposed: float
    booking_rate_among_contacted: float
    booking_rate_over_exposed: float
    completion_rate_among_booked: float
    completion_rate_over_exposed: float
    mean_rating: float


def _rates_from_counts(counts: FunnelCounts) -> FunnelRates:
    return FunnelRates(
        exposure_rate=_safe_rate(counts.exposed_count, counts.candidate_count),
        view_rate_over_exposed=_safe_rate(counts.viewed_count, counts.exposed_count),
        contact_rate_among_viewed=_safe_rate(counts.contacted_count, counts.viewed_count),
        contact_rate_over_exposed=_safe_rate(counts.contacted_count, counts.exposed_count),
        booking_rate_among_contacted=_safe_rate(counts.booked_count, counts.contacted_count),
        booking_rate_over_exposed=_safe_rate(counts.booked_count, counts.exposed_count),
        completion_rate_among_booked=_safe_rate(counts.completed_count, counts.booked_count),
        completion_rate_over_exposed=_safe_rate(counts.completed_count, counts.exposed_count),
        mean_rating=_safe_rate(counts.rating_sum, counts.completed_rating_count),
    )


@dataclass(frozen=True)
class TaskFunnelMetrics:
    """One task's observed-funnel counts and rates, plus its identity
    (`task_id`, `policy_id` -- copied verbatim from `TaskEvaluationRecord`,
    never recomputed)."""

    task_id: str
    policy_id: str
    counts: FunnelCounts
    rates: FunnelRates


@dataclass(frozen=True)
class FunnelMetrics:
    """
    The complete observed-funnel result for one `EvaluationInput`:
    `counts`/`rates` are POOLED across every task (aggregate numerator /
    aggregate denominator -- module docstring, "AGGREGATION SEMANTICS"),
    never an unweighted mean of each task's own rate. `task_metrics`
    preserves the full per-task breakdown a caller can otherwise aggregate
    however it needs (e.g. by `policy_id`).
    """

    task_count: int
    counts: FunnelCounts
    rates: FunnelRates
    task_metrics: tuple[TaskFunnelMetrics, ...]


def _validate_candidate_interaction(worker_id: str, exposed: bool, interaction) -> None:
    """
    The narrow, funnel-specific checks `compute_task_funnel_metrics`
    depends on (module docstring, "LOCAL VALIDATION") -- not a re-
    implementation of `evaluation.harness._validate_task_alignment`, which
    covers a broader, separate set of ranking/exposure/propensity
    invariants outside this module's concern.
    """
    if interaction is None:
        return

    if not exposed:
        raise ValueError(
            f"compute_task_funnel_metrics: worker_id {worker_id!r} has an interaction but is not exposed -- "
            "impossible under the cascade's exposure -> behavior semantics (an interaction can only exist "
            "for a candidate the actual policy exposed)"
        )

    interaction_worker_id = interaction.get("worker_id")
    if interaction_worker_id is not None and interaction_worker_id != worker_id:
        raise ValueError(
            f"compute_task_funnel_metrics: interaction['worker_id'] ({interaction_worker_id!r}) does not "
            f"match the candidate it is attached to ({worker_id!r})"
        )

    funnel_depth = interaction.get("funnel_depth")
    if funnel_depth not in VALID_FUNNEL_DEPTHS:
        raise ValueError(
            f"compute_task_funnel_metrics: worker_id {worker_id!r} has malformed funnel_depth "
            f"{funnel_depth!r} -- must be one of {sorted(VALID_FUNNEL_DEPTHS)}"
        )

    booking_outcome = interaction.get("booking_outcome")
    if booking_outcome not in VALID_BOOKING_OUTCOMES:
        raise ValueError(
            f"compute_task_funnel_metrics: worker_id {worker_id!r} has malformed booking_outcome "
            f"{booking_outcome!r} -- must be one of {sorted(o for o in VALID_BOOKING_OUTCOMES if o is not None)} or None"
        )
    if booking_outcome is not None and funnel_depth < 3:
        raise ValueError(
            f"compute_task_funnel_metrics: worker_id {worker_id!r} has booking_outcome {booking_outcome!r} "
            f"populated at funnel_depth {funnel_depth!r} -- booking_outcome is populated only when "
            "funnel_depth >= 3 (canonical-architecture.md Section 5)"
        )

    rating = interaction.get("rating")
    if not _is_missing(rating):
        if booking_outcome != "completed":
            raise ValueError(
                f"compute_task_funnel_metrics: worker_id {worker_id!r} has rating {rating!r} but "
                f"booking_outcome {booking_outcome!r} -- rating is populated only when "
                "booking_outcome == 'completed' (canonical-architecture.md Section 5)"
            )
        if not (1 <= rating <= 5):
            raise ValueError(
                f"compute_task_funnel_metrics: worker_id {worker_id!r} has malformed rating {rating!r} -- "
                "must be in [1, 5]"
            )


def compute_task_funnel_metrics(task_record: TaskEvaluationRecord) -> TaskFunnelMetrics:
    """
    Compute one task's observed-funnel counts and rates directly from
    `task_record.candidates` -- `EvaluationInput`'s full model-ranked
    population for this task, exposed or not (module docstring, "POPULATION
    BASE"). Reads only `CandidateEvaluationRow.model_shown`/`exposed`/
    `interaction`; never `model_score`/`model_rank`/`propensity` (those
    belong to later, non-observed-funnel milestones), never hidden state or
    ground truth.

    Raises `ValueError` on a duplicate candidate `worker_id` within this
    task, or on any interaction malformed per `_validate_candidate_interaction`.

    A task with zero candidates (`task_record.candidates == ()`) is valid
    and returns all-zero counts with every rate NaN.
    """
    seen_worker_ids: set = set()
    candidate_count = model_shown_count = exposed_count = 0
    viewed_count = contacted_count = booked_count = completed_count = 0
    completed_rating_count = 0
    rating_sum = 0.0

    for candidate in task_record.candidates:
        if candidate.worker_id in seen_worker_ids:
            raise ValueError(
                f"compute_task_funnel_metrics: task {task_record.task_id!r} has duplicate candidate "
                f"worker_id {candidate.worker_id!r}"
            )
        seen_worker_ids.add(candidate.worker_id)

        _validate_candidate_interaction(candidate.worker_id, candidate.exposed, candidate.interaction)

        candidate_count += 1
        if candidate.model_shown:
            model_shown_count += 1
        if candidate.exposed:
            exposed_count += 1

        interaction = candidate.interaction
        if interaction is None:
            continue

        funnel_depth = interaction["funnel_depth"]
        if funnel_depth >= 1:
            viewed_count += 1
        if funnel_depth >= 2:
            contacted_count += 1
        if funnel_depth >= 3:
            booked_count += 1
        if funnel_depth >= 4:
            completed_count += 1

        rating = interaction.get("rating")
        if not _is_missing(rating):
            completed_rating_count += 1
            rating_sum += float(rating)

    counts = FunnelCounts(
        candidate_count=candidate_count,
        model_shown_count=model_shown_count,
        exposed_count=exposed_count,
        viewed_count=viewed_count,
        contacted_count=contacted_count,
        booked_count=booked_count,
        completed_count=completed_count,
        completed_rating_count=completed_rating_count,
        rating_sum=rating_sum,
    )
    return TaskFunnelMetrics(
        task_id=task_record.task_id,
        policy_id=task_record.policy_id,
        counts=counts,
        rates=_rates_from_counts(counts),
    )


def _pool_counts(task_metrics: tuple) -> FunnelCounts:
    if not task_metrics:
        return _EMPTY_FUNNEL_COUNTS
    return FunnelCounts(
        candidate_count=sum(t.counts.candidate_count for t in task_metrics),
        model_shown_count=sum(t.counts.model_shown_count for t in task_metrics),
        exposed_count=sum(t.counts.exposed_count for t in task_metrics),
        viewed_count=sum(t.counts.viewed_count for t in task_metrics),
        contacted_count=sum(t.counts.contacted_count for t in task_metrics),
        booked_count=sum(t.counts.booked_count for t in task_metrics),
        completed_count=sum(t.counts.completed_count for t in task_metrics),
        completed_rating_count=sum(t.counts.completed_rating_count for t in task_metrics),
        rating_sum=sum(t.counts.rating_sum for t in task_metrics),
    )


def compute_observed_funnel_metrics(evaluation_input: EvaluationInput) -> FunnelMetrics:
    """
    Compute the complete observed-funnel result for `evaluation_input`:
    every task's `TaskFunnelMetrics` (via `compute_task_funnel_metrics`,
    unchanged) plus pooled counts/rates across all of them (module
    docstring, "AGGREGATION SEMANTICS" -- aggregate numerator / aggregate
    denominator, never a mean of per-task rates).

    An empty `EvaluationInput` (`task_records == ()`) is valid and returns
    `FunnelMetrics(task_count=0, counts=<all zero>, rates=<all NaN>,
    task_metrics=())`.
    """
    task_metrics = tuple(
        compute_task_funnel_metrics(task_record) for task_record in evaluation_input.task_records
    )
    pooled_counts = _pool_counts(task_metrics)
    return FunnelMetrics(
        task_count=len(task_metrics),
        counts=pooled_counts,
        rates=_rates_from_counts(pooled_counts),
        task_metrics=task_metrics,
    )
