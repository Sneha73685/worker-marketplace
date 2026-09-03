"""
evaluation/exposure_metrics.py

===============================================================================
SCOPE (Exposure Metrics + Propensity Diagnostics milestone)
===============================================================================

Descriptive exposure diagnostics and propensity diagnostics, computed
entirely from an already-built `evaluation.harness.EvaluationInput` --
`CandidateEvaluationRow.model_rank`/`model_shown`/`exposed`/`exposure_rank`/
`propensity` fields, read verbatim, never recomputed, never re-derived from
epsilon or the exposure policy. This is the diagnostic foundation the later
IPS/SNIPS milestone will build on: it characterizes HOW exposure diverged
from model ranking and HOW WELL-BEHAVED the logged propensities are (support/
positivity), but does not itself produce any counterfactual estimate.

NOT implemented here, deliberately, deferred to the next milestone: IPS,
SNIPS, doubly robust estimation, any counterfactual/policy-value estimator,
significance testing. Also NOT implemented here (a separate, still-deferred
slice of this same file, per canonical-architecture.md Section 21): worker-
level exposure share / Gini coefficient / exposure-S correlation / catalog
coverage / cold-start-bucket outcomes -- that distributional/fairness track
reads `suitability.parquet` (test-only, like oracle_metrics.py) and worker-
level aggregation, a genuinely different analysis from this milestone's
task-level exposure/propensity diagnostics, and is left for whenever that
track is actually implemented.

THE CORE DISTINCTION (mirrors evaluation/harness.py's own "FOUR DISTINCT
STAGES" banner and evaluation/funnel_metrics.py's "CORE DISTINCTION"):
`model_rank`/`model_shown` (would the recommender have shown/ranked it) is
never conflated with `exposed` (did the actual epsilon-mixture policy show
it) -- both are read directly off the same `CandidateEvaluationRow`, so a
"model-vs-exposure" comparison never needs to join across two separate
lists by worker_id (there is only ever one row per worker_id already
carrying both flags) and can never accidentally compare mismatched workers.

POPULATION BASE: every count/rate below is denominated against
`EvaluationInput`'s full model-ranked candidate population (`task_record.
candidates`), never narrowed to `model_shown`. `model_shown_count` is a
descriptive population count alongside `exposed_count`; it never
substitutes for or redefines actual exposure (canonical-architecture.md
Section 11: exposure comes only from the epsilon-mixture policy over the
full candidate pool W(q), never from the model).

ZERO-DENOMINATOR POLICY (identical convention to evaluation/funnel_metrics.
py): a rate whose denominator is 0 is `float("nan")`, never a silently-
misleading `0.0` -- see `_safe_rate`. The counts behind every rate are
always available on the accompanying `ExposureCounts`/`PropensityDiagnostics`,
so a NaN rate is always explainable, never a dead end.

AGGREGATION SEMANTICS: `compute_exposure_metrics`'s `ExposureMetrics.counts`/
`.rates`/`.propensity` are POOLED across every task (aggregate numerator /
aggregate denominator; `propensity` diagnostics are computed once over every
task's exposed, valid propensities concatenated into a single population),
never an unweighted mean of each task's own rate/diagnostic -- matching the
milestone brief's explicit instruction and evaluation/funnel_metrics.py's
own precedent. The THREE fields that ARE explicitly-named macro-averages
(the milestone brief's own "mean_..._per_task" naming, an intentional
exception carved out for exactly this trio):
  - `mean_candidates_per_task`      = total candidate_count / task_count
  - `mean_exposure_count_per_task`  = total exposed_count / task_count
  - `mean_exposure_fraction_per_task` = the unweighted mean of each task's
    OWN `exposure_rate` (skipping any task with an undefined, i.e. NaN,
    per-task rate) -- this one is deliberately NOT the same number as the
    pooled `ExposureMetrics.rates.exposure_rate`, and a dedicated test
    proves the two diverge under unequal task sizes.

ONE CANONICAL NAME PER QUANTITY (no duplicate fields for one ratio, matching
evaluation/funnel_metrics.py's own "view_rate_over_exposed" precedent):
  - the milestone brief's "fraction of model_shown candidates that were
    actually exposed" is the identical ratio as `model_shown_exposure_rate`
    (`model_shown_and_exposed_count / model_shown_count`) -- not a second
    field.
  - "count of exposed candidates outside model top-N" is the identical
    count as `exposed_but_not_model_shown_count` (a candidate is "outside
    model top-N" exactly when `model_shown` is False, by `TaskRanking.
    shown_ranking`'s own definition) -- not a second field.
  - "count of model top-N candidates not actually exposed" is the identical
    count as `model_shown_but_unexposed_count` -- not a second field.
  - `propensity_median` is not a separate top-level field: it is exactly
    `PropensityDiagnostics.propensity_quantiles.p50` (Part 5's quantile set
    already contains it).
The two genuinely NEW diagnostics Part 2 asks for beyond Part 1's counts are
`exposed_model_shown_fraction` (`model_shown_and_exposed_count /
exposed_count` -- note the different denominator from
`model_shown_exposure_rate`) and `mean_rank_displacement` (mean
`|model_rank - exposure_rank|` over exposed candidates, i.e. candidates that
have both a model rank -- every candidate does -- and an actual exposure
rank).

PROPENSITY: CONSUMED, NEVER RECOMPUTED. Every propensity value used below is
`CandidateEvaluationRow.propensity`, copied verbatim from `exposure.
exposure_records` by `evaluation.harness.build_task_evaluation_record`
(itself copied verbatim from `simulator.exposure_policy.apply_exposure_
policy`'s own `compute_rank_propensity` output). This module never imports
`simulator.exposure_policy`, never calls `compute_rank_propensity` or
`apply_exposure_policy`, never reconstructs a propensity from epsilon or
pool size, and never imports any other `simulator` module -- it consumes
only `evaluation.harness` structures (plus the standard library and numpy,
the same dependencies `evaluation.harness` itself already uses). Data flow
is strictly `actual exposure -> EvaluationInput -> exposure_metrics ->
descriptive diagnostics`, never the reverse.

EFFECTIVE SAMPLE SIZE (ESS): the standard inverse-propensity diagnostic,
`ESS = (sum(w))**2 / sum(w**2)` where `w = 1 / propensity`, computed over
exactly the population described below -- NOT an estimator-specific
weighted sample size for any particular IPS/SNIPS estimator (there is no
estimator here to speak of; this is a pure diagnostic of the propensity
distribution's own weight concentration, describing whatever population of
propensities it is handed -- a task's exposed candidates, or every exposed
candidate pooled across an entire `EvaluationInput`).

POPULATION DESCRIBED BY EVERY PROPENSITY DIAGNOSTIC (`PropensityDiagnostics`,
wherever it appears -- `TaskExposureMetrics.propensity` or `ExposureMetrics.
propensity`): every candidate in scope (one task, or the whole
`EvaluationInput`) with `exposed == True` and a propensity that has already
passed this module's own validation (see below) -- i.e. finite and in
(0, 1]. Unexposed candidates are never included (their propensity is `None`
by contract, never treated as 0 or imputed). `exposed_propensity_count` is
this population's exact size, always available alongside every ratio/
statistic derived from it.

LOCAL VALIDATION (Part 7): `EvaluationInput`/`TaskEvaluationRecord` built
through `evaluation.harness.build_task_evaluation_record` already guarantee
most of the invariants this module depends on (no duplicate worker_id,
exposure ranks forming a contiguous 1..N, propensity present for every
exposed worker) -- but, like `evaluation.funnel_metrics.
compute_task_funnel_metrics`, `TaskEvaluationRecord` is a plain frozen
dataclass a test (or a future caller) can construct directly, bypassing
that harness-level check. Rather than duplicate `_validate_task_alignment`'s
broader alignment logic, `compute_task_exposure_metrics` performs the
narrow checks this module actually depends on, failing loudly
(`ValueError`, never a silent drop or coercion) on: a duplicate candidate
worker_id; a malformed or non-positive `model_rank`, or one that repeats
within a task; an exposed candidate missing `exposure_rank` or `propensity`,
or with a non-positive/non-integer `exposure_rank`, or one that repeats
within a task; an exposed candidate's `propensity` that is missing,
non-finite, or outside (0, 1]; or an unexposed candidate carrying a
fabricated `exposure_rank`/`propensity` (must both be `None`). A
"model-vs-exposure comparison uses mismatched worker IDs" is structurally
unreachable here -- `model_shown` and `exposed` are two fields on the SAME
`CandidateEvaluationRow`, never independently looked up by worker_id from
two different collections, so there is no join step that could mismatch
them.

Because `compute_task_exposure_metrics` always validates every exposed
candidate's propensity into (0, 1] before this module ever computes a
statistic from it, `PropensityDiagnostics.zero_propensity_count` and
`.invalid_propensity_count` are structurally always 0 in any successfully-
returned result -- kept as explicit fields (rather than omitted) so this
module's return schema is self-describing and stable for the later IPS/
SNIPS milestone regardless of whether this module's own validation
strictness ever changes. `low_propensity_count`/`high_inverse_propensity_
count` (and their `fraction_*` counterparts) are the genuine SOFT
diagnostics this milestone exists to compute -- configurable-threshold
counts over otherwise-VALID propensities, never a validation failure.
"""

import math
from dataclasses import dataclass

import numpy as np

from evaluation.harness import EvaluationInput, TaskEvaluationRecord

# Diagnostic defaults, not methodological claims (module docstring / Part 4
# of the milestone brief): 0.01 / 100.0 are a commonly-used off-policy-
# evaluation rule of thumb for "worth a closer look," not a scientifically
# validated cutoff for this simulator's own calibration. Callers should pick
# thresholds appropriate to their own analysis; these only make the
# functions usable with zero required arguments.
DEFAULT_PROPENSITY_FLOOR = 0.01
DEFAULT_INVERSE_PROPENSITY_CEILING = 100.0

_QUANTILE_LEVELS = (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)


def _safe_rate(numerator: float, denominator: float) -> float:
    """numerator / denominator, or `float("nan")` when denominator is 0 --
    this module's one zero-denominator policy, applied uniformly."""
    if denominator == 0:
        return math.nan
    return numerator / denominator


def _validate_thresholds(propensity_floor: float, inverse_propensity_ceiling: float) -> None:
    if (
        not isinstance(propensity_floor, (int, float)) or isinstance(propensity_floor, bool)
        or not (0 < propensity_floor <= 1)
    ):
        raise ValueError(
            f"exposure_metrics: propensity_floor must satisfy 0 < propensity_floor <= 1, got {propensity_floor!r}"
        )
    if (
        not isinstance(inverse_propensity_ceiling, (int, float)) or isinstance(inverse_propensity_ceiling, bool)
        or inverse_propensity_ceiling < 1
    ):
        raise ValueError(
            "exposure_metrics: inverse_propensity_ceiling must satisfy inverse_propensity_ceiling >= 1, "
            f"got {inverse_propensity_ceiling!r}"
        )


# ---------------------------------------------------------------------------
# Exposure counts / rates
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExposureCounts:
    """
    Raw exposure counts for one task or pooled across many. `candidate_count`
    is always the full model-ranked population (never narrowed to
    `model_shown` or `exposed`). Every `ExposureRates` field is a ratio of
    two fields here (or, for `mean_rank_displacement`, `rank_displacement_sum`
    over `exposed_count`), so a caller holding only `ExposureRates` never
    loses the numerator/denominator behind an undefined (NaN) rate.
    """

    candidate_count: int
    model_shown_count: int
    exposed_count: int
    unexposed_count: int
    not_model_shown_count: int
    model_shown_and_exposed_count: int
    model_shown_but_unexposed_count: int
    exposed_but_not_model_shown_count: int
    rank_displacement_sum: float


_EMPTY_EXPOSURE_COUNTS = ExposureCounts(
    candidate_count=0, model_shown_count=0, exposed_count=0, unexposed_count=0,
    not_model_shown_count=0, model_shown_and_exposed_count=0,
    model_shown_but_unexposed_count=0, exposed_but_not_model_shown_count=0,
    rank_displacement_sum=0.0,
)


@dataclass(frozen=True)
class ExposureRates:
    """
    Every rate derived from an `ExposureCounts`, via `_safe_rate`. See the
    module docstring's "ONE CANONICAL NAME PER QUANTITY" section for the
    milestone-brief metrics folded into these five fields rather than
    duplicated.
    """

    exposure_rate: float
    model_shown_exposure_rate: float
    non_model_shown_exposure_rate: float
    exposed_model_shown_fraction: float
    mean_rank_displacement: float


def _rates_from_counts(counts: ExposureCounts) -> ExposureRates:
    return ExposureRates(
        exposure_rate=_safe_rate(counts.exposed_count, counts.candidate_count),
        model_shown_exposure_rate=_safe_rate(counts.model_shown_and_exposed_count, counts.model_shown_count),
        non_model_shown_exposure_rate=_safe_rate(counts.exposed_but_not_model_shown_count, counts.not_model_shown_count),
        exposed_model_shown_fraction=_safe_rate(counts.model_shown_and_exposed_count, counts.exposed_count),
        mean_rank_displacement=_safe_rate(counts.rank_displacement_sum, counts.exposed_count),
    )


# ---------------------------------------------------------------------------
# Propensity diagnostics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PropensityQuantiles:
    """p01/p05/p25/p50/p75/p95/p99 -- `p50` IS the median (module docstring:
    no separate `propensity_median` field)."""

    p01: float
    p05: float
    p25: float
    p50: float
    p75: float
    p95: float
    p99: float


_NAN_QUANTILES = PropensityQuantiles(*([math.nan] * 7))


def _quantiles(values: np.ndarray) -> PropensityQuantiles:
    if values.size == 0:
        return _NAN_QUANTILES
    qs = np.quantile(values, _QUANTILE_LEVELS)
    return PropensityQuantiles(*(float(q) for q in qs))


@dataclass(frozen=True)
class PropensityDiagnostics:
    """
    Diagnostics over one population of VALID, exposed propensities -- see
    the module docstring's "POPULATION DESCRIBED BY EVERY PROPENSITY
    DIAGNOSTIC". All statistics are `float("nan")` (`effective_sample_size`
    included) when `exposed_propensity_count == 0`; every count field is a
    real 0 in that case, never NaN.
    """

    exposed_propensity_count: int

    propensity_min: float
    propensity_max: float
    propensity_mean: float
    propensity_std: float
    propensity_quantiles: PropensityQuantiles

    inverse_propensity_min: float
    inverse_propensity_max: float
    inverse_propensity_mean: float
    inverse_propensity_quantiles: PropensityQuantiles

    effective_sample_size: float

    # Always 0 in any successfully-returned result -- see module docstring's
    # "LOCAL VALIDATION" closing paragraph.
    zero_propensity_count: int
    invalid_propensity_count: int

    # Soft, configurable-threshold support/positivity diagnostics -- the
    # thresholds actually used are carried alongside the counts so a
    # serialized result is self-describing.
    propensity_floor: float
    low_propensity_count: int
    fraction_low_propensity: float
    inverse_propensity_ceiling: float
    high_inverse_propensity_count: int
    fraction_high_inverse_propensity: float


def _propensity_diagnostics(
    propensities: list, *, propensity_floor: float, inverse_propensity_ceiling: float,
) -> PropensityDiagnostics:
    """
    `propensities` must already be validated (finite, in (0, 1]) -- this
    module's own `_validate_exposure_row` guarantees that for every value
    that ever reaches here (module docstring). Never touches hidden state,
    simulator internals, or anything outside its plain float input.
    """
    n = len(propensities)
    if n == 0:
        return PropensityDiagnostics(
            exposed_propensity_count=0,
            propensity_min=math.nan, propensity_max=math.nan, propensity_mean=math.nan, propensity_std=math.nan,
            propensity_quantiles=_NAN_QUANTILES,
            inverse_propensity_min=math.nan, inverse_propensity_max=math.nan, inverse_propensity_mean=math.nan,
            inverse_propensity_quantiles=_NAN_QUANTILES,
            effective_sample_size=math.nan,
            zero_propensity_count=0, invalid_propensity_count=0,
            propensity_floor=propensity_floor, low_propensity_count=0, fraction_low_propensity=math.nan,
            inverse_propensity_ceiling=inverse_propensity_ceiling, high_inverse_propensity_count=0,
            fraction_high_inverse_propensity=math.nan,
        )

    values = np.asarray(propensities, dtype=float)
    inverse = 1.0 / values

    zero_propensity_count = int(np.sum(values == 0.0))
    invalid_propensity_count = int(np.sum(~np.isfinite(values) | (values <= 0.0) | (values > 1.0)))

    low_propensity_count = int(np.sum(values < propensity_floor))
    high_inverse_propensity_count = int(np.sum(inverse > inverse_propensity_ceiling))

    sum_w = float(np.sum(inverse))
    sum_w_sq = float(np.sum(inverse ** 2))
    effective_sample_size = _safe_rate(sum_w ** 2, sum_w_sq)

    return PropensityDiagnostics(
        exposed_propensity_count=n,
        propensity_min=float(np.min(values)),
        propensity_max=float(np.max(values)),
        propensity_mean=float(np.mean(values)),
        propensity_std=float(np.std(values, ddof=0)),
        propensity_quantiles=_quantiles(values),
        inverse_propensity_min=float(np.min(inverse)),
        inverse_propensity_max=float(np.max(inverse)),
        inverse_propensity_mean=float(np.mean(inverse)),
        inverse_propensity_quantiles=_quantiles(inverse),
        effective_sample_size=effective_sample_size,
        zero_propensity_count=zero_propensity_count,
        invalid_propensity_count=invalid_propensity_count,
        propensity_floor=propensity_floor,
        low_propensity_count=low_propensity_count,
        fraction_low_propensity=_safe_rate(low_propensity_count, n),
        inverse_propensity_ceiling=inverse_propensity_ceiling,
        high_inverse_propensity_count=high_inverse_propensity_count,
        fraction_high_inverse_propensity=_safe_rate(high_inverse_propensity_count, n),
    )


# ---------------------------------------------------------------------------
# Per-task / aggregate results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskExposureMetrics:
    """One task's exposure counts, rates, and propensity diagnostics, plus
    its identity (`task_id`, `policy_id` -- copied verbatim, never
    recomputed)."""

    task_id: str
    policy_id: str
    counts: ExposureCounts
    rates: ExposureRates
    propensity: PropensityDiagnostics


@dataclass(frozen=True)
class ExposureMetrics:
    """
    The complete exposure/propensity result for one `EvaluationInput`:
    `counts`/`rates`/`propensity` are POOLED across every task (module
    docstring, "AGGREGATION SEMANTICS"); `mean_candidates_per_task`/
    `mean_exposure_count_per_task`/`mean_exposure_fraction_per_task` are the
    three explicitly-named macro-averages the milestone brief carves out as
    an exception. `task_metrics` preserves the full per-task breakdown.
    """

    task_count: int
    counts: ExposureCounts
    rates: ExposureRates
    mean_candidates_per_task: float
    mean_exposure_count_per_task: float
    mean_exposure_fraction_per_task: float
    propensity: PropensityDiagnostics
    task_metrics: tuple


def _validate_exposure_row(worker_id: str, model_rank, exposed: bool, exposure_rank, propensity) -> None:
    if not isinstance(model_rank, int) or isinstance(model_rank, bool) or model_rank < 1:
        raise ValueError(
            f"compute_task_exposure_metrics: worker_id {worker_id!r} has malformed model_rank "
            f"{model_rank!r} -- must be a positive integer"
        )

    if exposed:
        if exposure_rank is None:
            raise ValueError(
                f"compute_task_exposure_metrics: exposed worker_id {worker_id!r} is missing exposure_rank"
            )
        if not isinstance(exposure_rank, int) or isinstance(exposure_rank, bool) or exposure_rank < 1:
            raise ValueError(
                f"compute_task_exposure_metrics: worker_id {worker_id!r} has malformed exposure_rank "
                f"{exposure_rank!r} -- must be a positive integer"
            )
        if propensity is None:
            raise ValueError(
                f"compute_task_exposure_metrics: exposed worker_id {worker_id!r} is missing propensity"
            )
        if not isinstance(propensity, (int, float)) or isinstance(propensity, bool) or not math.isfinite(propensity):
            raise ValueError(
                f"compute_task_exposure_metrics: worker_id {worker_id!r} has non-finite propensity {propensity!r}"
            )
        if not (0 < propensity <= 1):
            raise ValueError(
                f"compute_task_exposure_metrics: worker_id {worker_id!r} has propensity {propensity!r} "
                "outside the valid range (0, 1]"
            )
    else:
        if exposure_rank is not None:
            raise ValueError(
                f"compute_task_exposure_metrics: unexposed worker_id {worker_id!r} has a fabricated "
                f"exposure_rank {exposure_rank!r} -- exposure metadata must be None when exposed is False"
            )
        if propensity is not None:
            raise ValueError(
                f"compute_task_exposure_metrics: unexposed worker_id {worker_id!r} has a fabricated "
                f"propensity {propensity!r} -- exposure metadata must be None when exposed is False"
            )


def compute_task_exposure_metrics(
    task_record: TaskEvaluationRecord,
    propensity_floor: float = DEFAULT_PROPENSITY_FLOOR,
    inverse_propensity_ceiling: float = DEFAULT_INVERSE_PROPENSITY_CEILING,
) -> TaskExposureMetrics:
    """
    Compute one task's exposure counts, rates, and propensity diagnostics
    directly from `task_record.candidates` -- `EvaluationInput`'s full
    model-ranked population for this task, exposed or not (module
    docstring, "POPULATION BASE"). Reads only `model_rank`/`model_shown`/
    `exposed`/`exposure_rank`/`propensity`; never `interaction` (that is
    `evaluation.funnel_metrics`'s concern), never hidden state or ground
    truth, never calls into `simulator`.

    Raises `ValueError` on any violation `_validate_exposure_row` catches,
    a duplicate candidate `worker_id`, a repeated `model_rank`, or a
    repeated `exposure_rank` within this task (module docstring, "LOCAL
    VALIDATION").

    A task with zero candidates (`task_record.candidates == ()`) is valid
    and returns all-zero counts with every rate/diagnostic NaN.
    """
    _validate_thresholds(propensity_floor, inverse_propensity_ceiling)

    seen_worker_ids: set = set()
    seen_model_ranks: set = set()
    seen_exposure_ranks: set = set()

    candidate_count = model_shown_count = exposed_count = 0
    model_shown_and_exposed_count = model_shown_but_unexposed_count = exposed_but_not_model_shown_count = 0
    rank_displacement_sum = 0.0
    valid_propensities: list = []

    for candidate in task_record.candidates:
        if candidate.worker_id in seen_worker_ids:
            raise ValueError(
                f"compute_task_exposure_metrics: task {task_record.task_id!r} has duplicate candidate "
                f"worker_id {candidate.worker_id!r}"
            )
        seen_worker_ids.add(candidate.worker_id)

        _validate_exposure_row(
            candidate.worker_id, candidate.model_rank, candidate.exposed,
            candidate.exposure_rank, candidate.propensity,
        )

        if candidate.model_rank in seen_model_ranks:
            raise ValueError(
                f"compute_task_exposure_metrics: task {task_record.task_id!r} has duplicate model_rank "
                f"{candidate.model_rank!r}"
            )
        seen_model_ranks.add(candidate.model_rank)

        candidate_count += 1
        if candidate.model_shown:
            model_shown_count += 1

        if candidate.exposed:
            if candidate.exposure_rank in seen_exposure_ranks:
                raise ValueError(
                    f"compute_task_exposure_metrics: task {task_record.task_id!r} has duplicate exposure_rank "
                    f"{candidate.exposure_rank!r}"
                )
            seen_exposure_ranks.add(candidate.exposure_rank)

            exposed_count += 1
            valid_propensities.append(float(candidate.propensity))
            rank_displacement_sum += abs(candidate.model_rank - candidate.exposure_rank)

        if candidate.model_shown and candidate.exposed:
            model_shown_and_exposed_count += 1
        elif candidate.model_shown and not candidate.exposed:
            model_shown_but_unexposed_count += 1
        elif candidate.exposed and not candidate.model_shown:
            exposed_but_not_model_shown_count += 1

    counts = ExposureCounts(
        candidate_count=candidate_count,
        model_shown_count=model_shown_count,
        exposed_count=exposed_count,
        unexposed_count=candidate_count - exposed_count,
        not_model_shown_count=candidate_count - model_shown_count,
        model_shown_and_exposed_count=model_shown_and_exposed_count,
        model_shown_but_unexposed_count=model_shown_but_unexposed_count,
        exposed_but_not_model_shown_count=exposed_but_not_model_shown_count,
        rank_displacement_sum=rank_displacement_sum,
    )

    return TaskExposureMetrics(
        task_id=task_record.task_id,
        policy_id=task_record.policy_id,
        counts=counts,
        rates=_rates_from_counts(counts),
        propensity=_propensity_diagnostics(
            valid_propensities, propensity_floor=propensity_floor, inverse_propensity_ceiling=inverse_propensity_ceiling,
        ),
    )


def _pool_counts(task_metrics: tuple) -> ExposureCounts:
    if not task_metrics:
        return _EMPTY_EXPOSURE_COUNTS
    return ExposureCounts(
        candidate_count=sum(t.counts.candidate_count for t in task_metrics),
        model_shown_count=sum(t.counts.model_shown_count for t in task_metrics),
        exposed_count=sum(t.counts.exposed_count for t in task_metrics),
        unexposed_count=sum(t.counts.unexposed_count for t in task_metrics),
        not_model_shown_count=sum(t.counts.not_model_shown_count for t in task_metrics),
        model_shown_and_exposed_count=sum(t.counts.model_shown_and_exposed_count for t in task_metrics),
        model_shown_but_unexposed_count=sum(t.counts.model_shown_but_unexposed_count for t in task_metrics),
        exposed_but_not_model_shown_count=sum(t.counts.exposed_but_not_model_shown_count for t in task_metrics),
        rank_displacement_sum=sum(t.counts.rank_displacement_sum for t in task_metrics),
    )


def _macro_mean_exposure_fraction(task_metrics: tuple) -> float:
    """Unweighted mean of each task's OWN `exposure_rate`, skipping any task
    whose per-task rate is undefined (NaN, i.e. zero candidates) -- module
    docstring, "AGGREGATION SEMANTICS". Deliberately distinct from the
    pooled `ExposureMetrics.rates.exposure_rate`."""
    defined = [t.rates.exposure_rate for t in task_metrics if not math.isnan(t.rates.exposure_rate)]
    if not defined:
        return math.nan
    return sum(defined) / len(defined)


def compute_exposure_metrics(
    evaluation_input: EvaluationInput,
    propensity_floor: float = DEFAULT_PROPENSITY_FLOOR,
    inverse_propensity_ceiling: float = DEFAULT_INVERSE_PROPENSITY_CEILING,
) -> ExposureMetrics:
    """
    Compute the complete exposure/propensity result for `evaluation_input`:
    every task's `TaskExposureMetrics` (via `compute_task_exposure_metrics`,
    unchanged) plus pooled counts/rates/propensity diagnostics across all of
    them, plus the three explicitly-named per-task macro-averages (module
    docstring, "AGGREGATION SEMANTICS").

    An empty `EvaluationInput` (`task_records == ()`) is valid and returns
    `ExposureMetrics(task_count=0, counts=<all zero>, rates=<all NaN>,
    mean_candidates_per_task=NaN, mean_exposure_count_per_task=NaN,
    mean_exposure_fraction_per_task=NaN, propensity=<all NaN/zero>,
    task_metrics=())`.
    """
    _validate_thresholds(propensity_floor, inverse_propensity_ceiling)

    task_metrics_list = []
    all_propensities: list = []
    for task_record in evaluation_input.task_records:
        task_metrics = compute_task_exposure_metrics(
            task_record, propensity_floor=propensity_floor, inverse_propensity_ceiling=inverse_propensity_ceiling,
        )
        task_metrics_list.append(task_metrics)
        all_propensities.extend(float(c.propensity) for c in task_record.candidates if c.exposed)

    task_metrics = tuple(task_metrics_list)
    task_count = len(task_metrics)
    pooled_counts = _pool_counts(task_metrics)

    return ExposureMetrics(
        task_count=task_count,
        counts=pooled_counts,
        rates=_rates_from_counts(pooled_counts),
        mean_candidates_per_task=_safe_rate(pooled_counts.candidate_count, task_count),
        mean_exposure_count_per_task=_safe_rate(pooled_counts.exposed_count, task_count),
        mean_exposure_fraction_per_task=_macro_mean_exposure_fraction(task_metrics),
        propensity=_propensity_diagnostics(
            all_propensities, propensity_floor=propensity_floor, inverse_propensity_ceiling=inverse_propensity_ceiling,
        ),
        task_metrics=task_metrics,
    )
