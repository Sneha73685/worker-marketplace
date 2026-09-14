"""
evaluation/significance.py

===============================================================================
SCOPE (Comparative Policy Evaluation Harness -- statistical inference layer)
===============================================================================

This module computes NO policy value -- it quantifies UNCERTAINTY around
the DIFFERENCE between two already-computed policy evaluation results
(`evaluation.ips.IPSEstimate`/`SNIPSEstimate`, `evaluation.dr.DREstimate`).
It calls no estimator math of its own: IPS's and SNIPS's per-task
membership/contribution rules are reused VERBATIM via `evaluation.ips.
ips_task_contribution`/`snips_task_terms` (the exact functions
`evaluation.ips._pool_task_estimates` itself is now written in terms of --
see that module's own docstring section 11), and DR's per-task contribution
is read directly off `TaskDREstimate.contribution` (already the exact value
needed -- `evaluation.dr.compute_task_dr` computes it once; this module
never recomputes it).

===============================================================================
1. THE ESTIMAND: A PAIRED, TASK-LEVEL DIFFERENCE
===============================================================================

For two policies A and B evaluated over a COMMON set of tasks, and a metric
(IPS, SNIPS, or DR):

    d_t = contribution_A(t) - contribution_B(t)     (IPS, DR)

    mean_difference = mean_t(d_t)

The UNIT OF INDEPENDENCE IS THE TASK -- never a candidate row. A task with
many exposed candidates is not many independent observations (the same
principle `evaluation/ips.py`/`evaluation/dr.py` already enforce for the
point estimate itself); this module inherits that discipline rather than
re-deriving it, since `contribution_A(t)`/`contribution_B(t)` are already
SINGLE per-task numbers by construction (one target action per task,
`evaluation/ips.py` module docstring section 1).

SNIPS is NOT bootstrapped this way -- see section 4.

===============================================================================
2. TASK ALIGNMENT -- BY task_id, NEVER BY ROW POSITION
===============================================================================

`_align_task_estimates` builds `{task_id: TaskIPSEstimate}` (or
`TaskDREstimate`) maps for BOTH inputs and pairs them by KEY, never by
tuple position -- reordering either input's `task_estimates` changes
nothing about the result. Rejects, loudly (`ValueError`, never a silent
drop):

  - a duplicate `task_id` within EITHER input's own `task_estimates`
    (a malformed `IPSEstimate`/`SNIPSEstimate`/`DREstimate` -- should be
    structurally impossible from the real `compute_ips`/`compute_snips`/
    `compute_dr` pipeline, which already rejects duplicate `task_id`s
    inside one `EvaluationInput`, but checked here too rather than trusted
    blindly);
  - a MISMATCHED task_id population between the two inputs (A has a task B
    lacks, or vice versa) -- the default, and only, behavior this module
    implements is STRICT: both inputs must cover the identical task_id
    set. This module does NOT silently intersect two different task
    populations (milestone brief: "DO NOT silently drop tasks from the
    comparison").

A task present in both inputs can still fail to yield a paired
OBSERVATION -- e.g. IPS's `ips_task_contribution` returns `None` for a
reward-undefined task on EITHER side. Such tasks are EXCLUDED from the
paired sample (there is no way to form `d_t` when one side is undefined)
and counted in `SignificanceEstimate.excluded_task_count` -- never
silently coerced to `0.0`, and never causing the whole comparison to fail
(this is an expected, legitimate outcome of comparing two DIFFERENT target
policies, which can support/reward-define a different task subset each).

CONSEQUENCE, STATED EXPLICITLY: because of this exclusion,
`SignificanceEstimate.estimate` (computed over exactly the paired,
non-excluded population) is NOT guaranteed to equal
`IPSEstimate_A.estimate - IPSEstimate_B.estimate` (each computed over its
OWN, possibly larger, population) when `excluded_task_count > 0`. When
`excluded_task_count == 0` (the common case: comparing two target policies
against the SAME `EvaluationInput`, where reward-undefined tasks -- if
any at all -- typically arise from data anomalies independent of which
target policy is being asked about) the two agree exactly for IPS/DR, and
SNIPS's paired ratio agrees with the independently-computed
`SNIPSEstimate_A.estimate - SNIPSEstimate_B.estimate` for the identical
reason.

===============================================================================
3. PAIRED BOOTSTRAP (IPS, DR): PRIMARY METHOD
===============================================================================

Given the paired differences `d_1, ..., d_N` (N = the aligned, non-excluded
task count): for `n_bootstrap` replicates, resample N task INDICES with
replacement from `{1, ..., N}` (a single local `numpy.random.Generator`
seeded by the caller-supplied `seed` -- never global `numpy.random` state,
never a model/world seed reused for anything else), take the mean of the
resampled `d_t` values, and collect the `n_bootstrap` replicate means.
`SignificanceEstimate.estimate` is the POINT estimate, `mean(d_1..d_N)`,
computed ONCE, directly, from the ORIGINAL (unresampled) data -- it never
depends on the bootstrap RNG or replicate count in any way (verified
directly by a dedicated test: same data + different seeds -> identical
`estimate`, generally different `confidence_interval_*`).
`standard_error` is the sample standard deviation (`ddof=1`) of the
`n_bootstrap` replicate means.

===============================================================================
4. PAIRED BOOTSTRAP (SNIPS): RATIO-OF-SUMS, NOT A MEAN OF PER-TASK RATIOS
===============================================================================

SNIPS is `numerator_sum / weight_sum` -- a RATIO estimator, never an
ordinary mean of per-task contributions (module docstring, and
`evaluation/ips.py`'s own section 11). Bootstrapping the SCALAR per-task
SNIPS "share" as if it were an IPS-style mean would silently change the
estimand and is explicitly NOT done here. Instead: for each task, pull the
paired `(numerator_A, weight_A)`/`(numerator_B, weight_B)` terms via
`evaluation.ips.snips_task_terms` (module docstring section 1's shared-
helper discipline); for each bootstrap replicate, resample the SAME N task
indices (paired -- one resample, applied to A's and B's terms together,
never two independent resamples) and recompute BOTH ratios FROM SCRATCH
over the resampled multiset (`sum(resampled numerators) /
sum(resampled weights)` for A and for B), then take their difference. The
POINT estimate is the identical ratio-difference computed once over the
UNRESAMPLED aligned population -- never a mean of per-task ratios, and
never dependent on the bootstrap RNG. A replicate whose resampled weight
sum is exactly `0.0` for either policy (possible by chance when few tasks
are supported, or always when `n_tasks` is very small) yields an undefined
(`NaN`) ratio for that replicate; such replicates are excluded from the
percentile calculation (via `numpy.nanpercentile`) and counted in
`SignificanceEstimate.nan_replicate_count` -- never coerced to `0.0`,
matching `evaluation/ips.py`'s own "never silently return 0" zero-
denominator discipline. If EVERY replicate is `NaN` (or `weight_sum == 0`
in the original, unresampled data for either policy), the point estimate
and the whole confidence interval are `NaN`.

===============================================================================
5. CONFIDENCE INTERVAL: SIMPLE PAIRED PERCENTILE BOOTSTRAP
===============================================================================

For `confidence_level` (default 0.95): `lower_percentile = (1 -
confidence_level) / 2 * 100`, `upper_percentile = (1 - lower_percentile /
100) * 100` -- e.g. the 2.5th and 97.5th percentiles of the (non-NaN)
bootstrap replicate distribution, via `numpy.percentile`/
`numpy.nanpercentile`. No BCa or other bias-correction is implemented --
the milestone brief is explicit that the simple percentile method is the
canonical choice here, not a compromise.

===============================================================================
6. NO P-VALUES
===============================================================================

This module reports confidence intervals only -- no p-value, decorative or
otherwise, is computed anywhere in this file. A caller can informally read
"does the interval cross zero" from `confidence_interval_low`/
`confidence_interval_high`, but this module makes no formal hypothesis-test
claim and names no significance threshold.

===============================================================================
7. RNG / DETERMINISM
===============================================================================

Every bootstrap draws from exactly one `numpy.random.default_rng(seed)`
instance, constructed fresh inside the comparison function and never
reused or leaked outside it -- `numpy.random`'s GLOBAL state is never
touched (no `numpy.random.seed`, no bare `numpy.random.randint`, etc.). The
same `(paired differences, confidence_level, n_bootstrap, seed)` always
produces the identical `SignificanceEstimate` (bootstrap fields included);
a different `seed` generally changes `confidence_interval_low`/`_high`/
`standard_error` (and `nan_replicate_count`/effective replicate contents
for SNIPS) but NEVER `estimate` (section 3/4).

===============================================================================
8. VALIDATION
===============================================================================

Rejects, loudly (`ValueError`), rather than silently coercing: fewer than
one aligned, non-excluded task (`n_tasks == 0` after alignment/exclusion --
the estimand is not identified from zero paired observations);
`confidence_level` outside the open interval `(0, 1)`; a non-positive or
non-integer `n_bootstrap`; a non-integer `seed`; a duplicate `task_id`
within either input; a mismatched task_id population between the two
inputs (section 2); and any non-finite (`NaN`/`inf`) value that reaches the
paired-difference (or SNIPS numerator/weight) array despite the upstream
estimators' own validation -- a defensive, should-be-unreachable check,
not an expected code path.

===============================================================================
9. WHAT THIS MODULE DOES NOT DO
===============================================================================

No feature reconstruction, no candidate-pool computation, no exposure-
policy recomputation, no propensity recomputation, no hidden-state or
suitability access, no reward-model fitting or retraining, no replay call,
no oracle policy value (deferred -- see `evaluation/policy_evaluation.py`'s
own module docstring section 6 for the full reasoning; nothing here
revisits that decision). No IPS/SNIPS/DR formula is reimplemented -- see
the top of this docstring. This module imports ONLY the standard library,
`numpy`, and `evaluation.ips`/`evaluation.dr` (for their TYPES and the two
reused helper functions) -- no `simulator.*`, no `experiments.*`, no
`features.*`, no `models.*` (enforced by `tests/test_significance.py`'s
AST import-boundary test).

===============================================================================
10. SCIENTIFIC SAFETY
===============================================================================

This module does not claim: that a confidence interval crossing zero means
"no difference" in any formal hypothesis-testing sense (no p-value is
computed to make that claim precise); that SNIPS's or IPS's point estimate
is unbiased (that claim, and its caveats, live in `evaluation/ips.py`); that
DR is unbiased without target-action support (`evaluation/dr.py`); that
candidate-level propensity is slate propensity; or that tasks/candidates
are independent in any sense beyond "this module treats the TASK as the
unit of resampling" (section 1) -- across-task independence itself is
assumed by the bootstrap, as it is by any i.i.d.-resampling method, and is
NOT separately verified by this module.
"""

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from evaluation.dr import DREstimate, TaskDREstimate
from evaluation.ips import IPSEstimate, SNIPSEstimate, ips_task_contribution, snips_task_terms

DEFAULT_CONFIDENCE_LEVEL = 0.95
DEFAULT_N_BOOTSTRAP = 2000
DEFAULT_SEED = 0

METHOD_MEAN_BOOTSTRAP = "paired_percentile_bootstrap"
METHOD_RATIO_BOOTSTRAP = "paired_ratio_percentile_bootstrap"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate_confidence_level(confidence_level: float) -> None:
    if (
        not isinstance(confidence_level, (int, float)) or isinstance(confidence_level, bool)
        or not (0.0 < confidence_level < 1.0)
    ):
        raise ValueError(
            f"evaluation.significance: confidence_level must satisfy 0 < confidence_level < 1, "
            f"got {confidence_level!r}"
        )


def _validate_n_bootstrap(n_bootstrap: int) -> None:
    if not isinstance(n_bootstrap, int) or isinstance(n_bootstrap, bool) or n_bootstrap < 1:
        raise ValueError(f"evaluation.significance: n_bootstrap must be a positive integer, got {n_bootstrap!r}")


def _validate_seed(seed: int) -> None:
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"evaluation.significance: seed must be an integer, got {seed!r}")


def _validate_finite(values, *, label: str) -> None:
    array = np.asarray(values, dtype=float)
    if array.size and not np.all(np.isfinite(array)):
        raise ValueError(f"evaluation.significance: {label} contains non-finite value(s): {array.tolist()}")


# ---------------------------------------------------------------------------
# Task alignment (module docstring section 2)
# ---------------------------------------------------------------------------

def _index_by_task_id(task_estimates: tuple, *, label: str) -> dict:
    by_id = {}
    for t in task_estimates:
        if t.task_id in by_id:
            raise ValueError(f"evaluation.significance: {label} has duplicate task_id {t.task_id!r}")
        by_id[t.task_id] = t
    return by_id


def _align_task_estimates(estimates_a: tuple, estimates_b: tuple) -> list:
    """
    Strict, by-key pairing -- module docstring section 2. Returns a list of
    `(task_id, task_estimate_a, task_estimate_b)` in `task_id`-sorted order
    (deterministic, independent of either input's own row order). Raises
    `ValueError` on a duplicate `task_id` within either input, or on a
    mismatched task_id population between the two.
    """
    by_id_a = _index_by_task_id(estimates_a, label="policy_a.task_estimates")
    by_id_b = _index_by_task_id(estimates_b, label="policy_b.task_estimates")

    ids_a, ids_b = set(by_id_a), set(by_id_b)
    if ids_a != ids_b:
        missing_from_b = sorted(ids_a - ids_b)
        missing_from_a = sorted(ids_b - ids_a)
        raise ValueError(
            "evaluation.significance: policy_a and policy_b do not cover the identical task_id population "
            f"-- present in policy_a but not policy_b: {missing_from_b}; "
            f"present in policy_b but not policy_a: {missing_from_a}"
        )

    return [(task_id, by_id_a[task_id], by_id_b[task_id]) for task_id in sorted(ids_a)]


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SignificanceEstimate:
    """
    Uncertainty quantification for one paired, task-level comparison --
    module docstring sections 1-8. `estimate`/`standard_error`/
    `confidence_interval_low`/`confidence_interval_high` are `float("nan")`
    when the estimand cannot be computed (e.g. SNIPS with a zero weight sum
    -- module docstring section 4) -- NEVER a misleading `0.0`.

    `n_tasks` is the ALIGNED, non-excluded paired-observation count (module
    docstring section 2) -- may be smaller than either input's own raw
    `evaluated_count`/`task_count` when `excluded_task_count > 0`.
    `nan_replicate_count` is always `0` for a mean-based comparison (IPS/DR)
    -- only SNIPS's ratio replicates can individually be undefined.
    """

    metric_name: str
    estimate: float
    standard_error: float
    confidence_level: float
    confidence_interval_low: float
    confidence_interval_high: float
    n_tasks: int
    method: str
    n_bootstrap: int
    seed: int
    excluded_task_count: int
    nan_replicate_count: int


@dataclass(frozen=True)
class PolicyComparisonResult:
    """
    One comparison between two already-computed policy evaluations --
    NEVER a second `PolicyEvaluationResult` (milestone brief: "do not
    duplicate the entire PolicyEvaluationResult"). `policy_a_name`/
    `policy_b_name` name the policies BEING COMPARED (analogous to, but
    independent of, `evaluation.policy_evaluation.PolicyEvaluationResult.
    target_policy_name` -- never a logging `policy_id`). `metric` names
    which estimator this comparison is over (`"ips"`, `"snips"`, or
    `"dr"`) -- `compare_ips`/`compare_snips`/`compare_dr` each set it to
    their own fixed value, never inferred. `estimate` is the point
    difference (`policy_a - policy_b`) over the ALIGNED population (module
    docstring section 2's caveat applies); `significance` carries the full
    uncertainty quantification.
    """

    policy_a_name: str
    policy_b_name: str
    metric: str
    estimate: float
    significance: SignificanceEstimate


# ---------------------------------------------------------------------------
# Mean-based paired bootstrap (IPS, DR) -- module docstring section 3
# ---------------------------------------------------------------------------

def _paired_mean_bootstrap(
    differences: np.ndarray, *, confidence_level: float, n_bootstrap: int, seed: int,
) -> tuple:
    """Returns (estimate, standard_error, ci_low, ci_high) -- the point
    estimate is computed ONCE, directly, never from a bootstrap replicate
    (module docstring section 3)."""
    n = len(differences)
    estimate = float(np.mean(differences))

    rng = np.random.default_rng(seed)
    replicate_indices = rng.integers(0, n, size=(n_bootstrap, n))
    replicate_means = differences[replicate_indices].mean(axis=1)

    lower_pct = (1.0 - confidence_level) / 2.0 * 100.0
    upper_pct = 100.0 - lower_pct
    ci_low = float(np.percentile(replicate_means, lower_pct))
    ci_high = float(np.percentile(replicate_means, upper_pct))
    standard_error = float(np.std(replicate_means, ddof=1)) if n_bootstrap >= 2 else 0.0

    return estimate, standard_error, ci_low, ci_high


def _compare_mean_metric(
    metric_name: str,
    aligned: list,
    extract_contribution,
    *,
    policy_a_name: str,
    policy_b_name: str,
    confidence_level: float,
    n_bootstrap: int,
    seed: int,
) -> PolicyComparisonResult:
    _validate_confidence_level(confidence_level)
    _validate_n_bootstrap(n_bootstrap)
    _validate_seed(seed)

    differences = []
    excluded_task_count = 0
    for _task_id, task_a, task_b in aligned:
        contribution_a = extract_contribution(task_a)
        contribution_b = extract_contribution(task_b)
        if contribution_a is None or contribution_b is None:
            excluded_task_count += 1
            continue
        differences.append(contribution_a - contribution_b)

    if len(differences) == 0:
        raise ValueError(
            f"evaluation.significance.compare_{metric_name}: no paired, non-excluded task observations -- "
            f"{excluded_task_count} of {len(aligned)} aligned task(s) were excluded (undefined contribution "
            "on at least one side); the estimand is not identified from zero paired observations"
        )

    _validate_finite(differences, label="paired differences")
    differences_array = np.asarray(differences, dtype=float)

    estimate, standard_error, ci_low, ci_high = _paired_mean_bootstrap(
        differences_array, confidence_level=confidence_level, n_bootstrap=n_bootstrap, seed=seed,
    )

    significance = SignificanceEstimate(
        metric_name=metric_name,
        estimate=estimate,
        standard_error=standard_error,
        confidence_level=confidence_level,
        confidence_interval_low=ci_low,
        confidence_interval_high=ci_high,
        n_tasks=len(differences),
        method=METHOD_MEAN_BOOTSTRAP,
        n_bootstrap=n_bootstrap,
        seed=seed,
        excluded_task_count=excluded_task_count,
        nan_replicate_count=0,
    )
    return PolicyComparisonResult(
        policy_a_name=policy_a_name, policy_b_name=policy_b_name, metric=metric_name,
        estimate=estimate, significance=significance,
    )


def compare_ips(
    policy_a: IPSEstimate,
    policy_b: IPSEstimate,
    *,
    policy_a_name: str,
    policy_b_name: str,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> PolicyComparisonResult:
    """
    Paired, task-level bootstrap comparison of two `IPSEstimate`s --
    `evaluation.ips.ips_task_contribution` supplies the per-task numerator
    term (module docstring sections 1/3). See module docstring for the
    full estimand, alignment, and RNG contract.
    """
    aligned = _align_task_estimates(policy_a.task_estimates, policy_b.task_estimates)
    return _compare_mean_metric(
        "ips", aligned, ips_task_contribution,
        policy_a_name=policy_a_name, policy_b_name=policy_b_name,
        confidence_level=confidence_level, n_bootstrap=n_bootstrap, seed=seed,
    )


def _dr_task_contribution(task_estimate: TaskDREstimate):
    """`TaskDREstimate.contribution` is ALREADY exactly the per-task value
    needed (`evaluation.dr.compute_task_dr`'s own docstring: 'ALWAYS
    populated whenever target_action is not None') -- `None` iff
    `target_action is None`, by that module's own construction. No new
    helper is added to `evaluation/dr.py`; this is a one-line accessor,
    not a re-derivation of DR's math."""
    return task_estimate.contribution


def compare_dr(
    policy_a: DREstimate,
    policy_b: DREstimate,
    *,
    policy_a_name: str,
    policy_b_name: str,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> PolicyComparisonResult:
    """
    Paired, task-level bootstrap comparison of two `DREstimate`s --
    `TaskDREstimate.contribution` (unsupported/reward-undefined -> `r_hat`
    alone; supported and reward-defined -> `r_hat` plus the propensity-
    weighted residual, `evaluation/dr.py`'s own unchanged formula) supplies
    the per-task value directly. No reward model is touched, trained, or
    re-invoked here -- only the already-computed `contribution` field is
    read.
    """
    aligned = _align_task_estimates(policy_a.task_estimates, policy_b.task_estimates)
    return _compare_mean_metric(
        "dr", aligned, _dr_task_contribution,
        policy_a_name=policy_a_name, policy_b_name=policy_b_name,
        confidence_level=confidence_level, n_bootstrap=n_bootstrap, seed=seed,
    )


# ---------------------------------------------------------------------------
# Ratio-based paired bootstrap (SNIPS only) -- module docstring section 4
# ---------------------------------------------------------------------------

def _safe_ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return math.nan
    return numerator / denominator


def compare_snips(
    policy_a: SNIPSEstimate,
    policy_b: SNIPSEstimate,
    *,
    policy_a_name: str,
    policy_b_name: str,
    confidence_level: float = DEFAULT_CONFIDENCE_LEVEL,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> PolicyComparisonResult:
    """
    Paired, task-level bootstrap comparison of two `SNIPSEstimate`s --
    module docstring section 4. NEVER bootstraps a per-task SNIPS "share"
    as an ordinary mean: each bootstrap replicate resamples task indices
    once and recomputes BOTH policies' `sum(numerator) / sum(weight)`
    ratios over that SAME resampled multiset, via `evaluation.ips.
    snips_task_terms` for the per-task `(numerator, weight)` pairs.
    """
    _validate_confidence_level(confidence_level)
    _validate_n_bootstrap(n_bootstrap)
    _validate_seed(seed)

    aligned = _align_task_estimates(policy_a.task_estimates, policy_b.task_estimates)

    numerators_a, weights_a, numerators_b, weights_b = [], [], [], []
    excluded_task_count = 0
    for _task_id, task_a, task_b in aligned:
        terms_a = snips_task_terms(task_a)
        terms_b = snips_task_terms(task_b)
        if terms_a is None or terms_b is None:
            excluded_task_count += 1
            continue
        numerators_a.append(terms_a[0])
        weights_a.append(terms_a[1])
        numerators_b.append(terms_b[0])
        weights_b.append(terms_b[1])

    n = len(numerators_a)
    if n == 0:
        raise ValueError(
            f"evaluation.significance.compare_snips: no paired, non-excluded task observations -- "
            f"{excluded_task_count} of {len(aligned)} aligned task(s) had no identifiable target action "
            "on at least one side; the estimand is not identified from zero paired observations"
        )

    _validate_finite(numerators_a, label="policy_a SNIPS numerator terms")
    _validate_finite(weights_a, label="policy_a SNIPS weight terms")
    _validate_finite(numerators_b, label="policy_b SNIPS numerator terms")
    _validate_finite(weights_b, label="policy_b SNIPS weight terms")

    numerators_a = np.asarray(numerators_a, dtype=float)
    weights_a = np.asarray(weights_a, dtype=float)
    numerators_b = np.asarray(numerators_b, dtype=float)
    weights_b = np.asarray(weights_b, dtype=float)

    ratio_a = _safe_ratio(float(numerators_a.sum()), float(weights_a.sum()))
    ratio_b = _safe_ratio(float(numerators_b.sum()), float(weights_b.sum()))
    estimate = ratio_a - ratio_b

    rng = np.random.default_rng(seed)
    replicate_indices = rng.integers(0, n, size=(n_bootstrap, n))

    resampled_num_a = numerators_a[replicate_indices].sum(axis=1)
    resampled_w_a = weights_a[replicate_indices].sum(axis=1)
    resampled_num_b = numerators_b[replicate_indices].sum(axis=1)
    resampled_w_b = weights_b[replicate_indices].sum(axis=1)

    with np.errstate(invalid="ignore", divide="ignore"):
        replicate_ratio_a = np.where(resampled_w_a != 0.0, resampled_num_a / resampled_w_a, np.nan)
        replicate_ratio_b = np.where(resampled_w_b != 0.0, resampled_num_b / resampled_w_b, np.nan)
    replicate_diffs = replicate_ratio_a - replicate_ratio_b

    valid = replicate_diffs[np.isfinite(replicate_diffs)]
    nan_replicate_count = int(n_bootstrap - len(valid))

    if len(valid) == 0:
        standard_error, ci_low, ci_high = math.nan, math.nan, math.nan
    else:
        lower_pct = (1.0 - confidence_level) / 2.0 * 100.0
        upper_pct = 100.0 - lower_pct
        ci_low = float(np.percentile(valid, lower_pct))
        ci_high = float(np.percentile(valid, upper_pct))
        standard_error = float(np.std(valid, ddof=1)) if len(valid) >= 2 else 0.0

    significance = SignificanceEstimate(
        metric_name="snips",
        estimate=estimate,
        standard_error=standard_error,
        confidence_level=confidence_level,
        confidence_interval_low=ci_low,
        confidence_interval_high=ci_high,
        n_tasks=n,
        method=METHOD_RATIO_BOOTSTRAP,
        n_bootstrap=n_bootstrap,
        seed=seed,
        excluded_task_count=excluded_task_count,
        nan_replicate_count=nan_replicate_count,
    )
    return PolicyComparisonResult(
        policy_a_name=policy_a_name, policy_b_name=policy_b_name, metric="snips",
        estimate=estimate, significance=significance,
    )
