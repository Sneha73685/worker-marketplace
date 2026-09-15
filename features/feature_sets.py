"""
features/feature_sets.py

Declares, PER MODEL STAGE, which canonical feature NAMES that stage uses
(canonical-architecture.md Section 14: "features/feature_sets.py declares,
per model stage, which named functions to call ... so B1's and M3's shared
features (e.g. `smoothed_reputation`) can never silently drift into two
different implementations"). Section 14's own prose names B1 and M3
explicitly as the stages sharing `smoothed_reputation`; Section 15's table
checkmarks it under B1, M3, and M4 (row 7) -- B0/B1/M2-A/M2-B/M3/M4 are the
canonical stage vocabulary (Section 17's model ladder), not an invented
naming scheme.

MILESTONE A SCOPE: `FEATURE_SETS` now declares the two canonical stages
whose full feature sets this milestone completes -- "B0" (row 1 only,
`distance_ratio`) and "B1" (rows 1-7, all seven features, per Section 15's
literal "B1 = 7 (rows 1-7)" count and the "constant-within-group principle"
paragraph's independent proof that `urgency`/`budget_missing` are unusable
by B1). "M2-A"/"M2-B"/"M3"/"M4" are deliberately NOT declared -- each is
several milestones further out (Section 30's M5/M6/M10 rows), and several
of them need features this milestone does not implement (`urgency`,
`semantic_similarity`, `category_specific_completion_count`,
`category_specific_smoothed_rating`, `completion_rate`,
`contact_booking_conversion`, `budget_missing` all remain canonical-but-
unimplemented, exactly as before this milestone).

FOUR DISTINCT, DELIBERATELY UNCOLLAPSED RESPONSIBILITIES (do not merge
them): `FEATURE_SETS` says WHICH canonical feature NAMES (strings, never
function objects) a stage uses; `features.boundary.CANONICAL_FEATURE_NAMES`
is the full 14-name vocabulary those names are validated against;
`IMPLEMENTED_FEATURE_SET` (below) resolves an implemented name to its real
callable, and is the single source of truth for "is this feature
computable right now" -- distinct from both `CANONICAL_FEATURE_NAMES`
(legitimate name, not necessarily implemented) and `FEATURE_SETS` (a
stage's declared, already-implemented subset); `build_candidate_feature_frame`
(below) is the per-task ASSEMBLY seam -- it supplies each implemented
primitive the already-loaded observable context it needs (via
`FeatureBuildContext`) and concatenates the resulting same-order Series into
one explicit `(task_id, worker_id, <features>)` frame. It never decides
which features exist (`FEATURE_SETS` already did) and never computes a
value itself (each primitive in `features/point_in_time.py` still does
that, unchanged) -- it only wires the two together for one task, once.

CANDIDATE MEMBERSHIP IS NOT DECIDED HERE (Evaluation/Experiment Harness
Audit, "Candidate Feature Construction"): `build_candidate_feature_frame`
receives `worker_ids` as already-resolved plain data on `FeatureBuildContext`
-- it never calls `simulator.candidate_filter.compute_candidate_pool` and
never imports anything under `simulator/` (mechanically enforced by
tests/test_no_leakage_imports.py's `FORBIDDEN_FOR_FEATURES`, which includes
`simulator.candidate_filter`). Computing W(q) for a task is the eventual
experiment-orchestration layer's job; this module only ever consumes its
result.

`validate_feature_sets` enforces, for every declared name: (1) it is a
string, (2) it exists in `features.boundary.CANONICAL_FEATURE_NAMES`, and
(3) it is a key in `IMPLEMENTED_FEATURE_SET` -- a stage declaration must
never claim an unimplemented feature is currently usable. It raises
ValueError loudly and specifically on the first violation; it never
silently discards an invalid name. Run once at import time against the
real `FEATURE_SETS`, and independently unit-testable against synthetic
declarations (tests/test_feature_boundary.py).

SPLIT-FITTED STATISTIC OWNERSHIP (B0/B1 Design Resolution Pass, Decision
3): `price_fit`'s category-median-price fallback is a SPLIT-FITTED
statistic (Section 19's other named category, distinct from
`features/point_in_time.py`'s `as_of`-filtered point-in-time statistics --
Section 19 names this exact fallback, alongside TF-IDF vocabulary, as one
of exactly two split-fitted statistics in the whole architecture, but
Section 19 is silent on WHERE the fitting logic should live -- a genuine
gap, not a canonical mandate). `fit_price_fallback_state` (below) fits it
here, in `feature_sets.py`, rather than inside `point_in_time.py` (would
blur that module's single as_of-filtering responsibility) or inside any
model (would violate Section 14 directly -- price_fit is shared across
B1/M2-B/M3/M4, so a model-local fit would be four independent
implementations of "the same" feature, and would invert the Section 4
`features -> models` dependency direction by requiring a model to read
`split.parquet`/raw budgets itself). `fit_price_fallback_state` is fit
ONCE, from training-split rows only, and the frozen result is threaded
into `point_in_time.price_fit` as a plain, explicit, already-computed
argument -- `price_fit` itself never inspects the split.
"""

from dataclasses import dataclass
from typing import Sequence

import pandas as pd

from features.boundary import CANONICAL_FEATURE_NAMES, validate_feature_frame
from features.point_in_time import (
    DEFAULT_COMMITMENT_DURATION_DAYS,
    budget_missing,
    category_match,
    category_specific_completion_count,
    completion_rate,
    contact_booking_conversion,
    distance_ratio,
    lexical_overlap,
    price_fit,
    smoothed_reputation,
    urgency,
    verification_flag,
    worker_active_commitment_count,
    years_experience,
)

# name -> real callable. The single source of truth for "is this feature
# name actually computable right now." A name may be in
# CANONICAL_FEATURE_NAMES (the full 14-name vocabulary) without being a key
# here -- see the module docstring's list of still-unimplemented canonical
# names (M10-lite implements four more of them: urgency, budget_missing,
# completion_rate, contact_booking_conversion -- semantic_similarity,
# category_specific_completion_count, category_specific_smoothed_rating
# remain unimplemented, exactly as before this milestone).
IMPLEMENTED_FEATURE_SET = {
    "distance_ratio": distance_ratio,
    "category_match": category_match,
    "lexical_overlap": lexical_overlap,
    "years_experience": years_experience,
    "price_fit": price_fit,
    "verification_flag": verification_flag,
    "smoothed_reputation": smoothed_reputation,
    "urgency": urgency,
    "budget_missing": budget_missing,
    "completion_rate": completion_rate,
    "contact_booking_conversion": contact_booking_conversion,
    "category_specific_completion_count": category_specific_completion_count,
    "worker_active_commitment_count": worker_active_commitment_count,
}

# Per-model-stage declaration (Section 14): stage name -> tuple of FEATURE
# NAMES (strings, never function objects) that stage uses.
#
# B0/B1 are UNCHANGED from Milestone A -- not touched by M10-lite.
#
# M10_LITE/M10_HISTORY are product-development-track stages (NOT Section
# 15/17 research-ladder names -- see canonical-architecture.md's own
# M2-A/M2-B/M3/M4 vocabulary, which these are deliberately NOT members of):
#
#   M10_LITE   -- B1's exact 7 features, in B1's exact order, PLUS all four
#                 M10-lite additions (urgency, budget_missing,
#                 completion_rate, contact_booking_conversion).
#   M10_HISTORY -- B1's exact 7, PLUS ONLY the two history-side additions
#                 (completion_rate, contact_booking_conversion) -- the
#                 feature-group ablation's strongest variant, promoted here
#                 from an experiment-local column slice (the ablation
#                 milestone's own deliberate choice, to avoid permanently
#                 registering four short-lived experimental variants) to a
#                 real, reusable FEATURE_SETS entry now that a genuine
#                 product model (models/m10_history_lgbm_ranker.py) needs
#                 to consume it through the standard run_single dispatch.
#
# M9 (`naive_booking`) is NOT changed to consume either -- it keeps reusing
# "B1" verbatim (`experiments/run_single.py`'s own `_SUPPORTED_MODEL_TYPES`
# mapping, unmodified).
FEATURE_SETS = {
    "B0": ("distance_ratio",),
    "B1": (
        "distance_ratio",
        "category_match",
        "lexical_overlap",
        "years_experience",
        "price_fit",
        "verification_flag",
        "smoothed_reputation",
    ),
    "M10_LITE": (
        "distance_ratio",
        "category_match",
        "lexical_overlap",
        "years_experience",
        "price_fit",
        "verification_flag",
        "smoothed_reputation",
        "urgency",
        "budget_missing",
        "completion_rate",
        "contact_booking_conversion",
    ),
    "M10_HISTORY": (
        "distance_ratio",
        "category_match",
        "lexical_overlap",
        "years_experience",
        "price_fit",
        "verification_flag",
        "smoothed_reputation",
        "completion_rate",
        "contact_booking_conversion",
    ),
    # M11 Category History milestone: EXACTLY M10_HISTORY's 9 features, in
    # M10_HISTORY's own unchanged order, plus the ONE new feature this
    # milestone adds -- never a reordering or removal of any M10_HISTORY
    # member (M10_HISTORY itself is untouched, above, and remains frozen).
    "M11_CATEGORY_HISTORY": (
        "distance_ratio",
        "category_match",
        "lexical_overlap",
        "years_experience",
        "price_fit",
        "verification_flag",
        "smoothed_reputation",
        "completion_rate",
        "contact_booking_conversion",
        "category_specific_completion_count",
    ),
    # M14 Worker Capacity & Availability milestone: EXACTLY M10_HISTORY's
    # 9 features, in M10_HISTORY's own unchanged order, plus the ONE new
    # feature this milestone adds -- never a reordering/removal of any
    # M10_HISTORY member (M10_HISTORY itself is untouched, above, and
    # remains frozen), and never mixed with M11's own separate addition
    # (a distinct, sibling stage -- M14 does not build on M11_CATEGORY_
    # HISTORY). This milestone implements the mechanism/feature only --
    # NOTHING evaluates this stage yet; it exists purely so a FUTURE
    # evaluation milestone has a real, registered feature set to consume
    # via the standard build_candidate_feature_frame path, exactly
    # mirroring M11's own "implement + register first, evaluate later"
    # precedent.
    "M14_CAPACITY": (
        "distance_ratio",
        "category_match",
        "lexical_overlap",
        "years_experience",
        "price_fit",
        "verification_flag",
        "smoothed_reputation",
        "completion_rate",
        "contact_booking_conversion",
        "worker_active_commitment_count",
    ),
}


def validate_feature_sets(feature_sets: dict) -> None:
    """
    Validate a per-stage feature-name declaration (the shape of
    FEATURE_SETS) against the canonical vocabulary and this module's own
    implemented-feature registry. See module docstring for the exact
    3-part contract each declared name must satisfy. Raises ValueError,
    specifically, on the first violation found.
    """
    for stage_name, feature_names in feature_sets.items():
        if not isinstance(stage_name, str):
            raise ValueError(f"feature_sets: stage name must be a string, got {stage_name!r}")
        for feature_name in feature_names:
            if not isinstance(feature_name, str):
                raise ValueError(
                    f"feature_sets: FEATURE_SETS[{stage_name!r}] must contain feature NAMES (strings), "
                    f"not {feature_name!r}"
                )
            if feature_name not in CANONICAL_FEATURE_NAMES:
                raise ValueError(
                    f"feature_sets: FEATURE_SETS[{stage_name!r}] declares {feature_name!r}, "
                    "which is not in features.boundary.CANONICAL_FEATURE_NAMES"
                )
            if feature_name not in IMPLEMENTED_FEATURE_SET:
                raise ValueError(
                    f"feature_sets: FEATURE_SETS[{stage_name!r}] declares {feature_name!r} as usable, "
                    "but it is not yet implemented -- a stage declaration must never claim an "
                    "unimplemented feature is currently usable"
                )


validate_feature_sets(FEATURE_SETS)


def get_feature_function(name: str):
    """
    Look up the callable implementing a declared, implemented feature.
    Raises KeyError for any name not in IMPLEMENTED_FEATURE_SET -- this
    covers both an unrecognized name AND a name that is a legitimate
    canonical feature (Section 15) not yet implemented this milestone
    (e.g. "urgency", "semantic_similarity"). Whitelist membership in
    features.boundary.CANONICAL_FEATURE_NAMES never implies this function
    will succeed.
    """
    if name not in IMPLEMENTED_FEATURE_SET:
        raise KeyError(
            f"feature_sets.get_feature_function: {name!r} is not an implemented feature this milestone "
            "(it may be a recognized canonical feature name awaiting a later milestone, or an unknown name)"
        )
    return IMPLEMENTED_FEATURE_SET[name]


def fit_price_fallback_state(tasks: pd.DataFrame, split_assignment: pd.DataFrame) -> dict:
    """
    Fit `price_fit`'s split-fitted category-median-price fallback statistic
    (canonical-architecture.md Section 19; see module docstring's "SPLIT-
    FITTED STATISTIC OWNERSHIP"). Owns the `tasks` <-> `split_assignment`
    join internally (mirroring `point_in_time.smoothed_reputation`'s own
    "the function owns the join, never trusts a caller to pre-join
    correctly" discipline) -- callers pass the two raw, already-loaded
    tables, never a pre-joined frame.

    Eligible rows (ALL three conditions, per the B0/B1 Design Resolution
    Pass's Decision 2): `split_name == "train"`, `budget` non-null,
    `declared_category` non-null. Test/validation rows are NEVER included,
    regardless of how many are present or what their budgets are.

    Fits, from exactly the eligible rows: a per-`declared_category` median
    of `tasks.budget`, and a single global median of `tasks.budget` across
    all eligible rows (used when the scored task's own declared_category is
    itself missing, or has zero training observations of its own).

    Raises ValueError, loudly, if there are zero eligible training rows at
    all -- never silently substitutes an invented constant (e.g. the rating
    scale's midpoint the way `GLOBAL_PRIOR_FALLBACK` does for a completely
    unrelated feature) -- there is no principled model-agnostic default for
    a currency-denominated budget the way there is for a bounded 1-5 rating
    scale, so a genuinely empty training set is a caller error to surface,
    not a value to guess.

    Parameters
    ----------
    tasks : DataFrame with at least task_id, declared_category, budget.
    split_assignment : DataFrame with at least task_id, split_name (the
        canonical split.parquet schema, Section 5/20).

    Returns
    -------
    dict: {"category_medians": {category: median_budget, ...},
    "global_median": float} -- passed, frozen and unchanged, into every
    later `point_in_time.price_fit` call. The exact internal representation
    is an implementation detail; only this shape's semantics are load-
    bearing.
    """
    joined = tasks.merge(split_assignment[["task_id", "split_name"]], on="task_id", how="left")
    eligible_mask = (
        (joined["split_name"] == "train")
        & joined["budget"].notna()
        & joined["declared_category"].notna()
    )
    eligible = joined.loc[eligible_mask]

    if len(eligible) == 0:
        raise ValueError(
            "fit_price_fallback_state: no eligible training rows found "
            "(split_name=='train', budget non-null, declared_category non-null) -- "
            "refusing to silently invent a fallback constant"
        )

    global_median = float(eligible["budget"].median())
    category_medians = {
        category: float(median_budget)
        for category, median_budget in eligible.groupby("declared_category")["budget"].median().items()
    }

    return {"category_medians": category_medians, "global_median": global_median}


# ---------------------------------------------------------------------------
# Candidate feature frame construction (Evaluation/Experiment Harness Audit,
# "Candidate Feature Construction" -- the seam identified as missing).
#
# `FeatureBuildContext` carries exactly the already-loaded observable inputs
# and fitted feature state the seven point_in_time.py primitives collectively
# need -- nothing hidden, nothing read from disk, nothing computed by the
# context object itself. It intentionally does NOT carry a stage/feature-set
# name: which features to build is `build_candidate_feature_frame`'s own
# argument, not something baked into the context.
#
# Each primitive keeps its own, different signature unchanged (see
# features/point_in_time.py -- not modified by this milestone). Rather than
# forcing every primitive to accept one giant shared signature, or reaching
# into the context via reflection/kwargs-matching, each one gets a small,
# explicit adapter below (`_invoke_*`) that picks exactly the fields it
# needs off the context and calls the real primitive positionally, exactly
# as features/feature_sets.py's own existing tests already call it. Adding a
# feature here means adding one adapter function and one registry entry --
# never touching an existing primitive's signature.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FeatureBuildContext:
    """
    Already-loaded observable inputs and fitted feature state needed to
    build ONE task's candidate feature frame. Every field is either a plain
    already-loaded DataFrame/dict/scalar or previously-fitted, frozen state
    (`fitted_price_state`, produced once by `fit_price_fallback_state`) --
    nothing here is read from disk, nothing here is hidden state or
    suitability, and nothing here is computed by this object itself.

    Fields
    ------
    task : pd.Series
        The single task row being scored. Must contain at least task_id,
        declared_category, free_text, budget, zone_id, posted_at.
    worker_ids : Sequence[str]
        The candidate pool's worker_id values, in the exact order the
        resulting feature frame must preserve -- already resolved upstream
        (e.g. `simulator.candidate_filter.compute_candidate_pool(...)
        ["worker_id"].tolist()`, by the eventual experiment-orchestration
        layer). This module never computes W(q) itself.
    workers : pd.DataFrame
        The observable worker table (at least the candidates in
        `worker_ids`, though a superset is fine -- every primitive that
        reads it indexes by worker_id).
    tasks : pd.DataFrame
        The full observable tasks table -- needed only by
        `smoothed_reputation`, to look up each historical interaction's
        OWNING task's posted_at (never just the one scored `task`).
    interactions : pd.DataFrame
        The observable interactions table -- needed only by
        `smoothed_reputation`.
    taxonomy : dict
        Already-loaded taxonomy.yaml-shaped dict -- needed by
        `category_match`.
    zones : dict
        Already-loaded zones.yaml-shaped dict ({"zones": [...]}) -- needed
        by `distance_ratio`, which derives centroids from it internally
        (`point_in_time._zone_centroids`). Deliberately not pre-reduced to
        centroids here: `distance_ratio`'s real signature takes this exact
        shape, and this milestone does not alter that signature.
    detour_factor : float
        World-config parameter -- needed by `distance_ratio`.
    fitted_price_state : dict
        The frozen {"category_medians": {...}, "global_median": float}
        state already produced by `fit_price_fallback_state` -- needed by
        `price_fit`. This context never fits it and never inspects
        split_assignment; fitting remains that function's job alone.
    commitment_duration_days : float
        M14 Worker Capacity & Availability milestone -- needed only by
        `worker_active_commitment_count`, the world's own configured
        commitment occupancy window (`world_config["worker_capacity"]
        ["commitment_duration_days"]`, or `simulator.world_builder.
        DEFAULT_COMMITMENT_DURATION_DAYS` when a world's capacity block
        omits it). Defaults to `features.point_in_time.DEFAULT_
        COMMITMENT_DURATION_DAYS` here too, so every EXISTING caller that
        constructs a `FeatureBuildContext` without this field (every call
        site that predates M14) is completely unaffected.
    """

    task: pd.Series
    worker_ids: Sequence[str]
    workers: pd.DataFrame
    tasks: pd.DataFrame
    interactions: pd.DataFrame
    taxonomy: dict
    zones: dict
    detour_factor: float
    fitted_price_state: dict
    commitment_duration_days: float = DEFAULT_COMMITMENT_DURATION_DAYS


def _invoke_distance_ratio(ctx: FeatureBuildContext) -> pd.Series:
    return distance_ratio(ctx.workers, ctx.task, ctx.worker_ids, ctx.zones, ctx.detour_factor)


def _invoke_category_match(ctx: FeatureBuildContext) -> pd.Series:
    return category_match(ctx.workers, ctx.task, ctx.worker_ids, ctx.taxonomy)


def _invoke_lexical_overlap(ctx: FeatureBuildContext) -> pd.Series:
    return lexical_overlap(ctx.workers, ctx.task, ctx.worker_ids)


def _invoke_years_experience(ctx: FeatureBuildContext) -> pd.Series:
    return years_experience(ctx.workers, ctx.worker_ids)


def _invoke_price_fit(ctx: FeatureBuildContext) -> pd.Series:
    return price_fit(ctx.workers, ctx.task, ctx.worker_ids, ctx.fitted_price_state)


def _invoke_verification_flag(ctx: FeatureBuildContext) -> pd.Series:
    return verification_flag(ctx.workers, ctx.worker_ids)


def _invoke_smoothed_reputation(ctx: FeatureBuildContext) -> pd.Series:
    return smoothed_reputation(ctx.interactions, ctx.tasks, ctx.worker_ids, as_of=ctx.task["posted_at"])


def _invoke_urgency(ctx: FeatureBuildContext) -> pd.Series:
    return urgency(ctx.task, ctx.worker_ids)


def _invoke_budget_missing(ctx: FeatureBuildContext) -> pd.Series:
    return budget_missing(ctx.task, ctx.worker_ids)


def _invoke_completion_rate(ctx: FeatureBuildContext) -> pd.Series:
    return completion_rate(ctx.interactions, ctx.tasks, ctx.worker_ids, as_of=ctx.task["posted_at"])


def _invoke_contact_booking_conversion(ctx: FeatureBuildContext) -> pd.Series:
    return contact_booking_conversion(ctx.interactions, ctx.tasks, ctx.worker_ids, as_of=ctx.task["posted_at"])


def _invoke_category_specific_completion_count(ctx: FeatureBuildContext) -> pd.Series:
    return category_specific_completion_count(
        ctx.interactions, ctx.tasks, ctx.worker_ids, ctx.task["declared_category"], as_of=ctx.task["posted_at"],
    )


def _invoke_worker_active_commitment_count(ctx: FeatureBuildContext) -> pd.Series:
    return worker_active_commitment_count(
        ctx.interactions, ctx.worker_ids, as_of=ctx.task["posted_at"],
        commitment_duration_days=ctx.commitment_duration_days,
    )


# name -> (FeatureBuildContext) -> pd.Series. Kept separate from
# IMPLEMENTED_FEATURE_SET (name -> raw primitive) rather than replacing it:
# IMPLEMENTED_FEATURE_SET remains the source of truth for "is this feature
# implemented at all" (get_feature_function, validate_feature_sets both
# already depend on that exact shape); this dict is only the dispatch layer
# that knows how to call each implemented primitive from a context. The
# assertion immediately below keeps the two from silently drifting apart.
_FEATURE_INVOKERS = {
    "distance_ratio": _invoke_distance_ratio,
    "category_match": _invoke_category_match,
    "lexical_overlap": _invoke_lexical_overlap,
    "years_experience": _invoke_years_experience,
    "price_fit": _invoke_price_fit,
    "verification_flag": _invoke_verification_flag,
    "smoothed_reputation": _invoke_smoothed_reputation,
    "urgency": _invoke_urgency,
    "budget_missing": _invoke_budget_missing,
    "completion_rate": _invoke_completion_rate,
    "contact_booking_conversion": _invoke_contact_booking_conversion,
    "category_specific_completion_count": _invoke_category_specific_completion_count,
    "worker_active_commitment_count": _invoke_worker_active_commitment_count,
}

assert set(IMPLEMENTED_FEATURE_SET) == set(_FEATURE_INVOKERS), (
    "features/feature_sets.py: IMPLEMENTED_FEATURE_SET and _FEATURE_INVOKERS "
    "have drifted out of sync -- every implemented feature needs exactly one "
    "context-dispatch adapter, and vice versa"
)


def _validate_aligned_series(series: pd.Series, worker_ids: list, *, feature_name: str) -> None:
    """
    Enforce the load-bearing ordering invariant a feature primitive's
    returned Series must satisfy relative to the candidate `worker_ids` it
    was called with: same length, same worker_id set, no internal
    duplicates, AND the same order -- checked explicitly and loudly here
    rather than trusted to pandas concat/join, which would silently
    realign by index value instead of failing on a primitive that returned
    the right workers in the wrong order.
    """
    if len(series) != len(worker_ids):
        raise ValueError(
            f"build_candidate_feature_frame: feature {feature_name!r} returned {len(series)} "
            f"value(s), expected {len(worker_ids)} (one per candidate worker_id)"
        )

    actual_ids = list(series.index)

    if len(actual_ids) != len(set(actual_ids)):
        duplicates = sorted({w for w in actual_ids if actual_ids.count(w) > 1})
        raise ValueError(
            f"build_candidate_feature_frame: feature {feature_name!r} returned duplicate "
            f"worker_id(s) in its index: {duplicates}"
        )

    if set(actual_ids) != set(worker_ids):
        missing = [w for w in worker_ids if w not in actual_ids]
        unexpected = [w for w in actual_ids if w not in worker_ids]
        raise ValueError(
            f"build_candidate_feature_frame: feature {feature_name!r} returned a worker_id "
            f"index that does not match the candidate pool -- missing: {missing}, "
            f"unexpected: {unexpected}"
        )

    if actual_ids != worker_ids:
        raise ValueError(
            f"build_candidate_feature_frame: feature {feature_name!r} returned the correct "
            f"worker_id set but in the wrong order -- expected {worker_ids}, got {actual_ids}"
        )


def build_candidate_feature_frame(feature_set: str, context: FeatureBuildContext) -> pd.DataFrame:
    """
    Build the candidate feature frame for ONE task, for ONE declared model
    stage (`feature_set`, a key of FEATURE_SETS -- e.g. "B0", "B1").

    Steps (Evaluation/Experiment Harness Audit, "Candidate Feature
    Construction"): validate `feature_set` is declared and every feature it
    names is implemented; fix `worker_ids` once from `context`; call each
    named feature's primitive via `_FEATURE_INVOKERS`, in FEATURE_SETS
    order; validate each returned Series is exactly aligned to `worker_ids`
    (see `_validate_aligned_series` -- length, set, no duplicates, AND
    order, never left to implicit pandas realignment); assemble one
    DataFrame with explicit `task_id`/`worker_id` columns (never relying on
    the pandas index as row identity) plus the feature columns, in
    `task_id, worker_id, <FEATURE_SETS[feature_set] order>` column order;
    validate the result against `features.boundary.validate_feature_frame`
    (unmodified -- its default `metadata_columns` already permits exactly
    `worker_id`/`task_id`) before returning it.

    Never calls `simulator.candidate_filter.compute_candidate_pool` or
    anything else under `simulator/` -- `context.worker_ids` is already-
    resolved candidate membership, supplied by the caller.

    Parameters
    ----------
    feature_set : str
        A key of FEATURE_SETS (currently "B0" or "B1"). Any other value
        raises ValueError -- M2/M3/M4 are deliberately undeclared until
        their feature contracts exist (see module docstring).
    context : FeatureBuildContext
        Already-loaded observable inputs and fitted feature state for this
        one task. See FeatureBuildContext's own docstring for field shapes.

    Returns
    -------
    pd.DataFrame with columns exactly `["task_id", "worker_id",
    *FEATURE_SETS[feature_set]]`, one row per `context.worker_ids` entry,
    in that exact order: `output.iloc[i]["worker_id"] == list(context.worker_ids)[i]`.
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(
            f"build_candidate_feature_frame: unknown feature set {feature_set!r}; "
            f"must be one of {sorted(FEATURE_SETS)}"
        )
    feature_names = FEATURE_SETS[feature_set]

    unimplemented = [name for name in feature_names if name not in IMPLEMENTED_FEATURE_SET]
    if unimplemented:
        # Should be unreachable for any feature_set already validated by
        # validate_feature_sets(FEATURE_SETS) at import time -- checked
        # explicitly anyway, loudly, rather than trusting that invariant
        # silently forever.
        raise ValueError(
            f"build_candidate_feature_frame: feature set {feature_set!r} declares "
            f"unimplemented feature(s) {unimplemented}"
        )

    worker_ids = list(context.worker_ids)
    if len(worker_ids) != len(set(worker_ids)):
        duplicates = sorted({w for w in worker_ids if worker_ids.count(w) > 1})
        raise ValueError(
            f"build_candidate_feature_frame: context.worker_ids contains duplicate "
            f"value(s): {duplicates}"
        )

    task_id = context.task["task_id"]

    feature_columns = {}
    for name in feature_names:
        series = _FEATURE_INVOKERS[name](context)
        _validate_aligned_series(series, worker_ids, feature_name=name)
        feature_columns[name] = series.to_numpy()

    frame = pd.DataFrame({"task_id": task_id, "worker_id": worker_ids, **feature_columns})
    frame = frame[["task_id", "worker_id", *feature_names]]

    validate_feature_frame(frame)
    return frame
