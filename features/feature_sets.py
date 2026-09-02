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

THREE DISTINCT, DELIBERATELY UNCOLLAPSED RESPONSIBILITIES (do not merge
them): `FEATURE_SETS` says WHICH canonical feature NAMES (strings, never
function objects) a stage uses; `features.boundary.CANONICAL_FEATURE_NAMES`
is the full 14-name vocabulary those names are validated against;
`IMPLEMENTED_FEATURE_SET` (below) resolves an implemented name to its real
callable, and is the single source of truth for "is this feature
computable right now" -- distinct from both `CANONICAL_FEATURE_NAMES`
(legitimate name, not necessarily implemented) and `FEATURE_SETS` (a
stage's declared, already-implemented subset).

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

import pandas as pd

from features.boundary import CANONICAL_FEATURE_NAMES
from features.point_in_time import (
    category_match,
    distance_ratio,
    lexical_overlap,
    price_fit,
    smoothed_reputation,
    verification_flag,
    years_experience,
)

# name -> real callable. The single source of truth for "is this feature
# name actually computable right now." A name may be in
# CANONICAL_FEATURE_NAMES (the full 14-name vocabulary) without being a key
# here -- see the module docstring's list of still-unimplemented canonical
# names, none of which are added here this milestone.
IMPLEMENTED_FEATURE_SET = {
    "distance_ratio": distance_ratio,
    "category_match": category_match,
    "lexical_overlap": lexical_overlap,
    "years_experience": years_experience,
    "price_fit": price_fit,
    "verification_flag": verification_flag,
    "smoothed_reputation": smoothed_reputation,
}

# Per-model-stage declaration (Section 14): stage name -> tuple of FEATURE
# NAMES (strings, never function objects) that stage uses. See module
# docstring for exactly which canonical stages are declared this milestone.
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
