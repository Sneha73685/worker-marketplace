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

MILESTONE SCOPE: `FEATURE_SETS` declares exactly one stage, "B1" -- the
nearest canonical stage in the milestone sequence (Section 30: M4 = "Full
B1 (7-feature) pipeline and ranker," the very next milestone after M3's
B0-only feature pipeline) that legitimately uses the one feature this
milestone actually implements. "M3"/"M4" are ALSO checkmarked for
`smoothed_reputation` in Section 15's table, but are deliberately NOT
declared here: those stages are many milestones further out (Section 30's
M6/M10 rows), and declaring their usage now would presume feature-set
context for models not remotely in scope yet. Extending `FEATURE_SETS`
with an "M3"/"M4" entry later needs no redesign of this structure.  "B0"
is NOT declared -- Section 15: B0's only feature is `distance_ratio`, not
`smoothed_reputation`, and `distance_ratio` is not implemented this
milestone. "M2-A"/"M2-B" are not declared either -- neither uses
`smoothed_reputation` at all per Section 15's table.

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
"""

from features.boundary import CANONICAL_FEATURE_NAMES
from features.point_in_time import smoothed_reputation

# name -> real callable. The single source of truth for "is this feature
# name actually computable right now." A name may be in
# CANONICAL_FEATURE_NAMES (the full 14-name vocabulary) without being a key
# here.
IMPLEMENTED_FEATURE_SET = {
    "smoothed_reputation": smoothed_reputation,
}

# Per-model-stage declaration (Section 14): stage name -> tuple of FEATURE
# NAMES (strings, never function objects) that stage uses. See module
# docstring for exactly which canonical stage is declared this milestone,
# and why the others (B0, M2-A, M2-B, M3, M4) are not.
FEATURE_SETS = {
    "B1": ("smoothed_reputation",),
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
    (e.g. "distance_ratio"). Whitelist membership in
    features.boundary.CANONICAL_FEATURE_NAMES never implies this function
    will succeed.
    """
    if name not in IMPLEMENTED_FEATURE_SET:
        raise KeyError(
            f"feature_sets.get_feature_function: {name!r} is not an implemented feature this milestone "
            "(it may be a recognized canonical feature name awaiting a later milestone, or an unknown name)"
        )
    return IMPLEMENTED_FEATURE_SET[name]
