"""
features/boundary.py

The feature whitelist every declared feature name is validated against
(canonical-architecture.md Section 14) -- the mechanism that keeps a
forbidden field (an ID, S, hidden state, rank_position, a raw exposure
count, policy_id, a raw outcome column) from silently entering a model's
feature frame.

Two DISTINCT sets are deliberately kept separate here:

  - `CANONICAL_FEATURE_NAMES`: originally the 14-name feature VOCABULARY
    frozen by Section 15's table (distance_ratio ... budget_missing).
    Membership here means "this is a legitimate feature name the
    architecture defines (or a later, explicitly-scoped product milestone
    has legitimately extended it to define)," NOT "this is implemented
    yet." M14 (Worker Capacity & Availability) adds the one genuinely NEW
    15th name, `worker_active_commitment_count` -- unlike every prior
    product-track addition (M10-lite, M11), which only ever IMPLEMENTED a
    name Section 15 had already reserved, this is the first name in this
    set that Section 15's own table never named at all, because it
    corresponds to a marketplace mechanism (worker capacity) that did not
    exist anywhere in the DGP until M14 introduced it -- documented here
    explicitly, never silently. Which names are actually callable right
    now is features/feature_sets.py's own concern (its
    IMPLEMENTED_FEATURE_SET registry), never this module's.
  - `FORBIDDEN_FIELD_NAMES`: explicit, enumerated names that must NEVER
    appear in a model-facing feature frame under any circumstances --
    join/logging IDs, rank_position, every hidden-state/suitability field,
    and every raw interaction outcome/behavior-draw column (Section 19's
    forbidden-feature-source list, plus Section 15's "IDs ... and policy_id
    are join/logging fields only, never features, for any model").

Deliberately NOT a substring/prefix blacklist beyond one well-justified
exception (`true_` -- the fixed naming convention Section 5 already uses
for every hidden worker/task trait, e.g. `true_competence`,
`true_task_type`): an overly clever substring rule risks rejecting a
legitimate future feature name that happens to contain a forbidden
fragment. Everything else here is an exact, enumerated name.

`validate_feature_frame` fails LOUDLY (raises ValueError) on any column
that is either forbidden or simply unrecognized -- it never silently drops
a column, per Section 14's own stated purpose.

IDENTIFIER HANDLING: a feature frame legitimately needs `worker_id`/
`task_id` to align rows across a join, but neither is ever a model feature
(Section 15: "IDs ... are join/logging fields only, never features, for
any model"). `validate_feature_frame` accepts an explicit, NON-caller-
extensible `metadata_columns` parameter (defaulting to, and restricted to a
subset of, `ALLOWED_METADATA_COLUMNS`) so identifiers can be carried
alongside a feature frame without either (a) being treated as a feature
that must appear in CANONICAL_FEATURE_NAMES, or (b) letting a caller smuggle
a forbidden field through by mislabeling it as "metadata" -- `metadata_columns`
itself is validated against `ALLOWED_METADATA_COLUMNS`, a fixed set this
module owns, not an arbitrary caller-supplied allowlist.
"""

CANONICAL_FEATURE_NAMES = frozenset({
    "distance_ratio",
    "category_match",
    "lexical_overlap",
    "years_experience",
    "price_fit",
    "verification_flag",
    "smoothed_reputation",
    "urgency",
    "semantic_similarity",
    "category_specific_completion_count",
    "category_specific_smoothed_rating",
    "completion_rate",
    "contact_booking_conversion",
    "budget_missing",
    "worker_active_commitment_count",
})

# Alignment/join columns a feature frame is legitimately allowed to carry
# alongside its feature columns -- never validated as features themselves,
# never forbidden either, as long as they're explicitly declared via
# `metadata_columns` (never implicitly).
ALLOWED_METADATA_COLUMNS = frozenset({"worker_id", "task_id"})

# Explicit, enumerated forbidden field names (canonical-architecture.md
# Section 19's forbidden-feature-source list, Section 15's ID/policy_id
# discipline, Section 5's suitability/hidden-state/behavior-draw schemas).
FORBIDDEN_FIELD_NAMES = frozenset({
    # IDs and logging fields (Section 15: "join/logging fields only, never
    # features, for any model") -- worker_id/task_id are legitimate
    # METADATA columns (see ALLOWED_METADATA_COLUMNS) but are still
    # forbidden as ordinary FEATURE columns, which is exactly what this set
    # guards against for any column not explicitly carved out as metadata.
    "worker_id", "task_id", "customer_id", "interaction_id", "policy_id",
    # Training-time-only exposure metadata (Section 15, Section 19) --
    # never a feature at serving or training time.
    "rank_position",
    # Suitability/oracle table (Section 10) -- forbidden as any feature
    # source, for any model, at any stage (Section 19).
    "S",
    "specialization_match_term", "competence_term", "reliability_term",
    "feasibility_term", "price_fit_term", "noise_term",
    # Hidden worker state (Section 5).
    "true_specialization_vector", "true_competence", "true_reliability",
    "bio_quality_noise",
    # Hidden customer state (Section 5) -- no customer-level personalization
    # feature may exist at all (the observable Customer schema is only
    # customer_id/zone_id/joined_at); these hidden traits are the reason
    # why not.
    "customer_type", "price_sensitivity", "trust_sensitivity",
    "comparison_thoroughness",
    # Hidden task state (Section 5).
    "true_task_type", "true_requirement_vector", "true_difficulty",
    # Raw interaction outcome/timestamp columns (Section 5) -- the current
    # (or any) task's own outcome is forbidden as a feature source (Section
    # 19); derived, point-in-time-safe AGGREGATES of these (e.g.
    # smoothed_reputation) are the only sanctioned way this information
    # ever reaches a feature frame, and those aggregates are named in
    # CANONICAL_FEATURE_NAMES instead, never these raw columns.
    "funnel_depth", "booking_outcome", "rating",
    "viewed_at", "contacted_at", "booked_at", "completed_at",
    # Hidden behavior-draw fields (Section 5) -- ground truth, never
    # observable to any model.
    "stage", "draw_probability", "outcome", "customer_rule_fired",
})

# The one well-justified prefix exception (see module docstring): every
# hidden worker/task trait in this codebase's schema is named with this
# exact prefix (Section 5), so a column matching it is rejected even if a
# new hidden field is added later without this module being updated first.
_FORBIDDEN_PREFIXES = ("true_",)


def _is_forbidden(column_name: str) -> bool:
    if column_name in FORBIDDEN_FIELD_NAMES:
        return True
    return any(column_name.startswith(prefix) for prefix in _FORBIDDEN_PREFIXES)


def validate_feature_frame(df, *, metadata_columns=ALLOWED_METADATA_COLUMNS) -> None:
    """
    Validate that every column of `df` OUTSIDE `metadata_columns` is a
    recognized canonical feature name (CANONICAL_FEATURE_NAMES) and not a
    forbidden field. Raises ValueError, loudly and specifically, on the
    first problem found -- never silently drops a column.

    `metadata_columns` must itself be a subset of ALLOWED_METADATA_COLUMNS
    -- a caller cannot bypass validation by declaring a forbidden field
    "metadata".
    """
    metadata_columns = set(metadata_columns)
    invalid_metadata = metadata_columns - ALLOWED_METADATA_COLUMNS
    if invalid_metadata:
        raise ValueError(
            f"validate_feature_frame: metadata_columns must be a subset of {sorted(ALLOWED_METADATA_COLUMNS)}, "
            f"got disallowed entry/entries: {sorted(invalid_metadata)}"
        )

    for column_name in df.columns:
        if column_name in metadata_columns:
            continue
        if _is_forbidden(column_name):
            raise ValueError(f"validate_feature_frame: column {column_name!r} is a forbidden field, never a model feature")
        if column_name not in CANONICAL_FEATURE_NAMES:
            raise ValueError(
                f"validate_feature_frame: column {column_name!r} is not a recognized canonical feature name "
                f"(see features.boundary.CANONICAL_FEATURE_NAMES) and is not declared as metadata"
            )
