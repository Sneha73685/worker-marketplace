"""
Tests for features/boundary.py (the feature whitelist/forbidden-field
mechanism) and features/feature_sets.py (the minimal feature-set
declaration) -- canonical-architecture.md Section 14.
"""

import ast
import builtins
from pathlib import Path

import pandas as pd
import pytest

from features.boundary import (
    ALLOWED_METADATA_COLUMNS,
    CANONICAL_FEATURE_NAMES,
    FORBIDDEN_FIELD_NAMES,
    validate_feature_frame,
)
from features.feature_sets import (
    FEATURE_SETS,
    IMPLEMENTED_FEATURE_SET,
    get_feature_function,
    validate_feature_sets,
)
from features.point_in_time import smoothed_reputation

REPO_ROOT = Path(__file__).resolve().parent.parent
BOUNDARY_SOURCE = REPO_ROOT / "features" / "boundary.py"
FEATURE_SETS_SOURCE = REPO_ROOT / "features" / "feature_sets.py"

_FORBIDDEN_SIMULATOR_AND_PIPELINE_MODULES = {
    "simulator.hidden_state", "simulator.suitability", "simulator.world_builder",
    "simulator.behavior_model", "simulator.replay", "simulator.candidate_filter",
    "simulator.exposure_policy", "simulator.worker_gen", "simulator.customer_gen",
    "simulator.task_gen", "simulator.persistence", "evaluation", "models", "experiments",
}


def _imported_modules(py_file: Path) -> set:
    tree = ast.parse(py_file.read_text(), filename=str(py_file))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                modules.add(node.module)
    return modules


# ---------------------------------------------------------------------------
# Whitelist / vocabulary sanity
# ---------------------------------------------------------------------------

def test_canonical_feature_names_matches_section_15_plus_the_m14_addition_exactly():
    """Section 15's own table names exactly the first 14 of these --
    `worker_active_commitment_count` is the one addition Section 15 itself
    never names (see features/boundary.py's own module docstring's
    documented account of why: it corresponds to a marketplace mechanism,
    worker capacity, that did not exist in the DGP until the M14 Worker
    Capacity & Availability milestone introduced it). This assertion is
    deliberately widened to match, exactly like every prior product-track
    addition's own equivalent test in this file -- never silently."""
    assert CANONICAL_FEATURE_NAMES == {
        "distance_ratio", "category_match", "lexical_overlap", "years_experience",
        "price_fit", "verification_flag", "smoothed_reputation", "urgency",
        "semantic_similarity", "category_specific_completion_count",
        "category_specific_smoothed_rating", "completion_rate",
        "contact_booking_conversion", "budget_missing",
        "worker_active_commitment_count",
    }


def test_canonical_feature_names_has_exactly_fifteen_entries():
    assert len(CANONICAL_FEATURE_NAMES) == 15


def test_forbidden_field_names_and_canonical_feature_names_never_overlap():
    assert not (FORBIDDEN_FIELD_NAMES & CANONICAL_FEATURE_NAMES)


def test_forbidden_field_names_do_not_accidentally_include_the_legitimate_price_fit_feature():
    """price_fit (an allowed B1 feature) must never be confused with
    price_fit_term (a forbidden suitability component) -- guards against
    an overly-clever substring rule rejecting the wrong thing."""
    assert "price_fit" not in FORBIDDEN_FIELD_NAMES
    assert "price_fit" in CANONICAL_FEATURE_NAMES
    assert "price_fit_term" in FORBIDDEN_FIELD_NAMES


# ---------------------------------------------------------------------------
# 13. whitelist accepts smoothed_reputation
# ---------------------------------------------------------------------------

def test_canonical_feature_names_contains_smoothed_reputation():
    assert "smoothed_reputation" in CANONICAL_FEATURE_NAMES


def test_validate_feature_frame_accepts_a_valid_smoothed_reputation_frame():
    df = pd.DataFrame({"worker_id": ["worker_000001"], "smoothed_reputation": [4.2]})
    validate_feature_frame(df, metadata_columns={"worker_id"})  # must not raise


# ---------------------------------------------------------------------------
# 14. unknown feature names rejected
# ---------------------------------------------------------------------------

def test_unknown_feature_name_is_rejected_not_silently_dropped():
    df = pd.DataFrame({"worker_id": ["worker_000001"], "not_a_real_feature": [1.0]})
    with pytest.raises(ValueError):
        validate_feature_frame(df, metadata_columns={"worker_id"})


# ---------------------------------------------------------------------------
# 15. forbidden model-field names rejected
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("forbidden_column", [
    "S", "true_competence", "true_reliability", "true_specialization_vector",
    "customer_type", "price_sensitivity", "trust_sensitivity", "comparison_thoroughness",
    "true_task_type", "true_requirement_vector", "true_difficulty",
    "rank_position", "policy_id", "customer_id", "interaction_id",
    "funnel_depth", "booking_outcome", "rating",
    "viewed_at", "contacted_at", "booked_at", "completed_at",
    "draw_probability", "outcome", "customer_rule_fired", "stage",
    "specialization_match_term", "competence_term", "reliability_term",
    "feasibility_term", "price_fit_term", "noise_term",
])
def test_forbidden_field_rejected_from_model_facing_frame(forbidden_column):
    df = pd.DataFrame({"worker_id": ["worker_000001"], forbidden_column: [1.0]})
    with pytest.raises(ValueError):
        validate_feature_frame(df, metadata_columns={"worker_id"})


def test_forbidden_prefix_catches_a_hypothetical_future_hidden_field():
    """A new hidden field following the true_* convention (Section 5) must
    be rejected even before this module is explicitly updated to name it."""
    df = pd.DataFrame({"worker_id": ["worker_000001"], "true_some_future_hidden_trait": [1.0]})
    with pytest.raises(ValueError):
        validate_feature_frame(df, metadata_columns={"worker_id"})


# ---------------------------------------------------------------------------
# 16. IDs as metadata, not features
# ---------------------------------------------------------------------------

def test_worker_id_and_task_id_are_accepted_as_metadata_not_validated_as_features():
    df = pd.DataFrame({
        "worker_id": ["worker_000001"], "task_id": ["task_000001"],
        "smoothed_reputation": [4.0],
    })
    validate_feature_frame(df, metadata_columns={"worker_id", "task_id"})  # must not raise


def test_worker_id_not_declared_as_metadata_is_rejected_as_a_feature_column():
    """worker_id is only exempt when EXPLICITLY declared via
    metadata_columns -- it must never silently pass otherwise."""
    df = pd.DataFrame({"worker_id": ["worker_000001"], "smoothed_reputation": [4.0]})
    with pytest.raises(ValueError):
        validate_feature_frame(df, metadata_columns=set())


def test_metadata_columns_cannot_be_used_to_smuggle_a_forbidden_field_through():
    df = pd.DataFrame({"S": [0.9], "smoothed_reputation": [4.0]})
    with pytest.raises(ValueError):
        validate_feature_frame(df, metadata_columns={"S"})


def test_allowed_metadata_columns_is_exactly_worker_id_and_task_id():
    assert ALLOWED_METADATA_COLUMNS == {"worker_id", "task_id"}


def test_default_metadata_columns_is_the_full_allowed_set():
    df = pd.DataFrame({
        "worker_id": ["worker_000001"], "task_id": ["task_000001"],
        "smoothed_reputation": [4.0],
    })
    validate_feature_frame(df)  # default metadata_columns must not raise


# ---------------------------------------------------------------------------
# 17. feature-set declaration uses only recognized names
# ---------------------------------------------------------------------------

def test_implemented_feature_set_keys_are_all_canonical_names():
    assert set(IMPLEMENTED_FEATURE_SET) <= CANONICAL_FEATURE_NAMES


def test_implemented_feature_set_declares_exactly_the_b0_b1_features_plus_m10_lite_additions():
    """Milestone A's own original scope was exactly the seven B0/B1
    features -- M10-lite (a later, sanctioned product-development-track
    milestone, see features/feature_sets.py's own module docstring)
    legitimately implements four more of the fourteen canonical names
    (urgency, budget_missing, completion_rate, contact_booking_
    conversion), the M11 Category History milestone implements one more
    still (category_specific_completion_count), and the M14 Worker
    Capacity & Availability milestone implements one more again
    (worker_active_commitment_count). This assertion is deliberately
    widened to match, exactly like tests/test_exposure_replay_
    integration.py's own precedent for a milestone-scoped guard
    superseded by a later, sanctioned extension -- never silently, always
    documented here."""
    assert set(IMPLEMENTED_FEATURE_SET) == {
        "distance_ratio", "category_match", "lexical_overlap", "years_experience",
        "price_fit", "verification_flag", "smoothed_reputation",
        "urgency", "budget_missing", "completion_rate", "contact_booking_conversion",
        "category_specific_completion_count", "worker_active_commitment_count",
    }


def test_get_feature_function_returns_the_real_smoothed_reputation_callable():
    assert get_feature_function("smoothed_reputation") is smoothed_reputation


# ---------------------------------------------------------------------------
# 18. unimplemented canonical names are not callable
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("unimplemented_name", [
    "semantic_similarity",
    "category_specific_smoothed_rating",
    # urgency, completion_rate, contact_booking_conversion, budget_missing
    # moved OUT of this list -- M10-lite implements all four now (see
    # test_implemented_feature_set_declares_exactly_the_b0_b1_features_
    # plus_m10_lite_additions above); they remain legitimate
    # CANONICAL_FEATURE_NAMES entries, just no longer UNIMPLEMENTED ones.
    # category_specific_completion_count moved OUT of this list too -- the
    # M11 Category History milestone implements it now (see
    # test_implemented_feature_set_declares_exactly_the_b0_b1_features_
    # plus_m10_lite_additions above, widened again for this milestone).
])
def test_canonical_but_unimplemented_feature_names_are_not_callable(unimplemented_name):
    assert unimplemented_name in CANONICAL_FEATURE_NAMES  # legitimate vocabulary...
    with pytest.raises(KeyError):
        get_feature_function(unimplemented_name)  # ...but not callable yet


def test_unrecognized_name_also_raises_key_error():
    with pytest.raises(KeyError):
        get_feature_function("totally_not_a_feature")


# ---------------------------------------------------------------------------
# 19. no filesystem access
# ---------------------------------------------------------------------------

def test_boundary_and_feature_sets_never_touch_the_filesystem(monkeypatch):
    def _guard_open(*args, **kwargs):
        raise AssertionError("features/boundary.py or feature_sets.py must never call open()")

    def _guard_read_parquet(*args, **kwargs):
        raise AssertionError("features/boundary.py or feature_sets.py must never call pandas.read_parquet")

    monkeypatch.setattr(builtins, "open", _guard_open)
    monkeypatch.setattr(pd, "read_parquet", _guard_read_parquet)

    df = pd.DataFrame({"worker_id": ["worker_000001"], "smoothed_reputation": [4.0]})
    validate_feature_frame(df, metadata_columns={"worker_id"})
    get_feature_function("smoothed_reputation")


def test_boundary_source_contains_no_file_path_or_store_references():
    source = BOUNDARY_SOURCE.read_text()
    assert "read_parquet" not in source
    assert "open(" not in source


# ---------------------------------------------------------------------------
# 20. import boundary
# ---------------------------------------------------------------------------

def test_boundary_module_imports_nothing_forbidden():
    imported = _imported_modules(BOUNDARY_SOURCE)
    assert not (imported & _FORBIDDEN_SIMULATOR_AND_PIPELINE_MODULES)
    assert not any(m.startswith("simulator") for m in imported)


def test_feature_sets_module_imports_nothing_forbidden_beyond_the_features_package():
    imported = _imported_modules(FEATURE_SETS_SOURCE)
    assert not (imported & _FORBIDDEN_SIMULATOR_AND_PIPELINE_MODULES)
    assert not any(m.startswith("simulator") for m in imported)


def test_feature_sets_module_does_not_import_a_ranking_model():
    """Section-scope guard: this milestone declares no B0/B1/M2/M3/M4
    model wiring -- feature_sets.py must not import anything under
    models/."""
    imported = _imported_modules(FEATURE_SETS_SOURCE)
    assert not any(m == "models" or m.startswith("models.") for m in imported)


# ---------------------------------------------------------------------------
# FEATURE_SETS: per-model-stage declaration (canonical-architecture.md
# Section 14) -- stage name -> tuple of FEATURE NAMES, never function
# objects. Requirement 6 ("smoothed_reputation is the only currently
# implemented feature") and requirement 8 ("no model is imported or
# created") are already covered above by
# test_implemented_feature_set_declares_exactly_smoothed_reputation_this_milestone
# and test_feature_sets_module_does_not_import_a_ranking_model respectively
# -- not duplicated here.
# ---------------------------------------------------------------------------

def test_feature_sets_exists_and_is_stage_oriented():
    assert isinstance(FEATURE_SETS, dict)
    assert len(FEATURE_SETS) > 0


@pytest.mark.parametrize("stage_name", list(FEATURE_SETS.keys()))
def test_feature_sets_stage_names_are_strings(stage_name):
    assert isinstance(stage_name, str)


@pytest.mark.parametrize("stage_name,feature_names", list(FEATURE_SETS.items()))
def test_feature_sets_each_stage_maps_to_a_nonempty_collection_of_feature_names(stage_name, feature_names):
    assert isinstance(feature_names, (tuple, list))
    assert len(feature_names) > 0


def test_feature_sets_declared_feature_names_are_strings_not_function_objects():
    for stage_name, feature_names in FEATURE_SETS.items():
        for feature_name in feature_names:
            assert isinstance(feature_name, str), (
                f"FEATURE_SETS[{stage_name!r}] must declare feature NAMES, not objects -- got {feature_name!r}"
            )
            assert feature_name != smoothed_reputation  # guards specifically against a leaked function object


def test_feature_sets_declared_feature_names_exist_in_the_canonical_vocabulary():
    for stage_name, feature_names in FEATURE_SETS.items():
        for feature_name in feature_names:
            assert feature_name in CANONICAL_FEATURE_NAMES, (
                f"FEATURE_SETS[{stage_name!r}] declares {feature_name!r}, not in CANONICAL_FEATURE_NAMES"
            )


def test_feature_sets_every_declared_name_is_currently_implemented():
    for stage_name, feature_names in FEATURE_SETS.items():
        for feature_name in feature_names:
            assert feature_name in IMPLEMENTED_FEATURE_SET


def test_feature_sets_declares_only_a_real_canonical_stage_name_or_the_m10_product_track():
    """Section 15's table columns (B0, B1, M2-A, M2-B, M3, M4) are the
    FROZEN RESEARCH stage vocabulary Section 14's "per model stage" refers
    to -- guards against a future edit silently replacing a declared stage
    with an invented one. "M10_LITE"/"M10_HISTORY"/"M11_CATEGORY_HISTORY"/
    "M14_CAPACITY" are deliberately ALSO allowed here: all four are
    distinct, later, product-development-track stage names (see
    features/feature_sets.py's own module docstring), never a redefinition
    of the frozen M8-M15 research ladder or of Section 17's M2-A/M2-B/M3/M4
    roadmap -- this widening is documented, not silent, mirroring tests/
    test_exposure_replay_integration.py's own precedent for a
    milestone-scoped guard superseded by a later, sanctioned extension."""
    assert set(FEATURE_SETS.keys()) <= {
        "B0", "B1", "M2-A", "M2-B", "M3", "M4", "M10_LITE", "M10_HISTORY",
        "M11_CATEGORY_HISTORY", "M14_CAPACITY",
    }
    assert "B1" in FEATURE_SETS  # Section 14's own prose names B1 explicitly for smoothed_reputation


def test_feature_sets_declares_exactly_the_b0_b1_features_plus_m10_lite_additions():
    """Milestone A's own original scope was exactly the seven B0/B1
    features, declared across exactly B0/B1. M10-lite adds a new stage
    (M10_LITE) declaring four more canonical names -- this assertion is
    widened to match, exactly as the sibling IMPLEMENTED_FEATURE_SET
    assertion above already is. B0's and B1's own exact declared contents
    are separately, still exactly verified by the two dedicated tests
    immediately below this one -- unchanged by this widening."""
    all_declared_features = {name for names in FEATURE_SETS.values() for name in names}
    assert all_declared_features == {
        "distance_ratio", "category_match", "lexical_overlap", "years_experience",
        "price_fit", "verification_flag", "smoothed_reputation",
        "urgency", "budget_missing", "completion_rate", "contact_booking_conversion",
        "category_specific_completion_count", "worker_active_commitment_count",
    }


def test_feature_sets_declares_b0_with_exactly_distance_ratio():
    """Section 15: B0's only feature is distance_ratio -- B0 now appears in
    FEATURE_SETS (Milestone A implements distance_ratio), with exactly that
    one feature, never smoothed_reputation or any other B1-only feature."""
    assert FEATURE_SETS["B0"] == ("distance_ratio",)


def test_feature_sets_declares_b1_with_exactly_its_seven_canonical_features_in_order():
    """Section 15: B1 = 7 (rows 1-7) -- exact membership AND the canonical
    row order, not just set-equality."""
    assert FEATURE_SETS["B1"] == (
        "distance_ratio",
        "category_match",
        "lexical_overlap",
        "years_experience",
        "price_fit",
        "verification_flag",
        "smoothed_reputation",
    )


def test_feature_sets_declares_m10_lite_with_exactly_b1_plus_the_four_new_features_in_order():
    """M10-lite = B1's exact 7 features, in B1's exact order, plus the
    four newly-implemented canonical features appended in this milestone's
    own task-list order -- exact membership AND order, mirroring B0's/
    B1's own dedicated tests above."""
    assert FEATURE_SETS["M10_LITE"] == (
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
    )


def test_feature_sets_declares_m10_history_with_exactly_b1_plus_the_two_history_features_in_order():
    """M10_HISTORY = B1's exact 7 features, in B1's exact order, plus ONLY
    completion_rate/contact_booking_conversion -- the feature-group
    ablation's strongest variant, promoted to a real FEATURE_SETS entry.
    Deliberately excludes urgency/budget_missing."""
    assert FEATURE_SETS["M10_HISTORY"] == (
        "distance_ratio",
        "category_match",
        "lexical_overlap",
        "years_experience",
        "price_fit",
        "verification_flag",
        "smoothed_reputation",
        "completion_rate",
        "contact_booking_conversion",
    )
    assert "urgency" not in FEATURE_SETS["M10_HISTORY"]
    assert "budget_missing" not in FEATURE_SETS["M10_HISTORY"]


def test_feature_sets_declares_m11_category_history_with_exactly_m10_history_plus_the_one_new_feature_in_order():
    """M11 Category History milestone: EXACTLY M10_HISTORY's own 9 features,
    in M10_HISTORY's own unchanged order (verified via the dedicated
    M10_HISTORY test above, never re-derived here), plus exactly ONE new
    feature appended -- category_specific_completion_count. M10_HISTORY
    itself is untouched, verified separately."""
    assert FEATURE_SETS["M11_CATEGORY_HISTORY"] == FEATURE_SETS["M10_HISTORY"] + ("category_specific_completion_count",)
    assert len(FEATURE_SETS["M11_CATEGORY_HISTORY"]) == 10


def test_feature_sets_declares_m14_capacity_with_exactly_m10_history_plus_the_one_new_feature_in_order():
    """M14 Worker Capacity & Availability milestone: EXACTLY M10_HISTORY's
    own 9 features, in M10_HISTORY's own unchanged order, plus exactly ONE
    new feature appended -- worker_active_commitment_count. A sibling of
    M11_CATEGORY_HISTORY (both extend M10_HISTORY by one feature each),
    never built on top of M11's own addition. M10_HISTORY itself is
    untouched, verified separately."""
    assert FEATURE_SETS["M14_CAPACITY"] == FEATURE_SETS["M10_HISTORY"] + ("worker_active_commitment_count",)
    assert len(FEATURE_SETS["M14_CAPACITY"]) == 10


def test_get_feature_function_returns_the_real_callable_for_each_m10_lite_addition():
    from features.point_in_time import budget_missing, completion_rate, contact_booking_conversion, urgency

    assert get_feature_function("urgency") is urgency
    assert get_feature_function("budget_missing") is budget_missing
    assert get_feature_function("completion_rate") is completion_rate
    assert get_feature_function("contact_booking_conversion") is contact_booking_conversion


def test_get_feature_function_returns_the_real_category_specific_completion_count_callable():
    from features.point_in_time import category_specific_completion_count

    assert get_feature_function("category_specific_completion_count") is category_specific_completion_count


def test_get_feature_function_returns_the_real_worker_active_commitment_count_callable():
    from features.point_in_time import worker_active_commitment_count

    assert get_feature_function("worker_active_commitment_count") is worker_active_commitment_count


# ---------------------------------------------------------------------------
# validate_feature_sets: the 3-part contract (string stage name, string
# feature name, canonical AND implemented), exercised directly against
# synthetic declarations -- not just passively confirmed via the one real,
# already-correct FEATURE_SETS dict above.
# ---------------------------------------------------------------------------

def test_validate_feature_sets_accepts_the_real_declaration():
    validate_feature_sets(FEATURE_SETS)  # must not raise


def test_validate_feature_sets_rejects_non_string_stage_name():
    with pytest.raises(ValueError):
        validate_feature_sets({123: ("smoothed_reputation",)})


def test_validate_feature_sets_rejects_a_function_object_where_a_feature_name_is_expected():
    with pytest.raises(ValueError):
        validate_feature_sets({"B1": (smoothed_reputation,)})


def test_validate_feature_sets_rejects_an_unrecognized_feature_name():
    with pytest.raises(ValueError):
        validate_feature_sets({"B1": ("not_a_real_feature",)})


def test_validate_feature_sets_rejects_a_canonical_but_unimplemented_feature_name():
    """A stage declaration must never claim an unimplemented feature is
    currently usable -- semantic_similarity is real canonical vocabulary
    (Section 15) but has no implementation yet (deferred to M5, see
    features/semantic.py's own docstring). urgency was this test's
    original example, but M10-lite implements it now -- semantic_
    similarity is the replacement example, still genuinely unimplemented."""
    with pytest.raises(ValueError):
        validate_feature_sets({"M3": ("semantic_similarity",)})


def test_validate_feature_sets_does_not_silently_discard_invalid_names_it_raises():
    """A declaration mixing one valid and one invalid name must still
    raise -- never silently keep the valid one and drop the invalid one."""
    with pytest.raises(ValueError):
        validate_feature_sets({"B1": ("smoothed_reputation", "not_a_real_feature")})
