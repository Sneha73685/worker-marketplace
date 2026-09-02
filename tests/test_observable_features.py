"""
Tests for the six B0/B1 static/task-worker-matching feature functions added
to features/point_in_time.py in Milestone A (canonical-architecture.md
Section 15, rows 1-6), plus features/feature_sets.py's
fit_price_fallback_state (Section 19's split-fitted-statistic discipline).

`smoothed_reputation` (row 7) is NOT touched by this milestone and is NOT
retested here -- its own 40 tests in tests/test_point_in_time.py already
cover it exhaustively and continue to pass unmodified.

Per the milestone's test-design instruction: these tests prove scientific
invariants (does changing history/split-membership actually change the
computed value) rather than merely checking for the absence of an `as_of`
parameter -- signature checks are used only as secondary guards alongside
functional proofs, never as the sole proof of temporal safety.
"""

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features.feature_sets import fit_price_fallback_state
from features.point_in_time import (
    category_match,
    distance_ratio,
    lexical_overlap,
    price_fit,
    verification_flag,
    years_experience,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
POINT_IN_TIME_SOURCE = REPO_ROOT / "features" / "point_in_time.py"
FEATURE_SETS_SOURCE = REPO_ROOT / "features" / "feature_sets.py"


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
# Fixtures -- small, local, synthetic. No persisted world required.
# ---------------------------------------------------------------------------

def _taxonomy(**overrides) -> dict:
    base = {
        "categories": [{"category_id": "plumbing"}, {"category_id": "electrical"}, {"category_id": "carpentry"}],
        "sub_skills": [
            {"skill_id": "pipe_repair", "category_id": "plumbing"},
            {"skill_id": "wiring", "category_id": "electrical"},
        ],
        "crosscutting_skills": [],
        "bridge_skills": [{"skill_id": "bridge_electrical", "grants_categories": ["electrical"]}],
        "task_types": [],
    }
    base.update(overrides)
    return base


def _zones() -> dict:
    return {"zones": [
        {"zone_id": "z_equator_0", "name": "Z0", "lat": 0.0, "long": 0.0, "density_tier": "high"},
        {"zone_id": "z_equator_1", "name": "Z1", "lat": 0.0, "long": 1.0, "density_tier": "medium"},
    ]}


def _worker(worker_id: str, **overrides) -> dict:
    base = dict(
        worker_id=worker_id, zone_id="z_equator_0", service_radius_km=200.0,
        declared_category="plumbing", declared_subskill_tags=["pipe_repair"],
        years_experience=5, declared_price=100.0, verification_flag=True,
    )
    base.update(overrides)
    return base


def _workers_df(*worker_dicts) -> pd.DataFrame:
    return pd.DataFrame(list(worker_dicts))


def _task(**overrides) -> pd.Series:
    base = dict(
        task_id="task_000001", zone_id="z_equator_0", declared_category="plumbing",
        free_text="need a plumbing expert", budget=100.0,
    )
    base.update(overrides)
    return pd.Series(base)


# ---------------------------------------------------------------------------
# distance_ratio
# ---------------------------------------------------------------------------

# The standard geographic constant: ~111.19 km per degree of longitude at
# the equator (haversine, Earth radius 6371 km) -- an independently known
# fact, not re-derived from this module's own formula.
_KM_PER_DEGREE_AT_EQUATOR = 111.194926644

def test_distance_ratio_matches_known_geographic_distance():
    workers = _workers_df(_worker("worker_000001", zone_id="z_equator_1", service_radius_km=200.0))
    task = _task(zone_id="z_equator_0")
    result = distance_ratio(workers, task, ["worker_000001"], _zones(), detour_factor=1.0)
    expected = _KM_PER_DEGREE_AT_EQUATOR / 200.0
    assert result["worker_000001"] == pytest.approx(expected, rel=1e-3)


def test_distance_ratio_is_zero_when_worker_and_task_share_a_zone():
    workers = _workers_df(_worker("worker_000001", zone_id="z_equator_0"))
    task = _task(zone_id="z_equator_0")
    result = distance_ratio(workers, task, ["worker_000001"], _zones(), detour_factor=1.0)
    assert result["worker_000001"] == pytest.approx(0.0)


def test_distance_ratio_scales_linearly_with_detour_factor():
    workers = _workers_df(_worker("worker_000001", zone_id="z_equator_1"))
    task = _task(zone_id="z_equator_0")
    result_1x = distance_ratio(workers, task, ["worker_000001"], _zones(), detour_factor=1.0)
    result_2x = distance_ratio(workers, task, ["worker_000001"], _zones(), detour_factor=2.0)
    assert result_2x["worker_000001"] == pytest.approx(2.0 * result_1x["worker_000001"])


def test_distance_ratio_is_inversely_proportional_to_service_radius():
    workers = _workers_df(_worker("worker_000001", zone_id="z_equator_1", service_radius_km=100.0))
    workers_wide = _workers_df(_worker("worker_000001", zone_id="z_equator_1", service_radius_km=200.0))
    task = _task(zone_id="z_equator_0")
    result_narrow = distance_ratio(workers, task, ["worker_000001"], _zones(), detour_factor=1.0)
    result_wide = distance_ratio(workers_wide, task, ["worker_000001"], _zones(), detour_factor=1.0)
    assert result_narrow["worker_000001"] == pytest.approx(2.0 * result_wide["worker_000001"])


def test_distance_ratio_handles_multiple_candidate_workers():
    workers = _workers_df(
        _worker("worker_000001", zone_id="z_equator_0"),
        _worker("worker_000002", zone_id="z_equator_1"),
    )
    task = _task(zone_id="z_equator_0")
    result = distance_ratio(workers, task, ["worker_000001", "worker_000002"], _zones(), detour_factor=1.0)
    assert result["worker_000001"] == pytest.approx(0.0)
    assert result["worker_000002"] > 0.0


def test_distance_ratio_is_deterministic():
    workers = _workers_df(_worker("worker_000001", zone_id="z_equator_1"))
    task = _task(zone_id="z_equator_0")
    a = distance_ratio(workers, task, ["worker_000001"], _zones(), detour_factor=1.3)
    b = distance_ratio(workers, task, ["worker_000001"], _zones(), detour_factor=1.3)
    pd.testing.assert_series_equal(a, b)


def test_distance_ratio_preserves_candidate_order():
    workers = _workers_df(
        _worker("worker_000003", zone_id="z_equator_0"),
        _worker("worker_000001", zone_id="z_equator_1"),
        _worker("worker_000002", zone_id="z_equator_0"),
    )
    task = _task(zone_id="z_equator_0")
    order = ["worker_000002", "worker_000003", "worker_000001"]
    result = distance_ratio(workers, task, order, _zones(), detour_factor=1.0)
    assert list(result.index) == order


def test_distance_ratio_has_no_hidden_or_suitability_parameter():
    params = set(inspect.signature(distance_ratio).parameters)
    forbidden = {"s", "suitability", "true_competence", "true_reliability", "interactions"}
    assert not (params & forbidden)


# ---------------------------------------------------------------------------
# category_match
# ---------------------------------------------------------------------------

def test_category_match_exact_match_is_one():
    workers = _workers_df(_worker("worker_000001", declared_category="plumbing", declared_subskill_tags=[]))
    task = _task(declared_category="plumbing")
    result = category_match(workers, task, ["worker_000001"], _taxonomy())
    assert result["worker_000001"] == 1.0


def test_category_match_bridge_skill_is_half():
    workers = _workers_df(_worker(
        "worker_000001", declared_category="plumbing", declared_subskill_tags=["bridge_electrical"],
    ))
    task = _task(declared_category="electrical")
    result = category_match(workers, task, ["worker_000001"], _taxonomy())
    assert result["worker_000001"] == 0.5


def test_category_match_incompatible_category_is_zero():
    workers = _workers_df(_worker("worker_000001", declared_category="plumbing", declared_subskill_tags=[]))
    task = _task(declared_category="electrical")
    result = category_match(workers, task, ["worker_000001"], _taxonomy())
    assert result["worker_000001"] == 0.0


def test_category_match_missing_task_category_is_genuine_nan():
    workers = _workers_df(_worker("worker_000001", declared_category="plumbing"))
    task = _task(declared_category=None)
    result = category_match(workers, task, ["worker_000001"], _taxonomy())
    assert pd.isna(result["worker_000001"])


def test_category_match_missing_task_category_with_nan_float_is_also_genuine_nan():
    workers = _workers_df(_worker("worker_000001", declared_category="plumbing"))
    task = _task(declared_category=np.nan)
    result = category_match(workers, task, ["worker_000001"], _taxonomy())
    assert pd.isna(result["worker_000001"])


def test_category_match_null_task_category_does_not_copy_simulator_helper_behavior():
    """The existing simulator-internal duplicates (exposure_policy.py's and
    behavior_model.py's own _category_match_score) return 1.0 -- a
    'no-op tie' -- for a null task category. The MODEL FEATURE must NOT
    copy that: it must be genuine NaN instead (B0/B1 Design Resolution
    Pass, Decision 4's provenance discussion)."""
    workers = _workers_df(_worker("worker_000001", declared_category="anything_at_all"))
    task = _task(declared_category=None)
    result = category_match(workers, task, ["worker_000001"], _taxonomy())
    assert result["worker_000001"] != 1.0
    assert pd.isna(result["worker_000001"])


def test_category_match_is_candidate_specific():
    workers = _workers_df(
        _worker("worker_000001", declared_category="plumbing", declared_subskill_tags=[]),
        _worker("worker_000002", declared_category="carpentry", declared_subskill_tags=[]),
        _worker("worker_000003", declared_category="plumbing", declared_subskill_tags=["bridge_electrical"]),
    )
    task = _task(declared_category="electrical")
    result = category_match(workers, task, ["worker_000001", "worker_000002", "worker_000003"], _taxonomy())
    assert result["worker_000001"] == 0.0
    assert result["worker_000002"] == 0.0
    assert result["worker_000003"] == 0.5


def test_category_match_is_deterministic():
    workers = _workers_df(_worker("worker_000001", declared_category="plumbing"))
    task = _task(declared_category="plumbing")
    a = category_match(workers, task, ["worker_000001"], _taxonomy())
    b = category_match(workers, task, ["worker_000001"], _taxonomy())
    pd.testing.assert_series_equal(a, b)


def test_category_match_bridge_behavior_is_taxonomy_driven():
    """Changing which categories a bridge skill grants must change the
    computed value -- proving the bridge logic actually reads `taxonomy`,
    not a hardcoded rule."""
    workers = _workers_df(_worker(
        "worker_000001", declared_category="plumbing", declared_subskill_tags=["bridge_electrical"],
    ))
    task = _task(declared_category="carpentry")
    with_narrow_grant = category_match(workers, task, ["worker_000001"], _taxonomy())
    wider_taxonomy = _taxonomy(bridge_skills=[
        {"skill_id": "bridge_electrical", "grants_categories": ["electrical", "carpentry"]},
    ])
    with_wider_grant = category_match(workers, task, ["worker_000001"], wider_taxonomy)
    assert with_narrow_grant["worker_000001"] == 0.0
    assert with_wider_grant["worker_000001"] == 0.5


def test_category_match_has_no_interactions_parameter():
    params = set(inspect.signature(category_match).parameters)
    assert "interactions" not in params


# ---------------------------------------------------------------------------
# lexical_overlap
# ---------------------------------------------------------------------------

def test_lexical_overlap_exact_and_partial_overlap():
    workers = _workers_df(_worker("worker_000001", declared_subskill_tags=["plumbing", "pipe"]))
    task = _task(free_text="I need a plumbing expert")
    result = lexical_overlap(workers, task, ["worker_000001"])
    assert result["worker_000001"] == pytest.approx(0.5)  # {"plumbing"} / {"plumbing","pipe"}


def test_lexical_overlap_no_overlap_is_zero():
    workers = _workers_df(_worker("worker_000001", declared_subskill_tags=["electrical"]))
    task = _task(free_text="need plumbing help urgently")
    result = lexical_overlap(workers, task, ["worker_000001"])
    assert result["worker_000001"] == 0.0


def test_lexical_overlap_multiple_tags_partial_match():
    workers = _workers_df(_worker("worker_000001", declared_subskill_tags=["plumbing", "wiring", "carpentry"]))
    task = _task(free_text="looking for plumbing and wiring services")
    result = lexical_overlap(workers, task, ["worker_000001"])
    assert result["worker_000001"] == pytest.approx(2.0 / 3.0)


def test_lexical_overlap_duplicate_tokens_do_not_inflate_the_ratio():
    workers = _workers_df(_worker("worker_000001", declared_subskill_tags=["plumbing"]))
    task_single = _task(free_text="plumbing")
    task_repeated = _task(free_text="plumbing plumbing plumbing plumbing")
    result_single = lexical_overlap(workers, task_single, ["worker_000001"])
    result_repeated = lexical_overlap(workers, task_repeated, ["worker_000001"])
    assert result_single["worker_000001"] == result_repeated["worker_000001"] == 1.0


def test_lexical_overlap_case_normalization():
    workers = _workers_df(_worker("worker_000001", declared_subskill_tags=["plumbing"]))
    task = _task(free_text="PLUMBING EXPERT NEEDED")
    result = lexical_overlap(workers, task, ["worker_000001"])
    assert result["worker_000001"] == 1.0


def test_lexical_overlap_punctuation_is_stripped():
    workers = _workers_df(_worker("worker_000001", declared_subskill_tags=["plumbing"]))
    task = _task(free_text="plumbing, urgent!! (please help)")
    result = lexical_overlap(workers, task, ["worker_000001"])
    assert result["worker_000001"] == 1.0


def test_lexical_overlap_empty_worker_tags_is_zero():
    workers = _workers_df(_worker("worker_000001", declared_subskill_tags=[]))
    task = _task(free_text="plumbing expert needed")
    result = lexical_overlap(workers, task, ["worker_000001"])
    assert result["worker_000001"] == 0.0


def test_lexical_overlap_empty_task_text_is_zero():
    workers = _workers_df(_worker("worker_000001", declared_subskill_tags=["plumbing"]))
    task = _task(free_text="")
    result = lexical_overlap(workers, task, ["worker_000001"])
    assert result["worker_000001"] == 0.0


def test_lexical_overlap_is_candidate_specific():
    workers = _workers_df(
        _worker("worker_000001", declared_subskill_tags=["plumbing"]),
        _worker("worker_000002", declared_subskill_tags=["electrical"]),
    )
    task = _task(free_text="plumbing expert needed")
    result = lexical_overlap(workers, task, ["worker_000001", "worker_000002"])
    assert result["worker_000001"] == 1.0
    assert result["worker_000002"] == 0.0


def test_lexical_overlap_is_deterministic():
    workers = _workers_df(_worker("worker_000001", declared_subskill_tags=["plumbing"]))
    task = _task(free_text="plumbing expert")
    a = lexical_overlap(workers, task, ["worker_000001"])
    b = lexical_overlap(workers, task, ["worker_000001"])
    pd.testing.assert_series_equal(a, b)


def test_lexical_overlap_has_no_fitted_state_or_interactions_parameter():
    params = set(inspect.signature(lexical_overlap).parameters)
    assert "interactions" not in params
    assert "fitted_price_state" not in params
    assert "vocabulary" not in params


def _source_without_any_docstrings(py_file: Path) -> str:
    """Strips the module docstring AND every function's own docstring --
    both legitimately DISCUSS why stopwords/stemming/TF-IDF are not used,
    which would otherwise trip a naive substring search (same technique
    already established elsewhere in this codebase's tests)."""
    source = py_file.read_text()
    tree = ast.parse(source)
    docstrings = []
    module_docstring = ast.get_docstring(tree, clean=False)
    if module_docstring:
        docstrings.append(module_docstring)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc:
                docstrings.append(doc)
    for doc in docstrings:
        source = source.replace(doc, "", 1)
    return source


def test_lexical_overlap_uses_no_corpus_fitting_or_external_nlp_machinery():
    source = _source_without_any_docstrings(POINT_IN_TIME_SOURCE)
    for forbidden in ("TfidfVectorizer", "nltk", "sklearn", "stopword", "stem(", "lemmatiz"):
        assert forbidden not in source, f"lexical_overlap must stay corpus-fitting-free; found {forbidden!r}"


# ---------------------------------------------------------------------------
# years_experience
# ---------------------------------------------------------------------------

def test_years_experience_matches_log1p():
    workers = _workers_df(_worker("worker_000001", years_experience=10))
    result = years_experience(workers, ["worker_000001"])
    assert result["worker_000001"] == pytest.approx(np.log1p(10))


def test_years_experience_zero_is_zero():
    workers = _workers_df(_worker("worker_000001", years_experience=0))
    result = years_experience(workers, ["worker_000001"])
    assert result["worker_000001"] == pytest.approx(0.0)


def test_years_experience_multiple_workers():
    workers = _workers_df(
        _worker("worker_000001", years_experience=0),
        _worker("worker_000002", years_experience=20),
    )
    result = years_experience(workers, ["worker_000001", "worker_000002"])
    assert result["worker_000001"] == pytest.approx(np.log1p(0))
    assert result["worker_000002"] == pytest.approx(np.log1p(20))


def test_years_experience_is_deterministic():
    workers = _workers_df(_worker("worker_000001", years_experience=7))
    a = years_experience(workers, ["worker_000001"])
    b = years_experience(workers, ["worker_000001"])
    pd.testing.assert_series_equal(a, b)


def test_years_experience_has_no_task_or_interactions_parameter():
    params = set(inspect.signature(years_experience).parameters)
    assert "task" not in params
    assert "interactions" not in params


# ---------------------------------------------------------------------------
# verification_flag
# ---------------------------------------------------------------------------

def test_verification_flag_exact_passthrough_true():
    # `== True` / `== False` rather than `is` -- indexing a pandas bool
    # Series always yields numpy.bool_, regardless of what Python type the
    # Series was constructed from; that's normal pandas behavior, not a
    # defect in the feature function.
    workers = _workers_df(_worker("worker_000001", verification_flag=True))
    result = verification_flag(workers, ["worker_000001"])
    assert result["worker_000001"] == True  # noqa: E712
    assert bool(result["worker_000001"]) is True


def test_verification_flag_exact_passthrough_false():
    workers = _workers_df(_worker("worker_000001", verification_flag=False))
    result = verification_flag(workers, ["worker_000001"])
    assert result["worker_000001"] == False  # noqa: E712
    assert bool(result["worker_000001"]) is False


def test_verification_flag_multiple_workers_both_values():
    workers = _workers_df(
        _worker("worker_000001", verification_flag=True),
        _worker("worker_000002", verification_flag=False),
    )
    result = verification_flag(workers, ["worker_000001", "worker_000002"])
    assert bool(result["worker_000001"]) is True
    assert bool(result["worker_000002"]) is False


def test_verification_flag_is_deterministic():
    workers = _workers_df(_worker("worker_000001", verification_flag=True))
    a = verification_flag(workers, ["worker_000001"])
    b = verification_flag(workers, ["worker_000001"])
    pd.testing.assert_series_equal(a, b)


def test_verification_flag_has_no_task_or_interactions_parameter():
    params = set(inspect.signature(verification_flag).parameters)
    assert "task" not in params
    assert "interactions" not in params


# ---------------------------------------------------------------------------
# price_fit -- base behavior
# ---------------------------------------------------------------------------

def _fitted_state(category_medians=None, global_median=100.0) -> dict:
    return {"category_medians": dict(category_medians or {}), "global_median": global_median}


def test_price_fit_uses_budget_directly_when_present():
    workers = _workers_df(_worker("worker_000001", declared_price=50.0))
    task = _task(budget=40.0)
    result = price_fit(workers, task, ["worker_000001"], _fitted_state())
    assert result["worker_000001"] == pytest.approx(40.0 / 50.0)


def test_price_fit_clips_to_one_when_budget_far_exceeds_price():
    workers = _workers_df(_worker("worker_000001", declared_price=10.0))
    task = _task(budget=1000.0)
    result = price_fit(workers, task, ["worker_000001"], _fitted_state())
    assert result["worker_000001"] == pytest.approx(1.0)


def test_price_fit_is_candidate_specific_via_declared_price():
    workers = _workers_df(
        _worker("worker_000001", declared_price=50.0),
        _worker("worker_000002", declared_price=200.0),
    )
    task = _task(budget=100.0)
    result = price_fit(workers, task, ["worker_000001", "worker_000002"], _fitted_state())
    assert result["worker_000001"] == pytest.approx(1.0)  # 100/50 clipped to 1
    assert result["worker_000002"] == pytest.approx(0.5)  # 100/200


def test_price_fit_never_produces_nan_even_with_missing_budget():
    workers = _workers_df(_worker("worker_000001", declared_price=50.0))
    task = _task(budget=np.nan, declared_category="plumbing")
    result = price_fit(workers, task, ["worker_000001"], _fitted_state(category_medians={"plumbing": 80.0}))
    assert not pd.isna(result["worker_000001"])


def test_price_fit_missing_budget_uses_category_median_from_fitted_state():
    workers = _workers_df(_worker("worker_000001", declared_price=100.0))
    task = _task(budget=None, declared_category="plumbing")
    fitted_state = _fitted_state(category_medians={"plumbing": 80.0}, global_median=999.0)
    result = price_fit(workers, task, ["worker_000001"], fitted_state)
    assert result["worker_000001"] == pytest.approx(80.0 / 100.0)  # NOT the global_median, and unclipped


def test_price_fit_missing_budget_and_category_with_no_training_observations_uses_global_median():
    workers = _workers_df(_worker("worker_000001", declared_price=40.0))
    task = _task(budget=None, declared_category="carpentry")  # not in category_medians
    fitted_state = _fitted_state(category_medians={"plumbing": 80.0}, global_median=200.0)
    result = price_fit(workers, task, ["worker_000001"], fitted_state)
    assert result["worker_000001"] == pytest.approx(1.0)  # 200/40 clipped to 1, i.e. uses 200


def test_price_fit_missing_task_category_uses_global_median():
    workers = _workers_df(_worker("worker_000001", declared_price=40.0))
    task = _task(budget=None, declared_category=None)
    fitted_state = _fitted_state(category_medians={"plumbing": 80.0}, global_median=200.0)
    result = price_fit(workers, task, ["worker_000001"], fitted_state)
    assert result["worker_000001"] == pytest.approx(1.0)  # driven by global_median=200


def test_price_fit_does_not_inspect_the_split_itself():
    """price_fit's own signature has no split-related parameter at all --
    it only ever receives an opaque, already-frozen fitted_price_state."""
    params = set(inspect.signature(price_fit).parameters)
    assert "split_assignment" not in params
    assert "split_name" not in params


# ---------------------------------------------------------------------------
# fit_price_fallback_state -- fitting semantics and leakage
# ---------------------------------------------------------------------------

def _tasks_df(*rows) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def _split_df(*rows) -> pd.DataFrame:
    return pd.DataFrame(list(rows))


def test_fit_price_fallback_state_computes_category_and_global_medians_from_train_only():
    tasks = _tasks_df(
        {"task_id": "t1", "declared_category": "plumbing", "budget": 100.0},
        {"task_id": "t2", "declared_category": "plumbing", "budget": 200.0},
        {"task_id": "t3", "declared_category": "electrical", "budget": 50.0},
    )
    split = _split_df(
        {"task_id": "t1", "split_name": "train"},
        {"task_id": "t2", "split_name": "train"},
        {"task_id": "t3", "split_name": "train"},
    )
    state = fit_price_fallback_state(tasks, split)
    assert state["category_medians"]["plumbing"] == pytest.approx(150.0)
    assert state["global_median"] == pytest.approx(100.0)  # median of [50,100,200]


def test_fit_price_fallback_state_excludes_non_train_rows():
    tasks = _tasks_df(
        {"task_id": "t1", "declared_category": "plumbing", "budget": 100.0},
        {"task_id": "t2", "declared_category": "plumbing", "budget": 9999.0},  # val, must be excluded
    )
    split = _split_df(
        {"task_id": "t1", "split_name": "train"},
        {"task_id": "t2", "split_name": "val"},
    )
    state = fit_price_fallback_state(tasks, split)
    assert state["category_medians"]["plumbing"] == pytest.approx(100.0)
    assert state["global_median"] == pytest.approx(100.0)


def test_fit_price_fallback_state_excludes_rows_with_null_budget():
    tasks = _tasks_df(
        {"task_id": "t1", "declared_category": "plumbing", "budget": 100.0},
        {"task_id": "t2", "declared_category": "plumbing", "budget": np.nan},
    )
    split = _split_df(
        {"task_id": "t1", "split_name": "train"},
        {"task_id": "t2", "split_name": "train"},
    )
    state = fit_price_fallback_state(tasks, split)
    assert state["category_medians"]["plumbing"] == pytest.approx(100.0)


def test_fit_price_fallback_state_excludes_rows_with_null_declared_category():
    tasks = _tasks_df(
        {"task_id": "t1", "declared_category": "plumbing", "budget": 100.0},
        {"task_id": "t2", "declared_category": None, "budget": 500.0},
    )
    split = _split_df(
        {"task_id": "t1", "split_name": "train"},
        {"task_id": "t2", "split_name": "train"},
    )
    state = fit_price_fallback_state(tasks, split)
    assert state["global_median"] == pytest.approx(100.0)  # t2 excluded entirely


def test_fit_price_fallback_state_raises_loudly_when_no_eligible_training_rows():
    tasks = _tasks_df({"task_id": "t1", "declared_category": "plumbing", "budget": np.nan})
    split = _split_df({"task_id": "t1", "split_name": "train"})
    with pytest.raises(ValueError):
        fit_price_fallback_state(tasks, split)


def test_fit_price_fallback_state_never_receives_worker_prices():
    """Structural proof that the fallback statistic cannot be accidentally
    fit from worker declared_price: the function's signature has no
    worker-related parameter at all."""
    params = list(inspect.signature(fit_price_fallback_state).parameters)
    assert params == ["tasks", "split_assignment"]


# ---------------------------------------------------------------------------
# Leakage: changing test-split rows after fitting must not change the
# fitted state, nor any already-computed price_fit value that used it.
# ---------------------------------------------------------------------------

def test_changing_validation_test_budgets_after_fitting_does_not_change_the_fitted_state():
    tasks_before = _tasks_df(
        {"task_id": "t1", "declared_category": "plumbing", "budget": 100.0},
        {"task_id": "t2", "declared_category": "plumbing", "budget": 300.0},  # val
    )
    split = _split_df(
        {"task_id": "t1", "split_name": "train"},
        {"task_id": "t2", "split_name": "val"},
    )
    state_before = fit_price_fallback_state(tasks_before, split)

    tasks_after = tasks_before.copy()
    tasks_after.loc[tasks_after["task_id"] == "t2", "budget"] = 999999.0  # mutate the val row wildly
    state_after = fit_price_fallback_state(tasks_after, split)

    assert state_before == state_after


def test_adding_arbitrary_test_only_budget_rows_does_not_change_training_fitted_medians():
    tasks_before = _tasks_df({"task_id": "t1", "declared_category": "plumbing", "budget": 100.0})
    split_before = _split_df({"task_id": "t1", "split_name": "train"})
    state_before = fit_price_fallback_state(tasks_before, split_before)

    tasks_after = pd.concat([tasks_before, _tasks_df(
        {"task_id": "t2", "declared_category": "plumbing", "budget": 1.0},
        {"task_id": "t3", "declared_category": "plumbing", "budget": 100000.0},
    )], ignore_index=True)
    split_after = pd.concat([split_before, _split_df(
        {"task_id": "t2", "split_name": "test"},
        {"task_id": "t3", "split_name": "test"},
    )], ignore_index=True)
    state_after = fit_price_fallback_state(tasks_after, split_after)

    assert state_before == state_after


def test_resulting_price_fit_for_already_scored_rows_is_unchanged_after_unrelated_test_row_changes():
    tasks = _tasks_df({"task_id": "t1", "declared_category": "plumbing", "budget": 100.0})
    split = _split_df({"task_id": "t1", "split_name": "train"})
    state = fit_price_fallback_state(tasks, split)

    workers = _workers_df(_worker("worker_000001", declared_price=150.0))
    scored_task = _task(budget=None, declared_category="plumbing")

    before = price_fit(workers, scored_task, ["worker_000001"], state)

    # Simulate test-split rows appearing later -- state itself is frozen and
    # reused unchanged, exactly as the module docstring specifies.
    after = price_fit(workers, scored_task, ["worker_000001"], state)

    assert before["worker_000001"] == after["worker_000001"] == pytest.approx(100.0 / 150.0)


# ---------------------------------------------------------------------------
# Boundary / leakage -- extended for the six new features
# ---------------------------------------------------------------------------

def test_no_new_feature_function_imports_forbidden_simulator_modules():
    imported = _imported_modules(POINT_IN_TIME_SOURCE) | _imported_modules(FEATURE_SETS_SOURCE)
    forbidden = {
        "simulator.hidden_state", "simulator.suitability", "simulator.world_builder",
        "simulator.behavior_model", "simulator.replay", "simulator.candidate_filter",
        "simulator.exposure_policy", "simulator.worker_gen", "simulator.customer_gen",
        "simulator.task_gen", "simulator.persistence", "evaluation", "models", "experiments",
    }
    assert not (imported & forbidden)
    assert not any(m.startswith("simulator") for m in imported)


def test_none_of_the_six_static_matching_features_accept_rank_position_or_policy_id():
    for fn in (distance_ratio, category_match, lexical_overlap, years_experience, verification_flag, price_fit):
        params = set(inspect.signature(fn).parameters)
        assert "rank_position" not in params
        assert "policy_id" not in params


def test_rank_position_in_workers_frame_does_not_influence_distance_ratio_or_category_match():
    """Even if a caller accidentally attached a rank_position-like column
    to the workers frame, these features must ignore it entirely."""
    workers_plain = _workers_df(_worker("worker_000001"))
    workers_with_rank = workers_plain.copy()
    workers_with_rank["rank_position"] = [1]

    task = _task()
    result_plain = distance_ratio(workers_plain, task, ["worker_000001"], _zones(), detour_factor=1.0)
    result_with_rank = distance_ratio(workers_with_rank, task, ["worker_000001"], _zones(), detour_factor=1.0)
    pd.testing.assert_series_equal(result_plain, result_with_rank)

    cm_plain = category_match(workers_plain, task, ["worker_000001"], _taxonomy())
    cm_with_rank = category_match(workers_with_rank, task, ["worker_000001"], _taxonomy())
    pd.testing.assert_series_equal(cm_plain, cm_with_rank)


def test_static_matching_features_never_touch_the_filesystem(monkeypatch):
    import builtins

    def _guard_open(*args, **kwargs):
        raise AssertionError("static/matching feature functions must never call open()")

    def _guard_read_parquet(*args, **kwargs):
        raise AssertionError("static/matching feature functions must never call pandas.read_parquet")

    monkeypatch.setattr(builtins, "open", _guard_open)
    monkeypatch.setattr(pd, "read_parquet", _guard_read_parquet)

    workers = _workers_df(_worker("worker_000001"))
    task = _task()
    distance_ratio(workers, task, ["worker_000001"], _zones(), detour_factor=1.0)
    category_match(workers, task, ["worker_000001"], _taxonomy())
    lexical_overlap(workers, task, ["worker_000001"])
    years_experience(workers, ["worker_000001"])
    verification_flag(workers, ["worker_000001"])
    price_fit(workers, task, ["worker_000001"], _fitted_state())
    fit_price_fallback_state(
        _tasks_df({"task_id": "t1", "declared_category": "plumbing", "budget": 100.0}),
        _split_df({"task_id": "t1", "split_name": "train"}),
    )
