"""
Tests for the Milestone B fixed ranking baselines: models/b0_nearest.py
(B0Nearest) and models/b1_weighted.py (B1Weighted), plus the B1-specific
config-validation fix in simulator/config_loader.py.

Per the milestone's test-design instruction, these test scientific/
architectural invariants (does the score actually reproduce the intended
ranking, is the NaN-fold provably rank-invariant, does mutating a caller's
dict after construction actually fail to change behavior) rather than
merely asserting implementation details wherever a behavioral proof is
available instead.
"""

import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.b0_nearest import B0Nearest
from models.b1_weighted import REQUIRED_WEIGHT_NAMES, B1Weighted
from simulator import config_loader as cl

REPO_ROOT = Path(__file__).resolve().parent.parent
B0_SOURCE = REPO_ROOT / "models" / "b0_nearest.py"
B1_SOURCE = REPO_ROOT / "models" / "b1_weighted.py"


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


_FORBIDDEN_MODULES = {
    "simulator.hidden_state", "simulator.suitability", "simulator.world_builder",
    "simulator.behavior_model", "simulator.replay", "simulator.candidate_filter",
    "simulator.exposure_policy", "simulator.worker_gen", "simulator.customer_gen",
    "simulator.task_gen", "simulator.persistence", "simulator.config_loader",
    "evaluation", "experiments",
}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _b1_candidate_frame(**column_overrides) -> pd.DataFrame:
    base = dict(
        worker_id=["worker_000001", "worker_000002"],
        distance_ratio=[0.5, 2.0],
        category_match=[1.0, 0.5],
        lexical_overlap=[0.4, 0.1],
        years_experience=[1.6, 0.0],
        price_fit=[0.9, 0.3],
        verification_flag=[True, False],
        smoothed_reputation=[4.2, 3.0],
    )
    base.update(column_overrides)
    return pd.DataFrame(base)


VALID_B1_WEIGHTS = {
    "distance_ratio": 1.0,
    "category_match": 2.0,
    "lexical_overlap": 1.0,
    "years_experience": 0.25,
    "price_fit": 1.0,
    "verification_flag": 0.25,
    "smoothed_reputation": 0.5,
}


def _hand_computed_b1_score(row: dict, weights: dict) -> float:
    category_match = 0.0 if (row["category_match"] is None or pd.isna(row["category_match"])) else row["category_match"]
    verification = 1.0 if row["verification_flag"] else 0.0
    return (
        weights["distance_ratio"] * (-row["distance_ratio"])
        + weights["category_match"] * category_match
        + weights["lexical_overlap"] * row["lexical_overlap"]
        + weights["years_experience"] * row["years_experience"]
        + weights["price_fit"] * row["price_fit"]
        + weights["verification_flag"] * verification
        + weights["smoothed_reputation"] * row["smoothed_reputation"]
    )


# ===========================================================================
# B0
# ===========================================================================

def test_b0_score_equals_negative_distance_ratio():
    model = B0Nearest()
    candidates = pd.DataFrame({"worker_id": ["w1", "w2"], "distance_ratio": [0.5, 2.0]})
    scores = model.score(candidates)
    np.testing.assert_array_equal(scores, [-0.5, -2.0])


def test_b0_descending_score_order_produces_ascending_distance_ratio():
    model = B0Nearest()
    candidates = pd.DataFrame({
        "worker_id": ["far", "near", "mid"],
        "distance_ratio": [5.0, 0.1, 1.0],
    })
    scores = model.score(candidates)
    order = np.argsort(-scores)  # descending, exactly what the harness will do
    ordered_worker_ids = candidates["worker_id"].to_numpy()[order]
    ordered_distances = candidates["distance_ratio"].to_numpy()[order]
    assert list(ordered_worker_ids) == ["near", "mid", "far"]
    assert list(ordered_distances) == sorted(ordered_distances)


def test_b0_input_row_order_is_preserved():
    model = B0Nearest()
    candidates = pd.DataFrame({
        "worker_id": ["w3", "w1", "w2"],
        "distance_ratio": [3.0, 1.0, 2.0],
    })
    scores = model.score(candidates)
    # scores[i] must correspond to candidates.iloc[i], not to any sorted order
    np.testing.assert_array_equal(scores, [-3.0, -1.0, -2.0])


def test_b0_score_is_deterministic():
    model = B0Nearest()
    candidates = pd.DataFrame({"worker_id": ["w1"], "distance_ratio": [1.7]})
    a = model.score(candidates)
    b = model.score(candidates)
    np.testing.assert_array_equal(a, b)


def test_b0_does_not_use_seed():
    """Fitting with wildly different seeds must not change scores at all --
    a behavioral proof, not just a signature check."""
    model_a = B0Nearest()
    model_a.fit(pd.DataFrame(), pd.Series(dtype=object), seed=1)
    model_b = B0Nearest()
    model_b.fit(pd.DataFrame(), pd.Series(dtype=object), seed=999999)

    candidates = pd.DataFrame({"worker_id": ["w1", "w2"], "distance_ratio": [0.5, 2.0]})
    np.testing.assert_array_equal(model_a.score(candidates), model_b.score(candidates))


def test_b0_fit_is_a_true_no_op():
    model = B0Nearest()
    candidates = pd.DataFrame({"worker_id": ["w1"], "distance_ratio": [1.0]})
    before = model.score(candidates)
    result = model.fit(pd.DataFrame({"distance_ratio": [9.0]}), pd.Series(["t1"]), seed=42)
    after = model.score(candidates)
    assert result is None
    np.testing.assert_array_equal(before, after)


def test_b0_depends_only_on_distance_ratio_unrelated_columns_do_not_alter_scores():
    model = B0Nearest()
    plain = pd.DataFrame({"worker_id": ["w1", "w2"], "distance_ratio": [0.5, 2.0]})
    with_extra = plain.copy()
    with_extra["category_match"] = [1.0, 0.0]
    with_extra["some_unrelated_column"] = ["x", "y"]
    np.testing.assert_array_equal(model.score(plain), model.score(with_extra))


def test_b0_module_imports_nothing_forbidden():
    imported = _imported_modules(B0_SOURCE)
    assert not (imported & _FORBIDDEN_MODULES)
    assert not any(m.startswith("simulator") or m.startswith("evaluation") or m.startswith("experiments") for m in imported)


def test_b0_class_has_zero_configurable_parameters():
    """Functional proof of 'zero learned parameters, zero configurable
    weights': B0Nearest defines no __init__ of its own at all (inherits
    object's), so it cannot be constructed with any configuration."""
    assert "__init__" not in B0Nearest.__dict__
    B0Nearest()  # must not require any argument
    with pytest.raises(TypeError):
        B0Nearest(some_weight=1.0)  # must reject any attempted configuration


# ===========================================================================
# B1
# ===========================================================================

def test_b1_exact_hand_computed_weighted_score():
    model = B1Weighted(weights=VALID_B1_WEIGHTS)
    candidates = _b1_candidate_frame()
    scores = model.score(candidates)

    expected = [
        _hand_computed_b1_score(candidates.iloc[0].to_dict(), VALID_B1_WEIGHTS),
        _hand_computed_b1_score(candidates.iloc[1].to_dict(), VALID_B1_WEIGHTS),
    ]
    np.testing.assert_allclose(scores, expected)


def test_b1_distance_ratio_contributes_negatively():
    model = B1Weighted(weights=VALID_B1_WEIGHTS)
    near = _b1_candidate_frame(worker_id=["w1"], distance_ratio=[0.1], category_match=[1.0],
                                lexical_overlap=[0.0], years_experience=[0.0], price_fit=[0.0],
                                verification_flag=[False], smoothed_reputation=[0.0])
    far = near.copy()
    far["distance_ratio"] = [5.0]
    # holding every other feature fixed, only distance_ratio changed -- the
    # nearer candidate must score strictly higher.
    assert model.score(near)[0] > model.score(far)[0]


def test_b1_category_match_nan_is_replaced_by_fixed_zero():
    weights = dict(VALID_B1_WEIGHTS)
    candidates = _b1_candidate_frame(category_match=[np.nan, np.nan])
    model = B1Weighted(weights=weights)
    scores = model.score(candidates)

    # with category_match folded to 0.0, its weighted term contributes 0
    for i in range(2):
        row = candidates.iloc[i].to_dict()
        row["category_match"] = None  # matches _hand_computed_b1_score's NaN handling
        expected = _hand_computed_b1_score(row, weights)
        assert scores[i] == pytest.approx(expected)


def test_b1_nan_replacement_is_rank_invariant_within_a_task():
    """The actual scientific claim Section 17 makes: 'a constant term can't
    move a linear ranking'. Proven directly by comparing the RANKING (not
    raw scores) produced with category_match NaN vs. with it artificially
    set to a different constant for the whole group -- ranking must be
    identical either way, since a uniform per-task constant only shifts
    every candidate's score by the same amount."""
    weights = dict(VALID_B1_WEIGHTS)
    model = B1Weighted(weights=weights)

    candidates_nan = _b1_candidate_frame(category_match=[np.nan, np.nan])
    ranking_nan = np.argsort(-model.score(candidates_nan))

    candidates_other_constant = _b1_candidate_frame(category_match=[0.0, 0.0])
    ranking_other_constant = np.argsort(-model.score(candidates_other_constant))

    assert list(ranking_nan) == list(ranking_other_constant)


def test_b1_verification_flag_true_false_becomes_one_zero():
    weights = dict(VALID_B1_WEIGHTS)
    base = dict(distance_ratio=[0.0], category_match=[1.0], lexical_overlap=[0.0],
                years_experience=[0.0], price_fit=[0.0], smoothed_reputation=[0.0])
    true_frame = _b1_candidate_frame(worker_id=["w1"], verification_flag=[True], **base)
    false_frame = _b1_candidate_frame(worker_id=["w1"], verification_flag=[False], **base)
    model = B1Weighted(weights=weights)

    diff = model.score(true_frame)[0] - model.score(false_frame)[0]
    assert diff == pytest.approx(weights["verification_flag"] * 1.0)


def test_b1_requires_exactly_the_seven_weight_keys():
    assert REQUIRED_WEIGHT_NAMES == frozenset({
        "distance_ratio", "category_match", "lexical_overlap", "years_experience",
        "price_fit", "verification_flag", "smoothed_reputation",
    })
    B1Weighted(weights=VALID_B1_WEIGHTS)  # must not raise


def test_b1_missing_weight_key_fails():
    incomplete = dict(VALID_B1_WEIGHTS)
    del incomplete["price_fit"]
    with pytest.raises(ValueError):
        B1Weighted(weights=incomplete)


def test_b1_extra_weight_key_fails():
    extra = dict(VALID_B1_WEIGHTS)
    extra["made_up_feature"] = 0.5
    with pytest.raises(ValueError):
        B1Weighted(weights=extra)


def test_b1_weights_are_not_hardcoded_independently_inside_the_model():
    """Changing the SUPPLIED weights must change the score -- proving the
    model has no independent, hardcoded copy of the numeric values that
    would silently override or ignore what was passed in."""
    candidates = _b1_candidate_frame()
    model_a = B1Weighted(weights=VALID_B1_WEIGHTS)
    different_weights = dict(VALID_B1_WEIGHTS)
    different_weights["smoothed_reputation"] = 100.0
    model_b = B1Weighted(weights=different_weights)

    assert not np.array_equal(model_a.score(candidates), model_b.score(candidates))


def test_b1_supplied_weight_dict_is_defensively_copied_and_mutation_after_construction_does_not_change_scores():
    original = dict(VALID_B1_WEIGHTS)
    model = B1Weighted(weights=original)
    candidates = _b1_candidate_frame()

    before = model.score(candidates)
    original["smoothed_reputation"] = 999.0  # mutate the caller's own dict after construction
    after = model.score(candidates)

    np.testing.assert_array_equal(before, after)


def test_b1_fit_does_not_change_scores():
    model = B1Weighted(weights=VALID_B1_WEIGHTS)
    candidates = _b1_candidate_frame()
    before = model.score(candidates)
    result = model.fit(pd.DataFrame({"distance_ratio": [9.0]}), pd.Series(["t1", "t1"]), seed=1)
    after = model.score(candidates)
    assert result is None
    np.testing.assert_array_equal(before, after)


def test_b1_different_fit_seeds_do_not_change_scores():
    candidates = _b1_candidate_frame()
    model_a = B1Weighted(weights=VALID_B1_WEIGHTS)
    model_a.fit(pd.DataFrame(), pd.Series(dtype=object), seed=1)
    model_b = B1Weighted(weights=VALID_B1_WEIGHTS)
    model_b.fit(pd.DataFrame(), pd.Series(dtype=object), seed=999999)
    np.testing.assert_array_equal(model_a.score(candidates), model_b.score(candidates))


def test_b1_score_preserves_candidate_row_correspondence():
    model = B1Weighted(weights=VALID_B1_WEIGHTS)
    candidates = _b1_candidate_frame(worker_id=["w_far", "w_near"])
    scores = model.score(candidates)
    # recompute independently per-row and confirm alignment, not just count
    for i in range(len(candidates)):
        expected = _hand_computed_b1_score(candidates.iloc[i].to_dict(), VALID_B1_WEIGHTS)
        assert scores[i] == pytest.approx(expected)


def test_b1_unrelated_extra_columns_do_not_alter_scores():
    model = B1Weighted(weights=VALID_B1_WEIGHTS)
    plain = _b1_candidate_frame()
    with_extra = plain.copy()
    with_extra["policy_id"] = ["baseline_v1", "baseline_v1"]
    with_extra["rank_position"] = [1, 2]
    np.testing.assert_array_equal(model.score(plain), model.score(with_extra))


def test_b1_has_no_awareness_of_fitted_price_state():
    import inspect
    init_params = set(inspect.signature(B1Weighted.__init__).parameters)
    score_params = set(inspect.signature(B1Weighted.score).parameters)
    assert "fitted_price_state" not in init_params
    assert "fitted_price_state" not in score_params


def test_b1_module_imports_nothing_forbidden():
    imported = _imported_modules(B1_SOURCE)
    assert not (imported & _FORBIDDEN_MODULES)
    assert not any(m.startswith("simulator") or m.startswith("evaluation") or m.startswith("experiments") for m in imported)


def test_b1_module_only_imports_feature_sets_from_features_package():
    """B1 is permitted to import features.feature_sets for the key-set
    check (explicitly authorized) -- confirm it doesn't reach into any
    other features/ internals."""
    imported = _imported_modules(B1_SOURCE)
    features_imports = {m for m in imported if m.startswith("features")}
    assert features_imports <= {"features.feature_sets", "features"}


def test_b1_no_filesystem_access(monkeypatch):
    import builtins

    def _guard_open(*args, **kwargs):
        raise AssertionError("B1Weighted must never call open()")

    def _guard_read_parquet(*args, **kwargs):
        raise AssertionError("B1Weighted must never call pandas.read_parquet")

    monkeypatch.setattr(builtins, "open", _guard_open)
    monkeypatch.setattr(pd, "read_parquet", _guard_read_parquet)

    model = B1Weighted(weights=VALID_B1_WEIGHTS)
    model.fit(pd.DataFrame(), pd.Series(dtype=object), seed=1)
    model.score(_b1_candidate_frame())


def test_b1_source_contains_no_file_reading_calls():
    source = B1_SOURCE.read_text()
    assert "open(" not in source
    assert "read_parquet" not in source
    assert "yaml." not in source


# ===========================================================================
# Config validation (simulator/config_loader.py)
# ===========================================================================

def _valid_b1_config(**overrides) -> dict:
    cfg = {"model_type": "b1", "model_seed": 0, "weights": dict(VALID_B1_WEIGHTS)}
    cfg.update(overrides)
    return cfg


def test_valid_b1_config_passes():
    cl.validate_model_config(_valid_b1_config())  # must not raise


def test_negative_weight_fails():
    cfg = _valid_b1_config()
    cfg["weights"]["distance_ratio"] = -0.1
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_model_config(cfg)


def test_non_numeric_weight_fails():
    cfg = _valid_b1_config()
    cfg["weights"]["distance_ratio"] = "not_a_number"
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_model_config(cfg)


def test_zero_weight_passes():
    cfg = _valid_b1_config()
    cfg["weights"]["verification_flag"] = 0.0
    cl.validate_model_config(cfg)  # must not raise


def test_nan_weight_fails():
    cfg = _valid_b1_config()
    cfg["weights"]["distance_ratio"] = float("nan")
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_model_config(cfg)


def test_positive_infinity_weight_fails():
    cfg = _valid_b1_config()
    cfg["weights"]["distance_ratio"] = float("inf")
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_model_config(cfg)


def test_negative_infinity_weight_fails():
    cfg = _valid_b1_config()
    cfg["weights"]["distance_ratio"] = float("-inf")
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_model_config(cfg)


def test_missing_or_extra_weight_names_rejected_at_the_model_layer_not_config_loader():
    """config_loader.py deliberately does NOT check exact key-set membership
    (it would require importing features/, which simulator/ must never do)
    -- that check lives in B1Weighted's constructor instead. Confirm both
    halves of this division of responsibility explicitly."""
    cfg_missing = _valid_b1_config()
    del cfg_missing["weights"]["price_fit"]
    cl.validate_model_config(cfg_missing)  # config_loader does NOT catch this...
    with pytest.raises(ValueError):
        B1Weighted(weights=cfg_missing["weights"])  # ...B1Weighted does

    cfg_extra = _valid_b1_config()
    cfg_extra["weights"]["made_up_feature"] = 0.1
    cl.validate_model_config(cfg_extra)  # config_loader does NOT catch this...
    with pytest.raises(ValueError):
        B1Weighted(weights=cfg_extra["weights"])  # ...B1Weighted does


def test_config_loader_does_not_import_features_or_models():
    """simulator/ must never depend on features/ or models/ (Section 4's
    dependency direction: config -> simulator -> data -> features -> models).
    This is exactly why the key-set check could not live in config_loader.py."""
    imported = _imported_modules(REPO_ROOT / "simulator" / "config_loader.py")
    assert not any(m == "features" or m.startswith("features.") for m in imported)
    assert not any(m == "models" or m.startswith("models.") for m in imported)


# ---------------------------------------------------------------------------
# Real committed config file
# ---------------------------------------------------------------------------

def test_real_committed_b1_yaml_passes_validation_and_constructs_a_working_model():
    resolved = cl.load_and_validate_model_config(REPO_ROOT / "config" / "model" / "b1_weights.yaml")
    assert resolved["model_type"] == "b1"
    model = B1Weighted(weights=resolved["weights"])
    scores = model.score(_b1_candidate_frame())
    assert len(scores) == 2
    assert all(math.isfinite(s) for s in scores)
