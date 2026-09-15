"""
Tests for models/reward_funnel_depth.py (FunnelDepthRewardModel,
FunnelDepthDiagnostics) -- T1, the graded/ordinal funnel-depth reward model
(Target/Reward Design milestone).

Mirrors tests/test_reward_model.py's Tier-A structure (hand-built M10_HISTORY
-shaped feature frames, no world generation) since this class is a
deliberate structural sibling of BookingRewardModel, differing only in its
fit/predict contract (module docstring's own "WHY A SEPARATE CLASS"
section).

Core thesis under test: satisfies the same design-matrix preprocessing
convention (category_match NaN-fill, float casts); fits multinomial
LogisticRegression over the raw observed funnel_depth values; predict_proba
returns E[funnel_depth]/4 in [0, 1], never a class-membership probability;
model_seed is genuinely threaded to the underlying LogisticRegression;
the single-(depth-)class training fallback is deterministic and uses no
invented weighting; scores are computed only from M10_HISTORY features
(worker_id/task_id/hidden fields never affect the score); and
FunnelDepthDiagnostics reports multiclass log-loss + expected-depth MAE/MSE,
never a binary log-loss/Brier (which would be meaningless here).
"""

import ast
import inspect
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features.feature_sets import FEATURE_SETS
from models.reward_funnel_depth import (
    MAX_FUNNEL_DEPTH,
    T1_MAX_ITER,
    M10_HISTORY_FEATURE_NAMES,
    FunnelDepthDiagnostics,
    FunnelDepthRewardModel,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_SOURCE = REPO_ROOT / "models" / "reward_funnel_depth.py"

_FORBIDDEN_TERMS = (
    "true_competence", "true_reliability", "true_specialization_vector", "bio_quality_noise",
    "true_task_type", "true_requirement_vector", "true_difficulty",
    "customer_type", "price_sensitivity", "trust_sensitivity", "comparison_thoroughness",
    "suitability", "hidden_state", "hidden_worker", "hidden_customer",
    "exposure_rank", "rank_position", "propensity",
)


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


# ===========================================================================
# 1. Import / feature-set fidelity / leakage
# ===========================================================================

def test_imports_successfully():
    model = FunnelDepthRewardModel()
    assert model is not None


def test_imports_no_forbidden_modules():
    imported = _imported_modules(MODEL_SOURCE)
    forbidden_prefixes = ("simulator", "evaluation", "experiments")
    hit = {m for m in imported if m.split(".")[0] in forbidden_prefixes}
    assert not hit, f"models/reward_funnel_depth.py imports forbidden module(s): {hit}"


def test_source_never_references_hidden_state_or_forbidden_fields():
    source = MODEL_SOURCE.read_text()
    for term in _FORBIDDEN_TERMS:
        assert term not in source, f"models/reward_funnel_depth.py references forbidden term {term!r}"


def test_feature_names_come_from_feature_sets_not_a_hard_coded_list():
    assert M10_HISTORY_FEATURE_NAMES == tuple(FEATURE_SETS["M10_HISTORY"])
    assert len(M10_HISTORY_FEATURE_NAMES) == 9


def test_max_funnel_depth_is_four():
    assert MAX_FUNNEL_DEPTH == 4


# ===========================================================================
# T1 Convergence Validation milestone: max_iter fix
# ===========================================================================

def test_t1_max_iter_constant_is_five_hundred():
    """The exact value selected by this milestone's own read-only
    convergence diagnostic (100 -> 0/20 worlds converged; 200 -> 12/20;
    500 -> 20/20, max observed iterations 307) -- never re-tuned here."""
    assert T1_MAX_ITER == 500


def test_fitted_model_uses_t1_max_iter_not_library_default():
    features, depths = _large_synthetic_frame(n=80, seed=1)
    model = FunnelDepthRewardModel()
    model.fit(features, depths, seed=1)
    assert model._model.get_params()["max_iter"] == T1_MAX_ITER
    assert model._model.get_params()["max_iter"] != 100  # sklearn's own library default, previously relied on implicitly


def test_c_remains_one_point_zero():
    features, depths = _large_synthetic_frame(n=80, seed=1)
    model = FunnelDepthRewardModel()
    model.fit(features, depths, seed=1)
    assert model._model.get_params()["C"] == pytest.approx(1.0)


def test_solver_remains_the_sklearn_default_lbfgs():
    """Never explicitly set by this class (module docstring: 'never set
    explicitly here') -- confirms the fix did not silently also change the
    solver."""
    features, depths = _large_synthetic_frame(n=80, seed=1)
    model = FunnelDepthRewardModel()
    model.fit(features, depths, seed=1)
    assert model._model.get_params()["solver"] == "lbfgs"


def test_fit_source_sets_max_iter_only_alongside_c_and_random_state():
    """Source-inspection guard: the LogisticRegression(...) construction
    call must name exactly C, random_state, max_iter -- never a fourth
    parameter this milestone did not authorize (e.g. solver, tol, penalty,
    class_weight)."""
    source = inspect.getsource(FunnelDepthRewardModel.fit)
    call_line = next(line for line in source.splitlines() if "LogisticRegression(" in line)
    assert "C=" in call_line and "random_state=" in call_line and "max_iter=" in call_line
    for forbidden in ("solver=", "tol=", "penalty=", "class_weight="):
        assert forbidden not in call_line, f"fit() unexpectedly sets {forbidden} -- out of this milestone's scope"


def _real_scale_synthetic_frame(n: int = 450, seed: int = 0):
    """Mirrors the real canonical world's own train-population scale
    (~350-530 rows across the 20 canonical worlds, per this milestone's
    own convergence_diagnostic.csv) -- large enough to actually exercise
    the same convergence behavior the real pipeline hits, unlike the
    smaller n=80-120 frames used by tests above (which converge trivially
    regardless of max_iter and would not have caught the original defect)."""
    return _large_synthetic_frame(n=n, seed=seed)


def test_fit_on_a_realistic_real_scale_frame_emits_no_convergence_warning():
    features, depths = _real_scale_synthetic_frame(n=450, seed=42)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = FunnelDepthRewardModel()
        model.fit(features, depths, seed=0)
    conv_warnings = [w for w in caught if "converge" in str(w.message).lower()]
    assert conv_warnings == [], f"unexpected convergence warning(s): {[str(w.message) for w in conv_warnings]}"
    assert model._model.n_iter_[0] < T1_MAX_ITER


def test_score_preserves_input_row_order_even_when_reversed():
    features, depths = _large_synthetic_frame(n=80, seed=11)
    model = FunnelDepthRewardModel()
    model.fit(features, depths, seed=1)

    reversed_features = features.iloc[::-1].reset_index(drop=True)
    forward_scores = model.predict_proba(features)
    reversed_scores = model.predict_proba(reversed_features)
    np.testing.assert_array_equal(forward_scores, reversed_scores[::-1])


def test_all_five_funnel_depth_classes_can_be_fit_together():
    rows = []
    depths = []
    rng = np.random.default_rng(0)
    for depth in range(5):
        for _ in range(30):
            rows.append(_feature_row(distance_ratio=float(rng.uniform(0.0, 1.0))))
            depths.append(float(depth))
    features = _feature_frame(rows)
    model = FunnelDepthRewardModel()
    diagnostics = model.fit(features, pd.Series(depths), seed=1)
    assert set(diagnostics.class_counts.keys()) == {0, 1, 2, 3, 4}
    assert set(model._model.classes_.tolist()) == {0.0, 1.0, 2.0, 3.0, 4.0}
    scores = model.predict_proba(features)
    assert np.all(np.isfinite(scores)) and np.all(scores >= 0.0) and np.all(scores <= 1.0)


# ===========================================================================
# Tier A: FunnelDepthRewardModel direct tests
# ===========================================================================

def _feature_row(**overrides) -> dict:
    base = dict(
        distance_ratio=0.3, category_match=1.0, lexical_overlap=0.2,
        years_experience=1.5, price_fit=0.8, verification_flag=True, smoothed_reputation=3.5,
        completion_rate=0.5, contact_booking_conversion=0.5,
    )
    base.update(overrides)
    return base


def _feature_frame(rows: list) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _large_synthetic_frame(n: int = 100, seed: int = 0):
    """Rows + depths covering all 5 funnel_depth classes, large enough for
    a genuinely non-degenerate multinomial fit."""
    rng = np.random.default_rng(seed)
    rows, depths = [], []
    for i in range(n):
        dr = float(rng.uniform(0.0, 1.0))
        cr = float(rng.uniform(0.0, 1.0))
        # Lower distance_ratio + higher completion_rate -> deeper funnel, on average.
        expected = 4.0 * (1.0 - dr) * 0.5 + 4.0 * cr * 0.5
        depth = int(np.clip(round(expected + rng.normal(0, 1.0)), 0, 4))
        rows.append(_feature_row(distance_ratio=dr, completion_rate=cr))
        depths.append(float(depth))
    return _feature_frame(rows), pd.Series(depths)


def test_fit_returns_diagnostics_and_predict_proba_in_unit_interval():
    features, depths = _large_synthetic_frame(n=80, seed=1)
    model = FunnelDepthRewardModel()
    diagnostics = model.fit(features, depths, seed=1)
    assert isinstance(diagnostics, FunnelDepthDiagnostics)
    assert diagnostics.row_count == 80
    assert np.isfinite(diagnostics.multiclass_log_loss)
    assert np.isfinite(diagnostics.expected_depth_mae)
    assert np.isfinite(diagnostics.expected_depth_mse)

    predicted = model.predict_proba(features)
    assert len(predicted) == 80
    assert np.all(predicted >= 0.0) and np.all(predicted <= 1.0)


def test_predict_proba_before_fit_raises():
    model = FunnelDepthRewardModel()
    with pytest.raises(RuntimeError, match="call fit"):
        model.predict_proba(_feature_frame([_feature_row()]))


def test_fit_on_empty_data_raises():
    model = FunnelDepthRewardModel()
    empty = pd.DataFrame(columns=list(M10_HISTORY_FEATURE_NAMES))
    with pytest.raises(ValueError, match="zero training rows"):
        model.fit(empty, pd.Series([], dtype=float), seed=1)


def test_fit_mismatched_lengths_raises():
    model = FunnelDepthRewardModel()
    features = _feature_frame([_feature_row()])
    with pytest.raises(ValueError, match="row"):
        model.fit(features, pd.Series([1.0, 0.0]), seed=1)


def test_fit_rejects_out_of_range_depth_values():
    model = FunnelDepthRewardModel()
    features = _feature_frame([_feature_row(), _feature_row()])
    with pytest.raises(ValueError, match="funnel_depth"):
        model.fit(features, pd.Series([1.0, 5.0]), seed=1)


def test_fit_rejects_non_integer_depth_values():
    model = FunnelDepthRewardModel()
    features = _feature_frame([_feature_row(), _feature_row()])
    with pytest.raises(ValueError, match="funnel_depth"):
        model.fit(features, pd.Series([1.0, 2.5]), seed=1)


def test_category_match_nan_is_filled_not_dropped():
    features, depths = _large_synthetic_frame(n=40, seed=2)
    features_with_nan = features.copy()
    features_with_nan.loc[0, "category_match"] = np.nan
    model = FunnelDepthRewardModel()
    model.fit(features_with_nan, depths, seed=1)
    predicted = model.predict_proba(_feature_frame([_feature_row(category_match=np.nan)]))
    assert np.isfinite(predicted).all()


def test_deterministic_seed_behavior():
    features, depths = _large_synthetic_frame(n=60, seed=3)
    model_a = FunnelDepthRewardModel()
    model_a.fit(features, depths, seed=42)
    model_b = FunnelDepthRewardModel()
    model_b.fit(features, depths, seed=42)
    np.testing.assert_array_equal(model_a.predict_proba(features), model_b.predict_proba(features))


def test_model_seed_is_passed_to_the_underlying_logistic_regression():
    features, depths = _large_synthetic_frame(n=40, seed=4)
    model = FunnelDepthRewardModel()
    model.fit(features, depths, seed=777)
    assert model._model.get_params()["random_state"] == 777


def test_expected_depth_score_is_meaningfully_non_constant_with_real_signal():
    features, depths = _large_synthetic_frame(n=120, seed=5)
    model = FunnelDepthRewardModel()
    model.fit(features, depths, seed=1)
    scores = model.predict_proba(features)
    assert len(set(np.round(scores, 6))) > 1


# --- Single-(depth-)class fallback -------------------------------------

def test_single_class_training_falls_back_to_constant_normalized_depth():
    rows = [_feature_row(distance_ratio=0.1), _feature_row(distance_ratio=0.9)]
    features = _feature_frame(rows)
    model = FunnelDepthRewardModel()
    diagnostics = model.fit(features, pd.Series([2.0, 2.0]), seed=1)
    assert diagnostics.class_counts == {2: 2}
    predicted = model.predict_proba(_feature_frame([_feature_row(distance_ratio=0.5)]))
    assert predicted[0] == pytest.approx(2.0 / MAX_FUNNEL_DEPTH)
    assert model._model is None


def test_single_class_fallback_at_depth_zero_and_four():
    for depth in (0.0, 4.0):
        rows = [_feature_row(distance_ratio=0.1), _feature_row(distance_ratio=0.9)]
        model = FunnelDepthRewardModel()
        model.fit(_feature_frame(rows), pd.Series([depth, depth]), seed=1)
        predicted = model.predict_proba(_feature_frame([_feature_row(distance_ratio=0.5)]))
        assert predicted[0] == pytest.approx(depth / MAX_FUNNEL_DEPTH)


def test_single_class_fallback_scores_are_finite_and_deterministic():
    rows = [_feature_row(distance_ratio=0.1), _feature_row(distance_ratio=0.9)]
    model_a = FunnelDepthRewardModel()
    model_a.fit(_feature_frame(rows), pd.Series([3.0, 3.0]), seed=1)
    model_b = FunnelDepthRewardModel()
    model_b.fit(_feature_frame(rows), pd.Series([3.0, 3.0]), seed=999)  # different seed -- fallback ignores it
    candidates = _feature_frame([_feature_row(distance_ratio=0.5)])
    scores_a, scores_b = model_a.predict_proba(candidates), model_b.predict_proba(candidates)
    assert np.all(np.isfinite(scores_a))
    np.testing.assert_array_equal(scores_a, scores_b)


# --- Forbidden/hidden fields never affect the score ----------------------

def test_worker_and_task_id_never_affect_the_score():
    features, depths = _large_synthetic_frame(n=40, seed=6)
    model = FunnelDepthRewardModel()
    model.fit(features, depths, seed=1)

    row1 = _feature_row(distance_ratio=0.5)
    row1_frame = _feature_frame([row1])
    row1_frame["task_id"] = "zzz"
    row1_frame["worker_id"] = "totally_different_id"

    row2_frame = _feature_frame([_feature_row(distance_ratio=0.5)])
    row2_frame["task_id"] = "aaa"
    row2_frame["worker_id"] = "another_id"

    assert model.predict_proba(row1_frame)[0] == pytest.approx(model.predict_proba(row2_frame)[0])


# --- Diagnostics are multiclass, never binary log-loss/Brier -------------

def test_diagnostics_has_no_binary_positive_rate_or_brier_fields():
    features, depths = _large_synthetic_frame(n=60, seed=7)
    model = FunnelDepthRewardModel()
    diagnostics = model.fit(features, depths, seed=1)
    assert not hasattr(diagnostics, "positive_rate")
    assert not hasattr(diagnostics, "brier_score")
    assert not hasattr(diagnostics, "log_loss")  # binary log_loss name -- this is multiclass_log_loss instead
    assert hasattr(diagnostics, "multiclass_log_loss")


def test_evaluate_on_held_out_frame_uses_fitted_model_without_refitting():
    train_features, train_depths = _large_synthetic_frame(n=80, seed=8)
    model = FunnelDepthRewardModel()
    model.fit(train_features, train_depths, seed=1)

    held_out_features, held_out_depths = _large_synthetic_frame(n=30, seed=9)
    diagnostics = model.evaluate(held_out_features, held_out_depths)
    assert diagnostics.row_count == 30
    assert np.isfinite(diagnostics.expected_depth_mae)


def test_evaluate_before_fit_raises():
    model = FunnelDepthRewardModel()
    with pytest.raises(RuntimeError, match="call fit"):
        model.evaluate(_feature_frame([_feature_row()]), pd.Series([1.0]))


# --- Missing feature columns fail clearly --------------------------------

@pytest.mark.parametrize("missing_col", list(M10_HISTORY_FEATURE_NAMES))
def test_fit_with_missing_each_feature_column_individually_raises_clearly(missing_col):
    features, depths = _large_synthetic_frame(n=20, seed=10)
    features = features.drop(columns=[missing_col])
    model = FunnelDepthRewardModel()
    with pytest.raises(KeyError):
        model.fit(features, depths, seed=1)


def test_predict_proba_signature_matches_booking_reward_model_convention():
    """Same method name as BookingRewardModel.predict_proba (module
    docstring's own naming-parity rationale), same single positional arg."""
    model = FunnelDepthRewardModel()
    params = list(inspect.signature(model.predict_proba).parameters)
    assert params == ["features"]
