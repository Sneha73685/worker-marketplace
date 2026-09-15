"""
Tests for experiments/observable_oracle.py (ObservableInformationOracle,
feature_identity_diagnostics) -- the M12 Observable Oracle Gap milestone's
nonparametric conditional-expectation ceiling estimator.

Mirrors tests/test_reward_model.py's Tier-A structure (hand-built
M10_HISTORY-shaped feature frames, no world generation).

Core thesis under test: uses only M10_HISTORY feature fields, never a
forbidden/hidden field; deterministic given fixed inputs; identical
observable feature vectors receive identical predictions (the
"indistinguishable candidates" property this milestone's own diagnostics
depend on); k is computed from n_train alone, never tuned; single-class
fallback mirrors BookingRewardModel's own discipline; the module never
imports simulator/ or anything that could read hidden state or future
outcomes; and produces scores directly usable by the existing, unmodified
evaluation.harness.rank_candidates seam.
"""

import ast
import inspect
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.harness import rank_candidates, ranking_worker_ids
from experiments.observable_oracle import (
    M10_HISTORY_FEATURE_NAMES,
    ObservableInformationOracle,
    _design_matrix,
    feature_identity_diagnostics,
)
from features.feature_sets import FEATURE_SETS

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_SOURCE = REPO_ROOT / "experiments" / "observable_oracle.py"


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
# 1/2. Only allowed feature fields; no forbidden fields; no simulator import
# ===========================================================================

def test_feature_names_come_from_feature_sets_not_a_hard_coded_list():
    assert M10_HISTORY_FEATURE_NAMES == tuple(FEATURE_SETS["M10_HISTORY"])
    assert len(M10_HISTORY_FEATURE_NAMES) == 9


def test_imports_no_forbidden_modules():
    imported = _imported_modules(MODULE_SOURCE)
    forbidden_prefixes = ("simulator",)
    hit = {m for m in imported if m.split(".")[0] in forbidden_prefixes}
    assert not hit, f"experiments/observable_oracle.py imports forbidden module(s): {hit}"


def test_source_never_references_hidden_state_or_forbidden_fields():
    """Inspects only the actual function/method bodies (never the module
    docstring, which legitimately DISCUSSES the forbidden hidden fields in
    prose to explain why they're excluded) -- mirrors tests/
    test_reward_model.py's own docstring-vs-code distinction exactly."""
    forbidden_terms = (
        "true_competence", "true_reliability", "true_specialization_vector", "bio_quality_noise",
        "true_task_type", "true_requirement_vector", "true_difficulty",
        "customer_type", "price_sensitivity", "trust_sensitivity", "comparison_thoroughness",
        "suitability", "hidden_state", "hidden_worker", "hidden_customer",
        "exposure_rank", "rank_position", "propensity",
    )
    for func in (
        _design_matrix,
        ObservableInformationOracle.__init__, ObservableInformationOracle.fit, ObservableInformationOracle.predict_proba,
        feature_identity_diagnostics,
    ):
        source = inspect.getsource(func)
        for term in forbidden_terms:
            assert term not in source, f"{func.__qualname__} source references forbidden term {term!r}"


def test_module_does_not_import_reward_training_data_or_run_single():
    """Data/feature construction stays entirely external -- this module only
    consumes already-built frames, exactly like models/reward_booking.py's
    own discipline."""
    imported = _imported_modules(MODULE_SOURCE)
    assert not any("reward_training_data" in m or "run_single" in m for m in imported)


# ===========================================================================
# Tier A: ObservableInformationOracle direct tests
# ===========================================================================

def _feature_row(**overrides) -> dict:
    base = dict(
        distance_ratio=0.3, category_match=1.0, lexical_overlap=0.0,
        years_experience=1.5, price_fit=0.8, verification_flag=True, smoothed_reputation=3.5,
        completion_rate=0.5, contact_booking_conversion=0.5,
    )
    base.update(overrides)
    return base


def _feature_frame(rows: list) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _large_synthetic_frame(n: int = 100, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows, rewards = [], []
    for i in range(n):
        dr = float(rng.uniform(0.0, 1.0))
        cr = float(rng.uniform(0.0, 1.0))
        p = 0.1 + 0.6 * (1.0 - dr) * cr
        reward = 1.0 if rng.random() < p else 0.0
        rows.append(_feature_row(distance_ratio=dr, completion_rate=cr))
        rewards.append(reward)
    return _feature_frame(rows), pd.Series(rewards)


# --- 3. no test outcomes enter training (structural) ------------------------

def test_predict_proba_never_reads_or_needs_a_reward_argument():
    """predict_proba's signature takes only features -- it structurally
    cannot read a label/outcome for the rows it scores."""
    oracle = ObservableInformationOracle()
    params = list(inspect.signature(oracle.predict_proba).parameters)
    assert params == ["features"]


def test_fit_signature_is_train_features_and_train_rewards_only():
    oracle = ObservableInformationOracle()
    params = list(inspect.signature(oracle.fit).parameters)
    assert params == ["train_features", "train_rewards"]


# --- 4/5. deterministic ranking / predictions -------------------------------

def test_predict_proba_is_deterministic():
    features, rewards = _large_synthetic_frame(n=60, seed=1)
    oracle_a = ObservableInformationOracle()
    oracle_a.fit(features, rewards)
    oracle_b = ObservableInformationOracle()
    oracle_b.fit(features, rewards)
    np.testing.assert_array_equal(oracle_a.predict_proba(features), oracle_b.predict_proba(features))


def test_scores_produce_a_deterministic_ranking_via_rank_candidates():
    features, rewards = _large_synthetic_frame(n=40, seed=2)
    oracle = ObservableInformationOracle()
    oracle.fit(features, rewards)
    scores = oracle.predict_proba(features)
    frame = pd.DataFrame({
        "task_id": ["t1"] * len(features), "worker_id": [f"w{i}" for i in range(len(features))], "score": scores,
    })
    result_a = rank_candidates(frame, top_n=8)
    result_b = rank_candidates(frame, top_n=8)
    assert ranking_worker_ids(result_a.task_rankings[0].full_ranking) == ranking_worker_ids(result_b.task_rankings[0].full_ranking)


# --- 6. identical observable vectors remain tied except for worker_id ------

def test_identical_feature_vectors_receive_identical_predictions():
    features, rewards = _large_synthetic_frame(n=50, seed=3)
    oracle = ObservableInformationOracle()
    oracle.fit(features, rewards)

    twin_a = _feature_row(distance_ratio=0.42, completion_rate=0.7)
    twin_b = _feature_row(distance_ratio=0.42, completion_rate=0.7)  # bit-identical feature values
    scores = oracle.predict_proba(_feature_frame([twin_a, twin_b]))
    assert scores[0] == pytest.approx(scores[1])


def test_feature_identity_diagnostics_detects_tied_candidates():
    rows = [
        _feature_row(distance_ratio=0.5), _feature_row(distance_ratio=0.5),  # tied pair
        _feature_row(distance_ratio=0.9),  # distinct
    ]
    diag = feature_identity_diagnostics(_feature_frame(rows))
    assert diag["n_candidates"] == 3
    assert diag["n_distinct_vectors"] == 2
    assert diag["n_tied_candidates"] == 2
    assert diag["fraction_tied"] == pytest.approx(2 / 3)


def test_feature_identity_diagnostics_all_distinct_reports_zero_tied():
    rows = [_feature_row(distance_ratio=x) for x in (0.1, 0.2, 0.3)]
    diag = feature_identity_diagnostics(_feature_frame(rows))
    assert diag["n_tied_candidates"] == 0
    assert diag["fraction_tied"] == pytest.approx(0.0)


def test_feature_identity_diagnostics_empty_frame():
    diag = feature_identity_diagnostics(_feature_frame([]))
    assert diag["n_candidates"] == 0
    assert diag["n_distinct_vectors"] == 0


# --- k computed from n_train alone, never tuned -----------------------------

def test_k_equals_round_sqrt_n_train():
    features, rewards = _large_synthetic_frame(n=64, seed=4)
    oracle = ObservableInformationOracle()
    oracle.fit(features, rewards)
    assert oracle._k == round(math.sqrt(64))


def test_k_clamped_to_n_train_when_n_is_small():
    rows = [_feature_row(distance_ratio=0.1), _feature_row(distance_ratio=0.9), _feature_row(distance_ratio=0.5)]
    rewards = pd.Series([1.0, 0.0, 1.0])
    oracle = ObservableInformationOracle()
    oracle.fit(_feature_frame(rows), rewards)
    assert oracle._k <= 3


# --- Single-class fallback ---------------------------------------------------

def test_single_class_training_falls_back_to_constant():
    rows = [_feature_row(distance_ratio=0.1), _feature_row(distance_ratio=0.9)]
    oracle = ObservableInformationOracle()
    oracle.fit(_feature_frame(rows), pd.Series([1.0, 1.0]))
    predicted = oracle.predict_proba(_feature_frame([_feature_row(distance_ratio=0.5)]))
    assert predicted[0] == pytest.approx(1.0)
    assert oracle._model is None


def test_all_negative_single_class_falls_back_to_zero():
    rows = [_feature_row(distance_ratio=0.1), _feature_row(distance_ratio=0.9)]
    oracle = ObservableInformationOracle()
    oracle.fit(_feature_frame(rows), pd.Series([0.0, 0.0]))
    predicted = oracle.predict_proba(_feature_frame([_feature_row(distance_ratio=0.5)]))
    assert predicted[0] == pytest.approx(0.0)


# --- Basic contract ----------------------------------------------------------

def test_predict_proba_before_fit_raises():
    oracle = ObservableInformationOracle()
    with pytest.raises(RuntimeError):
        oracle.predict_proba(_feature_frame([_feature_row()]))


def test_fit_on_zero_rows_raises():
    oracle = ObservableInformationOracle()
    with pytest.raises(ValueError):
        oracle.fit(_feature_frame([]).reindex(columns=list(M10_HISTORY_FEATURE_NAMES)), pd.Series([], dtype=float))


def test_fit_rejects_non_binary_rewards():
    rows = [_feature_row(), _feature_row(distance_ratio=0.9)]
    oracle = ObservableInformationOracle()
    with pytest.raises(ValueError):
        oracle.fit(_feature_frame(rows), pd.Series([1.0, 0.5]))


def test_scores_are_finite_and_bounded_in_unit_interval():
    features, rewards = _large_synthetic_frame(n=60, seed=5)
    oracle = ObservableInformationOracle()
    oracle.fit(features, rewards)
    scores = oracle.predict_proba(features)
    assert np.all(np.isfinite(scores))
    assert np.all(scores >= 0.0) and np.all(scores <= 1.0)


def test_worker_and_task_id_columns_never_affect_the_score():
    features, rewards = _large_synthetic_frame(n=40, seed=6)
    oracle = ObservableInformationOracle()
    oracle.fit(features, rewards)

    row1 = _feature_frame([_feature_row(distance_ratio=0.5)])
    row1["task_id"] = "zzz"
    row1["worker_id"] = "totally_different"
    row2 = _feature_frame([_feature_row(distance_ratio=0.5)])
    row2["task_id"] = "aaa"
    row2["worker_id"] = "another"
    assert oracle.predict_proba(row1)[0] == pytest.approx(oracle.predict_proba(row2)[0])
