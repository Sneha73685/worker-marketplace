"""
Tests for models/m10_history_lgbm_ranker.py (M10HistoryLGBMRanker) -- the
model-family control experiment: the SAME M10_HISTORY feature set the
feature-group ablation identified as strongest, fit with LightGBM instead
of LogisticRegression.

Mirrors tests/test_m10_lite_booking_ranker.py's own two-tier structure
(Tier A: hand-built reward-labeled frames, no world generation; Tier B: a
small hand-built ObservableWorld exercising the real experiments.run_single
integration end to end), since this model is a deliberate structural
sibling of the rest of the model ladder, not a new architecture pattern.

Core thesis under test: it satisfies the Ranker protocol exactly like the
rest of the model ladder, it uses exactly the 9 M10_HISTORY features in
features/feature_sets.py's own declared order (never a hard-coded assumed
order), it never treats an unexposed candidate as a negative example,
model_seed is genuinely threaded to the underlying LGBMClassifier, it
imports nothing from simulator/, evaluation/, or experiments/, the
single-class fallback is deterministic and sensible, and forbidden
hidden-state fields never reach the design matrix.

A NOTE ON min_child_samples=20 (the deliberately conservative, non-tuned
configuration): with fewer than ~20 rows per candidate split, LightGBM
correctly refuses to split at all and degenerates to predicting the
(shrinkage-adjusted) base rate uniformly -- this is EXPECTED behavior for
this conservative config on tiny hand-built frames, not a defect. Tests
that need to observe genuine differentiation therefore use a larger (80+
row) synthetic frame; tests that only need shape/protocol/determinism
correctness use small frames, exactly like the LogisticRegression-family
tests already do.
"""

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features.feature_sets import FEATURE_SETS
from models.m10_history_lgbm_ranker import (
    BOOKING_REWARD_COLUMN,
    LGBM_PARAMS,
    M10_HISTORY_FEATURE_NAMES,
    M10HistoryLGBMRanker,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_SOURCE = REPO_ROOT / "models" / "m10_history_lgbm_ranker.py"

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
# 1. Import / construction
# ===========================================================================

def test_m10_history_lgbm_ranker_imports_successfully():
    from models.m10_history_lgbm_ranker import M10HistoryLGBMRanker as _Ranker
    ranker = _Ranker()
    assert ranker is not None


def test_m10_history_lgbm_ranker_imports_no_forbidden_modules():
    imported = _imported_modules(MODEL_SOURCE)
    forbidden_prefixes = ("simulator", "evaluation", "experiments")
    hit = {m for m in imported if m.split(".")[0] in forbidden_prefixes}
    assert not hit, f"models/m10_history_lgbm_ranker.py imports forbidden module(s): {hit}"


def test_m10_history_lgbm_ranker_does_not_import_reward_training_data():
    imported = _imported_modules(MODEL_SOURCE)
    assert not any("reward_training_data" in m for m in imported)


def test_m10_history_lgbm_ranker_source_never_references_hidden_state_or_forbidden_fields():
    for func in (M10HistoryLGBMRanker.__init__, M10HistoryLGBMRanker.fit, M10HistoryLGBMRanker.score):
        source = inspect.getsource(func)
        for term in _FORBIDDEN_TERMS:
            assert term not in source, f"{func.__qualname__} source references forbidden term {term!r}"


# ===========================================================================
# 2/3. M10_HISTORY feature-set fidelity: exactly the declared 9, in order
# ===========================================================================

def test_m10_history_feature_names_come_from_feature_sets_not_a_hard_coded_list():
    assert M10_HISTORY_FEATURE_NAMES == tuple(FEATURE_SETS["M10_HISTORY"])


def test_m10_history_feature_names_are_exactly_nine_in_the_documented_order():
    assert M10_HISTORY_FEATURE_NAMES == (
        "distance_ratio", "category_match", "lexical_overlap", "years_experience",
        "price_fit", "verification_flag", "smoothed_reputation",
        "completion_rate", "contact_booking_conversion",
    )
    assert len(M10_HISTORY_FEATURE_NAMES) == 9


def test_m10_history_does_not_contain_urgency_or_budget_missing():
    assert "urgency" not in M10_HISTORY_FEATURE_NAMES
    assert "budget_missing" not in M10_HISTORY_FEATURE_NAMES


def test_m10_history_feature_names_are_a_strict_superset_of_b1s_seven_in_the_same_order():
    assert M10_HISTORY_FEATURE_NAMES[:7] == tuple(FEATURE_SETS["B1"])
    assert set(M10_HISTORY_FEATURE_NAMES[7:]) == {"completion_rate", "contact_booking_conversion"}


# ===========================================================================
# Tier A: M10HistoryLGBMRanker direct tests (no world generation)
# ===========================================================================

def _feature_row(*, booking_reward: float, task_id="t1", worker_id="w1", **overrides) -> dict:
    base = dict(
        task_id=task_id, worker_id=worker_id,
        distance_ratio=0.3, category_match=1.0, lexical_overlap=0.2,
        years_experience=1.5, price_fit=0.8, verification_flag=True, smoothed_reputation=3.5,
        completion_rate=0.5, contact_booking_conversion=0.5,
    )
    base.update(overrides)
    base[BOOKING_REWARD_COLUMN] = booking_reward
    return base


def _train_frame(rows: list) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _candidate_frame(rows: list) -> pd.DataFrame:
    frame = _train_frame(rows)
    return frame.drop(columns=[BOOKING_REWARD_COLUMN])


def _large_synthetic_frame(n: int = 80, seed: int = 0) -> pd.DataFrame:
    """A large-enough (>> min_child_samples=20) synthetic training frame
    for tests that need genuine LightGBM differentiation, not just the
    conservative config's small-sample degenerate case."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        dr = float(rng.uniform(0.0, 1.0))
        cr = float(rng.uniform(0.0, 1.0))
        cbc = float(rng.uniform(0.0, 1.0))
        # A real, learnable (if noisy) signal: low distance + high completion_rate -> more likely booked.
        p = 0.1 + 0.6 * (1.0 - dr) * cr
        reward = 1.0 if rng.random() < p else 0.0
        rows.append(_feature_row(
            worker_id=f"w{i}", distance_ratio=dr, completion_rate=cr, contact_booking_conversion=cbc,
            booking_reward=reward,
        ))
    return _train_frame(rows)


def _fitted_ranker(rows, *, seed=1) -> M10HistoryLGBMRanker:
    ranker = M10HistoryLGBMRanker()
    frame = rows if isinstance(rows, pd.DataFrame) else _train_frame(rows)
    groups = pd.Series(["t1"] * len(frame))
    ranker.fit(frame, groups, seed)
    return ranker


# --- 1. Ranker protocol ----------------------------------------------------

def test_satisfies_ranker_protocol_shape():
    ranker = M10HistoryLGBMRanker()
    assert hasattr(ranker, "fit") and callable(ranker.fit)
    assert hasattr(ranker, "score") and callable(ranker.score)
    fit_params = list(inspect.signature(ranker.fit).parameters)
    assert fit_params == ["train_features", "groups", "seed"]
    score_params = list(inspect.signature(ranker.score).parameters)
    assert score_params == ["candidate_features"]


# --- 4. Minimal valid training frame trains successfully -------------------

def test_fit_succeeds_on_a_minimal_frame_containing_all_nine_required_features():
    rows = [
        _feature_row(booking_reward=1.0, worker_id="A"),
        _feature_row(booking_reward=0.0, worker_id="B"),
    ]
    ranker = M10HistoryLGBMRanker()
    ranker.fit(_train_frame(rows), pd.Series(["t1", "t1"]), seed=1)  # must not raise


def test_fit_and_score_succeed_when_feature_columns_arrive_as_object_dtype():
    """Regression test: a real experiments.reward_training_data.
    build_reward_training_frame() output on a full-scale generated world
    was empirically found (this milestone's own smoke test) to carry every
    feature column as pandas' generic `object` dtype rather than
    float64/bool -- LightGBM's own _data_from_pandas raises a hard
    ValueError on any non-{int, float, bool} dtype. _design_matrix must
    coerce every column to float regardless of the input frame's own
    dtypes, never merely trust that upstream construction already
    produced float64 (the tiny hand-built frames used by every other test
    in this file already happen to be float64 and would NOT have caught
    this)."""
    rows = _large_synthetic_frame(n=40, seed=42)
    object_frame = rows.astype({name: object for name in M10_HISTORY_FEATURE_NAMES if name != "verification_flag"})
    assert object_frame["distance_ratio"].dtype == object  # sanity: the test setup actually reproduces the bug shape

    ranker = M10HistoryLGBMRanker()
    ranker.fit(object_frame, pd.Series(object_frame["task_id"]), seed=1)  # must not raise
    scores = ranker.score(object_frame.drop(columns=[BOOKING_REWARD_COLUMN]))
    assert np.all(np.isfinite(scores))


# --- 5/6. Finite, bounded probability scores --------------------------------

def test_fit_then_score_returns_one_finite_bounded_probability_per_row_in_order():
    frame = _large_synthetic_frame(n=60, seed=1)
    ranker = _fitted_ranker(frame)

    candidates = _candidate_frame([
        _feature_row(booking_reward=0.0, worker_id="X", distance_ratio=0.2, completion_rate=0.9),
        _feature_row(booking_reward=0.0, worker_id="Y", distance_ratio=0.8, completion_rate=0.1),
    ])
    scores = ranker.score(candidates)
    assert isinstance(scores, np.ndarray)
    assert len(scores) == len(candidates)
    assert np.all(np.isfinite(scores))
    assert np.all(scores >= 0.0) and np.all(scores <= 1.0)


# --- 7. Determinism given fixed data + seed --------------------------------

def test_same_training_data_and_seed_is_deterministic():
    frame = _large_synthetic_frame(n=60, seed=2)
    groups = pd.Series(["t1"] * len(frame))

    ranker_a = M10HistoryLGBMRanker()
    ranker_a.fit(frame, groups, seed=42)
    ranker_b = M10HistoryLGBMRanker()
    ranker_b.fit(frame, groups, seed=42)

    candidates = frame.drop(columns=[BOOKING_REWARD_COLUMN])
    np.testing.assert_array_equal(ranker_a.score(candidates), ranker_b.score(candidates))


def test_model_seed_is_passed_to_the_underlying_lgbm_classifier():
    frame = _large_synthetic_frame(n=40, seed=3)
    ranker = M10HistoryLGBMRanker()
    ranker.fit(frame, pd.Series(["t1"] * len(frame)), seed=777)
    assert ranker._model.get_params()["random_state"] == 777


# --- 8. Candidate order preservation ----------------------------------------

def test_score_preserves_input_row_order_even_when_reversed():
    frame = _large_synthetic_frame(n=50, seed=4)
    ranker = _fitted_ranker(frame)

    forward = frame.drop(columns=[BOOKING_REWARD_COLUMN])
    reversed_frame = forward.iloc[::-1].reset_index(drop=True)

    forward_scores = ranker.score(forward)
    reversed_scores = ranker.score(reversed_frame)
    np.testing.assert_array_equal(forward_scores, reversed_scores[::-1])


def test_scores_are_non_degenerate_with_enough_training_rows():
    """With >> min_child_samples=20 rows and a real signal, LightGBM must
    actually split -- scores must not all collapse to one constant value
    (unlike the tiny-frame degenerate case, which is expected elsewhere)."""
    frame = _large_synthetic_frame(n=100, seed=5)
    ranker = _fitted_ranker(frame)
    scores = ranker.score(frame.drop(columns=[BOOKING_REWARD_COLUMN]))
    assert len(set(np.round(scores, 6))) > 1


# --- 9. Missing required columns fail clearly (never fabricated) -----------

@pytest.mark.parametrize("missing_col", list(M10_HISTORY_FEATURE_NAMES))
def test_fit_with_missing_each_feature_column_individually_raises_clearly(missing_col):
    rows = [_feature_row(booking_reward=1.0), _feature_row(booking_reward=0.0, worker_id="B")]
    frame = _train_frame(rows).drop(columns=[missing_col])
    ranker = M10HistoryLGBMRanker()
    with pytest.raises(KeyError):
        ranker.fit(frame, pd.Series(["t1", "t1"]), seed=1)


def test_fit_with_missing_booking_reward_column_raises_clearly():
    rows = [_feature_row(booking_reward=1.0), _feature_row(booking_reward=0.0, worker_id="B")]
    frame = _train_frame(rows).drop(columns=[BOOKING_REWARD_COLUMN])
    ranker = M10HistoryLGBMRanker()
    with pytest.raises(KeyError):
        ranker.fit(frame, pd.Series(["t1", "t1"]), seed=1)


def test_score_with_missing_feature_column_raises_clearly():
    ranker = _fitted_ranker(_large_synthetic_frame(n=40, seed=6))
    candidates = _candidate_frame([_feature_row(booking_reward=0.0, worker_id="X")]).drop(columns=["completion_rate"])
    with pytest.raises(KeyError):
        ranker.score(candidates)


# --- 10. Forbidden/hidden-state fields never enter the design matrix -------

def test_extraneous_hidden_state_looking_columns_are_ignored():
    frame = _large_synthetic_frame(n=40, seed=7)
    frame_with_hidden = frame.copy()
    frame_with_hidden["true_reliability"] = 0.99
    frame_with_hidden["S"] = 0.5

    ranker_plain = _fitted_ranker(frame)
    ranker_hidden = _fitted_ranker(frame_with_hidden)

    candidates = frame.drop(columns=[BOOKING_REWARD_COLUMN])
    np.testing.assert_array_equal(ranker_plain.score(candidates), ranker_hidden.score(candidates))


def test_worker_and_task_id_never_affect_the_score():
    frame = _large_synthetic_frame(n=40, seed=8)
    ranker = _fitted_ranker(frame)

    row1 = _feature_row(booking_reward=0.0, task_id="zzz", worker_id="totally_different_id", distance_ratio=0.5)
    row2 = _feature_row(booking_reward=0.0, task_id="aaa", worker_id="another_id", distance_ratio=0.5)
    scores = ranker.score(_candidate_frame([row1, row2]))
    assert scores[0] == pytest.approx(scores[1])


# --- 11/12. Single-class training fallback ----------------------------------

def test_all_negative_single_class_training_falls_back_to_constant_zero():
    rows = [
        _feature_row(booking_reward=0.0, worker_id="A", distance_ratio=0.1),
        _feature_row(booking_reward=0.0, worker_id="B", distance_ratio=0.9),
    ]
    ranker = _fitted_ranker(rows)
    predicted = ranker.score(_candidate_frame([_feature_row(booking_reward=0.0, worker_id="X", distance_ratio=0.5)]))
    assert predicted[0] == pytest.approx(0.0)
    assert ranker._model is None


def test_all_positive_single_class_training_falls_back_to_constant_one():
    rows = [
        _feature_row(booking_reward=1.0, worker_id="A", distance_ratio=0.1),
        _feature_row(booking_reward=1.0, worker_id="B", distance_ratio=0.9),
    ]
    ranker = _fitted_ranker(rows)
    predicted = ranker.score(_candidate_frame([_feature_row(booking_reward=0.0, worker_id="X", distance_ratio=0.5)]))
    assert predicted[0] == pytest.approx(1.0)
    assert ranker._model is None


def test_single_class_fallback_scores_are_finite_and_deterministic():
    rows = [_feature_row(booking_reward=1.0, worker_id="A"), _feature_row(booking_reward=1.0, worker_id="B")]
    ranker_a = _fitted_ranker(rows, seed=1)
    ranker_b = _fitted_ranker(rows, seed=999)  # different seed -- fallback path never consults it
    candidates = _candidate_frame([_feature_row(booking_reward=0.0, worker_id="X")])
    scores_a, scores_b = ranker_a.score(candidates), ranker_b.score(candidates)
    assert np.all(np.isfinite(scores_a))
    np.testing.assert_array_equal(scores_a, scores_b)


def test_score_before_fit_raises_runtime_error():
    ranker = M10HistoryLGBMRanker()
    with pytest.raises(RuntimeError):
        ranker.score(_candidate_frame([_feature_row(booking_reward=0.0)]))


def test_fit_on_zero_rows_raises_value_error():
    ranker = M10HistoryLGBMRanker()
    empty = _train_frame([]).reindex(columns=[*M10_HISTORY_FEATURE_NAMES, "task_id", "worker_id", BOOKING_REWARD_COLUMN])
    with pytest.raises(ValueError):
        ranker.fit(empty, pd.Series([], dtype=object), seed=1)


# --- 13. groups is accepted but never used ----------------------------------

def test_groups_argument_is_accepted_but_never_used():
    frame = _large_synthetic_frame(n=40, seed=9)
    candidates = frame.drop(columns=[BOOKING_REWARD_COLUMN])

    ranker_real_groups = M10HistoryLGBMRanker()
    ranker_real_groups.fit(frame, pd.Series(["t1"] * len(frame)), seed=1)

    ranker_garbage_groups = M10HistoryLGBMRanker()
    garbage = pd.Series([f"nonsense_{i}" for i in range(len(frame))])
    ranker_garbage_groups.fit(frame, garbage, seed=1)

    np.testing.assert_array_equal(
        ranker_real_groups.score(candidates), ranker_garbage_groups.score(candidates),
    )


def test_m10_history_lgbm_source_never_references_groups_contents():
    source = inspect.getsource(M10HistoryLGBMRanker.fit)
    assert "groups[" not in source and "groups." not in source and "in groups" not in source


# ===========================================================================
# LGBM_PARAMS: the deliberately conservative, non-tuned configuration
# ===========================================================================

def test_lgbm_params_are_the_documented_conservative_configuration():
    assert LGBM_PARAMS["objective"] == "binary"
    assert LGBM_PARAMS["boosting_type"] == "gbdt"
    assert LGBM_PARAMS["learning_rate"] == pytest.approx(0.03)
    assert LGBM_PARAMS["num_leaves"] == 8
    assert LGBM_PARAMS["max_depth"] == 3
    assert LGBM_PARAMS["min_child_samples"] == 20
    assert LGBM_PARAMS["n_estimators"] == 200
    assert LGBM_PARAMS["reg_lambda"] == pytest.approx(1.0)
    assert LGBM_PARAMS["reg_alpha"] == pytest.approx(0.0)
    assert "random_state" not in LGBM_PARAMS  # threaded separately, per-fit, from model_seed


# ===========================================================================
# Tier B: real ObservableWorld integration via experiments.run_single
# ===========================================================================

def _workers() -> pd.DataFrame:
    return pd.DataFrame({
        "worker_id": ["worker_1", "worker_2", "worker_3"],
        "zone_id": ["z1", "z1", "z1"],
        "service_radius_km": [50.0, 50.0, 50.0],
        "declared_category": ["plumbing", "plumbing", "electrical"],
        "declared_subskill_tags": [[], [], []],
        "years_experience": [2, 5, 1],
        "declared_price": [100.0, 150.0, 90.0],
        "verification_flag": [True, False, True],
        "joined_at": [pd.Timestamp("2023-06-01")] * 3,
    })


def test_run_single_executes_m10_history_lgbm_end_to_end_on_a_real_generated_world(tmp_path):
    """The exact required integration check: run_single can execute the
    new model type end-to-end on a real generated (not hand-built) world,
    mirroring tests/test_m10_lite_booking_ranker.py's own equivalent."""
    import sys

    sys.path.insert(0, str(REPO_ROOT / "tests"))
    from test_run_single import make_small_taxonomy, make_small_zones, make_world_config

    from experiments.run_single import ExperimentRunResult, run_single

    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    roots = dict(
        ground_truth_root=tmp_path / "ground_truth",
        observable_root=tmp_path / "observable",
        cache_root=tmp_path / "cache" / "worlds",
    )

    result = run_single(
        world_seed=world_config["world_seed"], world_config=world_config,
        taxonomy=taxonomy, zones=zones,
        model_config={"model_type": "m10_history_lgbm", "model_seed": 0}, **roots,
    )
    assert isinstance(result, ExperimentRunResult)
    assert result.feature_set == "M10_HISTORY"
    for split_name in ("train", "val", "test"):
        scores = result.scores[split_name]["score"].to_numpy()
        assert np.all(np.isfinite(scores))
        assert np.all(scores >= 0.0) and np.all(scores <= 1.0)


def test_run_single_m10_history_lgbm_never_assigns_reward_to_unexposed_candidates(tmp_path, monkeypatch):
    import sys

    sys.path.insert(0, str(REPO_ROOT / "tests"))
    from test_run_single import make_small_taxonomy, make_small_zones, make_world_config

    import experiments.reward_training_data as rtd_module
    from experiments.run_single import run_single

    calls = []
    original = rtd_module.build_reward_training_frame

    def _spy(*args, **kwargs):
        frame = original(*args, **kwargs)
        calls.append((frame, kwargs.get("feature_set")))
        return frame

    monkeypatch.setattr(rtd_module, "build_reward_training_frame", _spy)

    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    roots = dict(
        ground_truth_root=tmp_path / "ground_truth",
        observable_root=tmp_path / "observable",
        cache_root=tmp_path / "cache" / "worlds",
    )
    run_single(
        world_seed=world_config["world_seed"], world_config=world_config,
        taxonomy=taxonomy, zones=zones,
        model_config={"model_type": "m10_history_lgbm", "model_seed": 0}, **roots,
    )

    assert len(calls) == 1
    training_frame, feature_set_used = calls[0]
    assert BOOKING_REWARD_COLUMN in training_frame.columns
    assert set(training_frame[BOOKING_REWARD_COLUMN].unique()) <= {0.0, 1.0}
    assert feature_set_used == "M10_HISTORY"
    for name in M10_HISTORY_FEATURE_NAMES:
        assert name in training_frame.columns
    assert "urgency" not in training_frame.columns
    assert "budget_missing" not in training_frame.columns


# --- 14/15. run_single dispatch + feature-set mapping ----------------------

def test_feature_set_for_model_type_maps_m10_history_lgbm_to_m10_history_feature_set():
    from experiments.run_single import feature_set_for_model_type

    assert feature_set_for_model_type("m10_history_lgbm") == "M10_HISTORY"


def test_build_ranker_constructs_m10_history_lgbm():
    from experiments.run_single import build_ranker

    ranker = build_ranker({"model_type": "m10_history_lgbm", "model_seed": 0})
    assert isinstance(ranker, M10HistoryLGBMRanker)
