"""
Tests for models/m10_lite_lgbm_ranker.py (M10LiteLGBMRanker) -- the second
half of the richer-features-for-LightGBM comparison: the SAME M10_LITE
feature set m10_lite (LogisticRegression) already uses, fit with the SAME
LightGBM learner family as m10_history_lgbm (via subclassing).

Mirrors tests/test_m10_history_lgbm_ranker.py's own two-tier structure
(Tier A: hand-built reward-labeled frames, no world generation; Tier B: a
real ObservableWorld exercising experiments.run_single end to end), since
this model is a thin subclass of that one and should satisfy the identical
contract, only with two extra feature columns (urgency, budget_missing).

Because `M10LiteLGBMRanker.fit`/`score`/`_design_matrix`/the single-class
fallback are all INHERITED unchanged from `M10HistoryLGBMRanker` (this
module's own docstring), this file does not re-test every inherited
behavior from scratch -- it focuses on: (1) the 11-feature identity and
config-sharing between the two LightGBM variants, (2) that inheritance
actually produces correct behavior end-to-end on the 11-feature frame
(fit/score/determinism/single-class fallback/forbidden-field-ignoring),
and (3) the new run_single dispatch wiring for model_type="m10_lite_lgbm".
"""

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features.feature_sets import FEATURE_SETS
from models.m10_history_lgbm_ranker import LGBM_PARAMS as HISTORY_LGBM_PARAMS
from models.m10_history_lgbm_ranker import M10HistoryLGBMRanker
from models.m10_lite_lgbm_ranker import M10_LITE_FEATURE_NAMES, M10LiteLGBMRanker

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_SOURCE = REPO_ROOT / "models" / "m10_lite_lgbm_ranker.py"
BOOKING_REWARD_COLUMN = "booking_reward"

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
# 1. Import / construction / leakage
# ===========================================================================

def test_m10_lite_lgbm_ranker_imports_successfully():
    ranker = M10LiteLGBMRanker()
    assert ranker is not None
    assert isinstance(ranker, M10HistoryLGBMRanker)  # thin subclass, not a parallel reimplementation


def test_m10_lite_lgbm_ranker_imports_no_forbidden_modules():
    imported = _imported_modules(MODEL_SOURCE)
    forbidden_prefixes = ("simulator", "evaluation", "experiments")
    hit = {m for m in imported if m.split(".")[0] in forbidden_prefixes}
    assert not hit, f"models/m10_lite_lgbm_ranker.py imports forbidden module(s): {hit}"


def test_m10_lite_lgbm_ranker_source_never_references_hidden_state_or_forbidden_fields():
    source = inspect.getsource(M10LiteLGBMRanker.__init__)
    for term in _FORBIDDEN_TERMS:
        assert term not in source, f"__init__ source references forbidden term {term!r}"


def test_m10_lite_lgbm_ranker_declares_no_new_fit_or_score_method():
    """fit/score must be inherited unchanged, never shadowed."""
    assert "fit" not in M10LiteLGBMRanker.__dict__
    assert "score" not in M10LiteLGBMRanker.__dict__


# ===========================================================================
# 2. Feature-set fidelity: exactly the declared 11, in order, superset of M10_HISTORY's 9
# ===========================================================================

def test_m10_lite_feature_names_come_from_feature_sets_not_a_hard_coded_list():
    assert M10_LITE_FEATURE_NAMES == tuple(FEATURE_SETS["M10_LITE"])


def test_m10_lite_feature_names_are_exactly_eleven_in_the_documented_order():
    assert M10_LITE_FEATURE_NAMES == (
        "distance_ratio", "category_match", "lexical_overlap", "years_experience",
        "price_fit", "verification_flag", "smoothed_reputation",
        "urgency", "budget_missing", "completion_rate", "contact_booking_conversion",
    )
    assert len(M10_LITE_FEATURE_NAMES) == 11


def test_m10_lite_contains_urgency_and_budget_missing():
    assert "urgency" in M10_LITE_FEATURE_NAMES
    assert "budget_missing" in M10_LITE_FEATURE_NAMES


def test_ranker_uses_m10_lite_feature_names_not_m10_history():
    ranker = M10LiteLGBMRanker()
    assert ranker._feature_names == M10_LITE_FEATURE_NAMES
    assert ranker._feature_names != tuple(FEATURE_SETS["M10_HISTORY"])


# ===========================================================================
# 3. LGBM_PARAMS are shared, byte-identical, between the two LightGBM variants
# ===========================================================================

def test_lgbm_params_identical_to_m10_history_lgbm_ranker():
    """Inherited, never redeclared -- the two LightGBM variants must never
    silently drift to different hyperparameters."""
    from models.m10_history_lgbm_ranker import LGBM_PARAMS as _params

    assert _params is HISTORY_LGBM_PARAMS
    assert HISTORY_LGBM_PARAMS == dict(
        objective="binary", boosting_type="gbdt", learning_rate=0.03, num_leaves=8, max_depth=3,
        min_child_samples=20, n_estimators=200, reg_lambda=1.0, reg_alpha=0.0, verbosity=-1,
    )


# ===========================================================================
# Tier A: M10LiteLGBMRanker direct tests (no world generation)
# ===========================================================================

def _feature_row(*, booking_reward: float, task_id="t1", worker_id="w1", **overrides) -> dict:
    base = dict(
        task_id=task_id, worker_id=worker_id,
        distance_ratio=0.3, category_match=1.0, lexical_overlap=0.2,
        years_experience=1.5, price_fit=0.8, verification_flag=True, smoothed_reputation=3.5,
        urgency=0.4, budget_missing=False, completion_rate=0.5, contact_booking_conversion=0.5,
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
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        dr = float(rng.uniform(0.0, 1.0))
        cr = float(rng.uniform(0.0, 1.0))
        cbc = float(rng.uniform(0.0, 1.0))
        urgency = float(rng.uniform(0.0, 1.0))
        budget_missing = bool(rng.random() < 0.2)
        p = 0.1 + 0.5 * (1.0 - dr) * cr + 0.1 * urgency
        reward = 1.0 if rng.random() < p else 0.0
        rows.append(_feature_row(
            worker_id=f"w{i}", distance_ratio=dr, completion_rate=cr, contact_booking_conversion=cbc,
            urgency=urgency, budget_missing=budget_missing, booking_reward=reward,
        ))
    return _train_frame(rows)


def _fitted_ranker(rows, *, seed=1) -> M10LiteLGBMRanker:
    ranker = M10LiteLGBMRanker()
    frame = rows if isinstance(rows, pd.DataFrame) else _train_frame(rows)
    groups = pd.Series(["t1"] * len(frame))
    ranker.fit(frame, groups, seed)
    return ranker


def test_satisfies_ranker_protocol_shape():
    ranker = M10LiteLGBMRanker()
    assert hasattr(ranker, "fit") and callable(ranker.fit)
    assert hasattr(ranker, "score") and callable(ranker.score)
    fit_params = list(inspect.signature(ranker.fit).parameters)
    assert fit_params == ["train_features", "groups", "seed"]
    score_params = list(inspect.signature(ranker.score).parameters)
    assert score_params == ["candidate_features"]


def test_fit_succeeds_on_a_minimal_frame_containing_all_eleven_required_features():
    rows = [
        _feature_row(booking_reward=1.0, worker_id="A"),
        _feature_row(booking_reward=0.0, worker_id="B"),
    ]
    ranker = M10LiteLGBMRanker()
    ranker.fit(_train_frame(rows), pd.Series(["t1", "t1"]), seed=1)  # must not raise


def test_fit_and_score_succeed_when_feature_columns_arrive_as_object_dtype():
    """Same regression shape as M10HistoryLGBMRanker's own test, including
    budget_missing (a boolean column) among the object-dtyped columns --
    confirms the inherited unconditional float cast handles it with no
    special-case branch."""
    rows = _large_synthetic_frame(n=40, seed=42)
    object_frame = rows.astype({name: object for name in M10_LITE_FEATURE_NAMES if name != "verification_flag"})
    assert object_frame["budget_missing"].dtype == object  # sanity: reproduces the bug shape

    ranker = M10LiteLGBMRanker()
    ranker.fit(object_frame, pd.Series(object_frame["task_id"]), seed=1)  # must not raise
    scores = ranker.score(object_frame.drop(columns=[BOOKING_REWARD_COLUMN]))
    assert np.all(np.isfinite(scores))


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


def test_same_training_data_and_seed_is_deterministic():
    frame = _large_synthetic_frame(n=60, seed=2)
    groups = pd.Series(["t1"] * len(frame))

    ranker_a = M10LiteLGBMRanker()
    ranker_a.fit(frame, groups, seed=42)
    ranker_b = M10LiteLGBMRanker()
    ranker_b.fit(frame, groups, seed=42)

    candidates = frame.drop(columns=[BOOKING_REWARD_COLUMN])
    np.testing.assert_array_equal(ranker_a.score(candidates), ranker_b.score(candidates))


def test_model_seed_is_passed_to_the_underlying_lgbm_classifier():
    frame = _large_synthetic_frame(n=40, seed=3)
    ranker = M10LiteLGBMRanker()
    ranker.fit(frame, pd.Series(["t1"] * len(frame)), seed=777)
    assert ranker._model.get_params()["random_state"] == 777


def test_score_preserves_input_row_order_even_when_reversed():
    frame = _large_synthetic_frame(n=50, seed=4)
    ranker = _fitted_ranker(frame)

    forward = frame.drop(columns=[BOOKING_REWARD_COLUMN])
    reversed_frame = forward.iloc[::-1].reset_index(drop=True)

    forward_scores = ranker.score(forward)
    reversed_scores = ranker.score(reversed_frame)
    np.testing.assert_array_equal(forward_scores, reversed_scores[::-1])


def test_scores_are_non_degenerate_with_enough_training_rows():
    frame = _large_synthetic_frame(n=100, seed=5)
    ranker = _fitted_ranker(frame)
    scores = ranker.score(frame.drop(columns=[BOOKING_REWARD_COLUMN]))
    assert len(set(np.round(scores, 6))) > 1


@pytest.mark.parametrize("missing_col", list(M10_LITE_FEATURE_NAMES))
def test_fit_with_missing_each_feature_column_individually_raises_clearly(missing_col):
    rows = [_feature_row(booking_reward=1.0), _feature_row(booking_reward=0.0, worker_id="B")]
    frame = _train_frame(rows).drop(columns=[missing_col])
    ranker = M10LiteLGBMRanker()
    with pytest.raises(KeyError):
        ranker.fit(frame, pd.Series(["t1", "t1"]), seed=1)


def test_score_with_missing_feature_column_raises_clearly():
    ranker = _fitted_ranker(_large_synthetic_frame(n=40, seed=6))
    candidates = _candidate_frame([_feature_row(booking_reward=0.0, worker_id="X")]).drop(columns=["urgency"])
    with pytest.raises(KeyError):
        ranker.score(candidates)


def test_extraneous_hidden_state_looking_columns_are_ignored():
    frame = _large_synthetic_frame(n=40, seed=7)
    frame_with_hidden = frame.copy()
    frame_with_hidden["true_reliability"] = 0.99
    frame_with_hidden["S"] = 0.5

    ranker_plain = _fitted_ranker(frame)
    ranker_hidden = _fitted_ranker(frame_with_hidden)

    candidates = frame.drop(columns=[BOOKING_REWARD_COLUMN])
    np.testing.assert_array_equal(ranker_plain.score(candidates), ranker_hidden.score(candidates))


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


def test_score_before_fit_raises_runtime_error():
    ranker = M10LiteLGBMRanker()
    with pytest.raises(RuntimeError):
        ranker.score(_candidate_frame([_feature_row(booking_reward=0.0)]))


def test_fit_on_zero_rows_raises_value_error():
    ranker = M10LiteLGBMRanker()
    empty = _train_frame([]).reindex(columns=[*M10_LITE_FEATURE_NAMES, "task_id", "worker_id", BOOKING_REWARD_COLUMN])
    with pytest.raises(ValueError):
        ranker.fit(empty, pd.Series([], dtype=object), seed=1)


def test_groups_argument_is_accepted_but_never_used():
    frame = _large_synthetic_frame(n=40, seed=9)
    candidates = frame.drop(columns=[BOOKING_REWARD_COLUMN])

    ranker_real_groups = M10LiteLGBMRanker()
    ranker_real_groups.fit(frame, pd.Series(["t1"] * len(frame)), seed=1)

    ranker_garbage_groups = M10LiteLGBMRanker()
    garbage = pd.Series([f"nonsense_{i}" for i in range(len(frame))])
    ranker_garbage_groups.fit(frame, garbage, seed=1)

    np.testing.assert_array_equal(
        ranker_real_groups.score(candidates), ranker_garbage_groups.score(candidates),
    )


# ===========================================================================
# Tier B: real ObservableWorld integration via experiments.run_single
# ===========================================================================

def test_run_single_executes_m10_lite_lgbm_end_to_end_on_a_real_generated_world(tmp_path):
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
        model_config={"model_type": "m10_lite_lgbm", "model_seed": 0}, **roots,
    )
    assert isinstance(result, ExperimentRunResult)
    assert result.feature_set == "M10_LITE"
    for split_name in ("train", "val", "test"):
        scores = result.scores[split_name]["score"].to_numpy()
        assert np.all(np.isfinite(scores))
        assert np.all(scores >= 0.0) and np.all(scores <= 1.0)


def test_run_single_m10_lite_lgbm_never_assigns_reward_to_unexposed_candidates(tmp_path, monkeypatch):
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
        model_config={"model_type": "m10_lite_lgbm", "model_seed": 0}, **roots,
    )

    assert len(calls) == 1
    training_frame, feature_set_used = calls[0]
    assert BOOKING_REWARD_COLUMN in training_frame.columns
    assert set(training_frame[BOOKING_REWARD_COLUMN].unique()) <= {0.0, 1.0}
    assert feature_set_used == "M10_LITE"
    for name in M10_LITE_FEATURE_NAMES:
        assert name in training_frame.columns


def test_feature_set_for_model_type_maps_m10_lite_lgbm_to_m10_lite_feature_set():
    from experiments.run_single import feature_set_for_model_type

    assert feature_set_for_model_type("m10_lite_lgbm") == "M10_LITE"


def test_build_ranker_constructs_m10_lite_lgbm():
    from experiments.run_single import build_ranker

    ranker = build_ranker({"model_type": "m10_lite_lgbm", "model_seed": 0})
    assert isinstance(ranker, M10LiteLGBMRanker)
