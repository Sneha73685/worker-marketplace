"""
Tests for models/m10_lite_booking_ranker.py (M10LiteBookingRanker) -- the
feature-isolation control model: the SAME learner M9 (NaiveBookingRanker)
uses, fit over the EXPANDED FEATURE_SETS["M10_LITE"] feature set instead of
B1's 7.

Mirrors tests/test_naive_booking_ranker.py's own two-tier structure exactly
(Tier A: hand-built reward-labeled frames, no world generation; Tier B: a
small hand-built ObservableWorld exercising the real experiments.run_single
integration end to end), since this model is a deliberate structural
sibling of NaiveBookingRanker, not a new architecture.

Core thesis under test: this is a plain composition around
models.reward_booking.BookingRewardModel(feature_names=M10_LITE_FEATURE_
NAMES) (never a shared mutable instance with M9's own BookingRewardModel
or with DR's), it satisfies the Ranker protocol exactly like the rest of
the model ladder, it uses exactly the 11 M10_LITE features in
features/feature_sets.py's own declared order (never a hard-coded assumed
order), it never treats an unexposed candidate as a negative example,
model_seed is genuinely threaded to the underlying estimator's fit call,
it imports nothing from simulator/, evaluation/, or experiments/, and every
axis NOT under test (target, training population, seed convention,
single-class fallback, scoring interface) is identical to M9.
"""

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features.feature_sets import FEATURE_SETS
from models.m10_lite_booking_ranker import (
    BOOKING_REWARD_COLUMN,
    M10_LITE_FEATURE_NAMES,
    M10LiteBookingRanker,
)
from models.naive_booking_ranker import BOOKING_REWARD_COLUMN as M9_BOOKING_REWARD_COLUMN
from models.naive_booking_ranker import NaiveBookingRanker
from models.reward_booking import BookingRewardModel

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_SOURCE = REPO_ROOT / "models" / "m10_lite_booking_ranker.py"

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
# Import-boundary / leakage source inspection
# ===========================================================================

def test_m10_lite_booking_ranker_imports_no_forbidden_modules():
    imported = _imported_modules(MODEL_SOURCE)
    forbidden_prefixes = ("simulator", "evaluation", "experiments")
    hit = {m for m in imported if m.split(".")[0] in forbidden_prefixes}
    assert not hit, f"models/m10_lite_booking_ranker.py imports forbidden module(s): {hit}"


def test_m10_lite_booking_ranker_does_not_import_reward_training_data():
    imported = _imported_modules(MODEL_SOURCE)
    assert not any("reward_training_data" in m for m in imported)


def test_m10_lite_booking_ranker_source_never_references_hidden_state_or_forbidden_fields():
    for func in (M10LiteBookingRanker.__init__, M10LiteBookingRanker.fit, M10LiteBookingRanker.score):
        source = inspect.getsource(func)
        for term in _FORBIDDEN_TERMS:
            assert term not in source, f"{func.__qualname__} source references forbidden term {term!r}"


def test_m10_lite_booking_ranker_does_not_modify_reward_booking_module():
    """Composition, never modification -- identical proof to
    test_naive_booking_ranker.py's own equivalent, adapted: fitting an
    M10LiteBookingRanker leaves a SEPARATE, independently constructed
    BookingRewardModel free to be fit differently."""
    frame = _train_frame([
        _feature_row(booking_reward=1.0, distance_ratio=0.1),
        _feature_row(booking_reward=0.0, distance_ratio=0.9),
    ])
    ranker = M10LiteBookingRanker()
    ranker.fit(frame, groups=pd.Series(["t1", "t2"]), seed=1)

    independent_reward_model = BookingRewardModel(feature_names=M10_LITE_FEATURE_NAMES)
    independent_reward_model.fit(
        frame[list(M10_LITE_FEATURE_NAMES)],
        pd.Series([0.0, 1.0]),  # deliberately the OPPOSITE labels
        seed=1,
    )
    ranker_pred = ranker.score(frame)
    independent_pred = independent_reward_model.predict_proba(frame)
    assert not np.allclose(ranker_pred, independent_pred)


# ===========================================================================
# M10_LITE feature-set fidelity: exactly the declared 11, in declared order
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


def test_m10_lite_feature_names_are_a_strict_superset_of_b1s_seven_in_the_same_order():
    """The 7 shared features must appear in the SAME relative order B1/M9
    already use them -- never reordered, since M9-vs-M10_LITE is meant to
    isolate feature ADDITION, not a reordering effect."""
    assert M10_LITE_FEATURE_NAMES[:7] == tuple(FEATURE_SETS["B1"])
    assert set(M10_LITE_FEATURE_NAMES[7:]) == {
        "urgency", "budget_missing", "completion_rate", "contact_booking_conversion",
    }


# ===========================================================================
# Tier A: M10LiteBookingRanker direct tests (no world generation)
# ===========================================================================

def _feature_row(*, booking_reward: float, task_id="t1", worker_id="w1", **overrides) -> dict:
    base = dict(
        task_id=task_id, worker_id=worker_id,
        distance_ratio=0.3, category_match=1.0, lexical_overlap=0.2,
        years_experience=1.5, price_fit=0.8, verification_flag=True, smoothed_reputation=3.5,
        urgency=2, budget_missing=False, completion_rate=0.5, contact_booking_conversion=0.5,
    )
    base.update(overrides)
    base[BOOKING_REWARD_COLUMN] = booking_reward
    return base


def _train_frame(rows: list) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _candidate_frame(rows: list) -> pd.DataFrame:
    frame = _train_frame(rows)
    return frame.drop(columns=[BOOKING_REWARD_COLUMN])


def _fitted_ranker(rows: list, *, seed=1) -> M10LiteBookingRanker:
    ranker = M10LiteBookingRanker()
    frame = _train_frame(rows)
    groups = pd.Series(["t1"] * len(rows))
    ranker.fit(frame, groups, seed)
    return ranker


# --- 1. Ranker protocol ----------------------------------------------------

def test_satisfies_ranker_protocol_shape():
    ranker = M10LiteBookingRanker()
    assert hasattr(ranker, "fit") and callable(ranker.fit)
    assert hasattr(ranker, "score") and callable(ranker.score)
    fit_params = list(inspect.signature(ranker.fit).parameters)
    assert fit_params == ["train_features", "groups", "seed"]
    score_params = list(inspect.signature(ranker.score).parameters)
    assert score_params == ["candidate_features"]


# --- 2. Trains on a minimal valid frame with all 11 features --------------

def test_fit_succeeds_on_a_minimal_frame_containing_all_eleven_required_features():
    rows = [
        _feature_row(booking_reward=1.0, worker_id="A"),
        _feature_row(booking_reward=0.0, worker_id="B"),
    ]
    ranker = M10LiteBookingRanker()
    ranker.fit(_train_frame(rows), pd.Series(["t1", "t1"]), seed=1)  # must not raise


# --- 3/4/5/6. fit produces a usable model; score shape/order/range/finite -

def test_fit_then_score_returns_one_finite_probability_per_row_in_order():
    rows = [
        _feature_row(booking_reward=1.0, worker_id="A", distance_ratio=0.1, smoothed_reputation=4.5),
        _feature_row(booking_reward=0.0, worker_id="B", distance_ratio=0.9, smoothed_reputation=1.0),
        _feature_row(booking_reward=1.0, worker_id="C", distance_ratio=0.4, smoothed_reputation=3.0),
        _feature_row(booking_reward=0.0, worker_id="D", distance_ratio=0.6, smoothed_reputation=2.0),
    ]
    ranker = _fitted_ranker(rows)

    candidates = _candidate_frame([
        _feature_row(booking_reward=0.0, worker_id="X", distance_ratio=0.2),
        _feature_row(booking_reward=0.0, worker_id="Y", distance_ratio=0.8),
    ])
    scores = ranker.score(candidates)
    assert isinstance(scores, np.ndarray)
    assert len(scores) == len(candidates)
    assert np.all(np.isfinite(scores))
    assert np.all(scores >= 0.0) and np.all(scores <= 1.0)


def test_score_preserves_input_row_order_even_when_reversed():
    rows = [
        _feature_row(booking_reward=1.0, worker_id="A", distance_ratio=0.1),
        _feature_row(booking_reward=0.0, worker_id="B", distance_ratio=0.9),
    ]
    ranker = _fitted_ranker(rows)

    forward = _candidate_frame([
        _feature_row(booking_reward=0.0, worker_id="P", distance_ratio=0.1),
        _feature_row(booking_reward=0.0, worker_id="Q", distance_ratio=0.9),
    ])
    reversed_frame = forward.iloc[::-1].reset_index(drop=True)

    forward_scores = ranker.score(forward)
    reversed_scores = ranker.score(reversed_frame)
    np.testing.assert_array_equal(forward_scores, reversed_scores[::-1])


def test_higher_booking_probability_scores_higher_never_negated():
    rows = [
        _feature_row(booking_reward=1.0, worker_id="A", distance_ratio=0.05, category_match=1.0, smoothed_reputation=4.9),
        _feature_row(booking_reward=1.0, worker_id="B", distance_ratio=0.05, category_match=1.0, smoothed_reputation=4.9),
        _feature_row(booking_reward=0.0, worker_id="C", distance_ratio=0.95, category_match=0.0, smoothed_reputation=0.1),
        _feature_row(booking_reward=0.0, worker_id="D", distance_ratio=0.95, category_match=0.0, smoothed_reputation=0.1),
    ]
    ranker = _fitted_ranker(rows, seed=3)

    good_candidate = _candidate_frame([_feature_row(booking_reward=0.0, worker_id="good", distance_ratio=0.05, category_match=1.0, smoothed_reputation=4.9)])
    bad_candidate = _candidate_frame([_feature_row(booking_reward=0.0, worker_id="bad", distance_ratio=0.95, category_match=0.0, smoothed_reputation=0.1)])

    assert ranker.score(good_candidate)[0] > ranker.score(bad_candidate)[0]


# --- 4. Determinism given fixed data + seed --------------------------------

def test_same_training_data_and_seed_is_deterministic():
    rows = [
        _feature_row(booking_reward=1.0, worker_id="A", distance_ratio=0.1, smoothed_reputation=4.5),
        _feature_row(booking_reward=0.0, worker_id="B", distance_ratio=0.9, smoothed_reputation=1.0),
        _feature_row(booking_reward=1.0, worker_id="C", distance_ratio=0.4, smoothed_reputation=3.0),
        _feature_row(booking_reward=0.0, worker_id="D", distance_ratio=0.6, smoothed_reputation=2.0),
    ]
    frame = _train_frame(rows)
    groups = pd.Series(["t1"] * len(rows))

    ranker_a = M10LiteBookingRanker()
    ranker_a.fit(frame, groups, seed=42)
    ranker_b = M10LiteBookingRanker()
    ranker_b.fit(frame, groups, seed=42)

    candidates = _candidate_frame(rows)
    np.testing.assert_array_equal(ranker_a.score(candidates), ranker_b.score(candidates))


def test_model_seed_is_passed_to_the_underlying_reward_model_fit(monkeypatch):
    captured = {}
    original_fit = BookingRewardModel.fit

    def _spy_fit(self, train_features, train_rewards, seed):
        captured["seed"] = seed
        return original_fit(self, train_features, train_rewards, seed)

    monkeypatch.setattr(BookingRewardModel, "fit", _spy_fit)

    rows = [
        _feature_row(booking_reward=1.0, worker_id="A", distance_ratio=0.1),
        _feature_row(booking_reward=0.0, worker_id="B", distance_ratio=0.9),
    ]
    ranker = M10LiteBookingRanker()
    ranker.fit(_train_frame(rows), pd.Series(["t1", "t1"]), seed=777)

    assert captured["seed"] == 777


# --- 5. Single-class training fallback, consistent with M9 -----------------

def test_single_class_training_uses_existing_constant_fallback():
    rows = [
        _feature_row(booking_reward=1.0, worker_id="A", distance_ratio=0.1),
        _feature_row(booking_reward=1.0, worker_id="B", distance_ratio=0.9),
    ]
    ranker = _fitted_ranker(rows)
    predicted = ranker.score(_candidate_frame([_feature_row(booking_reward=0.0, worker_id="X", distance_ratio=0.5)]))
    assert predicted[0] == pytest.approx(1.0)


def test_single_class_fallback_matches_m9s_own_constant_semantics_given_identical_seven_feature_data():
    """Direct cross-model consistency check (Phase 7's own guarantee): with
    training data that varies ONLY across the 7 features M9 also uses (the
    4 new features held IDENTICAL across every row -- so they carry zero
    information either way), a single-class training set must collapse to
    the SAME 1.0/0.0 constant for both M9 and M10_LITE -- the fallback
    mechanism itself is inherited unmodified from BookingRewardModel for
    both, never reimplemented differently."""
    common_kwargs = dict(booking_reward=1.0, urgency=2, budget_missing=False, completion_rate=0.5, contact_booking_conversion=0.5)
    rows_m10_lite = [
        _feature_row(worker_id="A", distance_ratio=0.1, **common_kwargs),
        _feature_row(worker_id="B", distance_ratio=0.9, **common_kwargs),
    ]
    rows_m9 = [
        {k: v for k, v in r.items() if k not in ("urgency", "budget_missing", "completion_rate", "contact_booking_conversion")}
        for r in rows_m10_lite
    ]

    m10_lite_ranker = _fitted_ranker(rows_m10_lite)
    m9_ranker = NaiveBookingRanker()
    m9_frame = pd.DataFrame(rows_m9)
    m9_ranker.fit(m9_frame, pd.Series(["t1", "t1"]), seed=1)

    m10_lite_pred = m10_lite_ranker.score(_candidate_frame([_feature_row(worker_id="X", distance_ratio=0.5, **common_kwargs)]))
    m9_pred = m9_ranker.score(pd.DataFrame([{k: v for k, v in _feature_row(worker_id="X", distance_ratio=0.5, **common_kwargs).items() if k not in (BOOKING_REWARD_COLUMN, "urgency", "budget_missing", "completion_rate", "contact_booking_conversion")}]))
    assert m10_lite_pred[0] == pytest.approx(1.0)
    assert m9_pred[0] == pytest.approx(1.0)
    assert m10_lite_pred[0] == pytest.approx(m9_pred[0])


# --- 6. Missing required columns fail clearly (never fabricated) -----------

def test_fit_with_missing_feature_column_raises_clearly():
    rows = [_feature_row(booking_reward=1.0), _feature_row(booking_reward=0.0, worker_id="B")]
    frame = _train_frame(rows).drop(columns=["distance_ratio"])
    ranker = M10LiteBookingRanker()
    with pytest.raises(KeyError):
        ranker.fit(frame, pd.Series(["t1", "t1"]), seed=1)


def test_fit_with_missing_one_of_the_four_new_feature_columns_raises_clearly():
    """The exact case that distinguishes this model from M9: a frame
    missing one of the FOUR NEWLY ADDED columns must still fail loudly,
    never silently fabricate/default it."""
    for missing_col in ("urgency", "budget_missing", "completion_rate", "contact_booking_conversion"):
        rows = [_feature_row(booking_reward=1.0), _feature_row(booking_reward=0.0, worker_id="B")]
        frame = _train_frame(rows).drop(columns=[missing_col])
        ranker = M10LiteBookingRanker()
        with pytest.raises(KeyError):
            ranker.fit(frame, pd.Series(["t1", "t1"]), seed=1)


def test_fit_with_missing_booking_reward_column_raises_clearly():
    rows = [_feature_row(booking_reward=1.0), _feature_row(booking_reward=0.0, worker_id="B")]
    frame = _train_frame(rows).drop(columns=[BOOKING_REWARD_COLUMN])
    ranker = M10LiteBookingRanker()
    with pytest.raises(KeyError):
        ranker.fit(frame, pd.Series(["t1", "t1"]), seed=1)


def test_score_with_missing_feature_column_raises_clearly():
    ranker = _fitted_ranker([
        _feature_row(booking_reward=1.0, worker_id="A"),
        _feature_row(booking_reward=0.0, worker_id="B", distance_ratio=0.9),
    ])
    candidates = _candidate_frame([_feature_row(booking_reward=0.0, worker_id="X")]).drop(columns=["completion_rate"])
    with pytest.raises(KeyError):
        ranker.score(candidates)


# --- 7. Worker/task IDs never used as features ------------------------------

def test_worker_and_task_id_never_affect_the_score():
    rows = [
        _feature_row(booking_reward=1.0, task_id="t1", worker_id="A", distance_ratio=0.1),
        _feature_row(booking_reward=0.0, task_id="t2", worker_id="B", distance_ratio=0.9),
    ]
    ranker = _fitted_ranker(rows)

    same_features_different_ids = _candidate_frame([
        _feature_row(booking_reward=0.0, task_id="zzz", worker_id="totally_different_id", distance_ratio=0.5),
        _feature_row(booking_reward=0.0, task_id="aaa", worker_id="another_id", distance_ratio=0.5),
    ])
    scores = ranker.score(same_features_different_ids)
    assert scores[0] == pytest.approx(scores[1])


# --- groups is accepted but never read --------------------------------------

def test_groups_argument_is_accepted_but_never_used():
    rows = [
        _feature_row(booking_reward=1.0, worker_id="A", distance_ratio=0.1),
        _feature_row(booking_reward=0.0, worker_id="B", distance_ratio=0.9),
    ]
    frame = _train_frame(rows)
    candidates = _candidate_frame(rows)

    ranker_real_groups = M10LiteBookingRanker()
    ranker_real_groups.fit(frame, pd.Series(["t1", "t1"]), seed=1)

    ranker_garbage_groups = M10LiteBookingRanker()
    ranker_garbage_groups.fit(frame, pd.Series(["nonsense", "also_nonsense"]), seed=1)

    np.testing.assert_array_equal(
        ranker_real_groups.score(candidates), ranker_garbage_groups.score(candidates),
    )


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


def test_run_single_executes_m10_lite_end_to_end_on_a_real_generated_world(tmp_path):
    """The exact required integration check: run_single can execute the
    new model type end-to-end on a real generated (not hand-built) world,
    mirroring tests/test_naive_booking_ranker.py's own equivalent."""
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
        model_config={"model_type": "m10_lite", "model_seed": 0}, **roots,
    )
    assert isinstance(result, ExperimentRunResult)
    assert result.feature_set == "M10_LITE"
    for split_name in ("train", "val", "test"):
        scores = result.scores[split_name]["score"].to_numpy()
        assert np.all(np.isfinite(scores))
        assert np.all(scores >= 0.0) and np.all(scores <= 1.0)


def test_run_single_m10_lite_never_assigns_reward_to_unexposed_candidates(tmp_path, monkeypatch):
    """Structural proof that fitting happens on the reward-labeled,
    exposure-selected frame (via build_reward_training_frame, unmodified)
    -- never on the plain W(q) frame -- mirroring the identical M9 check."""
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
        model_config={"model_type": "m10_lite", "model_seed": 0}, **roots,
    )

    assert len(calls) == 1
    training_frame, feature_set_used = calls[0]
    assert BOOKING_REWARD_COLUMN in training_frame.columns
    assert set(training_frame[BOOKING_REWARD_COLUMN].unique()) <= {0.0, 1.0}
    assert feature_set_used == "M10_LITE"
    for name in M10_LITE_FEATURE_NAMES:
        assert name in training_frame.columns


def test_b0_b1_naive_booking_fit_input_is_unaffected_by_m10_lite_existing(tmp_path):
    """Regression guard: adding m10_lite's training-input branch must not
    change what B0/B1/naive_booking are fit on."""
    import sys

    sys.path.insert(0, str(REPO_ROOT / "tests"))
    from test_run_single import VALID_B1_WEIGHTS, make_small_taxonomy, make_small_zones, make_world_config

    from experiments.run_single import _build_train_fit_input

    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    roots = dict(
        ground_truth_root=tmp_path / "ground_truth",
        observable_root=tmp_path / "observable",
        cache_root=tmp_path / "cache" / "worlds",
    )
    from experiments.run_single import acquire_world, fit_price_fallback_state, tasks_for_split

    world = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)
    fitted_price_state = fit_price_fallback_state(world.tasks, world.split_assignment)

    from experiments.run_single import build_split_feature_frame

    feature_frames = {
        split_name: build_split_feature_frame(
            "B1", tasks_for_split(world, split_name), world, taxonomy, zones,
            world_config["detour_factor"], fitted_price_state,
        )
        for split_name in ("train", "val", "test")
    }

    fit_input = _build_train_fit_input(
        "b1", feature_frames, world, taxonomy, zones, world_config["detour_factor"], fitted_price_state, "B1",
    )
    pd.testing.assert_frame_equal(fit_input, feature_frames["train"])


# ===========================================================================
# Phase 7: explicit M9-vs-M10_LITE parity guarantee
# ===========================================================================

def test_m10_lite_and_m9_share_the_identical_booking_target_definition():
    """Both rely on the SAME single existing definition
    (evaluation.ips.extract_reward / RewardKind.BOOKING via
    experiments.reward_training_data.build_reward_training_frame) --
    neither model file defines or references a target of its own; proven
    by both sharing the identical BOOKING_REWARD_COLUMN name/value."""
    assert BOOKING_REWARD_COLUMN == M9_BOOKING_REWARD_COLUMN == "booking_reward"


def test_m10_lite_and_m9_use_the_same_learner_class():
    m9 = NaiveBookingRanker()
    m10_lite = M10LiteBookingRanker()
    assert type(m9._model) is type(m10_lite._model) is BookingRewardModel


def test_m10_lite_and_m9_differ_only_in_feature_names_passed_to_booking_reward_model():
    m9 = NaiveBookingRanker()
    m10_lite = M10LiteBookingRanker()
    assert m9._model._feature_names == tuple(FEATURE_SETS["B1"])
    assert m10_lite._model._feature_names == tuple(FEATURE_SETS["M10_LITE"])
    assert m10_lite._model._feature_names[:7] == m9._model._feature_names
    assert set(m10_lite._model._feature_names) - set(m9._model._feature_names) == {
        "urgency", "budget_missing", "completion_rate", "contact_booking_conversion",
    }
    # Every other constructor default is identical (both call BookingRewardModel
    # with the library-default C, never overridden by either ranker).
    assert m9._model._C == m10_lite._model._C == 1.0
