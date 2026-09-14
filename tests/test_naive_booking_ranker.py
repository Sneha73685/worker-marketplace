"""
Tests for models/naive_booking_ranker.py (NaiveBookingRanker) -- M9's first
genuinely learned Ranker.

Two fixture tiers, matching tests/test_reward_model.py's own established
convention:

  A. Small, hand-built reward-labeled training frames -- exercise
     NaiveBookingRanker directly (fit/score), with no world generation at
     all.

  B. A small, hand-built ObservableWorld (mirrors tests/test_reward_model.py's
     own _workers/_taxonomy/_zones/_task/_interaction_row/_world helpers,
     independently duplicated here per this suite's "each test file is
     self-contained" convention) -- exercises the real experiments.run_single
     integration end to end.

Core thesis under test: this is a plain composition around
models.reward_booking.BookingRewardModel (never a rename, never a shared
mutable instance with DR's own reward model), it satisfies the Ranker
protocol exactly like B0Nearest/B1Weighted, it never treats an unexposed
candidate as a negative example, model_seed is genuinely threaded to the
underlying estimator's fit call, and it imports nothing from simulator/,
evaluation/, or experiments/.
"""

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.naive_booking_ranker import BOOKING_REWARD_COLUMN, NaiveBookingRanker
from models.reward_booking import REWARD_FEATURE_NAMES, BookingRewardModel

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL_SOURCE = REPO_ROOT / "models" / "naive_booking_ranker.py"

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
# Import-boundary / leakage source inspection (test items 11-12)
# ===========================================================================

def test_naive_booking_ranker_imports_no_forbidden_modules():
    imported = _imported_modules(MODEL_SOURCE)
    forbidden_prefixes = ("simulator", "evaluation", "experiments")
    hit = {m for m in imported if m.split(".")[0] in forbidden_prefixes}
    assert not hit, f"models/naive_booking_ranker.py imports forbidden module(s): {hit}"


def test_naive_booking_ranker_does_not_import_reward_training_data():
    """Training-data construction belongs to the experiment pipeline, not
    the model -- explicit, separate check beyond the generic prefix scan
    above, since experiments.reward_training_data is the one specific
    module this class must never reach for."""
    imported = _imported_modules(MODEL_SOURCE)
    assert not any("reward_training_data" in m for m in imported)


def test_naive_booking_ranker_source_never_references_hidden_state_or_forbidden_fields():
    """Inspects only the actual method bodies (never the module docstring,
    which legitimately DISCUSSES propensity/exposure-rank/rank_position in
    prose to explain why this class never uses them) -- mirrors tests/
    test_reward_model.py's own docstring-vs-code distinction."""
    for func in (NaiveBookingRanker.__init__, NaiveBookingRanker.fit, NaiveBookingRanker.score):
        source = inspect.getsource(func)
        for term in _FORBIDDEN_TERMS:
            assert term not in source, f"{func.__qualname__} source references forbidden term {term!r}"


def test_naive_booking_ranker_does_not_modify_reward_booking_module():
    """Composition, never modification: this class must not monkeypatch,
    subclass-and-override, or otherwise alter BookingRewardModel's own
    behavior -- verified by confirming the class object itself is
    untouched (identity check on a fresh import) and that fitting a
    NaiveBookingRanker leaves a SEPARATE, independently constructed
    BookingRewardModel instance able to be fit differently."""
    from models import reward_booking as reward_booking_module

    assert reward_booking_module.BookingRewardModel is BookingRewardModel

    frame = _train_frame([
        _feature_row(booking_reward=1.0, distance_ratio=0.1),
        _feature_row(booking_reward=0.0, distance_ratio=0.9),
    ])
    ranker = NaiveBookingRanker()
    ranker.fit(frame, groups=pd.Series(["t1", "t2"]), seed=1)

    independent_reward_model = BookingRewardModel()
    independent_reward_model.fit(
        frame[list(REWARD_FEATURE_NAMES)],
        pd.Series([0.0, 1.0]),  # deliberately the OPPOSITE labels
        seed=1,
    )
    # If these were secretly the same underlying object, fitting the
    # "independent" one to opposite labels would have mutated the
    # ranker's own predictions too.
    ranker_pred = ranker.score(frame)
    independent_pred = independent_reward_model.predict_proba(frame)
    assert not np.allclose(ranker_pred, independent_pred)


# ===========================================================================
# Tier A: NaiveBookingRanker direct tests (no world generation)
# ===========================================================================

def _feature_row(*, booking_reward: float, task_id="t1", worker_id="w1", **overrides) -> dict:
    base = dict(
        task_id=task_id, worker_id=worker_id,
        distance_ratio=0.3, category_match=1.0, lexical_overlap=0.2,
        years_experience=1.5, price_fit=0.8, verification_flag=True, smoothed_reputation=3.5,
    )
    base.update(overrides)
    base[BOOKING_REWARD_COLUMN] = booking_reward
    return base


def _train_frame(rows: list) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _candidate_frame(rows: list) -> pd.DataFrame:
    """A plain (no booking_reward) candidate feature frame -- what
    ranker.score() actually receives in run_single, for every split."""
    frame = _train_frame(rows)
    return frame.drop(columns=[BOOKING_REWARD_COLUMN])


def _fitted_ranker(rows: list, *, seed=1) -> NaiveBookingRanker:
    ranker = NaiveBookingRanker()
    frame = _train_frame(rows)
    groups = pd.Series(["t1"] * len(rows))
    ranker.fit(frame, groups, seed)
    return ranker


# --- 1. Ranker protocol ----------------------------------------------------

def test_satisfies_ranker_protocol_shape():
    ranker = NaiveBookingRanker()
    assert hasattr(ranker, "fit") and callable(ranker.fit)
    assert hasattr(ranker, "score") and callable(ranker.score)
    fit_params = list(inspect.signature(ranker.fit).parameters)
    assert fit_params == ["train_features", "groups", "seed"]
    score_params = list(inspect.signature(ranker.score).parameters)
    assert score_params == ["candidate_features"]


# --- 2. Accepts exactly B1's 7 features ------------------------------------

def test_reward_feature_names_are_exactly_b1s_seven():
    from features.feature_sets import FEATURE_SETS

    assert REWARD_FEATURE_NAMES == tuple(FEATURE_SETS["B1"])


# --- 3/4/5/6. fit produces a usable model; score shape/order/range --------

def test_fit_then_score_returns_one_probability_per_row_in_order():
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
    """Unlike B0Nearest's -distance_ratio trick, a HIGHER predicted
    probability must produce a HIGHER score (the harness sorts
    descending) -- this is the one thing that would silently invert the
    entire ranking if gotten wrong."""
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


# --- 7. Determinism given fixed data + seed --------------------------------

def test_same_training_data_and_seed_is_deterministic():
    rows = [
        _feature_row(booking_reward=1.0, worker_id="A", distance_ratio=0.1, smoothed_reputation=4.5),
        _feature_row(booking_reward=0.0, worker_id="B", distance_ratio=0.9, smoothed_reputation=1.0),
        _feature_row(booking_reward=1.0, worker_id="C", distance_ratio=0.4, smoothed_reputation=3.0),
        _feature_row(booking_reward=0.0, worker_id="D", distance_ratio=0.6, smoothed_reputation=2.0),
    ]
    frame = _train_frame(rows)
    groups = pd.Series(["t1"] * len(rows))

    ranker_a = NaiveBookingRanker()
    ranker_a.fit(frame, groups, seed=42)
    ranker_b = NaiveBookingRanker()
    ranker_b.fit(frame, groups, seed=42)

    candidates = _candidate_frame(rows)
    np.testing.assert_array_equal(ranker_a.score(candidates), ranker_b.score(candidates))


# --- 8. model_seed genuinely threaded to the underlying estimator ---------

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
    ranker = NaiveBookingRanker()
    ranker.fit(_train_frame(rows), pd.Series(["t1", "t1"]), seed=777)

    assert captured["seed"] == 777


def test_different_model_seeds_may_produce_identical_scores_lbfgs_is_deterministic():
    """Documents CURRENT behavior explicitly (models/reward_booking.py's
    own docstring): lbfgs is deterministic given fixed data regardless of
    random_state, so model_seed is genuinely CONSUMED (see the spy test
    above) but does not necessarily change output -- this is expected,
    not a bug, and this test exists so a future change to the solver is
    forced to consciously revisit this assumption rather than silently
    breaking it."""
    rows = [
        _feature_row(booking_reward=1.0, worker_id="A", distance_ratio=0.1, smoothed_reputation=4.5),
        _feature_row(booking_reward=0.0, worker_id="B", distance_ratio=0.9, smoothed_reputation=1.0),
        _feature_row(booking_reward=1.0, worker_id="C", distance_ratio=0.4, smoothed_reputation=3.0),
        _feature_row(booking_reward=0.0, worker_id="D", distance_ratio=0.6, smoothed_reputation=2.0),
    ]
    frame = _train_frame(rows)
    groups = pd.Series(["t1"] * len(rows))

    ranker_seed_1 = NaiveBookingRanker()
    ranker_seed_1.fit(frame, groups, seed=1)
    ranker_seed_2 = NaiveBookingRanker()
    ranker_seed_2.fit(frame, groups, seed=999999)

    candidates = _candidate_frame(rows)
    np.testing.assert_array_equal(ranker_seed_1.score(candidates), ranker_seed_2.score(candidates))


# --- 9. Single-class training fallback is inherited, not reimplemented ----

def test_single_class_training_uses_existing_constant_fallback():
    rows = [
        _feature_row(booking_reward=1.0, worker_id="A", distance_ratio=0.1),
        _feature_row(booking_reward=1.0, worker_id="B", distance_ratio=0.9),
    ]
    ranker = _fitted_ranker(rows)
    predicted = ranker.score(_candidate_frame([_feature_row(booking_reward=0.0, worker_id="X", distance_ratio=0.5)]))
    assert predicted[0] == pytest.approx(1.0)


# --- 10. Missing required columns fail clearly -----------------------------

def test_fit_with_missing_feature_column_raises_clearly():
    rows = [_feature_row(booking_reward=1.0), _feature_row(booking_reward=0.0, worker_id="B")]
    frame = _train_frame(rows).drop(columns=["distance_ratio"])
    ranker = NaiveBookingRanker()
    with pytest.raises(KeyError):
        ranker.fit(frame, pd.Series(["t1", "t1"]), seed=1)


def test_fit_with_missing_booking_reward_column_raises_clearly():
    rows = [_feature_row(booking_reward=1.0), _feature_row(booking_reward=0.0, worker_id="B")]
    frame = _train_frame(rows).drop(columns=[BOOKING_REWARD_COLUMN])
    ranker = NaiveBookingRanker()
    with pytest.raises(KeyError):
        ranker.fit(frame, pd.Series(["t1", "t1"]), seed=1)


def test_score_with_missing_feature_column_raises_clearly():
    ranker = _fitted_ranker([
        _feature_row(booking_reward=1.0, worker_id="A"),
        _feature_row(booking_reward=0.0, worker_id="B", distance_ratio=0.9),
    ])
    candidates = _candidate_frame([_feature_row(booking_reward=0.0, worker_id="X")]).drop(columns=["price_fit"])
    with pytest.raises(KeyError):
        ranker.score(candidates)


# --- 12. Worker/task IDs never used as features ----------------------------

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


# --- groups is accepted but never read -------------------------------------

def test_groups_argument_is_accepted_but_never_used():
    rows = [
        _feature_row(booking_reward=1.0, worker_id="A", distance_ratio=0.1),
        _feature_row(booking_reward=0.0, worker_id="B", distance_ratio=0.9),
    ]
    frame = _train_frame(rows)
    candidates = _candidate_frame(rows)

    ranker_real_groups = NaiveBookingRanker()
    ranker_real_groups.fit(frame, pd.Series(["t1", "t1"]), seed=1)

    ranker_garbage_groups = NaiveBookingRanker()
    ranker_garbage_groups.fit(frame, pd.Series(["nonsense", "also_nonsense"]), seed=1)

    np.testing.assert_array_equal(
        ranker_real_groups.score(candidates), ranker_garbage_groups.score(candidates),
    )


def test_naive_booking_ranker_source_never_references_groups_contents():
    source = inspect.getsource(NaiveBookingRanker.fit)
    # `groups` appears only as a parameter name -- its VALUE is never
    # indexed, iterated, or compared anywhere in the method body.
    assert "groups[" not in source and "groups." not in source and "in groups" not in source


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


def _taxonomy() -> dict:
    return {
        "categories": [{"category_id": "plumbing"}, {"category_id": "electrical"}],
        "sub_skills": [], "crosscutting_skills": [], "bridge_skills": [],
        "task_types": [{"task_type_id": "t", "category_weights": {"plumbing": 1.0}}],
    }


def _zones() -> dict:
    return {"zones": [{"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"}]}


def _task(task_id: str, posted_at: pd.Timestamp, **overrides) -> dict:
    base = dict(
        task_id=task_id, posted_at=posted_at, customer_id="cust_1", zone_id="z1",
        declared_category="plumbing", free_text="leaking pipe", urgency=2, budget=120.0,
    )
    base.update(overrides)
    return base


def _interaction_row(task_id: str, worker_id: str, funnel_depth: int, **overrides) -> dict:
    base = dict(
        interaction_id=f"int_{task_id}_{worker_id}", task_id=task_id, worker_id=worker_id,
        rank_position=1, funnel_depth=funnel_depth,
        booking_outcome=("completed" if funnel_depth >= 3 else None),
        rating=np.nan, viewed_at=pd.NaT, contacted_at=pd.NaT, booked_at=pd.NaT, completed_at=pd.NaT,
        policy_id="baseline_v1",
    )
    base.update(overrides)
    return base


def _world(tasks: list, split_assignment: pd.DataFrame, interactions: list):
    from experiments.run_single import ObservableWorld

    return ObservableWorld(
        world_id="test_world",
        workers=_workers(),
        customers=pd.DataFrame({"customer_id": ["cust_1"]}),
        tasks=pd.DataFrame(tasks),
        interactions=pd.DataFrame(interactions),
        split_assignment=split_assignment,
    )


def test_run_single_executes_naive_booking_end_to_end_on_a_real_generated_world(tmp_path):
    """The exact required integration check: run_single can execute the
    new model type end-to-end on a real generated (not hand-built) world,
    mirroring tests/test_run_single.py's own test_full_pipeline_b0_and_b1_
    end_to_end."""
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
        model_config={"model_type": "naive_booking", "model_seed": 0}, **roots,
    )
    assert isinstance(result, ExperimentRunResult)
    assert result.feature_set == "B1"
    for split_name in ("train", "val", "test"):
        scores = result.scores[split_name]["score"].to_numpy()
        assert np.all(scores >= 0.0) and np.all(scores <= 1.0)


def test_run_single_naive_booking_never_assigns_reward_to_unexposed_candidates(tmp_path, monkeypatch):
    """Structural proof that fitting happens on the reward-labeled,
    exposure-selected frame (via build_reward_training_frame, unmodified)
    -- never on the plain W(q) frame -- by spying on the exact function
    that enforces the exposure-selection discipline."""
    import sys

    sys.path.insert(0, str(REPO_ROOT / "tests"))
    from test_run_single import make_small_taxonomy, make_small_zones, make_world_config

    import experiments.reward_training_data as rtd_module
    from experiments.run_single import run_single

    calls = []
    original = rtd_module.build_reward_training_frame

    def _spy(*args, **kwargs):
        frame = original(*args, **kwargs)
        calls.append(frame)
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
        model_config={"model_type": "naive_booking", "model_seed": 0}, **roots,
    )

    assert len(calls) == 1
    training_frame = calls[0]
    assert BOOKING_REWARD_COLUMN in training_frame.columns
    assert set(training_frame[BOOKING_REWARD_COLUMN].unique()) <= {0.0, 1.0}


def test_b0_b1_fit_input_is_unaffected_by_naive_booking_existing(tmp_path):
    """Regression guard: adding naive_booking's special training-input
    branch must not change what B0/B1 are fit on."""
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
    from features.feature_sets import build_candidate_feature_frame  # noqa: F401 -- ensures import path exists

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
