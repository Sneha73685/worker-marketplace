"""
Tests for models/reward_booking.py (BookingRewardModel, RewardModelDiagnostics)
and experiments/reward_training_data.py (build_reward_training_frame) --
the Doubly Robust Evaluation milestone's leakage-safe reward-model layer.

Two fixture tiers, matching tests/test_run_single.py's own established
convention:

  A. Small, hand-built B1-shaped feature frames -- exercise
     BookingRewardModel directly (fit/predict_proba/evaluate), with no
     world generation at all.

  B. A small, hand-built ObservableWorld (mirrors tests/test_run_single.py's
     own _make_workers/_make_task/_make_taxonomy/_make_zones/
     _make_observable_world helpers, independently duplicated here per this
     test suite's existing "each test file is self-contained" convention)
     -- exercises build_reward_training_frame's leakage/exposure-selection
     behavior against the real point-in-time feature pipeline.

Core thesis under test: an unexposed candidate contributes NO training row
(never a fabricated reward=0); a task's own outcome can never affect its
own features (point-in-time strictness); future interactions can never
affect an earlier task's features; hidden state/suitability/propensity/
exposure_rank never reach the reward model as a feature; train/val/test
separation is respected; and probability outputs are always in [0, 1].
"""

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.reward_training_data import REWARD_COLUMN, build_reward_training_frame
from experiments.run_single import ObservableWorld, tasks_for_split
from features.feature_sets import FEATURE_SETS, fit_price_fallback_state
from models.reward_booking import REWARD_FEATURE_NAMES, BookingRewardModel, RewardModelDiagnostics

REPO_ROOT = Path(__file__).resolve().parent.parent
REWARD_MODEL_SOURCE = REPO_ROOT / "models" / "reward_booking.py"
REWARD_TRAINING_DATA_SOURCE = REPO_ROOT / "experiments" / "reward_training_data.py"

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
# Leakage-boundary source inspection (Part 10, items 6-9)
# ===========================================================================

def test_reward_model_source_never_references_hidden_state_or_forbidden_fields():
    source = REWARD_MODEL_SOURCE.read_text()
    for term in _FORBIDDEN_TERMS:
        assert term not in source, f"models/reward_booking.py references forbidden term {term!r}"


def test_reward_training_data_source_never_references_hidden_state_or_forbidden_fields():
    """Inspects only the actual function bodies (never the module
    docstring, which legitimately DISCUSSES propensity/exposure-rank in
    prose to explain why this file never uses them) -- mirrors tests/
    test_ips.py's own docstring-vs-code distinction."""
    from experiments import reward_training_data as rtd

    for func in (rtd.build_reward_training_frame,):
        source = inspect.getsource(func)
        for term in _FORBIDDEN_TERMS:
            assert term not in source, f"{func.__name__} source references forbidden term {term!r}"


def test_reward_model_does_not_import_evaluation():
    """Part 20: 'the reward model should not import evaluation. Avoid
    circular dependencies.'"""
    imported = _imported_modules(REWARD_MODEL_SOURCE)
    assert not any(m == "evaluation" or m.startswith("evaluation.") for m in imported)


def test_reward_feature_names_match_b1_exactly():
    assert REWARD_FEATURE_NAMES == tuple(FEATURE_SETS["B1"])
    assert "propensity" not in REWARD_FEATURE_NAMES
    assert "exposure_rank" not in REWARD_FEATURE_NAMES
    assert "rank_position" not in REWARD_FEATURE_NAMES


# ===========================================================================
# Tier A: BookingRewardModel direct tests (no world generation)
# ===========================================================================

def _feature_row(**overrides) -> dict:
    base = dict(
        distance_ratio=0.3, category_match=1.0, lexical_overlap=0.2,
        years_experience=1.5, price_fit=0.8, verification_flag=True, smoothed_reputation=3.5,
    )
    base.update(overrides)
    return base


def _feature_frame(rows: list) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_predict_proba_before_fit_raises():
    model = BookingRewardModel()
    with pytest.raises(RuntimeError, match="call fit"):
        model.predict_proba(_feature_frame([_feature_row()]))


def test_fit_on_empty_data_raises():
    model = BookingRewardModel()
    empty = pd.DataFrame(columns=list(REWARD_FEATURE_NAMES))
    with pytest.raises(ValueError, match="zero training rows"):
        model.fit(empty, pd.Series([], dtype=float), seed=1)


def test_fit_mismatched_lengths_raises():
    model = BookingRewardModel()
    features = _feature_frame([_feature_row()])
    with pytest.raises(ValueError, match="row"):
        model.fit(features, pd.Series([1.0, 0.0]), seed=1)


def test_fit_rejects_non_binary_rewards():
    model = BookingRewardModel()
    features = _feature_frame([_feature_row(), _feature_row()])
    with pytest.raises(ValueError, match="binary"):
        model.fit(features, pd.Series([1.0, 0.5]), seed=1)


def test_predict_proba_output_in_unit_interval():
    rows = [
        _feature_row(distance_ratio=0.1, smoothed_reputation=4.5, verification_flag=True),
        _feature_row(distance_ratio=0.9, smoothed_reputation=1.5, verification_flag=False),
        _feature_row(distance_ratio=0.5, category_match=np.nan, smoothed_reputation=3.0),
    ]
    features = _feature_frame(rows)
    rewards = pd.Series([1.0, 0.0, 1.0])
    model = BookingRewardModel()
    model.fit(features, rewards, seed=7)
    predicted = model.predict_proba(features)
    assert len(predicted) == 3
    assert np.all(predicted >= 0.0) and np.all(predicted <= 1.0)


def test_category_match_nan_is_filled_not_dropped():
    """category_match's genuine NaN (task category missing) must be
    handled, never raise and never silently drop the row -- mirrors
    models/b1_weighted.py's own fillna(0.0) convention exactly."""
    rows = [_feature_row(category_match=np.nan), _feature_row(category_match=1.0)]
    features = _feature_frame(rows)
    model = BookingRewardModel()
    model.fit(features, pd.Series([0.0, 1.0]), seed=1)
    predicted = model.predict_proba(_feature_frame([_feature_row(category_match=np.nan)]))
    assert np.isfinite(predicted).all()


def test_deterministic_seed_behavior():
    rows = [
        _feature_row(distance_ratio=0.1, smoothed_reputation=4.5),
        _feature_row(distance_ratio=0.9, smoothed_reputation=1.0),
        _feature_row(distance_ratio=0.4, smoothed_reputation=3.0),
        _feature_row(distance_ratio=0.6, smoothed_reputation=2.0),
    ]
    features = _feature_frame(rows)
    rewards = pd.Series([1.0, 0.0, 1.0, 0.0])

    model_a = BookingRewardModel()
    model_a.fit(features, rewards, seed=42)
    model_b = BookingRewardModel()
    model_b.fit(features, rewards, seed=42)

    np.testing.assert_array_equal(model_a.predict_proba(features), model_b.predict_proba(features))


def test_all_positive_training_data_predicts_constant_one():
    rows = [_feature_row(distance_ratio=0.1), _feature_row(distance_ratio=0.9)]
    features = _feature_frame(rows)
    model = BookingRewardModel()
    diagnostics = model.fit(features, pd.Series([1.0, 1.0]), seed=1)
    assert diagnostics.positive_count == 2 and diagnostics.negative_count == 0
    predicted = model.predict_proba(_feature_frame([_feature_row(distance_ratio=0.5)]))
    assert predicted[0] == pytest.approx(1.0)


def test_all_negative_training_data_predicts_constant_zero():
    rows = [_feature_row(distance_ratio=0.1), _feature_row(distance_ratio=0.9)]
    features = _feature_frame(rows)
    model = BookingRewardModel()
    diagnostics = model.fit(features, pd.Series([0.0, 0.0]), seed=1)
    assert diagnostics.positive_count == 0 and diagnostics.negative_count == 2
    predicted = model.predict_proba(_feature_frame([_feature_row(distance_ratio=0.5)]))
    assert predicted[0] == pytest.approx(0.0)


def test_fit_returns_training_diagnostics():
    rows = [_feature_row(distance_ratio=x) for x in (0.1, 0.3, 0.5, 0.7, 0.9)]
    features = _feature_frame(rows)
    rewards = pd.Series([1.0, 1.0, 0.0, 0.0, 0.0])
    model = BookingRewardModel()
    diagnostics = model.fit(features, rewards, seed=1)
    assert isinstance(diagnostics, RewardModelDiagnostics)
    assert diagnostics.row_count == 5
    assert diagnostics.positive_count == 2
    assert diagnostics.negative_count == 3
    assert diagnostics.positive_rate == pytest.approx(0.4)
    assert np.isfinite(diagnostics.log_loss)
    assert np.isfinite(diagnostics.brier_score)


def test_evaluate_uses_fitted_model_without_refitting():
    train_rows = [_feature_row(distance_ratio=x) for x in (0.1, 0.9)]
    train_features = _feature_frame(train_rows)
    model = BookingRewardModel()
    model.fit(train_features, pd.Series([1.0, 0.0]), seed=3)

    held_out = _feature_frame([_feature_row(distance_ratio=0.2), _feature_row(distance_ratio=0.8)])
    held_out_rewards = pd.Series([1.0, 0.0])
    diagnostics = model.evaluate(held_out, held_out_rewards)
    assert diagnostics.row_count == 2
    assert np.isfinite(diagnostics.brier_score)


# ===========================================================================
# Tier B: build_reward_training_frame against a small hand-built world
# ===========================================================================

def _workers() -> pd.DataFrame:
    return pd.DataFrame({
        "worker_id": ["worker_000001", "worker_000002", "worker_000003"],
        "zone_id": ["z1", "z1", "z1"],
        "service_radius_km": [50.0, 50.0, 50.0],
        "declared_category": ["plumbing", "plumbing", "plumbing"],
        "declared_subskill_tags": [["pipe"], ["pipe"], ["pipe"]],
        "years_experience": [2, 5, 1],
        "declared_price": [400.0, 500.0, 300.0],
        "verification_flag": [True, False, True],
        "joined_at": [pd.Timestamp("2024-01-01")] * 3,
    })


def _taxonomy() -> dict:
    return {"categories": [{"category_id": "plumbing"}], "bridge_skills": []}


def _zones() -> dict:
    return {"zones": [{"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"}]}


def _task(task_id: str, posted_at: pd.Timestamp, **overrides) -> dict:
    base = dict(
        task_id=task_id, customer_id="cust_000001", zone_id="z1", declared_category="plumbing",
        free_text="fix pipe", urgency=1, budget=400.0, posted_at=posted_at,
    )
    base.update(overrides)
    return base


def _interaction_row(task_id: str, worker_id: str, funnel_depth: int, **overrides) -> dict:
    base = dict(
        interaction_id=f"interaction_{task_id}_{worker_id}", task_id=task_id, worker_id=worker_id,
        rank_position=1, funnel_depth=funnel_depth, booking_outcome=None, rating=np.nan,
        viewed_at=pd.NaT, contacted_at=pd.NaT, booked_at=pd.NaT, completed_at=pd.NaT,
        policy_id="baseline_v1",
    )
    base.update(overrides)
    return base


def _world(tasks: list, split_assignment: pd.DataFrame, interactions: list) -> ObservableWorld:
    return ObservableWorld(
        world_id="test_world",
        workers=_workers(),
        customers=pd.DataFrame({"customer_id": ["cust_000001"], "zone_id": ["z1"], "joined_at": [pd.Timestamp("2024-01-01")]}),
        tasks=pd.DataFrame(tasks),
        interactions=pd.DataFrame(interactions) if interactions else pd.DataFrame(
            columns=["interaction_id", "task_id", "worker_id", "rank_position", "funnel_depth",
                     "booking_outcome", "rating", "viewed_at", "contacted_at", "booked_at", "completed_at", "policy_id"]
        ),
        split_assignment=split_assignment,
    )


def _fitted_price_state(world: ObservableWorld) -> dict:
    return fit_price_fallback_state(world.tasks, world.split_assignment)


def test_only_exposed_candidates_become_training_rows():
    """Part 10 items 1/2: a task with 3 W(q) candidates but only 2 exposed
    (interaction rows) yields exactly 2 training rows -- the unexposed
    candidate contributes NO row, never a fabricated reward=0."""
    task = _task("task_000001", pd.Timestamp("2024-06-01"))
    interactions = [
        _interaction_row("task_000001", "worker_000001", funnel_depth=3, booking_outcome="not_completed"),
        _interaction_row("task_000001", "worker_000002", funnel_depth=0),
        # worker_000003 is in W(q) but has NO interaction row -- unexposed
    ]
    split_assignment = pd.DataFrame({"task_id": ["task_000001"], "split_name": ["train"], "day_index": [0]})
    world = _world([task], split_assignment, interactions)
    fitted_price_state = _fitted_price_state(world)

    frame = build_reward_training_frame(
        world, _taxonomy(), _zones(), detour_factor=1.3, fitted_price_state=fitted_price_state,
        split_tasks=tasks_for_split(world, "train"),
    )

    assert set(frame["worker_id"]) == {"worker_000001", "worker_000002"}
    assert "worker_000003" not in set(frame["worker_id"])
    assert len(frame) == 2
    row1 = frame[frame["worker_id"] == "worker_000001"].iloc[0]
    row2 = frame[frame["worker_id"] == "worker_000002"].iloc[0]
    assert row1[REWARD_COLUMN] == pytest.approx(1.0)  # funnel_depth 3 -> booked
    assert row2[REWARD_COLUMN] == pytest.approx(0.0)  # funnel_depth 0 -> not booked


def test_training_frame_columns_are_exactly_features_plus_reward():
    task = _task("task_000001", pd.Timestamp("2024-06-01"))
    interactions = [_interaction_row("task_000001", "worker_000001", funnel_depth=4, booking_outcome="completed")]
    split_assignment = pd.DataFrame({"task_id": ["task_000001"], "split_name": ["train"], "day_index": [0]})
    world = _world([task], split_assignment, interactions)
    frame = build_reward_training_frame(
        world, _taxonomy(), _zones(), detour_factor=1.3, fitted_price_state=_fitted_price_state(world),
        split_tasks=tasks_for_split(world, "train"),
    )
    assert list(frame.columns) == ["task_id", "worker_id", *FEATURE_SETS["B1"], REWARD_COLUMN]
    assert "propensity" not in frame.columns
    assert "exposure_rank" not in frame.columns
    assert "rank_position" not in frame.columns


def test_empty_split_tasks_returns_empty_frame_with_correct_columns():
    world = _world([], pd.DataFrame(columns=["task_id", "split_name", "day_index"]), [])
    empty_tasks = pd.DataFrame(columns=["task_id", "posted_at"])
    frame = build_reward_training_frame(
        world, _taxonomy(), _zones(), detour_factor=1.3, fitted_price_state={"category_medians": {}, "global_median": 100.0},
        split_tasks=empty_tasks,
    )
    assert len(frame) == 0
    assert REWARD_COLUMN in frame.columns


def test_target_task_own_outcome_cannot_leak_into_its_own_features():
    """Part 10 item 1/3: two otherwise-identical worlds differ ONLY in
    worker_000001's own outcome on the SAME task it's being scored for --
    smoothed_reputation must be identical in both, since posted_at < as_of
    is strict (features/point_in_time.py's own documented rule)."""
    task = _task("task_000001", pd.Timestamp("2024-06-01"))
    split_assignment = pd.DataFrame({"task_id": ["task_000001"], "split_name": ["train"], "day_index": [0]})

    interactions_bad = [_interaction_row("task_000001", "worker_000001", funnel_depth=0)]
    interactions_great = [
        _interaction_row("task_000001", "worker_000001", funnel_depth=4, booking_outcome="completed", rating=5),
    ]

    world_bad = _world([task], split_assignment, interactions_bad)
    world_great = _world([task], split_assignment, interactions_great)

    frame_bad = build_reward_training_frame(
        world_bad, _taxonomy(), _zones(), detour_factor=1.3, fitted_price_state=_fitted_price_state(world_bad),
        split_tasks=tasks_for_split(world_bad, "train"),
    )
    frame_great = build_reward_training_frame(
        world_great, _taxonomy(), _zones(), detour_factor=1.3, fitted_price_state=_fitted_price_state(world_great),
        split_tasks=tasks_for_split(world_great, "train"),
    )

    rep_bad = frame_bad[frame_bad["worker_id"] == "worker_000001"]["smoothed_reputation"].iloc[0]
    rep_great = frame_great[frame_great["worker_id"] == "worker_000001"]["smoothed_reputation"].iloc[0]
    assert rep_bad == pytest.approx(rep_great)  # task's own outcome never affects its own features
    # but the REWARD LABEL correctly differs, since that's the observed outcome being predicted
    assert frame_bad[frame_bad["worker_id"] == "worker_000001"][REWARD_COLUMN].iloc[0] == pytest.approx(0.0)
    assert frame_great[frame_great["worker_id"] == "worker_000001"][REWARD_COLUMN].iloc[0] == pytest.approx(1.0)


def test_future_task_interaction_cannot_affect_historical_feature():
    """Part 10 item 3: an EARLIER task's smoothed_reputation feature must
    be identical whether or not a LATER task's interaction (for the same
    worker) is present."""
    earlier = _task("task_000001", pd.Timestamp("2024-06-01"))
    later = _task("task_000002", pd.Timestamp("2024-07-01"))
    split_assignment = pd.DataFrame({
        "task_id": ["task_000001", "task_000002"], "split_name": ["train", "train"], "day_index": [0, 1],
    })

    interactions_without_future = [_interaction_row("task_000001", "worker_000001", funnel_depth=1)]
    interactions_with_future = interactions_without_future + [
        _interaction_row("task_000002", "worker_000001", funnel_depth=4, booking_outcome="completed", rating=5),
    ]

    world_a = _world([earlier, later], split_assignment, interactions_without_future)
    world_b = _world([earlier, later], split_assignment, interactions_with_future)

    frame_a = build_reward_training_frame(
        world_a, _taxonomy(), _zones(), detour_factor=1.3, fitted_price_state=_fitted_price_state(world_a),
        split_tasks=tasks_for_split(world_a, "train"),
    )
    frame_b = build_reward_training_frame(
        world_b, _taxonomy(), _zones(), detour_factor=1.3, fitted_price_state=_fitted_price_state(world_b),
        split_tasks=tasks_for_split(world_b, "train"),
    )

    rep_a = frame_a[(frame_a["task_id"] == "task_000001") & (frame_a["worker_id"] == "worker_000001")]["smoothed_reputation"].iloc[0]
    rep_b = frame_b[(frame_b["task_id"] == "task_000001") & (frame_b["worker_id"] == "worker_000001")]["smoothed_reputation"].iloc[0]
    assert rep_a == pytest.approx(rep_b)


def test_val_and_test_tasks_are_never_included_when_building_train_frame():
    """Part 10 item 4: train/test separation."""
    train_task = _task("task_000001", pd.Timestamp("2024-06-01"))
    val_task = _task("task_000002", pd.Timestamp("2024-06-02"))
    test_task = _task("task_000003", pd.Timestamp("2024-06-03"))
    split_assignment = pd.DataFrame({
        "task_id": ["task_000001", "task_000002", "task_000003"],
        "split_name": ["train", "val", "test"], "day_index": [0, 1, 2],
    })
    interactions = [
        _interaction_row("task_000001", "worker_000001", funnel_depth=3),
        _interaction_row("task_000002", "worker_000001", funnel_depth=4, booking_outcome="completed"),
        _interaction_row("task_000003", "worker_000001", funnel_depth=4, booking_outcome="completed"),
    ]
    world = _world([train_task, val_task, test_task], split_assignment, interactions)

    train_frame = build_reward_training_frame(
        world, _taxonomy(), _zones(), detour_factor=1.3, fitted_price_state=_fitted_price_state(world),
        split_tasks=tasks_for_split(world, "train"),
    )
    assert set(train_frame["task_id"]) == {"task_000001"}
    assert "task_000002" not in set(train_frame["task_id"])
    assert "task_000003" not in set(train_frame["task_id"])


# ===========================================================================
# Target abstraction: target_name parameter (Target/Reward Design milestone)
# ===========================================================================

def test_default_target_name_is_booking_and_output_is_unchanged():
    """T0's own default output, with and without an explicit target_name,
    must be byte-for-byte identical -- the core 'default behavior MUST
    remain byte-for-byte semantically equivalent' requirement."""
    task = _task("task_000001", pd.Timestamp("2024-06-01"))
    interactions = [
        _interaction_row("task_000001", "worker_000001", funnel_depth=3, booking_outcome="not_completed"),
        _interaction_row("task_000001", "worker_000002", funnel_depth=0),
    ]
    split_assignment = pd.DataFrame({"task_id": ["task_000001"], "split_name": ["train"], "day_index": [0]})
    world = _world([task], split_assignment, interactions)
    fitted_price_state = _fitted_price_state(world)

    implicit = build_reward_training_frame(
        world, _taxonomy(), _zones(), detour_factor=1.3, fitted_price_state=fitted_price_state,
        split_tasks=tasks_for_split(world, "train"),
    )
    explicit = build_reward_training_frame(
        world, _taxonomy(), _zones(), detour_factor=1.3, fitted_price_state=fitted_price_state,
        split_tasks=tasks_for_split(world, "train"), target_name="booking",
    )
    pd.testing.assert_frame_equal(implicit, explicit)


def test_completion_target_uses_existing_reward_kind_completion_definition():
    """funnel_depth=4 (completed) -> 1.0; funnel_depth=3 (booked, not
    completed) -> 0.0 -- evaluation.ips.RewardKind.COMPLETION's own,
    already-existing definition, never redefined here."""
    task = _task("task_000001", pd.Timestamp("2024-06-01"))
    interactions = [
        _interaction_row("task_000001", "worker_000001", funnel_depth=4, booking_outcome="completed", rating=5),
        _interaction_row("task_000001", "worker_000002", funnel_depth=3, booking_outcome="not_completed"),
        _interaction_row("task_000001", "worker_000003", funnel_depth=1),
    ]
    split_assignment = pd.DataFrame({"task_id": ["task_000001"], "split_name": ["train"], "day_index": [0]})
    world = _world([task], split_assignment, interactions)
    frame = build_reward_training_frame(
        world, _taxonomy(), _zones(), detour_factor=1.3, fitted_price_state=_fitted_price_state(world),
        split_tasks=tasks_for_split(world, "train"), target_name="completion",
    )
    by_worker = frame.set_index("worker_id")[REWARD_COLUMN]
    assert by_worker["worker_000001"] == pytest.approx(1.0)
    assert by_worker["worker_000002"] == pytest.approx(0.0)
    assert by_worker["worker_000003"] == pytest.approx(0.0)


def test_funnel_depth_graded_target_returns_raw_depth_values():
    task = _task("task_000001", pd.Timestamp("2024-06-01"))
    interactions = [
        _interaction_row("task_000001", "worker_000001", funnel_depth=4, booking_outcome="completed", rating=5),
        _interaction_row("task_000001", "worker_000002", funnel_depth=2),
        _interaction_row("task_000001", "worker_000003", funnel_depth=0),
    ]
    split_assignment = pd.DataFrame({"task_id": ["task_000001"], "split_name": ["train"], "day_index": [0]})
    world = _world([task], split_assignment, interactions)
    frame = build_reward_training_frame(
        world, _taxonomy(), _zones(), detour_factor=1.3, fitted_price_state=_fitted_price_state(world),
        split_tasks=tasks_for_split(world, "train"), target_name="funnel_depth_graded",
    )
    by_worker = frame.set_index("worker_id")[REWARD_COLUMN]
    assert by_worker["worker_000001"] == pytest.approx(4.0)
    assert by_worker["worker_000002"] == pytest.approx(2.0)
    assert by_worker["worker_000003"] == pytest.approx(0.0)


def test_target_name_never_changes_row_membership_or_feature_values():
    """Only the label may differ across target_name values -- same rows,
    same features, same row order, for the SAME (world, split_tasks)."""
    task = _task("task_000001", pd.Timestamp("2024-06-01"))
    interactions = [
        _interaction_row("task_000001", "worker_000001", funnel_depth=4, booking_outcome="completed", rating=5),
        _interaction_row("task_000001", "worker_000002", funnel_depth=2),
        # worker_000003 unexposed -- must be absent under every target_name
    ]
    split_assignment = pd.DataFrame({"task_id": ["task_000001"], "split_name": ["train"], "day_index": [0]})
    world = _world([task], split_assignment, interactions)
    fitted_price_state = _fitted_price_state(world)

    frames = {
        target_name: build_reward_training_frame(
            world, _taxonomy(), _zones(), detour_factor=1.3, fitted_price_state=fitted_price_state,
            split_tasks=tasks_for_split(world, "train"), target_name=target_name,
        )
        for target_name in ("booking", "completion", "funnel_depth_graded")
    }
    for target_name, frame in frames.items():
        assert list(frame["task_id"]) == ["task_000001", "task_000001"]
        assert list(frame["worker_id"]) == ["worker_000001", "worker_000002"]
        assert "worker_000003" not in set(frame["worker_id"])

    non_reward_columns = [c for c in frames["booking"].columns if c != REWARD_COLUMN]
    pd.testing.assert_frame_equal(
        frames["booking"][non_reward_columns], frames["completion"][non_reward_columns],
    )
    pd.testing.assert_frame_equal(
        frames["booking"][non_reward_columns], frames["funnel_depth_graded"][non_reward_columns],
    )


def test_invalid_target_name_raises_clearly():
    task = _task("task_000001", pd.Timestamp("2024-06-01"))
    split_assignment = pd.DataFrame({"task_id": ["task_000001"], "split_name": ["train"], "day_index": [0]})
    world = _world([task], split_assignment, [_interaction_row("task_000001", "worker_000001", funnel_depth=1)])
    with pytest.raises(ValueError, match="target_name"):
        build_reward_training_frame(
            world, _taxonomy(), _zones(), detour_factor=1.3, fitted_price_state=_fitted_price_state(world),
            split_tasks=tasks_for_split(world, "train"), target_name="not_a_real_target",
        )


def test_empty_split_tasks_returns_empty_frame_for_every_target_name():
    world = _world([], pd.DataFrame(columns=["task_id", "split_name", "day_index"]), [])
    empty_tasks = pd.DataFrame(columns=["task_id", "posted_at"])
    for target_name in ("booking", "completion", "funnel_depth_graded"):
        frame = build_reward_training_frame(
            world, _taxonomy(), _zones(), detour_factor=1.3,
            fitted_price_state={"category_medians": {}, "global_median": 100.0},
            split_tasks=empty_tasks, target_name=target_name,
        )
        assert len(frame) == 0
        assert REWARD_COLUMN in frame.columns


def test_end_to_end_fit_and_predict_on_real_training_frame():
    """Fit BookingRewardModel directly on build_reward_training_frame's
    real output -- confirms the two modules' shapes are actually
    compatible, not merely independently plausible."""
    tasks = [_task(f"task_{i:06d}", pd.Timestamp("2024-06-01") + pd.Timedelta(days=i)) for i in range(1, 5)]
    split_assignment = pd.DataFrame({
        "task_id": [t["task_id"] for t in tasks], "split_name": ["train"] * 4, "day_index": range(4),
    })
    interactions = [
        _interaction_row("task_000001", "worker_000001", funnel_depth=4, booking_outcome="completed", rating=5),
        _interaction_row("task_000002", "worker_000002", funnel_depth=0),
        _interaction_row("task_000003", "worker_000001", funnel_depth=3, booking_outcome="not_completed"),
        _interaction_row("task_000004", "worker_000003", funnel_depth=1),
    ]
    world = _world(tasks, split_assignment, interactions)
    frame = build_reward_training_frame(
        world, _taxonomy(), _zones(), detour_factor=1.3, fitted_price_state=_fitted_price_state(world),
        split_tasks=tasks_for_split(world, "train"),
    )
    model = BookingRewardModel()
    diagnostics = model.fit(frame[list(REWARD_FEATURE_NAMES)], frame[REWARD_COLUMN], seed=5)
    assert diagnostics.row_count == 4
    predicted = model.predict_proba(frame[list(REWARD_FEATURE_NAMES)])
    assert np.all((predicted >= 0.0) & (predicted <= 1.0))
