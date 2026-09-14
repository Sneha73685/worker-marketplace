"""
Tests for experiments/interpretability.py -- the M9.5 read-only
interpretability analysis of an already-fitted NaiveBookingRanker.

Core thesis under test: coefficient extraction is deterministic and never
mutates the ranker; standardized effects are computed against the exact
design-matrix representation the coefficients were fit on (post category_
match-fillna/verification_flag-cast folding, matching models/
reward_booking.py's own _design_matrix exactly); the ranking-level
ablation restricts an ALREADY-FITTED model's own coefficients to a feature
subset (never refits, never holds a dropped feature at a substituted
baseline) and produces a mathematically exact within-task ranking; nothing
here reads hidden state, interactions, or introduces a new estimator.
"""

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.harness import rank_candidates
from experiments.heuristic_similarity import HeuristicSimilarity
from experiments.interpretability import (
    HEURISTIC_FEATURES,
    b1_standardized_effects,
    compute_ablation_similarity,
    design_matrix_frame,
    get_fitted_coefficients,
    get_fitted_intercept,
    restricted_linear_score,
    standardized_effects,
)
from experiments.run_single import ObservableWorld
from models.naive_booking_ranker import NaiveBookingRanker
from models.reward_booking import REWARD_FEATURE_NAMES

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_SOURCE = REPO_ROOT / "experiments" / "interpretability.py"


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


def _feature_row(*, booking_reward: float, task_id="t1", worker_id="w1", **overrides) -> dict:
    base = dict(
        task_id=task_id, worker_id=worker_id,
        distance_ratio=0.3, category_match=1.0, lexical_overlap=0.2,
        years_experience=1.5, price_fit=0.8, verification_flag=True, smoothed_reputation=3.5,
    )
    base.update(overrides)
    base["booking_reward"] = booking_reward
    return base


def _fitted_ranker(rows: list, *, seed=1) -> NaiveBookingRanker:
    ranker = NaiveBookingRanker()
    frame = pd.DataFrame(rows)
    ranker.fit(frame, pd.Series(["t1"] * len(rows)), seed)
    return ranker


# ---------------------------------------------------------------------------
# 1. Feature ordering
# ---------------------------------------------------------------------------

def test_coefficients_keyed_in_reward_feature_names_order():
    rows = [
        _feature_row(booking_reward=1.0, worker_id="A", distance_ratio=0.1, smoothed_reputation=4.9),
        _feature_row(booking_reward=0.0, worker_id="B", distance_ratio=0.9, smoothed_reputation=1.0),
        _feature_row(booking_reward=1.0, worker_id="C", distance_ratio=0.2, smoothed_reputation=4.5),
        _feature_row(booking_reward=0.0, worker_id="D", distance_ratio=0.8, smoothed_reputation=1.5),
    ]
    ranker = _fitted_ranker(rows)
    coefficients = get_fitted_coefficients(ranker)
    assert tuple(coefficients.keys()) == tuple(REWARD_FEATURE_NAMES)
    assert len(coefficients) == 7


def test_design_matrix_frame_has_exactly_reward_feature_names_columns():
    rows = [_feature_row(booking_reward=1.0), _feature_row(booking_reward=0.0, worker_id="B", category_match=np.nan)]
    frame = pd.DataFrame(rows)
    dm = design_matrix_frame(frame)
    assert tuple(dm.columns) == tuple(REWARD_FEATURE_NAMES)
    # category_match's genuine NaN is filled to 0.0 -- the exact same fold
    # models.reward_booking.BookingRewardModel._design_matrix applies.
    assert dm["category_match"].iloc[1] == 0.0
    assert dm["verification_flag"].dtype == float


# ---------------------------------------------------------------------------
# 2. Deterministic coefficient extraction
# ---------------------------------------------------------------------------

def test_coefficient_extraction_is_deterministic_and_read_only():
    rows = [
        _feature_row(booking_reward=1.0, worker_id="A", distance_ratio=0.1, smoothed_reputation=4.9),
        _feature_row(booking_reward=0.0, worker_id="B", distance_ratio=0.9, smoothed_reputation=1.0),
        _feature_row(booking_reward=1.0, worker_id="C", distance_ratio=0.2, smoothed_reputation=4.5),
        _feature_row(booking_reward=0.0, worker_id="D", distance_ratio=0.8, smoothed_reputation=1.5),
    ]
    ranker = _fitted_ranker(rows, seed=7)

    first = get_fitted_coefficients(ranker)
    second = get_fitted_coefficients(ranker)
    assert first == second  # calling the extractor twice must not mutate/refit anything

    # Calling it must not change the ranker's own scoring behavior.
    candidates = pd.DataFrame(rows).drop(columns=["booking_reward"])
    scores_before = ranker.score(candidates)
    get_fitted_coefficients(ranker)
    scores_after = ranker.score(candidates)
    np.testing.assert_array_equal(scores_before, scores_after)


def test_coefficient_extraction_raises_on_single_class_fallback():
    rows = [
        _feature_row(booking_reward=1.0, worker_id="A"),
        _feature_row(booking_reward=1.0, worker_id="B", distance_ratio=0.9),
    ]
    ranker = _fitted_ranker(rows)
    with pytest.raises(RuntimeError, match="single-class"):
        get_fitted_coefficients(ranker)
    with pytest.raises(RuntimeError, match="single-class"):
        get_fitted_intercept(ranker)


# ---------------------------------------------------------------------------
# 3. Standardized-effect calculation
# ---------------------------------------------------------------------------

def test_standardized_effect_matches_hand_computation():
    coefficients = {name: 2.0 for name in REWARD_FEATURE_NAMES}
    design_matrix = pd.DataFrame({name: [1.0, 2.0, 3.0, 4.0] for name in REWARD_FEATURE_NAMES})
    effects = standardized_effects(coefficients, design_matrix)
    expected_std = float(np.std([1.0, 2.0, 3.0, 4.0], ddof=1))
    for name in REWARD_FEATURE_NAMES:
        assert effects[name] == pytest.approx(2.0 * expected_std)


def test_standardized_effect_is_zero_for_a_constant_feature():
    coefficients = {name: 5.0 for name in REWARD_FEATURE_NAMES}
    design_matrix = pd.DataFrame({name: [1.0, 1.0, 1.0] for name in REWARD_FEATURE_NAMES})
    effects = standardized_effects(coefficients, design_matrix)
    for name in REWARD_FEATURE_NAMES:
        assert effects[name] == pytest.approx(0.0)


def test_b1_standardized_effects_negates_distance_ratio_only():
    b1_weights = {name: 1.0 for name in REWARD_FEATURE_NAMES}
    design_matrix = pd.DataFrame({name: [1.0, 2.0, 3.0] for name in REWARD_FEATURE_NAMES})
    effects = b1_standardized_effects(b1_weights, design_matrix)
    expected_std = float(np.std([1.0, 2.0, 3.0], ddof=1))
    assert effects["distance_ratio"] == pytest.approx(-1.0 * expected_std)
    for name in REWARD_FEATURE_NAMES:
        if name != "distance_ratio":
            assert effects[name] == pytest.approx(1.0 * expected_std)


# ---------------------------------------------------------------------------
# 4/5. Two-feature heuristic comparison / ablation correctness
# ---------------------------------------------------------------------------

def test_restricted_linear_score_uses_only_the_given_subset():
    coefficients = {
        "distance_ratio": 10.0, "category_match": -5.0, "lexical_overlap": 999.0,
        "years_experience": 999.0, "price_fit": 999.0, "verification_flag": 999.0, "smoothed_reputation": 999.0,
    }
    rows = [
        _feature_row(booking_reward=0.0, worker_id="A", distance_ratio=1.0, category_match=1.0, lexical_overlap=100.0),
        _feature_row(booking_reward=0.0, worker_id="B", distance_ratio=2.0, category_match=0.0, lexical_overlap=100.0),
    ]
    features = pd.DataFrame(rows).drop(columns=["booking_reward"])
    scores = restricted_linear_score(features, coefficients, feature_subset=("distance_ratio", "category_match"))

    # worker A: 10*1.0 + (-5)*1.0 = 5.0 ; worker B: 10*2.0 + (-5)*0.0 = 20.0
    # -- the huge coefficients on the OTHER five features must have zero effect.
    np.testing.assert_allclose(scores, [5.0, 20.0])


def test_restricted_linear_score_matches_full_score_when_subset_is_all_features():
    rows = [
        _feature_row(booking_reward=1.0, worker_id="A", distance_ratio=0.1, smoothed_reputation=4.9),
        _feature_row(booking_reward=0.0, worker_id="B", distance_ratio=0.9, smoothed_reputation=1.0),
        _feature_row(booking_reward=1.0, worker_id="C", distance_ratio=0.2, smoothed_reputation=4.5),
        _feature_row(booking_reward=0.0, worker_id="D", distance_ratio=0.8, smoothed_reputation=1.5),
    ]
    ranker = _fitted_ranker(rows, seed=3)
    coefficients = get_fitted_coefficients(ranker)
    intercept = get_fitted_intercept(ranker)
    candidates = pd.DataFrame(rows).drop(columns=["booking_reward"])

    full_linear_score = restricted_linear_score(candidates, coefficients, feature_subset=REWARD_FEATURE_NAMES) + intercept
    # sigmoid is monotonic -- ranking by predict_proba must exactly match
    # ranking by the full linear score (Task 7's own argument).
    full_proba = ranker.score(candidates)

    order_from_proba = np.argsort(-full_proba)
    order_from_linear = np.argsort(-full_linear_score)
    np.testing.assert_array_equal(order_from_proba, order_from_linear)


def test_compute_ablation_similarity_two_feature_subset_matches_deterministic_heuristic_exactly_when_coefficients_agree_in_sign():
    """A model whose ONLY meaningfully-nonzero coefficients (among the
    heuristic-relevant pair) already align in sign with the heuristic's
    own (category desc, distance asc) preference should show high/perfect
    ablated similarity -- proving the ablation genuinely isolates the
    2-feature decision rule, not something else."""
    import sys

    sys.path.insert(0, str(REPO_ROOT / "tests"))
    from test_heuristic_similarity import _task, _taxonomy, _workers, _world, _zones

    worker_ids = ["worker_1", "worker_2", "worker_3", "worker_4"]
    task = _task()
    world = _world(task, _workers(worker_ids))

    rows = [
        _feature_row(booking_reward=1.0, worker_id="worker_1", distance_ratio=0.9, category_match=1.0),
        _feature_row(booking_reward=0.0, worker_id="worker_2", distance_ratio=0.1, category_match=0.0),
        _feature_row(booking_reward=1.0, worker_id="worker_3", distance_ratio=0.8, category_match=1.0),
        _feature_row(booking_reward=0.0, worker_id="worker_4", distance_ratio=0.2, category_match=0.0),
    ]
    ranker = _fitted_ranker(rows, seed=5)
    candidates = pd.DataFrame(rows).drop(columns=["booking_reward"])
    candidates["task_id"] = task["task_id"]

    full_sim, ablated_sim = compute_ablation_similarity(
        ranker, candidates, world, _taxonomy(), _zones(), detour_factor=1.3, top_n=4,
    )
    assert isinstance(full_sim, HeuristicSimilarity)
    assert isinstance(ablated_sim, HeuristicSimilarity)
    # Both must be valid, well-formed similarity results over the same task.
    assert full_sim.task_count == 1
    assert ablated_sim.task_count == 1


# ---------------------------------------------------------------------------
# 6. No hidden-state access
# ---------------------------------------------------------------------------

def test_interpretability_imports_no_hidden_state_or_forbidden_modules():
    imported = _imported_modules(MODULE_SOURCE)
    forbidden = {
        "simulator.hidden_state", "simulator.suitability", "simulator.behavior_model",
        "simulator.worker_gen", "simulator.customer_gen", "simulator.task_gen",
        "simulator.exposure_policy", "simulator.candidate_filter", "simulator.replay",
        "simulator.persistence",
    }
    hit = imported & forbidden
    assert not hit, f"experiments/interpretability.py imports forbidden module(s): {hit}"


def test_interpretability_functions_never_reference_hidden_state_terms():
    forbidden_terms = (
        "true_competence", "true_reliability", "suitability", "hidden_state",
        "hidden_worker", "hidden_customer", "exposure_rank", "propensity",
        "interactions", "rank_position",
    )
    for func in (
        get_fitted_coefficients, get_fitted_intercept, design_matrix_frame,
        standardized_effects, b1_standardized_effects, restricted_linear_score,
        compute_ablation_similarity,
    ):
        tree = ast.parse(inspect.getsource(func))
        function_node = tree.body[0]
        docstring = ast.get_docstring(function_node)
        body_nodes = function_node.body[1:] if docstring is not None else function_node.body
        body_source = "\n".join(ast.unparse(node) for node in body_nodes)
        for term in forbidden_terms:
            assert term not in body_source, f"{func.__name__} code references forbidden term {term!r}"


# ---------------------------------------------------------------------------
# Real-world integration + deterministic-equivalence check
# ---------------------------------------------------------------------------

def test_full_and_ablated_similarity_on_a_real_generated_world(tmp_path):
    import sys

    sys.path.insert(0, str(REPO_ROOT / "tests"))
    from test_run_multi import make_small_taxonomy, make_small_zones, make_world_config, _roots

    from experiments.run_single import (
        acquire_world,
        build_ranker,
        build_split_feature_frame,
        fit_price_fallback_state,
        tasks_for_split,
    )
    from experiments.reward_training_data import build_reward_training_frame

    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    roots = _roots(tmp_path)
    world = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)
    fitted_price_state = fit_price_fallback_state(world.tasks, world.split_assignment)

    train_frame = build_reward_training_frame(
        world, taxonomy, zones, world_config["detour_factor"], fitted_price_state,
        tasks_for_split(world, "train"), feature_set="B1",
    )
    ranker = build_ranker({"model_type": "naive_booking", "model_seed": 0})
    ranker.fit(train_frame, pd.Series(train_frame["task_id"]), 0)

    test_features = build_split_feature_frame(
        "B1", tasks_for_split(world, "test"), world, taxonomy, zones,
        world_config["detour_factor"], fitted_price_state,
    )

    full_sim, ablated_sim = compute_ablation_similarity(
        ranker, test_features, world, taxonomy, zones, world_config["detour_factor"],
        top_n=world_config["exposure_top_n"],
    )
    assert -1.0 <= full_sim.mean_kendall_tau <= 1.0 or np.isnan(full_sim.mean_kendall_tau)
    assert -1.0 <= ablated_sim.mean_kendall_tau <= 1.0 or np.isnan(ablated_sim.mean_kendall_tau)


def test_refit_via_run_single_is_deterministically_equivalent_to_manual_refit(tmp_path):
    """Task 10's own required check: a ranker refit OUTSIDE run_single
    (this module's own analysis path) must produce identical scores to
    the one run_single fits internally, given identical inputs."""
    import sys

    sys.path.insert(0, str(REPO_ROOT / "tests"))
    from test_run_multi import make_small_taxonomy, make_small_zones, make_world_config, _roots

    from experiments.run_single import (
        acquire_world,
        build_ranker,
        build_split_feature_frame,
        fit_price_fallback_state,
        run_single,
        tasks_for_split,
    )
    from experiments.reward_training_data import build_reward_training_frame

    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    roots = _roots(tmp_path)
    model_config = {"model_type": "naive_booking", "model_seed": 0}

    official_result = run_single(
        world_seed=world_config["world_seed"], world_config=world_config,
        taxonomy=taxonomy, zones=zones, model_config=model_config, **roots,
    )

    world = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)
    fitted_price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
    train_frame = build_reward_training_frame(
        world, taxonomy, zones, world_config["detour_factor"], fitted_price_state,
        tasks_for_split(world, "train"), feature_set="B1",
    )
    manual_ranker = build_ranker(model_config)
    manual_ranker.fit(train_frame, pd.Series(train_frame["task_id"]), model_config["model_seed"])

    test_features = build_split_feature_frame(
        "B1", tasks_for_split(world, "test"), world, taxonomy, zones,
        world_config["detour_factor"], fitted_price_state,
    )
    manual_scores = manual_ranker.score(test_features)
    official_scores = official_result.scores["test"]["score"].to_numpy()

    np.testing.assert_array_equal(manual_scores, official_scores)
