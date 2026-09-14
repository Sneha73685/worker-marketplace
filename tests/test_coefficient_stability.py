"""
Tests for experiments/coefficient_stability.py -- the M9.8 read-only
coefficient-stability / joint-contribution audit for years_experience and
price_fit.

Core thesis under test: `joint_contribution` is an exact call-through to
`experiments.interpretability.restricted_linear_score` (never a new
formula); `partial_correlation` is the standard closed-form identity;
`ranking_agreement` reuses `experiments.heuristic_similarity._compare_one_
task`'s own comparison algorithm verbatim, applied to two arbitrary
rankings rather than a ranking-vs-heuristic comparison -- nothing here
retrains, refits, or changes any existing model/simulator/evaluation
behavior.
"""

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.harness import rank_candidates
from experiments.coefficient_stability import (
    JOINT_FEATURES,
    joint_contribution,
    partial_correlation,
    ranking_agreement,
)
from experiments.interpretability import design_matrix_frame, get_fitted_coefficients, standardized_effects
from experiments.reward_training_data import build_reward_training_frame
from experiments.run_single import (
    acquire_world,
    build_ranker,
    build_split_feature_frame,
    fit_price_fallback_state,
    tasks_for_split,
)
from models.reward_booking import REWARD_FEATURE_NAMES

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_SOURCE = REPO_ROOT / "experiments" / "coefficient_stability.py"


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


def _make_small_taxonomy() -> dict:
    return {
        "categories": [{"category_id": "plumbing"}, {"category_id": "electrical"}],
        "sub_skills": [
            {"skill_id": "plumbing_a", "category_id": "plumbing"},
            {"skill_id": "electrical_a", "category_id": "electrical"},
        ],
        "crosscutting_skills": [{"skill_id": "crosscutting_professionalism"}],
        "bridge_skills": [{"skill_id": "bridge_x", "grants_categories": ["plumbing", "electrical"]}],
        "task_types": [
            {"task_type_id": "leaking_pipe", "category_weights": {"plumbing": 1.0}, "difficulty_tag": "medium"},
            {"task_type_id": "switchboard_fault", "category_weights": {"electrical": 1.0}, "difficulty_tag": "high"},
        ],
    }


def _make_small_zones() -> dict:
    return {"zones": [
        {"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"},
        {"zone_id": "z2", "name": "Z2", "lat": 13.0, "long": 77.5, "density_tier": "medium"},
    ]}


def _make_world_config(**overrides) -> dict:
    cfg = {
        "world_seed": 910, "n_workers": 15, "n_customers": 10, "n_tasks": 30,
        "window_days": 60, "detour_factor": 1.3,
        "exposure_top_n": 5, "baseline_policy_epsilon": 0.15,
    }
    cfg.update(overrides)
    return cfg


def _roots(tmp_path):
    return dict(
        ground_truth_root=tmp_path / "ground_truth",
        observable_root=tmp_path / "observable",
        cache_root=tmp_path / "cache" / "worlds",
    )


def _fit_naive_booking(world, taxonomy, zones, world_config, seed=0):
    fitted_price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
    train_frame = build_reward_training_frame(
        world, taxonomy, zones, world_config["detour_factor"], fitted_price_state,
        tasks_for_split(world, "train"), feature_set="B1",
    )
    ranker = build_ranker({"model_type": "naive_booking", "model_seed": seed})
    ranker.fit(train_frame, pd.Series(train_frame["task_id"]), seed)
    return ranker, train_frame, fitted_price_state


def _build_world(tmp_path):
    taxonomy, zones, world_config = _make_small_taxonomy(), _make_small_zones(), _make_world_config()
    roots = _roots(tmp_path)
    world = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)
    return world, taxonomy, zones, world_config, roots


# ---------------------------------------------------------------------------
# Deterministic reconstruction / exact feature ordering / coefficient extraction
# (mostly re-confirms M9.5's own machinery still behaves identically when
# reused from this new module -- never a second implementation)
# ---------------------------------------------------------------------------

def test_deterministic_refit_reproduces_identical_coefficients(tmp_path):
    world, taxonomy, zones, world_config, roots = _build_world(tmp_path)
    ranker_a, _, _ = _fit_naive_booking(world, taxonomy, zones, world_config)
    ranker_b, _, _ = _fit_naive_booking(world, taxonomy, zones, world_config)
    coefs_a = get_fitted_coefficients(ranker_a)
    coefs_b = get_fitted_coefficients(ranker_b)
    assert coefs_a == coefs_b


def test_joint_features_are_exactly_years_experience_and_price_fit():
    assert JOINT_FEATURES == ("years_experience", "price_fit")
    assert set(JOINT_FEATURES) <= set(REWARD_FEATURE_NAMES)


# ---------------------------------------------------------------------------
# Joint contribution calculation
# ---------------------------------------------------------------------------

def test_joint_contribution_equals_sum_of_individual_contributions():
    coefficients = {name: 0.0 for name in REWARD_FEATURE_NAMES}
    coefficients["years_experience"] = 2.0
    coefficients["price_fit"] = -3.0
    frame = pd.DataFrame({
        "distance_ratio": [0.1, 0.2], "category_match": [1.0, 0.0], "lexical_overlap": [0.0, 0.0],
        "years_experience": [1.5, 2.0], "price_fit": [0.8, 0.9],
        "verification_flag": [True, False], "smoothed_reputation": [3.0, 4.0],
    })
    joint = joint_contribution(frame, coefficients)
    years_only = joint_contribution(frame, coefficients, ("years_experience",))
    price_only = joint_contribution(frame, coefficients, ("price_fit",))
    np.testing.assert_allclose(joint, years_only + price_only)
    np.testing.assert_allclose(joint, 2.0 * frame["years_experience"] - 3.0 * frame["price_fit"])


def test_joint_contribution_ignores_every_other_feature():
    coefficients = {name: 1000.0 for name in REWARD_FEATURE_NAMES}
    coefficients["years_experience"] = 1.0
    coefficients["price_fit"] = 1.0
    frame = pd.DataFrame({
        "distance_ratio": [0.5], "category_match": [1.0], "lexical_overlap": [0.5],
        "years_experience": [2.0], "price_fit": [3.0],
        "verification_flag": [True], "smoothed_reputation": [5.0],
    })
    result = joint_contribution(frame, coefficients)
    assert result[0] == pytest.approx(5.0)  # 1.0*2.0 + 1.0*3.0, NOT influenced by the huge other coefficients


def test_joint_contribution_matches_real_fitted_coefficients(tmp_path):
    world, taxonomy, zones, world_config, roots = _build_world(tmp_path)
    ranker, train_frame, _ = _fit_naive_booking(world, taxonomy, zones, world_config)
    coefficients = get_fitted_coefficients(ranker)

    result = joint_contribution(train_frame, coefficients)
    dm = design_matrix_frame(train_frame)
    expected = coefficients["years_experience"] * dm["years_experience"] + coefficients["price_fit"] * dm["price_fit"]
    np.testing.assert_allclose(result, expected.to_numpy())


# ---------------------------------------------------------------------------
# Partial correlation
# ---------------------------------------------------------------------------

def test_partial_correlation_matches_hand_computation():
    # r_xy=0.5, r_xz=0.3, r_zy=0.2 -> (0.5 - 0.06) / sqrt(0.91*0.96)
    result = partial_correlation(0.5, 0.3, 0.2)
    expected = (0.5 - 0.3 * 0.2) / np.sqrt((1 - 0.3 ** 2) * (1 - 0.2 ** 2))
    assert result == pytest.approx(expected)


def test_partial_correlation_equals_raw_correlation_when_z_uncorrelated_with_both():
    result = partial_correlation(0.4, 0.0, 0.0)
    assert result == pytest.approx(0.4)


def test_partial_correlation_nan_on_degenerate_denominator():
    result = partial_correlation(0.5, 1.0, 0.0)  # r_xz=1.0 -> denominator term is 0
    assert np.isnan(result)


# ---------------------------------------------------------------------------
# Ranking equivalence / reconstruction
# ---------------------------------------------------------------------------

def _ranking(task_id: str, scores: dict, top_n: int):
    frame = pd.DataFrame({
        "task_id": [task_id] * len(scores), "worker_id": list(scores.keys()), "score": list(scores.values()),
    })
    return rank_candidates(frame, top_n=top_n)


def test_ranking_agreement_identical_rankings_give_maximum_similarity():
    ranking_a = _ranking("t1", {"A": 3.0, "B": 2.0, "C": 1.0}, top_n=3)
    ranking_b = _ranking("t1", {"A": 30.0, "B": 20.0, "C": 10.0}, top_n=3)  # same order, different scale
    result = ranking_agreement(ranking_a, ranking_b)
    assert result.mean_kendall_tau == pytest.approx(1.0)
    assert result.top1_agreement_rate == pytest.approx(1.0)


def test_ranking_agreement_reversed_rankings_give_minimum_similarity():
    ranking_a = _ranking("t1", {"A": 3.0, "B": 2.0, "C": 1.0}, top_n=3)
    ranking_b = _ranking("t1", {"A": 1.0, "B": 2.0, "C": 3.0}, top_n=3)
    result = ranking_agreement(ranking_a, ranking_b)
    assert result.mean_kendall_tau == pytest.approx(-1.0)
    assert result.top1_agreement_rate == pytest.approx(0.0)


def test_ranking_agreement_only_compares_common_tasks():
    ranking_a = _ranking("t1", {"A": 1.0, "B": 2.0}, top_n=2)
    ranking_b_t2 = rank_candidates(pd.DataFrame({"task_id": ["t2", "t2"], "worker_id": ["A", "B"], "score": [1.0, 2.0]}), top_n=2)
    result = ranking_agreement(ranking_a, ranking_b_t2)
    assert result.task_count == 0
    assert np.isnan(result.mean_kendall_tau)


def test_ranking_agreement_full_model_vs_itself_is_perfect(tmp_path):
    world, taxonomy, zones, world_config, roots = _build_world(tmp_path)
    ranker, train_frame, fitted_price_state = _fit_naive_booking(world, taxonomy, zones, world_config)
    test_features = build_split_feature_frame(
        "B1", tasks_for_split(world, "test"), world, taxonomy, zones, world_config["detour_factor"], fitted_price_state,
    )
    scores = ranker.score(test_features)
    frame = test_features[["task_id", "worker_id"]].copy()
    frame["score"] = scores
    full_ranking = rank_candidates(frame, top_n=world_config["exposure_top_n"])

    result = ranking_agreement(full_ranking, full_ranking)
    assert result.mean_kendall_tau == pytest.approx(1.0)
    assert result.top1_agreement_rate == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# No hidden-state access / no production behavior changes
# ---------------------------------------------------------------------------

def test_coefficient_stability_imports_no_forbidden_modules():
    imported = _imported_modules(MODULE_SOURCE)
    forbidden = {
        "models", "features", "simulator", "simulator.hidden_state", "simulator.suitability",
        "simulator.persistence", "simulator.exposure_policy", "simulator.candidate_filter",
        "simulator.replay", "simulator.world_builder", "simulator.behavior_model",
    }
    hit = imported & forbidden
    assert not hit, f"experiments/coefficient_stability.py imports forbidden module(s): {hit}"


def test_coefficient_stability_never_references_hidden_state_terms():
    forbidden_terms = (
        "true_competence", "true_reliability", "suitability", "hidden_state",
        "hidden_worker", "hidden_customer", "exposure_rank", "propensity", "rank_position",
    )
    for func in (joint_contribution, partial_correlation, ranking_agreement):
        tree = ast.parse(inspect.getsource(func))
        function_node = tree.body[0]
        docstring = ast.get_docstring(function_node)
        body_nodes = function_node.body[1:] if docstring is not None else function_node.body
        body_source = "\n".join(ast.unparse(node) for node in body_nodes)
        for term in forbidden_terms:
            assert term not in body_source, f"{func.__name__} code references forbidden term {term!r}"


def test_m98_does_not_change_naive_booking_ranker_output(tmp_path):
    """Exercising every new M9.8 function must not alter the ranker's own
    fit/score behavior for an identical world."""
    world, taxonomy, zones, world_config, roots = _build_world(tmp_path)
    ranker, train_frame, fitted_price_state = _fit_naive_booking(world, taxonomy, zones, world_config)
    test_features = build_split_feature_frame(
        "B1", tasks_for_split(world, "test"), world, taxonomy, zones, world_config["detour_factor"], fitted_price_state,
    )
    before = ranker.score(test_features)

    coefficients = get_fitted_coefficients(ranker)
    joint_contribution(test_features, coefficients)
    dm = design_matrix_frame(train_frame)
    standardized_effects(coefficients, dm)
    partial_correlation(0.1, 0.2, 0.3)
    frame = test_features[["task_id", "worker_id"]].copy()
    frame["score"] = ranker.score(test_features)
    ranking = rank_candidates(frame, top_n=world_config["exposure_top_n"])
    ranking_agreement(ranking, ranking)

    after = ranker.score(test_features)
    np.testing.assert_array_equal(before, after)
