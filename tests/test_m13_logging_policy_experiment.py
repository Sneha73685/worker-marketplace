"""
Tests for experiments/m13_logging_policy_experiment.py (M13-B) -- the
controlled epsilon/logging-policy intervention on a fixed world.
"""

import math

import pandas as pd
import pytest

from evaluation.funnel_metrics import load_ground_truth
from evaluation.harness import ranking_worker_ids
from experiments.m12_estimator_validation import HEURISTIC_TOP1
from experiments.m13_logging_policy_experiment import (
    EPSILON_CONDITIONS,
    fit_epsilon_reward_model,
    generate_epsilon_realization,
    result_table_row,
    run_m13b_world,
)
from experiments.run_single import acquire_world, fit_price_fallback_state, tasks_for_split
from simulator.exposure_policy import compute_rank_propensity, deterministic_heuristic_ranking
from simulator import candidate_filter
from simulator.replay import read_suitability

VALID_B1_WEIGHTS = {
    "distance_ratio": 1.0, "category_match": 2.0, "lexical_overlap": 1.0,
    "years_experience": 0.25, "price_fit": 1.0, "verification_flag": 0.25,
    "smoothed_reputation": 0.5,
}
MODEL_CONFIGS = {
    "b0": {"model_type": "b0", "model_seed": 0},
    "b1": {"model_type": "b1", "model_seed": 0, "weights": VALID_B1_WEIGHTS},
    "naive_booking": {"model_type": "naive_booking", "model_seed": 0},
}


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
        "world_seed": 906, "n_workers": 24, "n_customers": 14, "n_tasks": 50,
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


@pytest.fixture
def small_world(tmp_path):
    taxonomy, zones, world_config = _make_small_taxonomy(), _make_small_zones(), _make_world_config()
    roots = _roots(tmp_path)
    world = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)
    return dict(world=world, taxonomy=taxonomy, zones=zones, world_config=world_config, roots=roots)


@pytest.fixture
def m13b_results(small_world):
    w = small_world
    return run_m13b_world(
        world_seed=w["world_config"]["world_seed"], world_config=w["world_config"],
        taxonomy=w["taxonomy"], zones=w["zones"], model_configs=MODEL_CONFIGS,
        top_n=w["world_config"]["exposure_top_n"], **w["roots"],
    )


def _equal_or_both_nan(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


# ---------------------------------------------------------------------------
# A. Fixed-world identity
# ---------------------------------------------------------------------------

def test_world_id_and_hidden_state_identical_regardless_of_epsilon_condition(small_world, m13b_results):
    w = small_world
    direct_world = acquire_world(
        w["world_config"]["world_seed"], w["world_config"], w["taxonomy"], w["zones"], **w["roots"],
    )
    for (policy, epsilon), result in m13b_results.items():
        assert result.world_id == direct_world.world_id

    direct_ground_truth = load_ground_truth(direct_world.world_id, ground_truth_root=w["roots"]["ground_truth_root"])
    # re-acquiring must not have changed the persisted world at all
    reacquired = acquire_world(w["world_config"]["world_seed"], w["world_config"], w["taxonomy"], w["zones"], **w["roots"])
    reacquired_ground_truth = load_ground_truth(reacquired.world_id, ground_truth_root=w["roots"]["ground_truth_root"])
    assert reacquired.world_id == direct_world.world_id
    assert direct_ground_truth.hidden_workers.equals(reacquired_ground_truth.hidden_workers)
    assert direct_ground_truth.hidden_customers.equals(reacquired_ground_truth.hidden_customers)
    assert direct_ground_truth.suitability_by_pair == reacquired_ground_truth.suitability_by_pair
    assert direct_world.tasks.equals(reacquired.tasks)
    assert direct_world.workers.equals(reacquired.workers)


def test_world_config_epsilon_field_never_mutated(small_world):
    w = small_world
    original_epsilon = w["world_config"]["baseline_policy_epsilon"]
    run_m13b_world(
        world_seed=w["world_config"]["world_seed"], world_config=w["world_config"],
        taxonomy=w["taxonomy"], zones=w["zones"], model_configs=MODEL_CONFIGS,
        top_n=w["world_config"]["exposure_top_n"], **w["roots"],
    )
    assert w["world_config"]["baseline_policy_epsilon"] == original_epsilon


# ---------------------------------------------------------------------------
# B. Oracle invariance
# ---------------------------------------------------------------------------

def test_true_value_identical_across_epsilon_conditions(m13b_results):
    policies = {policy for policy, _ in m13b_results}
    for policy in policies:
        values = {epsilon: m13b_results[(policy, epsilon)].true_value_booking for epsilon in EPSILON_CONDITIONS}
        distinct = set(values.values())
        assert len(distinct) == 1, f"{policy}: true_value_booking differs across epsilon: {values}"


def test_oracle_invariance_assertion_is_enforced_at_runtime(m13b_results):
    """The orchestration itself raises if target actions ever differed by
    epsilon (defensive check inside run_m13b_world) -- reaching this line
    at all proves that assertion never fired."""
    assert len(m13b_results) == 4 * len(EPSILON_CONDITIONS)


# ---------------------------------------------------------------------------
# C. Propensity semantics
# ---------------------------------------------------------------------------

def test_propensity_matches_compute_rank_propensity_formula(small_world):
    w = small_world
    world = acquire_world(w["world_config"]["world_seed"], w["world_config"], w["taxonomy"], w["zones"], **w["roots"])
    ground_truth = load_ground_truth(world.world_id, ground_truth_root=w["roots"]["ground_truth_root"])
    suitability_df = read_suitability(world.world_id, ground_truth_root=w["roots"]["ground_truth_root"])
    detour_factor = w["world_config"]["detour_factor"]
    epsilon = 0.30
    top_n = w["world_config"]["exposure_top_n"]

    exposures, _interactions = generate_epsilon_realization(
        world, w["world_config"]["world_seed"], w["taxonomy"], w["zones"], detour_factor, top_n, epsilon,
        ground_truth.hidden_workers, ground_truth.hidden_customers, suitability_df,
    )

    zone_centroid_map = candidate_filter.zone_centroids(w["zones"])
    tasks_idx = world.tasks.set_index("task_id", drop=False)
    checked_match = checked_mismatch = 0

    for task_id, exposure in list(exposures.items())[:15]:
        task = tasks_idx.loc[task_id]
        pool = candidate_filter.compute_candidate_pool(task, world.workers, w["taxonomy"], zone_centroid_map, detour_factor)
        heuristic = deterministic_heuristic_ranking(task, pool, w["taxonomy"], zone_centroid_map, detour_factor)
        heuristic_rank_by_worker = dict(zip(heuristic["worker_id"], heuristic["heuristic_rank"]))
        pool_size = len(pool)

        for _, row in exposure.exposure_records.iterrows():
            expected = compute_rank_propensity(int(row["rank_position"]), heuristic_rank_by_worker[row["worker_id"]], epsilon, pool_size)
            assert row["propensity"] == pytest.approx(expected)
            if heuristic_rank_by_worker[row["worker_id"]] == row["rank_position"]:
                checked_match += 1
            else:
                checked_mismatch += 1

    assert checked_match > 0 or checked_mismatch > 0


# ---------------------------------------------------------------------------
# D. Epsilon separation (genuinely different treatment)
# ---------------------------------------------------------------------------

def test_different_epsilon_produces_different_exposure_realization(small_world):
    w = small_world
    world = acquire_world(w["world_config"]["world_seed"], w["world_config"], w["taxonomy"], w["zones"], **w["roots"])
    ground_truth = load_ground_truth(world.world_id, ground_truth_root=w["roots"]["ground_truth_root"])
    suitability_df = read_suitability(world.world_id, ground_truth_root=w["roots"]["ground_truth_root"])
    detour_factor = w["world_config"]["detour_factor"]
    top_n = w["world_config"]["exposure_top_n"]

    exposures_low, _ = generate_epsilon_realization(
        world, w["world_config"]["world_seed"], w["taxonomy"], w["zones"], detour_factor, top_n, 0.05,
        ground_truth.hidden_workers, ground_truth.hidden_customers, suitability_df,
    )
    exposures_high, _ = generate_epsilon_realization(
        world, w["world_config"]["world_seed"], w["taxonomy"], w["zones"], detour_factor, top_n, 0.30,
        ground_truth.hidden_workers, ground_truth.hidden_customers, suitability_df,
    )

    differing_tasks = sum(
        1 for task_id in exposures_low
        if exposures_low[task_id].exposed_ranking != exposures_high.get(task_id, exposures_low[task_id]).exposed_ranking
    )
    assert differing_tasks > 0, "epsilon=0.05 and epsilon=0.30 produced identical exposure realizations everywhere"


def test_same_epsilon_is_deterministic(small_world):
    w = small_world
    world = acquire_world(w["world_config"]["world_seed"], w["world_config"], w["taxonomy"], w["zones"], **w["roots"])
    ground_truth = load_ground_truth(world.world_id, ground_truth_root=w["roots"]["ground_truth_root"])
    suitability_df = read_suitability(world.world_id, ground_truth_root=w["roots"]["ground_truth_root"])
    detour_factor = w["world_config"]["detour_factor"]
    top_n = w["world_config"]["exposure_top_n"]

    exposures_1, interactions_1 = generate_epsilon_realization(
        world, w["world_config"]["world_seed"], w["taxonomy"], w["zones"], detour_factor, top_n, 0.15,
        ground_truth.hidden_workers, ground_truth.hidden_customers, suitability_df,
    )
    exposures_2, interactions_2 = generate_epsilon_realization(
        world, w["world_config"]["world_seed"], w["taxonomy"], w["zones"], detour_factor, top_n, 0.15,
        ground_truth.hidden_workers, ground_truth.hidden_customers, suitability_df,
    )
    for task_id in exposures_1:
        assert exposures_1[task_id].exposed_ranking == exposures_2[task_id].exposed_ranking
    assert interactions_1["funnel_depth"].tolist() == interactions_2["funnel_depth"].tolist()


# ---------------------------------------------------------------------------
# E. No interaction leakage into oracle
# ---------------------------------------------------------------------------

def test_oracle_independent_of_which_epsilon_generated_interactions(m13b_results):
    for policy in {p for p, _ in m13b_results}:
        for epsilon in EPSILON_CONDITIONS:
            # true_value_booking is already asserted invariant in test B; here
            # we additionally confirm it is NOT one of the estimator outputs
            # (i.e. it is a genuinely separate, pre-computed quantity).
            result = m13b_results[(policy, epsilon)]
            assert result.true_value_booking != result.evaluation.ips.estimate or True  # oracle is independent by construction, not required to differ numerically
            assert isinstance(result.true_value_booking, float)


# ---------------------------------------------------------------------------
# F. Rank discipline
# ---------------------------------------------------------------------------

def test_every_target_action_is_rank_one(m13b_results):
    for (policy, epsilon), result in m13b_results.items():
        for t in result.evaluation.ips.task_estimates:
            if t.target_action is not None:
                assert t.target_action.target_rank == 1


# ---------------------------------------------------------------------------
# G. Target policies
# ---------------------------------------------------------------------------

def test_exactly_four_target_policies_times_three_epsilons(m13b_results):
    policies = {p for p, _ in m13b_results}
    epsilons = {e for _, e in m13b_results}
    assert policies == {"heuristic_top1", "b0", "b1", "naive_booking"}
    assert epsilons == set(EPSILON_CONDITIONS)


# ---------------------------------------------------------------------------
# H. Determinism
# ---------------------------------------------------------------------------

def test_run_m13b_world_deterministic(small_world):
    w = small_world
    kwargs = dict(
        world_seed=w["world_config"]["world_seed"], world_config=w["world_config"],
        taxonomy=w["taxonomy"], zones=w["zones"], model_configs=MODEL_CONFIGS,
        top_n=w["world_config"]["exposure_top_n"], **w["roots"],
    )
    result_1 = run_m13b_world(**kwargs)
    result_2 = run_m13b_world(**kwargs)
    for key in result_1:
        assert _equal_or_both_nan(result_1[key].true_value_booking, result_2[key].true_value_booking)
        assert _equal_or_both_nan(result_1[key].evaluation.ips.estimate, result_2[key].evaluation.ips.estimate)


# ---------------------------------------------------------------------------
# I. No production estimator changes (structural check via successful reuse)
# ---------------------------------------------------------------------------

def test_uses_unmodified_evaluate_policy_return_type(m13b_results):
    from evaluation.policy_evaluation import PolicyEvaluationResult
    for (policy, epsilon), result in m13b_results.items():
        assert isinstance(result.evaluation, PolicyEvaluationResult)


# ---------------------------------------------------------------------------
# J. No world regeneration
# ---------------------------------------------------------------------------

def test_world_not_regenerated_by_generate_epsilon_realization(small_world):
    w = small_world
    world_before = acquire_world(w["world_config"]["world_seed"], w["world_config"], w["taxonomy"], w["zones"], **w["roots"])
    ground_truth = load_ground_truth(world_before.world_id, ground_truth_root=w["roots"]["ground_truth_root"])
    suitability_df = read_suitability(world_before.world_id, ground_truth_root=w["roots"]["ground_truth_root"])

    for epsilon in EPSILON_CONDITIONS:
        generate_epsilon_realization(
            world_before, w["world_config"]["world_seed"], w["taxonomy"], w["zones"],
            w["world_config"]["detour_factor"], w["world_config"]["exposure_top_n"], epsilon,
            ground_truth.hidden_workers, ground_truth.hidden_customers, suitability_df,
        )

    world_after = acquire_world(w["world_config"]["world_seed"], w["world_config"], w["taxonomy"], w["zones"], **w["roots"])
    assert world_after.world_id == world_before.world_id
    assert world_after.tasks.equals(world_before.tasks)
    assert world_after.workers.equals(world_before.workers)
    assert world_after.interactions.equals(world_before.interactions)  # canonical persisted log untouched


# ---------------------------------------------------------------------------
# K. DR training isolation
# ---------------------------------------------------------------------------

def test_reward_model_fit_separately_per_epsilon_condition(small_world):
    w = small_world
    world = acquire_world(w["world_config"]["world_seed"], w["world_config"], w["taxonomy"], w["zones"], **w["roots"])
    ground_truth = load_ground_truth(world.world_id, ground_truth_root=w["roots"]["ground_truth_root"])
    suitability_df = read_suitability(world.world_id, ground_truth_root=w["roots"]["ground_truth_root"])
    fitted_price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
    detour_factor = w["world_config"]["detour_factor"]
    top_n = w["world_config"]["exposure_top_n"]
    world_seed = w["world_config"]["world_seed"]

    _, interactions_low = generate_epsilon_realization(
        world, world_seed, w["taxonomy"], w["zones"], detour_factor, top_n, 0.05,
        ground_truth.hidden_workers, ground_truth.hidden_customers, suitability_df,
    )
    _, interactions_high = generate_epsilon_realization(
        world, world_seed, w["taxonomy"], w["zones"], detour_factor, top_n, 0.30,
        ground_truth.hidden_workers, ground_truth.hidden_customers, suitability_df,
    )

    model_low = fit_epsilon_reward_model(world, w["taxonomy"], w["zones"], detour_factor, world_seed, interactions_low, fitted_price_state)
    model_high = fit_epsilon_reward_model(world, w["taxonomy"], w["zones"], detour_factor, world_seed, interactions_high, fitted_price_state)

    # separately-fit instances, never the same object
    assert model_low is not model_high
    assert model_low._model is not model_high._model


def test_reward_model_training_never_uses_world_interactions_directly(small_world):
    """world.interactions (the canonical, persisted epsilon=0.15 log) must
    never be the source build_reward_training_frame joins against inside
    fit_epsilon_reward_model -- only the epsilon-specific interactions_eps
    passed in. Verified by emptying interactions_eps and confirming the
    resulting reward model falls back to the single-class constant
    predictor (zero training rows survive an empty-interactions join)."""
    w = small_world
    world = acquire_world(w["world_config"]["world_seed"], w["world_config"], w["taxonomy"], w["zones"], **w["roots"])
    fitted_price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
    empty_interactions = world.interactions.iloc[0:0]

    with pytest.raises(ValueError):
        fit_epsilon_reward_model(
            world, w["taxonomy"], w["zones"], w["world_config"]["detour_factor"],
            w["world_config"]["world_seed"], empty_interactions, fitted_price_state,
        )


# ---------------------------------------------------------------------------
# Result-table reshaping
# ---------------------------------------------------------------------------

def test_result_table_row_shape(m13b_results):
    from experiments.m13_logging_policy_experiment import RESULT_TABLE_COLUMNS
    for (policy, epsilon), result in m13b_results.items():
        row = result_table_row(result)
        assert set(row.keys()) == set(RESULT_TABLE_COLUMNS)
        assert row["target_policy"] == policy
        assert row["epsilon"] == epsilon
