"""
Tests for experiments/m14_softmax_logging_experiment.py (M14-B) -- the
controlled baseline_v1-vs-softmax_top1_heuristic_fill logging-policy
comparison, target-policy frozen across both conditions.
"""

import math

import pytest

from experiments.m14_softmax_logging_experiment import (
    BASELINE_LOGGING_POLICY,
    CANONICAL_EPSILON,
    LOGGING_POLICIES,
    SOFTMAX_LOGGING_POLICY,
    TARGET_POLICY_NAMES,
    collect_test_split_pool_sizes,
    derive_temperature,
    heuristic_rank_bin,
    heuristic_rank_diagnostic_rows,
    result_table_row,
    run_m14b_world,
)
from experiments.run_single import acquire_world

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
        "world_seed": 907, "n_workers": 24, "n_customers": 14, "n_tasks": 45,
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
def derived_temperature(small_world):
    w = small_world
    pool_sizes = collect_test_split_pool_sizes(
        [w["world_config"]["world_seed"]], w["world_config"], w["taxonomy"], w["zones"], **w["roots"],
    )
    return derive_temperature(pool_sizes)


@pytest.fixture
def m14b_results(small_world, derived_temperature):
    w = small_world
    return run_m14b_world(
        world_seed=w["world_config"]["world_seed"], world_config=w["world_config"],
        taxonomy=w["taxonomy"], zones=w["zones"], model_configs=MODEL_CONFIGS,
        top_n=w["world_config"]["exposure_top_n"], temperature=derived_temperature.temperature, **w["roots"],
    )


def _equal_or_both_nan(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


# ---------------------------------------------------------------------------
# 14. Temperature derivation determinism / no-outcome-dependence
# ---------------------------------------------------------------------------

def test_temperature_derivation_deterministic(small_world):
    w = small_world
    pool_sizes = collect_test_split_pool_sizes(
        [w["world_config"]["world_seed"]], w["world_config"], w["taxonomy"], w["zones"], **w["roots"],
    )
    a = derive_temperature(pool_sizes)
    b = derive_temperature(pool_sizes)
    assert a.temperature == b.temperature
    assert a.baseline_mean_entropy == b.baseline_mean_entropy


def test_temperature_derivation_matches_entropy_within_tolerance(derived_temperature):
    assert abs(derived_temperature.entropy_difference) < 1e-4
    assert derived_temperature.temperature > 0


def test_temperature_derivation_uses_no_outcome_or_interaction_data():
    """Structural: derive_temperature's own signature and collect_test_split_
    pool_sizes never accept/touch an interactions frame, exposure record, or
    estimator result -- only pool sizes (ints) and epsilon."""
    import inspect
    params = set(inspect.signature(derive_temperature).parameters)
    forbidden = {"interaction", "exposure", "reward", "booking", "ips", "snips", "dr", "estimate"}
    for p in params:
        for f in forbidden:
            assert f not in p.lower()


def test_temperature_derivation_fails_loudly_on_infeasible_bounds():
    with pytest.raises(RuntimeError):
        derive_temperature([5, 5, 5], t_bounds=(1e-4, 1e-3))  # too narrow to reach baseline entropy


# ---------------------------------------------------------------------------
# 16/27/28. Frozen M9 across conditions; trained exactly once
# ---------------------------------------------------------------------------

def test_naive_booking_target_actions_identical_across_conditions(m14b_results):
    baseline = m14b_results[("naive_booking", BASELINE_LOGGING_POLICY)]
    softmax = m14b_results[("naive_booking", SOFTMAX_LOGGING_POLICY)]
    baseline_actions = {(t.task_id, t.target_action.worker_id) for t in baseline.evaluation.ips.task_estimates if t.target_action}
    softmax_actions = {(t.task_id, t.target_action.worker_id) for t in softmax.evaluation.ips.task_estimates if t.target_action}
    assert baseline_actions == softmax_actions
    assert len(baseline_actions) > 0


def test_naive_booking_oracle_value_identical_across_conditions(m14b_results):
    baseline = m14b_results[("naive_booking", BASELINE_LOGGING_POLICY)]
    softmax = m14b_results[("naive_booking", SOFTMAX_LOGGING_POLICY)]
    assert baseline.oracle_value == softmax.oracle_value


# ---------------------------------------------------------------------------
# 17/18. B0/B1 target actions identical between conditions
# ---------------------------------------------------------------------------

def test_b0_and_b1_target_actions_identical_across_conditions(m14b_results):
    for policy in ("b0", "b1"):
        baseline = m14b_results[(policy, BASELINE_LOGGING_POLICY)]
        softmax = m14b_results[(policy, SOFTMAX_LOGGING_POLICY)]
        baseline_actions = {(t.task_id, t.target_action.worker_id) for t in baseline.evaluation.ips.task_estimates if t.target_action}
        softmax_actions = {(t.task_id, t.target_action.worker_id) for t in softmax.evaluation.ips.task_estimates if t.target_action}
        assert baseline_actions == softmax_actions


# ---------------------------------------------------------------------------
# 19. Oracle values identical/in-tolerance across logging conditions, all policies
# ---------------------------------------------------------------------------

def test_oracle_values_identical_across_logging_conditions_all_policies(m14b_results):
    for policy in TARGET_POLICY_NAMES:
        values = {logging: m14b_results[(policy, logging)].oracle_value for logging in LOGGING_POLICIES}
        distinct = set(values.values())
        assert len(distinct) == 1, f"{policy}: oracle differs across logging policy: {values}"


# ---------------------------------------------------------------------------
# 20/21. World IDs unchanged; canonical world.interactions not overwritten
# ---------------------------------------------------------------------------

def test_world_id_unchanged_and_canonical_interactions_untouched(small_world, m14b_results):
    w = small_world
    world_before = acquire_world(w["world_config"]["world_seed"], w["world_config"], w["taxonomy"], w["zones"], **w["roots"])
    for (policy, logging), result in m14b_results.items():
        assert result.world_id == world_before.world_id

    world_after = acquire_world(w["world_config"]["world_seed"], w["world_config"], w["taxonomy"], w["zones"], **w["roots"])
    assert world_after.world_id == world_before.world_id
    assert world_after.interactions.equals(world_before.interactions)
    assert world_after.tasks.equals(world_before.tasks)
    assert world_after.workers.equals(world_before.workers)


# ---------------------------------------------------------------------------
# 22/23/24. epsilon stays 0.15, target_rank stays 1, reward stays BOOKING
# ---------------------------------------------------------------------------

def test_canonical_epsilon_constant_is_0_15():
    assert CANONICAL_EPSILON == 0.15


def test_all_target_actions_rank_one(m14b_results):
    for (policy, logging), result in m14b_results.items():
        for t in result.evaluation.ips.task_estimates:
            if t.target_action is not None:
                assert t.target_action.target_rank == 1


def test_reward_kind_is_booking(m14b_results):
    from evaluation.ips import RewardKind
    for (policy, logging), result in m14b_results.items():
        assert result.evaluation.reward_kind == RewardKind.BOOKING


# ---------------------------------------------------------------------------
# 25. IPS/SNIPS/DR estimator semantics unchanged (structural: successful
# reuse of the unmodified PolicyEvaluationResult type)
# ---------------------------------------------------------------------------

def test_uses_unmodified_policy_evaluation_result(m14b_results):
    from evaluation.policy_evaluation import PolicyEvaluationResult
    for (policy, logging), result in m14b_results.items():
        assert isinstance(result.evaluation, PolicyEvaluationResult)


# ---------------------------------------------------------------------------
# 26. Softmax RNG namespace separation from baseline
# ---------------------------------------------------------------------------

def test_softmax_and_baseline_exposure_realizations_can_differ(m14b_results):
    baseline = m14b_results[("naive_booking", BASELINE_LOGGING_POLICY)]
    softmax = m14b_results[("naive_booking", SOFTMAX_LOGGING_POLICY)]
    # different logging mechanisms over the same world should not be
    # forced into identical support/propensity patterns
    assert (
        baseline.support_rate != softmax.support_rate
        or baseline.mean_target_propensity != softmax.mean_target_propensity
    )


# ---------------------------------------------------------------------------
# Determinism of the whole pipeline
# ---------------------------------------------------------------------------

def test_run_m14b_world_deterministic(small_world, derived_temperature):
    w = small_world
    kwargs = dict(
        world_seed=w["world_config"]["world_seed"], world_config=w["world_config"],
        taxonomy=w["taxonomy"], zones=w["zones"], model_configs=MODEL_CONFIGS,
        top_n=w["world_config"]["exposure_top_n"], temperature=derived_temperature.temperature, **w["roots"],
    )
    result_1 = run_m14b_world(**kwargs)
    result_2 = run_m14b_world(**kwargs)
    for key in result_1:
        assert _equal_or_both_nan(result_1[key].oracle_value, result_2[key].oracle_value)
        assert _equal_or_both_nan(result_1[key].evaluation.ips.estimate, result_2[key].evaluation.ips.estimate)


# ---------------------------------------------------------------------------
# Result table / diagnostic reshaping
# ---------------------------------------------------------------------------

def test_result_table_row_shape(m14b_results):
    from experiments.m14_softmax_logging_experiment import RESULT_TABLE_COLUMNS
    for key, result in m14b_results.items():
        row = result_table_row(result)
        assert set(row.keys()) == set(RESULT_TABLE_COLUMNS)


def test_heuristic_rank_bin_covers_all_ranks():
    assert heuristic_rank_bin(1) == "rank_1"
    assert heuristic_rank_bin(2) == "rank_2_3"
    assert heuristic_rank_bin(3) == "rank_2_3"
    assert heuristic_rank_bin(4) == "rank_4_5"
    assert heuristic_rank_bin(5) == "rank_4_5"
    assert heuristic_rank_bin(6) == "rank_6_plus"
    assert heuristic_rank_bin(30) == "rank_6_plus"


def test_heuristic_rank_diagnostics_nonempty(m14b_results):
    rows = heuristic_rank_diagnostic_rows(m14b_results)
    assert len(rows) > 0
    for row in rows:
        assert row["logging_policy"] in LOGGING_POLICIES
        assert row["target_policy"] in TARGET_POLICY_NAMES


# ---------------------------------------------------------------------------
# Baseline_v1 module-level identity remains what M12/M13 established
# ---------------------------------------------------------------------------

def test_baseline_logging_policy_label_matches_simulator_constant():
    from simulator.exposure_policy import DEFAULT_POLICY_ID
    assert BASELINE_LOGGING_POLICY == DEFAULT_POLICY_ID == "baseline_v1"


def test_softmax_logging_policy_label_matches_simulator_constant():
    from simulator.exposure_policy import SOFTMAX_TOP1_POLICY_ID
    assert SOFTMAX_LOGGING_POLICY == SOFTMAX_TOP1_POLICY_ID == "softmax_top1_heuristic_fill"
