"""
Tests for experiments/m12_estimator_validation.py (M12-A) -- the four-
target-policy IPS/SNIPS/DR-vs-oracle orchestration.
"""

import math

import pytest

from evaluation.funnel_metrics import load_ground_truth
from evaluation.harness import ranking_worker_ids
from experiments.m12_estimator_validation import (
    HEURISTIC_TOP1,
    TARGET_POLICY_NAMES,
    _heuristic_top1_ranking_result,
    run_m12a_world,
)
from experiments.run_single import acquire_world, tasks_for_split
from simulator import candidate_filter
from simulator.exposure_policy import deterministic_heuristic_ranking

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
        "world_seed": 905, "n_workers": 22, "n_customers": 14, "n_tasks": 45,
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
def m12a_results(small_world):
    w = small_world
    return run_m12a_world(
        world_seed=w["world_config"]["world_seed"], world_config=w["world_config"],
        taxonomy=w["taxonomy"], zones=w["zones"], model_configs=MODEL_CONFIGS,
        top_n=w["world_config"]["exposure_top_n"], **w["roots"],
    )


# ---------------------------------------------------------------------------
# Four target policies, exactly
# ---------------------------------------------------------------------------

def test_exactly_four_target_policy_names():
    assert TARGET_POLICY_NAMES == ("heuristic_top1", "b0", "b1", "naive_booking")


def test_run_m12a_world_returns_exactly_four_policies(m12a_results):
    assert set(m12a_results.keys()) == {"heuristic_top1", "b0", "b1", "naive_booking"}


# ---------------------------------------------------------------------------
# heuristic_top1 identity
# ---------------------------------------------------------------------------

def test_heuristic_top1_ranking_matches_deterministic_heuristic_directly(small_world):
    w = small_world
    test_task_ids = list(tasks_for_split(w["world"], "test")["task_id"])
    ranking = _heuristic_top1_ranking_result(
        w["world"], test_task_ids, w["taxonomy"], w["zones"], w["world_config"]["detour_factor"],
        w["world_config"]["exposure_top_n"],
    )

    zone_centroid_map = candidate_filter.zone_centroids(w["zones"])
    tasks_idx = w["world"].tasks.set_index("task_id", drop=False)

    for task_ranking in ranking.task_rankings:
        task = tasks_idx.loc[task_ranking.task_id]
        pool = candidate_filter.compute_candidate_pool(
            task, w["world"].workers, w["taxonomy"], zone_centroid_map, w["world_config"]["detour_factor"],
        )
        direct_heuristic = deterministic_heuristic_ranking(
            task, pool, w["taxonomy"], zone_centroid_map, w["world_config"]["detour_factor"],
        )
        expected_top1 = direct_heuristic.iloc[0]["worker_id"]
        assert task_ranking.full_ranking[0].worker_id == expected_top1


def test_heuristic_top1_full_ranking_order_matches_heuristic_rank_order(small_world):
    w = small_world
    test_task_ids = list(tasks_for_split(w["world"], "test")["task_id"])
    ranking = _heuristic_top1_ranking_result(
        w["world"], test_task_ids, w["taxonomy"], w["zones"], w["world_config"]["detour_factor"],
        w["world_config"]["exposure_top_n"],
    )
    zone_centroid_map = candidate_filter.zone_centroids(w["zones"])
    tasks_idx = w["world"].tasks.set_index("task_id", drop=False)

    for task_ranking in ranking.task_rankings:
        task = tasks_idx.loc[task_ranking.task_id]
        pool = candidate_filter.compute_candidate_pool(
            task, w["world"].workers, w["taxonomy"], zone_centroid_map, w["world_config"]["detour_factor"],
        )
        direct_heuristic = deterministic_heuristic_ranking(
            task, pool, w["taxonomy"], zone_centroid_map, w["world_config"]["detour_factor"],
        )
        assert ranking_worker_ids(task_ranking.full_ranking) == list(direct_heuristic["worker_id"])


# ---------------------------------------------------------------------------
# Rank always equals 1; same target action used by oracle and estimator
# ---------------------------------------------------------------------------

def test_all_target_ranks_are_one(m12a_results):
    for policy_name, result in m12a_results.items():
        for task_estimate in result.evaluation.ips.task_estimates:
            if task_estimate.target_action is not None:
                assert task_estimate.target_action.target_rank == 1


def test_oracle_evaluated_over_same_tasks_as_ips(m12a_results):
    for policy_name, result in m12a_results.items():
        oracle_task_ids = set(result.per_task_true_booking.keys())
        ips_evaluated_task_ids = {
            t.task_id for t in result.evaluation.ips.task_estimates if t.target_action is not None
        }
        assert oracle_task_ids == ips_evaluated_task_ids
        assert len(oracle_task_ids) == result.evaluated_count


# ---------------------------------------------------------------------------
# No shown_ranking as evaluation population
# ---------------------------------------------------------------------------

def test_full_ranking_used_never_truncated_shown_ranking(small_world):
    w = small_world
    test_task_ids = list(tasks_for_split(w["world"], "test")["task_id"])
    small_top_n = 1
    ranking = _heuristic_top1_ranking_result(
        w["world"], test_task_ids, w["taxonomy"], w["zones"], w["world_config"]["detour_factor"], small_top_n,
    )
    # full_ranking must still contain every candidate even though top_n=1 truncates shown_ranking
    for task_ranking in ranking.task_rankings:
        assert len(task_ranking.shown_ranking) <= small_top_n
        if len(task_ranking.full_ranking) > small_top_n:
            assert len(task_ranking.full_ranking) > len(task_ranking.shown_ranking)


# ---------------------------------------------------------------------------
# Deterministic; world IDs preserved
# ---------------------------------------------------------------------------

def _equal_or_both_nan(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def test_run_m12a_world_deterministic(small_world):
    w = small_world
    kwargs = dict(
        world_seed=w["world_config"]["world_seed"], world_config=w["world_config"],
        taxonomy=w["taxonomy"], zones=w["zones"], model_configs=MODEL_CONFIGS,
        top_n=w["world_config"]["exposure_top_n"], **w["roots"],
    )
    result_1 = run_m12a_world(**kwargs)
    result_2 = run_m12a_world(**kwargs)
    for policy_name in TARGET_POLICY_NAMES:
        assert _equal_or_both_nan(result_1[policy_name].true_value_booking, result_2[policy_name].true_value_booking)
        assert _equal_or_both_nan(result_1[policy_name].evaluation.ips.estimate, result_2[policy_name].evaluation.ips.estimate)
        assert _equal_or_both_nan(result_1[policy_name].evaluation.snips.estimate, result_2[policy_name].evaluation.snips.estimate)


def test_world_id_matches_direct_acquire_world(m12a_results, small_world):
    w = small_world
    direct_world = acquire_world(
        w["world_config"]["world_seed"], w["world_config"], w["taxonomy"], w["zones"], **w["roots"],
    )
    for policy_name, result in m12a_results.items():
        assert result.world_id == direct_world.world_id


# ---------------------------------------------------------------------------
# Support diagnostics sourced from existing infrastructure, not reinvented
# ---------------------------------------------------------------------------

def test_support_rate_consistent_with_ips_counts(m12a_results):
    for policy_name, result in m12a_results.items():
        if result.evaluated_count > 0:
            expected_rate = result.supported_count / result.evaluated_count
            assert result.support_rate == pytest.approx(expected_rate)
        assert result.supported_count == result.evaluation.ips.supported_count
        assert result.unsupported_count == result.evaluation.ips.unsupported_count
        assert result.evaluated_count == result.evaluation.ips.evaluated_count


def test_heuristic_top1_has_dr_computed(m12a_results):
    assert m12a_results[HEURISTIC_TOP1].evaluation.dr is not None


# ---------------------------------------------------------------------------
# True value independent computation reproduces oracle module directly
# ---------------------------------------------------------------------------

def test_true_value_matches_direct_oracle_call(small_world, m12a_results):
    from evaluation.funnel_metrics import load_ground_truth
    from experiments.policy_value_oracle import rank1_booking_value_by_pair

    w = small_world
    world = acquire_world(w["world_config"]["world_seed"], w["world_config"], w["taxonomy"], w["zones"], **w["roots"])
    ground_truth = load_ground_truth(world.world_id, ground_truth_root=w["roots"]["ground_truth_root"])

    for policy_name, result in m12a_results.items():
        by_task = {
            t.task_id: t.target_action.worker_id
            for t in result.evaluation.ips.task_estimates if t.target_action is not None
        }
        pairs = list(by_task.items())
        direct_values = rank1_booking_value_by_pair(pairs, world, ground_truth, w["taxonomy"])
        for task_id, worker_id in pairs:
            assert result.per_task_true_booking[task_id] == pytest.approx(direct_values[(task_id, worker_id)])
