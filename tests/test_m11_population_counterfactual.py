"""
Tests for experiments/m11_population_counterfactual.py (M11) -- fitting
M11-A/M11-B with NaiveBookingRanker/BookingRewardModel UNMODIFIED, and
ranking both over the identical full candidate population.
"""

import pytest

from evaluation.harness import ranking_worker_ids
from experiments.m11_population_counterfactual import (
    MODEL_TYPE_M11_A,
    MODEL_TYPE_M11_B,
    fit_m11_ranker,
    run_m11_world,
)
from experiments.oracle_population_training import M11_TARGET_COLUMN, build_m11_training_frames
from experiments.oracle_ranking_evaluation import build_model_full_ranking
from experiments.run_single import fit_price_fallback_state, tasks_for_split
from evaluation.funnel_metrics import load_ground_truth
from experiments.run_single import acquire_world
from models.naive_booking_ranker import BOOKING_REWARD_COLUMN, NaiveBookingRanker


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
        "world_seed": 903, "n_workers": 20, "n_customers": 12, "n_tasks": 40,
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
    ground_truth = load_ground_truth(world.world_id, ground_truth_root=roots["ground_truth_root"])
    fitted_price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
    train_tasks = tasks_for_split(world, "train")
    return dict(
        world=world, ground_truth=ground_truth, taxonomy=taxonomy, zones=zones,
        world_config=world_config, roots=roots, fitted_price_state=fitted_price_state, train_tasks=train_tasks,
    )


# ---------------------------------------------------------------------------
# fit_m11_ranker: rename-only-at-call-site discipline
# ---------------------------------------------------------------------------

def test_fit_m11_ranker_does_not_mutate_input_frame(small_world):
    w = small_world
    m11_a_frame, _ = build_m11_training_frames(
        w["world"], w["ground_truth"], w["taxonomy"], w["zones"], w["world_config"]["detour_factor"],
        w["fitted_price_state"], w["train_tasks"], w["world_config"]["world_seed"],
    )
    columns_before = list(m11_a_frame.columns)
    fit_m11_ranker(m11_a_frame, model_seed=0)
    assert list(m11_a_frame.columns) == columns_before
    assert M11_TARGET_COLUMN in m11_a_frame.columns
    assert BOOKING_REWARD_COLUMN not in m11_a_frame.columns


def test_fit_m11_ranker_returns_fresh_fitted_ranker(small_world):
    w = small_world
    m11_a_frame, m11_b_frame = build_m11_training_frames(
        w["world"], w["ground_truth"], w["taxonomy"], w["zones"], w["world_config"]["detour_factor"],
        w["fitted_price_state"], w["train_tasks"], w["world_config"]["world_seed"],
    )
    ranker_a = fit_m11_ranker(m11_a_frame, model_seed=0)
    ranker_b = fit_m11_ranker(m11_b_frame, model_seed=0)
    assert isinstance(ranker_a, NaiveBookingRanker)
    assert isinstance(ranker_b, NaiveBookingRanker)
    assert ranker_a is not ranker_b
    assert ranker_a._model is not ranker_b._model  # separate fits, no shared state


# ---------------------------------------------------------------------------
# run_m11_world: end-to-end pipeline
# ---------------------------------------------------------------------------

def test_run_m11_world_provenance_fields(small_world):
    w = small_world
    result = run_m11_world(
        world_seed=w["world_config"]["world_seed"], world_config=w["world_config"],
        taxonomy=w["taxonomy"], zones=w["zones"], model_seed=0, **w["roots"],
    )
    assert result.milestone == "M11"
    assert result.world_id == w["world"].world_id
    assert result.model_seed == 0
    assert result.used_binarization is True
    assert result.exposed_candidate_row_count <= result.full_candidate_row_count
    assert result.evaluation_population_row_count == result.full_candidate_row_count
    assert result.m11_a_training_row_count == result.exposed_candidate_row_count
    assert result.m11_b_training_row_count == result.full_candidate_row_count


def test_m11_a_and_m11_b_ranked_over_identical_full_population(small_world):
    w = small_world
    result = run_m11_world(
        world_seed=w["world_config"]["world_seed"], world_config=w["world_config"],
        taxonomy=w["taxonomy"], zones=w["zones"], model_seed=0, **w["roots"],
    )
    a_by_task = {tr.task_id: set(ranking_worker_ids(tr.full_ranking)) for tr in result.m11_a_ranking.task_rankings}
    b_by_task = {tr.task_id: set(ranking_worker_ids(tr.full_ranking)) for tr in result.m11_b_ranking.task_rankings}
    assert set(a_by_task) == set(b_by_task)
    for task_id in a_by_task:
        assert a_by_task[task_id] == b_by_task[task_id]  # identical candidate population scored


def test_m9_ranking_matches_direct_build_model_full_ranking_call(small_world):
    w = small_world
    result = run_m11_world(
        world_seed=w["world_config"]["world_seed"], world_config=w["world_config"],
        taxonomy=w["taxonomy"], zones=w["zones"], model_seed=0, **w["roots"],
    )
    direct = build_model_full_ranking(
        world_seed=w["world_config"]["world_seed"], world_config=w["world_config"],
        taxonomy=w["taxonomy"], zones=w["zones"],
        model_config={"model_type": "naive_booking", "model_seed": 0}, **w["roots"],
    )
    for got_task, direct_task in zip(result.m9_ranking.task_rankings, direct.task_rankings):
        assert ranking_worker_ids(got_task.full_ranking) == ranking_worker_ids(direct_task.full_ranking)


def test_run_m11_world_deterministic(small_world):
    w = small_world
    kwargs = dict(
        world_seed=w["world_config"]["world_seed"], world_config=w["world_config"],
        taxonomy=w["taxonomy"], zones=w["zones"], model_seed=0, **w["roots"],
    )
    result_1 = run_m11_world(**kwargs)
    result_2 = run_m11_world(**kwargs)

    for a1, a2 in zip(result_1.m11_a_ranking.task_rankings, result_2.m11_a_ranking.task_rankings):
        assert ranking_worker_ids(a1.full_ranking) == ranking_worker_ids(a2.full_ranking)
    for b1, b2 in zip(result_1.m11_b_ranking.task_rankings, result_2.m11_b_ranking.task_rankings):
        assert ranking_worker_ids(b1.full_ranking) == ranking_worker_ids(b2.full_ranking)


def test_model_type_labels_are_distinct_and_not_naive_booking():
    assert MODEL_TYPE_M11_A != MODEL_TYPE_M11_B
    assert MODEL_TYPE_M11_A != "naive_booking"
    assert MODEL_TYPE_M11_B != "naive_booking"
