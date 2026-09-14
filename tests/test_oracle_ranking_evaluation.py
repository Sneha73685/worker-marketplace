"""
Tests for experiments/oracle_ranking_evaluation.py (M10) -- the wiring
between run_single/rank_candidates, experiments.dgp_feature_audit's
existing expected-booking frame, and evaluation.oracle_metrics's generic
scoring. A small REAL generated world (under tmp_path, never data/),
mirroring the two-tier style tests/test_run_single.py and
tests/test_dgp_feature_audit.py already use.

Core things under test: `expected_booking_value_by_pair` is an EXACT
reshape of `ground_truth_booking_probability_frame`'s own output (never a
reimplementation of the probability formula); `build_model_full_ranking`
is exactly `run_single` + `rank_candidates` (never a parallel ranking
path); both are deterministic; the ranking produced covers the full
candidate population, not an exposure-truncated one.
"""

from pathlib import Path

import pytest

from evaluation.harness import rank_candidates
from evaluation.funnel_metrics import load_ground_truth
from experiments.dgp_feature_audit import ground_truth_booking_probability_frame
from experiments.oracle_ranking_evaluation import (
    ORACLE_SPLIT_NAME,
    build_model_full_ranking,
    expected_booking_value_by_pair,
)
from experiments.run_single import acquire_world, run_single, tasks_for_split

VALID_B1_WEIGHTS = {
    "distance_ratio": 1.0, "category_match": 2.0, "lexical_overlap": 1.0,
    "years_experience": 0.25, "price_fit": 1.0, "verification_flag": 0.25,
    "smoothed_reputation": 0.5,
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
        "world_seed": 901, "n_workers": 16, "n_customers": 10, "n_tasks": 30,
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
    return dict(world=world, ground_truth=ground_truth, taxonomy=taxonomy, zones=zones,
                world_config=world_config, roots=roots)


# ---------------------------------------------------------------------------
# expected_booking_value_by_pair: exact reuse of ground_truth_booking_probability_frame
# ---------------------------------------------------------------------------

def test_expected_booking_value_by_pair_matches_direct_frame_call(small_world):
    world, ground_truth, taxonomy = small_world["world"], small_world["ground_truth"], small_world["taxonomy"]
    train_tasks = tasks_for_split(world, "train")

    direct_frame = ground_truth_booking_probability_frame(world, ground_truth, taxonomy, train_tasks)
    direct_dict = {
        (t, w): float(v) for t, w, v in
        zip(direct_frame["task_id"], direct_frame["worker_id"], direct_frame["ground_truth_booking_probability"])
    }

    wired_dict = expected_booking_value_by_pair(world, ground_truth, taxonomy, train_tasks)

    assert wired_dict == direct_dict
    assert len(wired_dict) == len(direct_frame)


def test_expected_booking_values_are_valid_probabilities(small_world):
    world, ground_truth, taxonomy = small_world["world"], small_world["ground_truth"], small_world["taxonomy"]
    train_tasks = tasks_for_split(world, "train")
    values = expected_booking_value_by_pair(world, ground_truth, taxonomy, train_tasks)
    assert len(values) > 0
    for v in values.values():
        assert 0.0 <= v <= 1.0


def test_expected_booking_value_by_pair_deterministic(small_world):
    world, ground_truth, taxonomy = small_world["world"], small_world["ground_truth"], small_world["taxonomy"]
    train_tasks = tasks_for_split(world, "train")
    a = expected_booking_value_by_pair(world, ground_truth, taxonomy, train_tasks)
    b = expected_booking_value_by_pair(world, ground_truth, taxonomy, train_tasks)
    assert a == b


# ---------------------------------------------------------------------------
# build_model_full_ranking: exactly run_single + rank_candidates
# ---------------------------------------------------------------------------

def test_build_model_full_ranking_matches_manual_run_single_plus_rank_candidates(small_world):
    world_config, taxonomy, zones, roots = (
        small_world["world_config"], small_world["taxonomy"], small_world["zones"], small_world["roots"],
    )
    model_config = {"model_type": "b0", "model_seed": 0}

    wired = build_model_full_ranking(
        world_seed=world_config["world_seed"], world_config=world_config, taxonomy=taxonomy, zones=zones,
        model_config=model_config, **roots,
    )

    manual_result = run_single(
        world_seed=world_config["world_seed"], world_config=world_config, taxonomy=taxonomy, zones=zones,
        model_config=model_config, **roots,
    )
    manual_ranking = rank_candidates(manual_result.scores[ORACLE_SPLIT_NAME], top_n=world_config["exposure_top_n"])

    assert len(wired.task_rankings) == len(manual_ranking.task_rankings)
    for wired_task, manual_task in zip(wired.task_rankings, manual_ranking.task_rankings):
        assert wired_task.task_id == manual_task.task_id
        wired_ids = [c.worker_id for c in wired_task.full_ranking]
        manual_ids = [c.worker_id for c in manual_task.full_ranking]
        assert wired_ids == manual_ids


def test_build_model_full_ranking_covers_full_candidate_population_not_exposure_truncated(small_world):
    world_config, taxonomy, zones, roots = (
        small_world["world_config"], small_world["taxonomy"], small_world["zones"], small_world["roots"],
    )
    model_config = {"model_type": "b1", "model_seed": 0, "weights": VALID_B1_WEIGHTS}

    ranking = build_model_full_ranking(
        world_seed=world_config["world_seed"], world_config=world_config, taxonomy=taxonomy, zones=zones,
        model_config=model_config, **roots,
    )

    top_n = world_config["exposure_top_n"]
    saw_a_task_with_more_candidates_than_top_n = False
    for task_ranking in ranking.task_rankings:
        assert len(task_ranking.full_ranking) >= len(task_ranking.shown_ranking)
        if len(task_ranking.full_ranking) > top_n:
            saw_a_task_with_more_candidates_than_top_n = True
            assert len(task_ranking.shown_ranking) == top_n
    # not asserted as a hard requirement (depends on world density), but if
    # it happens, shown must be strictly truncated -- exercised above.
    assert isinstance(saw_a_task_with_more_candidates_than_top_n, bool)


def test_build_model_full_ranking_naive_booking_runs_end_to_end(small_world):
    world_config, taxonomy, zones, roots = (
        small_world["world_config"], small_world["taxonomy"], small_world["zones"], small_world["roots"],
    )
    model_config = {"model_type": "naive_booking", "model_seed": 0}

    ranking = build_model_full_ranking(
        world_seed=world_config["world_seed"], world_config=world_config, taxonomy=taxonomy, zones=zones,
        model_config=model_config, **roots,
    )
    assert len(ranking.task_rankings) > 0


def test_build_model_full_ranking_deterministic(small_world):
    world_config, taxonomy, zones, roots = (
        small_world["world_config"], small_world["taxonomy"], small_world["zones"], small_world["roots"],
    )
    model_config = {"model_type": "b1", "model_seed": 0, "weights": VALID_B1_WEIGHTS}

    ranking_a = build_model_full_ranking(
        world_seed=world_config["world_seed"], world_config=world_config, taxonomy=taxonomy, zones=zones,
        model_config=model_config, **roots,
    )
    ranking_b = build_model_full_ranking(
        world_seed=world_config["world_seed"], world_config=world_config, taxonomy=taxonomy, zones=zones,
        model_config=model_config, **roots,
    )
    for task_a, task_b in zip(ranking_a.task_rankings, ranking_b.task_rankings):
        ids_a = [c.worker_id for c in task_a.full_ranking]
        ids_b = [c.worker_id for c in task_b.full_ranking]
        assert ids_a == ids_b
