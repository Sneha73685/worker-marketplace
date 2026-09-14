"""
Tests for experiments/oracle_population_training.py (M11) -- construction of
the M11-A (exposed) / M11-B (full) training populations, sharing one common
oracle expected-booking target. A small REAL generated world (under
tmp_path, never data/), mirroring tests/test_oracle_ranking_evaluation.py's
own fixture style.
"""

import pytest

from evaluation.funnel_metrics import load_ground_truth
from experiments.oracle_label_binarization import binarize_expected_booking_values
from experiments.oracle_population_training import (
    M11_PROBABILITY_COLUMN,
    M11_TARGET_COLUMN,
    attach_oracle_target,
    build_m11_training_frames,
    exposed_candidate_population_frame,
    full_candidate_population_frame,
)
from experiments.oracle_ranking_evaluation import expected_booking_value_by_pair
from experiments.reward_training_data import build_reward_training_frame
from experiments.run_single import acquire_world, build_split_feature_frame, fit_price_fallback_state, tasks_for_split
from features.feature_sets import FEATURE_SETS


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
        "world_seed": 902, "n_workers": 18, "n_customers": 12, "n_tasks": 35,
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


def _pairs(frame):
    return set(zip(frame["task_id"], frame["worker_id"]))


# ---------------------------------------------------------------------------
# Population sourcing: exact reuse, never reimplemented
# ---------------------------------------------------------------------------

def test_full_population_matches_build_split_feature_frame_directly(small_world):
    w = small_world
    got = full_candidate_population_frame(
        w["world"], w["taxonomy"], w["zones"], w["world_config"]["detour_factor"],
        w["fitted_price_state"], w["train_tasks"],
    )
    expected = build_split_feature_frame(
        "B1", w["train_tasks"], w["world"], w["taxonomy"], w["zones"],
        w["world_config"]["detour_factor"], w["fitted_price_state"],
    )
    assert _pairs(got) == _pairs(expected)
    assert len(got) == len(expected)


def test_exposed_population_matches_build_reward_training_frame_minus_reward(small_world):
    w = small_world
    got = exposed_candidate_population_frame(
        w["world"], w["taxonomy"], w["zones"], w["world_config"]["detour_factor"],
        w["fitted_price_state"], w["train_tasks"],
    )
    expected = build_reward_training_frame(
        w["world"], w["taxonomy"], w["zones"], w["world_config"]["detour_factor"],
        w["fitted_price_state"], w["train_tasks"],
    )
    assert _pairs(got) == _pairs(expected)
    assert "booking_reward" not in got.columns


def test_exposed_is_subset_of_full(small_world):
    w = small_world
    full = full_candidate_population_frame(
        w["world"], w["taxonomy"], w["zones"], w["world_config"]["detour_factor"],
        w["fitted_price_state"], w["train_tasks"],
    )
    exposed = exposed_candidate_population_frame(
        w["world"], w["taxonomy"], w["zones"], w["world_config"]["detour_factor"],
        w["fitted_price_state"], w["train_tasks"],
    )
    assert _pairs(exposed) <= _pairs(full)
    assert len(exposed) > 0
    assert len(exposed) <= len(full)


def test_no_duplicate_task_worker_pairs(small_world):
    w = small_world
    full = full_candidate_population_frame(
        w["world"], w["taxonomy"], w["zones"], w["world_config"]["detour_factor"],
        w["fitted_price_state"], w["train_tasks"],
    )
    exposed = exposed_candidate_population_frame(
        w["world"], w["taxonomy"], w["zones"], w["world_config"]["detour_factor"],
        w["fitted_price_state"], w["train_tasks"],
    )
    assert len(_pairs(full)) == len(full)
    assert len(_pairs(exposed)) == len(exposed)


def test_no_hidden_state_columns_in_either_population_frame(small_world):
    w = small_world
    full = full_candidate_population_frame(
        w["world"], w["taxonomy"], w["zones"], w["world_config"]["detour_factor"],
        w["fitted_price_state"], w["train_tasks"],
    )
    expected_columns = {"task_id", "worker_id", *FEATURE_SETS["B1"]}
    assert set(full.columns) == expected_columns


# ---------------------------------------------------------------------------
# attach_oracle_target
# ---------------------------------------------------------------------------

def test_attach_oracle_target_matches_input_mappings():
    import pandas as pd
    frame = pd.DataFrame({"task_id": ["t1", "t1"], "worker_id": ["w1", "w2"]})
    probability_by_pair = {("t1", "w1"): 0.3, ("t1", "w2"): 0.8}
    binarized_by_pair = {("t1", "w1"): 0.0, ("t1", "w2"): 1.0}

    result = attach_oracle_target(frame, probability_by_pair, binarized_by_pair)

    assert list(result[M11_PROBABILITY_COLUMN]) == [0.3, 0.8]
    assert list(result[M11_TARGET_COLUMN]) == [0.0, 1.0]


def test_attach_oracle_target_raises_on_missing_probability():
    import pandas as pd
    frame = pd.DataFrame({"task_id": ["t1"], "worker_id": ["w1"]})
    with pytest.raises(ValueError):
        attach_oracle_target(frame, {}, {("t1", "w1"): 1.0})


def test_attach_oracle_target_raises_on_missing_binarized_target():
    import pandas as pd
    frame = pd.DataFrame({"task_id": ["t1"], "worker_id": ["w1"]})
    with pytest.raises(ValueError):
        attach_oracle_target(frame, {("t1", "w1"): 0.5}, {})


def test_attach_oracle_target_never_mutates_input_frame():
    import pandas as pd
    frame = pd.DataFrame({"task_id": ["t1"], "worker_id": ["w1"]})
    attach_oracle_target(frame, {("t1", "w1"): 0.5}, {("t1", "w1"): 1.0})
    assert M11_PROBABILITY_COLUMN not in frame.columns


# ---------------------------------------------------------------------------
# build_m11_training_frames: the central correctness property
# ---------------------------------------------------------------------------

def test_shared_pairs_have_identical_probability_and_target(small_world):
    w = small_world
    m11_a, m11_b = build_m11_training_frames(
        w["world"], w["ground_truth"], w["taxonomy"], w["zones"], w["world_config"]["detour_factor"],
        w["fitted_price_state"], w["train_tasks"], w["world_config"]["world_seed"],
    )
    a_by_pair = {
        (t, wk): (p, tgt) for t, wk, p, tgt in
        zip(m11_a["task_id"], m11_a["worker_id"], m11_a[M11_PROBABILITY_COLUMN], m11_a[M11_TARGET_COLUMN])
    }
    b_by_pair = {
        (t, wk): (p, tgt) for t, wk, p, tgt in
        zip(m11_b["task_id"], m11_b["worker_id"], m11_b[M11_PROBABILITY_COLUMN], m11_b[M11_TARGET_COLUMN])
    }
    shared_pairs = set(a_by_pair) & set(b_by_pair)
    assert len(shared_pairs) == len(a_by_pair)  # A is a subset of B
    for pair in shared_pairs:
        assert a_by_pair[pair] == b_by_pair[pair]


def test_m11_a_is_subset_of_m11_b(small_world):
    w = small_world
    m11_a, m11_b = build_m11_training_frames(
        w["world"], w["ground_truth"], w["taxonomy"], w["zones"], w["world_config"]["detour_factor"],
        w["fitted_price_state"], w["train_tasks"], w["world_config"]["world_seed"],
    )
    assert _pairs(m11_a) <= _pairs(m11_b)


def test_build_m11_training_frames_deterministic(small_world):
    w = small_world
    args = (
        w["world"], w["ground_truth"], w["taxonomy"], w["zones"], w["world_config"]["detour_factor"],
        w["fitted_price_state"], w["train_tasks"], w["world_config"]["world_seed"],
    )
    a1, b1 = build_m11_training_frames(*args)
    a2, b2 = build_m11_training_frames(*args)
    assert a1.equals(a2)
    assert b1.equals(b2)


def test_build_m11_training_frames_target_matches_direct_binarization(small_world):
    w = small_world
    probability_by_pair = expected_booking_value_by_pair(w["world"], w["ground_truth"], w["taxonomy"], w["train_tasks"])
    direct_binarized = binarize_expected_booking_values(probability_by_pair, w["world_config"]["world_seed"])

    _, m11_b = build_m11_training_frames(
        w["world"], w["ground_truth"], w["taxonomy"], w["zones"], w["world_config"]["detour_factor"],
        w["fitted_price_state"], w["train_tasks"], w["world_config"]["world_seed"],
    )
    for t, wk, tgt in zip(m11_b["task_id"], m11_b["worker_id"], m11_b[M11_TARGET_COLUMN]):
        assert tgt == direct_binarized[(t, wk)]


def test_probability_values_in_zero_one_range(small_world):
    w = small_world
    m11_a, m11_b = build_m11_training_frames(
        w["world"], w["ground_truth"], w["taxonomy"], w["zones"], w["world_config"]["detour_factor"],
        w["fitted_price_state"], w["train_tasks"], w["world_config"]["world_seed"],
    )
    assert m11_a[M11_PROBABILITY_COLUMN].between(0.0, 1.0).all()
    assert m11_b[M11_PROBABILITY_COLUMN].between(0.0, 1.0).all()
    assert set(m11_a[M11_TARGET_COLUMN].unique()) <= {0.0, 1.0}
    assert set(m11_b[M11_TARGET_COLUMN].unique()) <= {0.0, 1.0}
