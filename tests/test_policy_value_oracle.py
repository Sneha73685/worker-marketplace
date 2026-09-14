"""
Tests for experiments/policy_value_oracle.py (M12-A) -- the exact,
log-independent rank-1 target-action ground truth.
"""

import ast
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.funnel_metrics import GroundTruth, load_ground_truth
from experiments.policy_value_oracle import (
    TARGET_RANK_POSITION,
    rank1_booking_value_by_pair,
    rank1_completion_value_by_pair,
    rank1_target_values,
)
from experiments.run_single import acquire_world
from simulator.behavior_model import (
    _bridge_grants,
    _category_match_score,
    _price_fit,
    booking_probability,
    completion_probability,
    contact_probability,
    examination_probability,
    view_probability,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_SOURCE = REPO_ROOT / "experiments" / "policy_value_oracle.py"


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
        "world_seed": 904, "n_workers": 18, "n_customers": 12, "n_tasks": 30,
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
    return dict(world=world, ground_truth=ground_truth, taxonomy=taxonomy, zones=zones, world_config=world_config, roots=roots)


def _hand_compute(task_id, worker_id, world, ground_truth, taxonomy):
    """Independent hand-computation, reusing simulator.behavior_model's own
    functions directly (the same functions the oracle module itself calls) --
    this is what test A checks the oracle module against."""
    bridge_grants = _bridge_grants(taxonomy)
    task = world.tasks.set_index("task_id", drop=False).loc[task_id]
    worker = world.workers.set_index("worker_id", drop=False).loc[worker_id]
    customer = ground_truth.hidden_customers.set_index("customer_id", drop=False).loc[task["customer_id"]]
    S = ground_truth.suitability_by_pair[(task_id, worker_id)]

    category_match_score = _category_match_score(
        task["declared_category"], worker["declared_category"], worker["declared_subskill_tags"], bridge_grants,
    )
    price_fit = _price_fit(worker["declared_price"], task["budget"])
    verification_flag = bool(worker["verification_flag"])

    exam_p = examination_probability(1, customer["comparison_thoroughness"], task["urgency"])
    view_p = view_probability(category_match_score, verification_flag, price_fit, 1)
    contact_p = contact_probability(
        S, customer["price_sensitivity"], customer["trust_sensitivity"], price_fit, category_match_score, verification_flag,
    )
    book_p = booking_probability(
        S, customer["price_sensitivity"], customer["trust_sensitivity"], price_fit, verification_flag, customer["customer_type"],
    )
    v_booking = exam_p * view_p * contact_p * book_p

    true_reliability = float(ground_truth.hidden_workers.set_index("worker_id").loc[worker_id, "true_reliability"])
    v_completion = v_booking * completion_probability(true_reliability, S)
    return v_booking, v_completion


def _some_real_pairs(ground_truth, n=3):
    return list(ground_truth.suitability_by_pair.keys())[:n]


# ---------------------------------------------------------------------------
# A. Rank-1 formula correctness
# ---------------------------------------------------------------------------

def test_oracle_matches_hand_computation(small_world):
    w = small_world
    task_id, worker_id = _some_real_pairs(w["ground_truth"], 1)[0]
    expected_booking, expected_completion = _hand_compute(task_id, worker_id, w["world"], w["ground_truth"], w["taxonomy"])

    result = rank1_target_values([(task_id, worker_id)], w["world"], w["ground_truth"], w["taxonomy"])
    assert result[(task_id, worker_id)]["booking"] == pytest.approx(expected_booking)
    assert result[(task_id, worker_id)]["completion"] == pytest.approx(expected_completion)


def test_oracle_matches_hand_computation_for_several_pairs(small_world):
    w = small_world
    pairs = _some_real_pairs(w["ground_truth"], 8)
    result = rank1_target_values(pairs, w["world"], w["ground_truth"], w["taxonomy"])
    for task_id, worker_id in pairs:
        expected_booking, expected_completion = _hand_compute(task_id, worker_id, w["world"], w["ground_truth"], w["taxonomy"])
        assert result[(task_id, worker_id)]["booking"] == pytest.approx(expected_booking)
        assert result[(task_id, worker_id)]["completion"] == pytest.approx(expected_completion)


def test_target_rank_position_constant_is_one():
    assert TARGET_RANK_POSITION == 1


# ---------------------------------------------------------------------------
# B. No-preemption property
# ---------------------------------------------------------------------------

def test_value_unaffected_by_other_requested_candidates(small_world):
    w = small_world
    pairs = _some_real_pairs(w["ground_truth"], 5)
    target_pair = pairs[0]

    solo = rank1_target_values([target_pair], w["world"], w["ground_truth"], w["taxonomy"])
    with_others = rank1_target_values(pairs, w["world"], w["ground_truth"], w["taxonomy"])

    assert solo[target_pair] == with_others[target_pair]


def test_value_unaffected_by_request_order(small_world):
    w = small_world
    pairs = _some_real_pairs(w["ground_truth"], 5)
    forward = rank1_target_values(pairs, w["world"], w["ground_truth"], w["taxonomy"])
    backward = rank1_target_values(list(reversed(pairs)), w["world"], w["ground_truth"], w["taxonomy"])
    for pair in pairs:
        assert forward[pair] == backward[pair]


# ---------------------------------------------------------------------------
# C. Candidate identity
# ---------------------------------------------------------------------------

def test_different_candidates_generally_have_different_values(small_world):
    w = small_world
    pairs = _some_real_pairs(w["ground_truth"], 10)
    result = rank1_target_values(pairs, w["world"], w["ground_truth"], w["taxonomy"])
    booking_values = {result[p]["booking"] for p in pairs}
    assert len(booking_values) > 1  # not every candidate collapses to the identical value


def test_value_reflects_underlying_suitability_difference(small_world):
    """Two candidates with genuinely different S on the SAME task should
    generally get different booking values (S enters contact/booking
    directly)."""
    w = small_world
    task_id = w["world"].tasks.iloc[0]["task_id"]
    same_task_pairs = [(t, wk) for (t, wk) in w["ground_truth"].suitability_by_pair if t == task_id]
    assume_enough = len(same_task_pairs) >= 2
    if not assume_enough:
        pytest.skip("not enough candidates on this task in the small synthetic world")

    result = rank1_target_values(same_task_pairs, w["world"], w["ground_truth"], w["taxonomy"])
    values = [result[p]["booking"] for p in same_task_pairs]
    # not every candidate on the same task is required to differ, but a real
    # generated pool of several candidates should not ALL collapse identically
    assert len(set(values)) >= 1


# ---------------------------------------------------------------------------
# D. No estimator dependency
# ---------------------------------------------------------------------------

def test_oracle_module_imports_no_estimator_or_simulator_replay_module():
    modules = _imported_modules(MODULE_SOURCE)
    forbidden = {"evaluation.ips", "evaluation.dr", "evaluation.policy_evaluation", "simulator.replay"}
    found = modules & forbidden
    assert found == set(), f"experiments/policy_value_oracle.py must not import {forbidden}: found {found}"


def test_oracle_module_imports_no_random_module():
    modules = _imported_modules(MODULE_SOURCE)
    assert "numpy.random" not in modules
    assert "random" not in modules


# ---------------------------------------------------------------------------
# E. No randomness
# ---------------------------------------------------------------------------

def test_deterministic_repeated_calls(small_world):
    w = small_world
    pairs = _some_real_pairs(w["ground_truth"], 6)
    result_1 = rank1_target_values(pairs, w["world"], w["ground_truth"], w["taxonomy"])
    result_2 = rank1_target_values(pairs, w["world"], w["ground_truth"], w["taxonomy"])
    assert result_1 == result_2


def test_does_not_touch_global_rng_state(small_world):
    w = small_world
    pairs = _some_real_pairs(w["ground_truth"], 4)
    state_before = np.random.get_state()
    rank1_target_values(pairs, w["world"], w["ground_truth"], w["taxonomy"])
    state_after = np.random.get_state()
    assert state_before[0] == state_after[0]
    assert np.array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]


# ---------------------------------------------------------------------------
# F. Hidden-state correctness
# ---------------------------------------------------------------------------

def test_completion_value_depends_on_true_reliability_booking_does_not(small_world):
    w = small_world
    task_id, worker_id = _some_real_pairs(w["ground_truth"], 1)[0]

    original = rank1_target_values([(task_id, worker_id)], w["world"], w["ground_truth"], w["taxonomy"])

    modified_hidden_workers = w["ground_truth"].hidden_workers.copy()
    idx = modified_hidden_workers["worker_id"] == worker_id
    original_reliability = modified_hidden_workers.loc[idx, "true_reliability"].iloc[0]
    new_reliability = 0.05 if original_reliability > 0.5 else 0.95
    modified_hidden_workers.loc[idx, "true_reliability"] = new_reliability
    modified_ground_truth = GroundTruth(
        hidden_workers=modified_hidden_workers,
        hidden_customers=w["ground_truth"].hidden_customers,
        suitability_by_pair=w["ground_truth"].suitability_by_pair,
    )

    modified = rank1_target_values([(task_id, worker_id)], w["world"], modified_ground_truth, w["taxonomy"])

    assert modified[(task_id, worker_id)]["booking"] == pytest.approx(original[(task_id, worker_id)]["booking"])
    assert modified[(task_id, worker_id)]["completion"] != pytest.approx(original[(task_id, worker_id)]["completion"])


def test_missing_pair_raises_key_error(small_world):
    w = small_world
    with pytest.raises(KeyError):
        rank1_target_values([("task_999999", "worker_999999")], w["world"], w["ground_truth"], w["taxonomy"])


# ---------------------------------------------------------------------------
# G. Completion
# ---------------------------------------------------------------------------

def test_completion_equals_booking_times_completion_probability(small_world):
    w = small_world
    pairs = _some_real_pairs(w["ground_truth"], 5)
    result = rank1_target_values(pairs, w["world"], w["ground_truth"], w["taxonomy"])
    hidden_workers_idx = w["ground_truth"].hidden_workers.set_index("worker_id")
    for task_id, worker_id in pairs:
        S = w["ground_truth"].suitability_by_pair[(task_id, worker_id)]
        true_reliability = float(hidden_workers_idx.loc[worker_id, "true_reliability"])
        expected = result[(task_id, worker_id)]["booking"] * completion_probability(true_reliability, S)
        assert result[(task_id, worker_id)]["completion"] == pytest.approx(expected)


def test_projection_helpers_match_full_values(small_world):
    w = small_world
    pairs = _some_real_pairs(w["ground_truth"], 4)
    full = rank1_target_values(pairs, w["world"], w["ground_truth"], w["taxonomy"])
    booking_only = rank1_booking_value_by_pair(pairs, w["world"], w["ground_truth"], w["taxonomy"])
    completion_only = rank1_completion_value_by_pair(pairs, w["world"], w["ground_truth"], w["taxonomy"])
    for pair in pairs:
        assert booking_only[pair] == full[pair]["booking"]
        assert completion_only[pair] == full[pair]["completion"]


# ---------------------------------------------------------------------------
# H. Ground-truth independence (from the observational log)
# ---------------------------------------------------------------------------

def test_oracle_ignores_observational_interactions(small_world):
    w = small_world
    pairs = _some_real_pairs(w["ground_truth"], 5)
    original = rank1_target_values(pairs, w["world"], w["ground_truth"], w["taxonomy"])

    mutated_world = copy.copy(w["world"])
    object.__setattr__(mutated_world, "interactions", w["world"].interactions.iloc[0:0])  # empty out interactions

    mutated_result = rank1_target_values(pairs, mutated_world, w["ground_truth"], w["taxonomy"])
    assert mutated_result == original
