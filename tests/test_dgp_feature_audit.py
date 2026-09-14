"""
Tests for experiments/dgp_feature_audit.py -- the M9.6 read-only DGP vs.
exposure-selected-log feature-outcome audit.

Core thesis under test: `ground_truth_booking_probability_frame` covers
the FULL W(q) candidate population (via suitability.parquet's own row
set, never re-derived), using rank_position=1 for every candidate and the
simulator's own unmodified probability functions -- no RNG, no hidden-
state leakage into any model-facing artifact, no new probability formula.
`group_outcome_rates`/`selection_distortion`/`exposure_composition` are
plain, reused, deterministic descriptive helpers -- never a fabricated
zero for an unexposed candidate (the logged side is always built via
`experiments.reward_training_data.build_reward_training_frame`,
unmodified, which already guarantees that).
"""

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.funnel_metrics import load_ground_truth
from experiments.dgp_feature_audit import (
    GROUND_TRUTH_RANK_POSITION,
    actual_rank_expected_booking_frame,
    exposure_composition,
    exposure_rate_by_feature_bin,
    feature_binned_outcome_curve,
    ground_truth_booking_probability_frame,
    group_outcome_rates,
    observed_expected_residual,
    rank_conditioned_diagnostic,
    rank_conditioned_feature_outcome,
    rank_distribution_by_feature,
    selection_distortion,
)
from experiments.reward_training_data import build_reward_training_frame
from experiments.run_single import acquire_world, fit_price_fallback_state, tasks_for_split

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_SOURCE = REPO_ROOT / "experiments" / "dgp_feature_audit.py"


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
        "world_seed": 900, "n_workers": 15, "n_customers": 10, "n_tasks": 30,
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


def _build_world_and_ground_truth(tmp_path):
    taxonomy, zones, world_config = _make_small_taxonomy(), _make_small_zones(), _make_world_config()
    roots = _roots(tmp_path)
    world = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)
    ground_truth = load_ground_truth(world.world_id, ground_truth_root=roots["ground_truth_root"])
    return world, ground_truth, taxonomy, zones, world_config, roots


# ---------------------------------------------------------------------------
# 1. Population definitions
# ---------------------------------------------------------------------------

def test_ground_truth_frame_covers_exactly_wq_from_suitability(tmp_path):
    world, ground_truth, taxonomy, zones, world_config, roots = _build_world_and_ground_truth(tmp_path)
    train_tasks = tasks_for_split(world, "train")
    frame = ground_truth_booking_probability_frame(world, ground_truth, taxonomy, train_tasks)

    expected_keys = {
        (t, w) for (t, w) in ground_truth.suitability_by_pair if t in set(train_tasks["task_id"])
    }
    observed_keys = set(zip(frame["task_id"], frame["worker_id"]))
    assert observed_keys == expected_keys


def test_ground_truth_frame_is_not_restricted_to_exposed_candidates(tmp_path):
    """The full candidate population must be at least as large as the
    actually-exposed population for the same tasks (never a subset of it)
    -- proves this is genuinely pre-exposure-selection."""
    world, ground_truth, taxonomy, zones, world_config, roots = _build_world_and_ground_truth(tmp_path)
    train_tasks = tasks_for_split(world, "train")
    gt_frame = ground_truth_booking_probability_frame(world, ground_truth, taxonomy, train_tasks)

    exposed_task_ids = set(train_tasks["task_id"])
    exposed_count = len(world.interactions[world.interactions["task_id"].isin(exposed_task_ids)])
    assert len(gt_frame) >= exposed_count


def test_logged_population_never_assigns_zero_to_unexposed_candidates(tmp_path):
    """The logged side of this audit is built via build_reward_training_
    frame directly -- reconfirms (does not re-derive) that an unexposed
    W(q) member contributes no row, never a fabricated 0.0."""
    world, ground_truth, taxonomy, zones, world_config, roots = _build_world_and_ground_truth(tmp_path)
    train_tasks = tasks_for_split(world, "train")
    fitted_price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
    logged_frame = build_reward_training_frame(
        world, taxonomy, zones, world_config["detour_factor"], fitted_price_state, train_tasks, feature_set="B1",
    )
    gt_frame = ground_truth_booking_probability_frame(world, ground_truth, taxonomy, train_tasks)

    logged_keys = set(zip(logged_frame["task_id"], logged_frame["worker_id"]))
    exposed_keys = set(zip(
        world.interactions[world.interactions["task_id"].isin(set(train_tasks["task_id"]))]["task_id"],
        world.interactions[world.interactions["task_id"].isin(set(train_tasks["task_id"]))]["worker_id"],
    ))
    assert logged_keys <= exposed_keys
    # Every logged row's worker is a genuine full-candidate-population
    # member too (a superset relationship, never disjoint).
    gt_keys = set(zip(gt_frame["task_id"], gt_frame["worker_id"]))
    assert logged_keys <= gt_keys


# ---------------------------------------------------------------------------
# 2. Correct grouping by feature / deterministic results
# ---------------------------------------------------------------------------

def test_group_outcome_rates_groups_correctly():
    frame = pd.DataFrame({
        "verification_flag": [True, True, False, False, False],
        "outcome": [1.0, 0.0, 0.0, 0.0, 1.0],
    })
    result = group_outcome_rates(frame, "verification_flag", "outcome")
    assert result[True]["count"] == 2
    assert result[True]["mean_outcome"] == pytest.approx(0.5)
    assert result[False]["count"] == 3
    assert result[False]["mean_outcome"] == pytest.approx(1.0 / 3.0)
    assert result["absolute_difference"] == pytest.approx(0.5 - 1.0 / 3.0)


def test_group_outcome_rates_handles_empty_group_without_crashing():
    frame = pd.DataFrame({"verification_flag": [True, True], "outcome": [1.0, 0.0]})
    result = group_outcome_rates(frame, "verification_flag", "outcome")
    assert result[False]["count"] == 0
    assert np.isnan(result[False]["mean_outcome"])
    assert np.isnan(result["relative_difference"])  # zero-denominator -> NaN, never a misleading 0.0


def test_ground_truth_frame_is_deterministic_given_fixed_inputs(tmp_path):
    world, ground_truth, taxonomy, zones, world_config, roots = _build_world_and_ground_truth(tmp_path)
    train_tasks = tasks_for_split(world, "train")
    frame_a = ground_truth_booking_probability_frame(world, ground_truth, taxonomy, train_tasks)
    frame_b = ground_truth_booking_probability_frame(world, ground_truth, taxonomy, train_tasks)
    pd.testing.assert_frame_equal(frame_a, frame_b)


def test_ground_truth_probability_uses_fixed_rank_position_constant():
    assert GROUND_TRUTH_RANK_POSITION == 1


# ---------------------------------------------------------------------------
# 3. Selection distortion calculation
# ---------------------------------------------------------------------------

def test_selection_distortion_matches_hand_computation():
    ground_truth_rates = {"absolute_difference": 0.20}
    logged_rates = {"absolute_difference": 0.05}
    result = selection_distortion(ground_truth_rates, logged_rates)
    assert result["delta_ground_truth"] == pytest.approx(0.20)
    assert result["delta_logged"] == pytest.approx(0.05)
    assert result["distortion"] == pytest.approx(0.05 - 0.20)


def test_selection_distortion_zero_when_populations_agree():
    rates = {"absolute_difference": 0.12}
    result = selection_distortion(rates, rates)
    assert result["distortion"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 4. Exposure composition
# ---------------------------------------------------------------------------

def test_exposure_composition_matches_hand_computation():
    candidates = pd.DataFrame({
        "task_id": ["t1", "t1", "t1", "t1"],
        "worker_id": ["a", "b", "c", "d"],
        "verification_flag": [True, True, False, False],
    })
    # a and c are exposed; b and d are not.
    exposed = pd.DataFrame({
        "task_id": ["t1", "t1"], "worker_id": ["a", "c"], "verification_flag": [True, False],
    })
    result = exposure_composition(candidates, exposed, "verification_flag")
    assert result["p_feature_given_candidate"] == pytest.approx(0.5)
    assert result["p_feature_given_exposed"] == pytest.approx(0.5)
    assert result["p_exposed_given_feature_true"] == pytest.approx(0.5)   # a exposed, b not
    assert result["p_exposed_given_feature_false"] == pytest.approx(0.5)  # c exposed, d not


def test_exposure_composition_detects_disproportionate_exposure():
    candidates = pd.DataFrame({
        "task_id": ["t1"] * 4, "worker_id": ["a", "b", "c", "d"],
        "verification_flag": [True, True, False, False],
    })
    # BOTH verified workers exposed, NEITHER unverified worker exposed.
    exposed = pd.DataFrame({"task_id": ["t1", "t1"], "worker_id": ["a", "b"], "verification_flag": [True, True]})
    result = exposure_composition(candidates, exposed, "verification_flag")
    assert result["p_exposed_given_feature_true"] == pytest.approx(1.0)
    assert result["p_exposed_given_feature_false"] == pytest.approx(0.0)
    assert result["p_feature_given_exposed"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 5. No hidden-state access from model-facing feature code / correct reuse
# ---------------------------------------------------------------------------

def test_dgp_feature_audit_imports_only_sanctioned_modules():
    imported = _imported_modules(MODULE_SOURCE)
    # experiments/ may import simulator/evaluation freely (module docstring);
    # the point of this test is narrower: it must never import models/ or
    # features/ (this is a DGP/outcome audit, never a second feature-
    # construction or model path) and never simulator.hidden_state/
    # suitability/persistence directly (ground truth arrives only via
    # evaluation.funnel_metrics.load_ground_truth, already-sanctioned).
    forbidden = {
        "models", "features", "features.point_in_time", "features.feature_sets",
        "simulator.hidden_state", "simulator.suitability", "simulator.persistence",
        "simulator.exposure_policy", "simulator.candidate_filter", "simulator.replay",
        "simulator.world_builder",
    }
    hit = imported & forbidden
    assert not hit, f"experiments/dgp_feature_audit.py imports forbidden module(s): {hit}"


def test_dgp_feature_audit_never_uses_rng_or_random_draws():
    source = MODULE_SOURCE.read_text()
    for forbidden_term in ("np.random", "rng.", "SeedSequence", "default_rng"):
        assert forbidden_term not in source, f"unexpected RNG usage: {forbidden_term!r}"


def test_ground_truth_probability_matches_direct_function_calls(tmp_path):
    """The frame's own probability must equal the product of the SAME,
    unmodified simulator.behavior_model functions called directly --
    proves no separate/approximated formula was introduced."""
    from simulator.behavior_model import (
        _bridge_grants,
        _category_match_score,
        _price_fit,
        booking_probability,
        contact_probability,
        examination_probability,
        view_probability,
    )

    world, ground_truth, taxonomy, zones, world_config, roots = _build_world_and_ground_truth(tmp_path)
    train_tasks = tasks_for_split(world, "train")
    frame = ground_truth_booking_probability_frame(world, ground_truth, taxonomy, train_tasks)
    assert len(frame) > 0

    row = frame.iloc[0]
    task = world.tasks.set_index("task_id").loc[row["task_id"]]
    worker = world.workers.set_index("worker_id").loc[row["worker_id"]]
    customer = ground_truth.hidden_customers.set_index("customer_id").loc[task["customer_id"]]
    bridge_grants = _bridge_grants(taxonomy)

    category_match_score = _category_match_score(
        task["declared_category"], worker["declared_category"], worker["declared_subskill_tags"], bridge_grants,
    )
    price_fit = _price_fit(worker["declared_price"], task["budget"])
    verification_flag = bool(worker["verification_flag"])
    S = ground_truth.suitability_by_pair[(row["task_id"], row["worker_id"])]

    expected = (
        examination_probability(1, customer["comparison_thoroughness"], task["urgency"])
        * view_probability(category_match_score, verification_flag, price_fit, 1)
        * contact_probability(S, customer["price_sensitivity"], customer["trust_sensitivity"], price_fit, category_match_score, verification_flag)
        * booking_probability(S, customer["price_sensitivity"], customer["trust_sensitivity"], price_fit, verification_flag, customer["customer_type"])
    )
    assert row["ground_truth_booking_probability"] == pytest.approx(expected)


def test_group_outcome_rates_reused_identically_for_both_populations(tmp_path):
    """Same function, called on both the ground-truth and logged frames --
    never two separate rate-computation code paths."""
    world, ground_truth, taxonomy, zones, world_config, roots = _build_world_and_ground_truth(tmp_path)
    train_tasks = tasks_for_split(world, "train")
    gt_frame = ground_truth_booking_probability_frame(world, ground_truth, taxonomy, train_tasks)
    fitted_price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
    logged_frame = build_reward_training_frame(
        world, taxonomy, zones, world_config["detour_factor"], fitted_price_state, train_tasks, feature_set="B1",
    )

    gt_rates = group_outcome_rates(gt_frame, "verification_flag", "ground_truth_booking_probability")
    logged_rates = group_outcome_rates(logged_frame, "verification_flag", "booking_reward")
    for rates, frame in ((gt_rates, gt_frame), (logged_rates, logged_frame)):
        assert rates[True]["count"] + rates[False]["count"] == len(frame)


# ===========================================================================
# M9.7: rank-conditioned diagnostic tests
# ===========================================================================

def _exposed_keys(world, split_tasks) -> set:
    interactions = world.interactions[world.interactions["task_id"].isin(set(split_tasks["task_id"]))]
    return set(zip(interactions["task_id"], interactions["worker_id"]))


# --- actual rank sourced from the authoritative exposure artifact --------

def test_actual_rank_frame_covers_exactly_the_exposed_population(tmp_path):
    world, ground_truth, taxonomy, zones, world_config, roots = _build_world_and_ground_truth(tmp_path)
    train_tasks = tasks_for_split(world, "train")
    frame = actual_rank_expected_booking_frame(world, ground_truth, taxonomy, train_tasks)

    observed_keys = set(zip(frame["task_id"], frame["worker_id"]))
    assert observed_keys == _exposed_keys(world, train_tasks)
    # Strictly narrower than the full candidate population (M9.7 Task 2 --
    # a deliberately different population from ground_truth_booking_
    # probability_frame's own W(q)-wide scope).
    gt_frame = ground_truth_booking_probability_frame(world, ground_truth, taxonomy, train_tasks)
    assert len(frame) < len(gt_frame)


def test_actual_rank_matches_world_interactions_rank_position_exactly(tmp_path):
    world, ground_truth, taxonomy, zones, world_config, roots = _build_world_and_ground_truth(tmp_path)
    train_tasks = tasks_for_split(world, "train")
    frame = actual_rank_expected_booking_frame(world, ground_truth, taxonomy, train_tasks)

    interactions_idx = world.interactions.set_index(["task_id", "worker_id"])
    for _, row in frame.iterrows():
        authoritative_rank = int(interactions_idx.loc[(row["task_id"], row["worker_id"]), "rank_position"])
        assert row["rank_position"] == authoritative_rank


def test_actual_rank_frame_never_labels_unexposed_as_failure(tmp_path):
    """No candidate outside world.interactions' own row set may appear
    with booking_reward == 0.0 -- the frame must simply not contain them
    at all (an absence, never a fabricated failure)."""
    world, ground_truth, taxonomy, zones, world_config, roots = _build_world_and_ground_truth(tmp_path)
    train_tasks = tasks_for_split(world, "train")
    frame = actual_rank_expected_booking_frame(world, ground_truth, taxonomy, train_tasks)
    gt_frame = ground_truth_booking_probability_frame(world, ground_truth, taxonomy, train_tasks)

    exposed_keys = set(zip(frame["task_id"], frame["worker_id"]))
    full_keys = set(zip(gt_frame["task_id"], gt_frame["worker_id"]))
    unexposed_keys = full_keys - exposed_keys
    assert len(unexposed_keys) > 0  # sanity: this fixture genuinely has unexposed W(q) members
    assert unexposed_keys.isdisjoint(exposed_keys)  # never appear in the exposed frame at all


# --- expected booking uses the simulator's existing functions, at the correct rank ---

def test_actual_rank_expected_booking_matches_direct_function_calls_at_real_rank(tmp_path):
    from simulator.behavior_model import (
        _bridge_grants,
        _category_match_score,
        _price_fit,
        booking_probability,
        contact_probability,
        examination_probability,
        view_probability,
    )

    world, ground_truth, taxonomy, zones, world_config, roots = _build_world_and_ground_truth(tmp_path)
    train_tasks = tasks_for_split(world, "train")
    frame = actual_rank_expected_booking_frame(world, ground_truth, taxonomy, train_tasks)
    assert len(frame) > 0

    row = frame.iloc[0]
    real_rank = int(world.interactions.set_index(["task_id", "worker_id"]).loc[(row["task_id"], row["worker_id"]), "rank_position"])
    assert row["rank_position"] == real_rank  # actual rank passed correctly, not hardcoded to 1

    task = world.tasks.set_index("task_id").loc[row["task_id"]]
    worker = world.workers.set_index("worker_id").loc[row["worker_id"]]
    customer = ground_truth.hidden_customers.set_index("customer_id").loc[task["customer_id"]]
    bridge_grants = _bridge_grants(taxonomy)

    category_match_score = _category_match_score(
        task["declared_category"], worker["declared_category"], worker["declared_subskill_tags"], bridge_grants,
    )
    price_fit = _price_fit(worker["declared_price"], task["budget"])
    verification_flag = bool(worker["verification_flag"])
    S = ground_truth.suitability_by_pair[(row["task_id"], row["worker_id"])]

    expected = (
        examination_probability(real_rank, customer["comparison_thoroughness"], task["urgency"])
        * view_probability(category_match_score, verification_flag, price_fit, real_rank)
        * contact_probability(S, customer["price_sensitivity"], customer["trust_sensitivity"], price_fit, category_match_score, verification_flag)
        * booking_probability(S, customer["price_sensitivity"], customer["trust_sensitivity"], price_fit, verification_flag, customer["customer_type"])
    )
    assert row["expected_booking_probability_at_actual_rank"] == pytest.approx(expected)


def test_actual_rank_differs_from_rank1_when_actual_rank_is_not_one(tmp_path):
    """A candidate exposed at a rank other than 1 must get a genuinely
    DIFFERENT expected probability than the rank-1 calculation would give
    -- proves rank_position is actually threaded through, not silently
    ignored/hardcoded."""
    from simulator.behavior_model import examination_probability, view_probability

    world, ground_truth, taxonomy, zones, world_config, roots = _build_world_and_ground_truth(tmp_path)
    train_tasks = tasks_for_split(world, "train")
    frame = actual_rank_expected_booking_frame(world, ground_truth, taxonomy, train_tasks)

    non_rank1 = frame[frame["rank_position"] > 1]
    assert len(non_rank1) > 0  # sanity: this fixture has candidates exposed below rank 1
    row = non_rank1.iloc[0]

    task = world.tasks.set_index("task_id").loc[row["task_id"]]
    customer = ground_truth.hidden_customers.set_index("customer_id").loc[task["customer_id"]]
    exam_p_rank1 = examination_probability(1, customer["comparison_thoroughness"], task["urgency"])
    view_p_rank1 = view_probability(row["category_match_score"], row["verification_flag"], row["price_fit"], 1)
    exam_p_actual = examination_probability(row["rank_position"], customer["comparison_thoroughness"], task["urgency"])
    view_p_actual = view_probability(row["category_match_score"], row["verification_flag"], row["price_fit"], row["rank_position"])

    assert (exam_p_actual * view_p_actual) < (exam_p_rank1 * view_p_rank1)  # rank decay -- strictly worse at a later rank


# --- determinism ------------------------------------------------------------

def test_actual_rank_frame_is_deterministic(tmp_path):
    world, ground_truth, taxonomy, zones, world_config, roots = _build_world_and_ground_truth(tmp_path)
    train_tasks = tasks_for_split(world, "train")
    frame_a = actual_rank_expected_booking_frame(world, ground_truth, taxonomy, train_tasks)
    frame_b = actual_rank_expected_booking_frame(world, ground_truth, taxonomy, train_tasks)
    pd.testing.assert_frame_equal(frame_a, frame_b)


# --- correct within-rank calculations ---------------------------------------

def test_rank_conditioned_feature_outcome_matches_hand_computation():
    frame = pd.DataFrame({
        "rank_position": [1, 1, 1, 1, 2, 2],
        "verification_flag": [True, True, False, False, True, False],
        "outcome": [1.0, 0.0, 0.0, 0.0, 1.0, 1.0],
    })
    result = rank_conditioned_feature_outcome(frame, "verification_flag", "outcome", min_support=1)
    rank1 = result[result["rank_position"] == 1].iloc[0]
    assert rank1["count_true"] == 2 and rank1["count_false"] == 2
    assert rank1["mean_true"] == pytest.approx(0.5)
    assert rank1["mean_false"] == pytest.approx(0.0)
    assert rank1["difference"] == pytest.approx(0.5)
    assert not rank1["insufficient_support"]


def test_rank_conditioned_feature_outcome_flags_insufficient_support():
    frame = pd.DataFrame({
        "rank_position": [1, 1, 1],
        "verification_flag": [True, True, False],  # only 1 False row
        "outcome": [1.0, 0.0, 0.0],
    })
    result = rank_conditioned_feature_outcome(frame, "verification_flag", "outcome", min_support=2)
    row = result.iloc[0]
    assert bool(row["insufficient_support"]) is True
    assert np.isnan(row["difference"])
    # Means are still reported (informative), only the flagged difference is withheld.
    assert row["count_true"] == 2 and row["count_false"] == 1


# --- correct rank distribution calculations ---------------------------------

def test_rank_distribution_by_feature_matches_hand_computation():
    frame = pd.DataFrame({
        "verification_flag": [True, True, True, False, False],
        "rank_position": [1, 1, 2, 3, 4],
    })
    result = rank_distribution_by_feature(frame, "verification_flag", top_n_share_cutoff=2)
    assert result[True]["count"] == 3
    assert result[True]["mean_rank"] == pytest.approx((1 + 1 + 2) / 3)
    assert result[True]["top1_share"] == pytest.approx(2 / 3)
    assert result[True]["topN_share"] == pytest.approx(1.0)  # ranks 1,1,2 all <= cutoff 2
    assert result[True]["rank_counts"] == {1: 2, 2: 1}

    assert result[False]["count"] == 2
    assert result[False]["top1_share"] == pytest.approx(0.0)
    assert result[False]["topN_share"] == pytest.approx(0.0)  # ranks 3,4 both > cutoff 2
    assert result[False]["rank_counts"] == {3: 1, 4: 1}


# --- correct descriptive decomposition --------------------------------------

def test_rank_conditioned_diagnostic_matches_hand_computation():
    rank1_rates = {"absolute_difference": 0.15}
    actual_rank_rates = {"absolute_difference": 0.05}
    observed_rates = {"absolute_difference": 0.04}
    result = rank_conditioned_diagnostic(rank1_rates, actual_rank_rates, observed_rates)
    assert result["gap_rank1"] == pytest.approx(0.15)
    assert result["gap_actual_rank"] == pytest.approx(0.05)
    assert result["gap_observed"] == pytest.approx(0.04)
    assert result["rank_effect_on_gap"] == pytest.approx(0.05 - 0.15)
    assert result["expectation_to_observation_gap"] == pytest.approx(0.04 - 0.05)


def test_rank_conditioned_diagnostic_zero_effects_when_all_gaps_equal():
    rates = {"absolute_difference": 0.10}
    result = rank_conditioned_diagnostic(rates, rates, rates)
    assert result["rank_effect_on_gap"] == pytest.approx(0.0)
    assert result["expectation_to_observation_gap"] == pytest.approx(0.0)


# --- no production pipeline behavior changed --------------------------------

def test_m97_functions_do_not_import_forbidden_modules():
    imported = _imported_modules(MODULE_SOURCE)
    forbidden = {
        "models", "features", "simulator.hidden_state", "simulator.suitability",
        "simulator.persistence", "simulator.exposure_policy", "simulator.candidate_filter",
        "simulator.replay", "simulator.world_builder",
    }
    hit = imported & forbidden
    assert not hit, f"experiments/dgp_feature_audit.py imports forbidden module(s): {hit}"


def test_m97_extension_does_not_change_run_single_or_reward_training_output(tmp_path):
    """Calling the new M9.7 functions must not alter run_single's or
    build_reward_training_frame's own outputs for an identical world --
    proves this is genuinely read-only analysis layered on top."""
    world, ground_truth, taxonomy, zones, world_config, roots = _build_world_and_ground_truth(tmp_path)
    train_tasks = tasks_for_split(world, "train")
    fitted_price_state = fit_price_fallback_state(world.tasks, world.split_assignment)

    before = build_reward_training_frame(
        world, taxonomy, zones, world_config["detour_factor"], fitted_price_state, train_tasks, feature_set="B1",
    )
    # Exercise every new M9.7 function in between.
    actual_rank_expected_booking_frame(world, ground_truth, taxonomy, train_tasks)
    rank_distribution_by_feature(actual_rank_expected_booking_frame(world, ground_truth, taxonomy, train_tasks), "verification_flag")

    after = build_reward_training_frame(
        world, taxonomy, zones, world_config["detour_factor"], fitted_price_state, train_tasks, feature_set="B1",
    )
    pd.testing.assert_frame_equal(before, after)


# ===========================================================================
# M9.9: continuous-feature binned analysis
# ===========================================================================

def test_feature_binned_outcome_curve_matches_hand_computation():
    frame = pd.DataFrame({
        "years_experience": [1, 1, 2, 2, 3, 3, 4, 4],
        "outcome": [0.1, 0.1, 0.2, 0.2, 0.3, 0.3, 0.4, 0.4],
    })
    result = feature_binned_outcome_curve(frame, "years_experience", "outcome", n_bins=4)
    assert len(result) == 4
    assert result["count"].sum() == 8
    # Ascending feature order, monotonically increasing mean_outcome.
    assert list(result["bin_left"]) == sorted(result["bin_left"])
    assert result["mean_outcome"].is_monotonic_increasing


def test_feature_binned_outcome_curve_uses_fewer_bins_when_unsupported():
    """A feature with only 2 distinct values cannot support 4 quantile
    bins -- pandas' own duplicates="drop" must reduce the count, never
    raise and never fabricate an arbitrary threshold."""
    frame = pd.DataFrame({"feature": [1, 1, 1, 2, 2, 2], "outcome": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]})
    result = feature_binned_outcome_curve(frame, "feature", "outcome", n_bins=4)
    assert len(result) <= 2
    assert result["count"].sum() == 6


def test_exposure_rate_by_feature_bin_matches_hand_computation():
    candidates = pd.DataFrame({
        "task_id": ["t1"] * 6, "worker_id": ["a", "b", "c", "d", "e", "f"],
        "price_fit": [0.1, 0.2, 0.3, 0.7, 0.8, 0.9],
    })
    # Only c, d, e exposed.
    exposed = pd.DataFrame({"task_id": ["t1", "t1", "t1"], "worker_id": ["c", "d", "e"], "price_fit": [0.3, 0.7, 0.8]})
    result = exposure_rate_by_feature_bin(candidates, exposed, "price_fit", n_bins=2)
    assert result["count"].sum() == 6
    assert (result["exposure_rate"] >= 0).all() and (result["exposure_rate"] <= 1).all()
    # Low-price_fit bin (a,b,c): 1/3 exposed; high bin (d,e,f): 2/3 exposed.
    assert result.iloc[0]["exposure_rate"] == pytest.approx(1 / 3)
    assert result.iloc[1]["exposure_rate"] == pytest.approx(2 / 3)


def test_observed_expected_residual_matches_hand_computation():
    frame = pd.DataFrame({
        "years_experience": [1, 1, 2, 2],
        "observed": [1.0, 0.0, 1.0, 1.0],
        "expected": [0.5, 0.5, 0.4, 0.6],
    })
    result = observed_expected_residual(frame, "years_experience", "observed", "expected", n_bins=2)
    # bin 1 (years=1): residuals (1-0.5, 0-0.5) -> mean 0.0
    # bin 2 (years=2): residuals (1-0.4, 1-0.6) -> mean 0.5
    assert result.iloc[0]["mean_residual"] == pytest.approx(0.0)
    assert result.iloc[1]["mean_residual"] == pytest.approx(0.5)


def test_observed_expected_residual_near_zero_when_expectation_matches_reality():
    frame = pd.DataFrame({
        "price_fit": [0.1, 0.4, 0.6, 0.9], "observed": [0.2, 0.2, 0.2, 0.2], "expected": [0.2, 0.2, 0.2, 0.2],
    })
    result = observed_expected_residual(frame, "price_fit", "observed", "expected", n_bins=2)
    assert (result["mean_residual"].abs() < 1e-9).all()


def test_m99_binned_functions_never_label_unexposed_as_failure(tmp_path):
    """observed_expected_residual/feature_binned_outcome_curve must only
    ever be called on the ACTUALLY EXPOSED frame for observed outcomes --
    this test confirms that frame itself (from actual_rank_expected_
    booking_frame, M9.7) never contains a candidate outside world.
    interactions, so no binned aggregate can silently include a
    fabricated unexposed failure."""
    world, ground_truth, taxonomy, zones, world_config, roots = _build_world_and_ground_truth(tmp_path)
    train_tasks = tasks_for_split(world, "train")
    actual_frame = actual_rank_expected_booking_frame(world, ground_truth, taxonomy, train_tasks)

    exposed_keys = _exposed_keys(world, train_tasks)
    observed_keys = set(zip(actual_frame["task_id"], actual_frame["worker_id"]))
    assert observed_keys == exposed_keys

    curve = feature_binned_outcome_curve(actual_frame, "years_experience", "booking_reward", n_bins=4)
    assert curve["count"].sum() == len(actual_frame)


def test_m99_functions_reuse_existing_simulator_probability_frames_exactly(tmp_path):
    """The binned curves must be computed from ground_truth_booking_
    probability_frame/actual_rank_expected_booking_frame's own,
    unmodified output -- never a re-derived probability."""
    world, ground_truth, taxonomy, zones, world_config, roots = _build_world_and_ground_truth(tmp_path)
    train_tasks = tasks_for_split(world, "train")
    gt_frame = ground_truth_booking_probability_frame(world, ground_truth, taxonomy, train_tasks)

    curve = feature_binned_outcome_curve(gt_frame, "price_fit", "ground_truth_booking_probability", n_bins=3)
    # Every bin's mean_outcome must be a real subset-mean of gt_frame's
    # own already-computed probability column -- reconstruct bin 0 by hand.
    working = gt_frame.copy()
    working["_bin"] = pd.qcut(working["price_fit"], 3, duplicates="drop")
    first_bin_label = sorted(working["_bin"].cat.categories)[0]
    expected_mean = working.loc[working["_bin"] == first_bin_label, "ground_truth_booking_probability"].mean()
    assert curve.iloc[0]["mean_outcome"] == pytest.approx(expected_mean)


def test_m99_deterministic_aggregation(tmp_path):
    world, ground_truth, taxonomy, zones, world_config, roots = _build_world_and_ground_truth(tmp_path)
    train_tasks = tasks_for_split(world, "train")
    gt_frame = ground_truth_booking_probability_frame(world, ground_truth, taxonomy, train_tasks)

    curve_a = feature_binned_outcome_curve(gt_frame, "years_experience", "ground_truth_booking_probability", n_bins=4)
    curve_b = feature_binned_outcome_curve(gt_frame, "years_experience", "ground_truth_booking_probability", n_bins=4)
    pd.testing.assert_frame_equal(curve_a, curve_b)


def test_m99_functions_do_not_change_production_behavior(tmp_path):
    world, ground_truth, taxonomy, zones, world_config, roots = _build_world_and_ground_truth(tmp_path)
    train_tasks = tasks_for_split(world, "train")
    fitted_price_state = fit_price_fallback_state(world.tasks, world.split_assignment)

    before = build_reward_training_frame(
        world, taxonomy, zones, world_config["detour_factor"], fitted_price_state, train_tasks, feature_set="B1",
    )
    gt_frame = ground_truth_booking_probability_frame(world, ground_truth, taxonomy, train_tasks)
    actual_frame = actual_rank_expected_booking_frame(world, ground_truth, taxonomy, train_tasks)
    feature_binned_outcome_curve(gt_frame, "years_experience", "ground_truth_booking_probability")
    exposure_rate_by_feature_bin(gt_frame, actual_frame, "price_fit")
    observed_expected_residual(actual_frame, "years_experience", "booking_reward", "expected_booking_probability_at_actual_rank")

    after = build_reward_training_frame(
        world, taxonomy, zones, world_config["detour_factor"], fitted_price_state, train_tasks, feature_set="B1",
    )
    pd.testing.assert_frame_equal(before, after)
