"""
Tests for simulator/behavior_model.py: the stochastic customer behavior
cascade (canonical-architecture.md Section 13) and its generation-side
orchestration into the canonical interactions/behavior_draws tables.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulator.behavior_model import (
    BEHAVIOR_DRAW_COLUMNS,
    BEHAVIOR_DRAW_STAGES,
    BEHAVIOR_SPAWN_KEY,
    INTERACTION_COLUMNS,
    PROB_CEIL,
    PROB_FLOOR,
    booking_probability,
    completion_probability,
    contact_probability,
    effective_comparison_budget,
    examination_probability,
    generate_behavior,
    generate_rating,
    run_cascade,
    urgency_scaling,
    view_probability,
)
from simulator.hidden_state import generate_hidden_tasks, generate_hidden_workers
from simulator.persistence import (
    behavior_draws_path,
    dataframes_logically_equal,
    interactions_path,
    read_behavior_draws,
    read_interactions,
    write_behavior_draws,
    write_interactions,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BEHAVIOR_MODEL_SOURCE = REPO_ROOT / "simulator" / "behavior_model.py"


# ---------------------------------------------------------------------------
# Scripted RNG -- forces each stage's Bernoulli outcome exactly, independent
# of the calibration formula: 0.0 forces success (0.0 < any positive p),
# 1.0 forces failure (draw < p is false for any p <= 1.0). Lets these tests
# assert on cascade STRUCTURE, not on the provisional numeric constants.
# ---------------------------------------------------------------------------

class _ScriptedRNG:
    def __init__(self, draws, rating=3):
        self._draws = list(draws)
        self._i = 0
        self._rating_value = rating

    def random(self):
        v = self._draws[self._i]
        self._i += 1
        return v

    def normal(self, mean, std):
        return self._rating_value


SUCCEED = 0.0
FAIL = 1.0


def make_worker_bundle(**overrides) -> dict:
    base = dict(
        S=0.5, true_reliability=0.5, true_competence=0.5,
        category_match_score=1.0, price_fit=1.0, verification_flag=True,
    )
    base.update(overrides)
    return base


def make_bundle(workers: dict, **overrides) -> dict:
    customer = dict(
        customer_type="satisficer", price_sensitivity=0.5,
        trust_sensitivity=0.5, comparison_thoroughness=0.5,
    )
    customer.update({k: overrides.pop(k) for k in list(overrides) if k in customer})
    base = dict(customer=customer, urgency=1, posted_at=pd.Timestamp("2024-01-10"))
    base.update(overrides)
    base["workers"] = workers
    return base


def make_shown(*rows) -> pd.DataFrame:
    """rows: (worker_id, rank_position) tuples."""
    return pd.DataFrame(list(rows), columns=["worker_id", "rank_position"])


def draws_by_stage(draws: list) -> dict:
    return {d["stage"]: d for d in draws}


# ---------------------------------------------------------------------------
# A. Cascade ordering
# ---------------------------------------------------------------------------

def test_examination_failure_stops_progression():
    shown = make_shown(("w1", 1))
    bundle = make_bundle({"w1": make_worker_bundle()})
    rng = _ScriptedRNG([FAIL])
    outcome = run_cascade(shown, bundle, rng)

    row = outcome["interactions"][0]
    assert row["funnel_depth"] == 0
    assert pd.isna(row["viewed_at"])
    assert [d["stage"] for d in outcome["behavior_draws"]] == ["examination"]


def test_view_failure_stops_progression():
    shown = make_shown(("w1", 1))
    bundle = make_bundle({"w1": make_worker_bundle()})
    rng = _ScriptedRNG([SUCCEED, FAIL])
    outcome = run_cascade(shown, bundle, rng)

    row = outcome["interactions"][0]
    assert row["funnel_depth"] == 0
    assert pd.isna(row["viewed_at"])
    assert [d["stage"] for d in outcome["behavior_draws"]] == ["examination", "view"]


def test_contact_failure_stops_progression():
    shown = make_shown(("w1", 1))
    bundle = make_bundle({"w1": make_worker_bundle()})
    rng = _ScriptedRNG([SUCCEED, SUCCEED, FAIL])
    outcome = run_cascade(shown, bundle, rng)

    row = outcome["interactions"][0]
    assert row["funnel_depth"] == 1
    assert not pd.isna(row["viewed_at"])
    assert pd.isna(row["contacted_at"])
    assert [d["stage"] for d in outcome["behavior_draws"]] == ["examination", "view", "contact"]


def test_booking_failure_allows_later_candidates_to_be_considered():
    shown = make_shown(("w1", 1), ("w2", 2))
    bundle = make_bundle({"w1": make_worker_bundle(), "w2": make_worker_bundle()})
    # w1: exam,view,contact succeed. w2: exam,view,contact succeed.
    # booking pass: w1 fails, w2 succeeds. w2 completion succeeds.
    rng = _ScriptedRNG([
        SUCCEED, SUCCEED, SUCCEED,   # w1 exam/view/contact
        SUCCEED, SUCCEED, SUCCEED,   # w2 exam/view/contact
        FAIL,                        # w1 booking_decision -> fails
        SUCCEED,                     # w2 booking_decision -> succeeds
        SUCCEED,                     # w2 completion -> succeeds
    ])
    outcome = run_cascade(shown, bundle, rng)
    by_id = {r["worker_id"]: r for r in outcome["interactions"]}

    assert by_id["w1"]["funnel_depth"] == 2
    assert by_id["w1"]["booking_outcome"] is None
    assert by_id["w2"]["funnel_depth"] == 4
    assert by_id["w2"]["booking_outcome"] == "completed"


def test_successful_booking_stops_further_booking_attempts_only_one_booking_per_task():
    shown = make_shown(("w1", 1), ("w2", 2), ("w3", 3))
    workers = {w: make_worker_bundle() for w in ("w1", "w2", "w3")}
    bundle = make_bundle(workers)
    rng = _ScriptedRNG([
        SUCCEED, SUCCEED, SUCCEED,  # w1 exam/view/contact
        SUCCEED, SUCCEED, SUCCEED,  # w2 exam/view/contact
        SUCCEED, SUCCEED, SUCCEED,  # w3 exam/view/contact
        SUCCEED,                    # w1 booking_decision -> succeeds, stop
        FAIL,                       # w1 completion -> fails (irrelevant to this test)
    ])
    outcome = run_cascade(shown, bundle, rng)
    by_id = {r["worker_id"]: r for r in outcome["interactions"]}
    booking_draws = [d for d in outcome["behavior_draws"] if d["stage"] == "booking_decision"]

    assert len(booking_draws) == 1  # w2/w3 never got a booking_decision draw
    assert by_id["w1"]["funnel_depth"] >= 3
    assert by_id["w2"]["funnel_depth"] == 2
    assert by_id["w3"]["funnel_depth"] == 2
    booked_count = sum(1 for r in outcome["interactions"] if r["funnel_depth"] >= 3)
    assert booked_count == 1


# ---------------------------------------------------------------------------
# B. Funnel depth
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("draws,expected_depth", [
    ([FAIL], 0),
    ([SUCCEED, FAIL], 0),
    ([SUCCEED, SUCCEED, FAIL], 1),
    ([SUCCEED, SUCCEED, SUCCEED, FAIL], 2),
    ([SUCCEED, SUCCEED, SUCCEED, SUCCEED, FAIL], 3),
    ([SUCCEED, SUCCEED, SUCCEED, SUCCEED, SUCCEED], 4),
])
def test_funnel_depth_values(draws, expected_depth):
    shown = make_shown(("w1", 1))
    bundle = make_bundle({"w1": make_worker_bundle()})
    rng = _ScriptedRNG(draws)
    outcome = run_cascade(shown, bundle, rng)
    assert outcome["interactions"][0]["funnel_depth"] == expected_depth


# ---------------------------------------------------------------------------
# C. Booking outcome
# ---------------------------------------------------------------------------

def test_never_booked_gives_null_booking_outcome():
    shown = make_shown(("w1", 1))
    bundle = make_bundle({"w1": make_worker_bundle()})
    rng = _ScriptedRNG([SUCCEED, SUCCEED, SUCCEED, FAIL])  # reaches contact, booking fails
    outcome = run_cascade(shown, bundle, rng)
    assert outcome["interactions"][0]["booking_outcome"] is None


def test_booked_and_completed_gives_completed_outcome():
    shown = make_shown(("w1", 1))
    bundle = make_bundle({"w1": make_worker_bundle()})
    rng = _ScriptedRNG([SUCCEED, SUCCEED, SUCCEED, SUCCEED, SUCCEED])
    outcome = run_cascade(shown, bundle, rng)
    assert outcome["interactions"][0]["booking_outcome"] == "completed"


def test_booked_and_completion_failure_gives_not_completed_outcome():
    shown = make_shown(("w1", 1))
    bundle = make_bundle({"w1": make_worker_bundle()})
    rng = _ScriptedRNG([SUCCEED, SUCCEED, SUCCEED, SUCCEED, FAIL])
    outcome = run_cascade(shown, bundle, rng)
    assert outcome["interactions"][0]["booking_outcome"] == "not_completed"


# ---------------------------------------------------------------------------
# D. Ratings
# ---------------------------------------------------------------------------

def test_only_completed_interactions_receive_ratings():
    shown = make_shown(("w1", 1))
    bundle = make_bundle({"w1": make_worker_bundle()})

    completed = run_cascade(shown, bundle, _ScriptedRNG([SUCCEED, SUCCEED, SUCCEED, SUCCEED, SUCCEED], rating=4))
    assert completed["interactions"][0]["rating"] == 4

    not_completed = run_cascade(shown, bundle, _ScriptedRNG([SUCCEED, SUCCEED, SUCCEED, SUCCEED, FAIL]))
    assert np.isnan(not_completed["interactions"][0]["rating"])

    never_booked = run_cascade(shown, bundle, _ScriptedRNG([SUCCEED, SUCCEED, SUCCEED, FAIL]))
    assert np.isnan(never_booked["interactions"][0]["rating"])

    never_viewed = run_cascade(shown, bundle, _ScriptedRNG([FAIL]))
    assert np.isnan(never_viewed["interactions"][0]["rating"])


@pytest.mark.parametrize("true_competence", [0.0, 0.1, 0.5, 0.9, 1.0])
def test_generated_ratings_lie_in_one_to_five(true_competence):
    rng = np.random.default_rng(123)
    for _ in range(200):
        rating = generate_rating(true_competence, rng)
        assert 1 <= rating <= 5
        assert isinstance(rating, int)


def test_rating_distribution_is_not_perfectly_uniform_and_shows_a_positive_skew():
    rng = np.random.default_rng(7)
    ratings = [generate_rating(0.5, rng) for _ in range(2000)]
    counts = pd.Series(ratings).value_counts(normalize=True)
    # Modest positive skew (Section 11): high ratings (4-5) should be
    # noticeably more common than the bottom of the scale (1), not a flat
    # 1/5 each -- and not every value need even appear at rate 1/5.
    assert counts.get(5, 0) + counts.get(4, 0) > counts.get(1, 0) + counts.get(2, 0)
    assert not all(abs(counts.get(v, 0) - 0.2) < 0.01 for v in range(1, 6))


# ---------------------------------------------------------------------------
# E. Timestamps
# ---------------------------------------------------------------------------

def test_timestamps_are_chronologically_ordered_for_a_full_completion():
    posted_at = pd.Timestamp("2024-01-10")
    shown = make_shown(("w1", 1))
    bundle = make_bundle({"w1": make_worker_bundle()}, posted_at=posted_at)
    rng = _ScriptedRNG([SUCCEED, SUCCEED, SUCCEED, SUCCEED, SUCCEED])
    row = run_cascade(shown, bundle, rng)["interactions"][0]

    assert posted_at < row["viewed_at"] < row["contacted_at"] < row["booked_at"] < row["completed_at"]


def test_only_reached_stages_receive_timestamps():
    shown = make_shown(("w1", 1))
    bundle = make_bundle({"w1": make_worker_bundle()})

    row = run_cascade(shown, bundle, _ScriptedRNG([SUCCEED, SUCCEED, FAIL]))["interactions"][0]
    assert not pd.isna(row["viewed_at"])
    assert pd.isna(row["contacted_at"])
    assert pd.isna(row["booked_at"])
    assert pd.isna(row["completed_at"])

    row = run_cascade(shown, bundle, _ScriptedRNG([FAIL]))["interactions"][0]
    assert pd.isna(row["viewed_at"])
    assert pd.isna(row["contacted_at"])
    assert pd.isna(row["booked_at"])
    assert pd.isna(row["completed_at"])


# ---------------------------------------------------------------------------
# F. Hidden draws
# ---------------------------------------------------------------------------

def test_draw_rows_exist_only_for_reached_stages():
    shown = make_shown(("w1", 1))
    bundle = make_bundle({"w1": make_worker_bundle()})

    stages = [d["stage"] for d in run_cascade(shown, bundle, _ScriptedRNG([FAIL]))["behavior_draws"]]
    assert stages == ["examination"]

    stages = [d["stage"] for d in run_cascade(shown, bundle, _ScriptedRNG([SUCCEED, SUCCEED, FAIL]))["behavior_draws"]]
    assert stages == ["examination", "view", "contact"]

    stages = [d["stage"] for d in run_cascade(
        shown, bundle, _ScriptedRNG([SUCCEED, SUCCEED, SUCCEED, SUCCEED, SUCCEED])
    )["behavior_draws"]]
    assert stages == ["examination", "view", "contact", "booking_decision"]  # completion is NOT a draw stage


def test_draw_stage_names_match_the_canonical_vocabulary():
    shown = make_shown(("w1", 1))
    bundle = make_bundle({"w1": make_worker_bundle()})
    outcome = run_cascade(shown, bundle, _ScriptedRNG([SUCCEED, SUCCEED, SUCCEED, SUCCEED, SUCCEED]))
    for d in outcome["behavior_draws"]:
        assert d["stage"] in BEHAVIOR_DRAW_STAGES
    assert set(BEHAVIOR_DRAW_STAGES) == {"examination", "view", "contact", "booking_decision"}


def test_draw_probabilities_in_bounds_and_outcomes_valid_over_a_real_stochastic_run():
    workers = {f"w{i}": make_worker_bundle(S=np.random.default_rng(i).random()) for i in range(20)}
    shown = make_shown(*[(f"w{i}", i + 1) for i in range(20)])
    bundle = make_bundle(workers, comparison_thoroughness=0.6, urgency=2)
    rng = np.random.default_rng(99)
    outcome = run_cascade(shown, bundle, rng)

    assert len(outcome["behavior_draws"]) > 0
    for d in outcome["behavior_draws"]:
        assert 0.0 <= d["draw_probability"] <= 1.0
        assert isinstance(d["outcome"], bool)
        assert d["customer_rule_fired"] in {"comparison_budget", "observable_preference", "suitability_preference", "booking_threshold"}


def test_no_observable_leakage_into_draw_or_interaction_rows():
    shown = make_shown(("w1", 1))
    bundle = make_bundle({"w1": make_worker_bundle()})
    outcome = run_cascade(shown, bundle, _ScriptedRNG([SUCCEED, SUCCEED, SUCCEED, SUCCEED, SUCCEED]))

    forbidden = {"S", "true_reliability", "true_competence", "true_specialization_vector", "suitability", "customer_type", "price_sensitivity", "trust_sensitivity", "comparison_thoroughness"}
    for row in outcome["interactions"]:
        assert not (set(row.keys()) & forbidden)
    for d in outcome["behavior_draws"]:
        assert not (set(d.keys()) & forbidden)


# ---------------------------------------------------------------------------
# G. Customer behavior
# ---------------------------------------------------------------------------

def test_comparison_thoroughness_increases_examination_probability_at_distant_ranks():
    thorough = examination_probability(rank_position=6, comparison_thoroughness=0.9, urgency=1)
    quick = examination_probability(rank_position=6, comparison_thoroughness=0.1, urgency=1)
    assert thorough > quick


def test_urgency_reduces_effective_comparison_budget():
    low_urgency_budget = effective_comparison_budget(0.5, urgency=1)
    high_urgency_budget = effective_comparison_budget(0.5, urgency=3)
    assert high_urgency_budget < low_urgency_budget


def test_urgency_scaling_is_zero_at_minimum_urgency_and_grows_with_urgency():
    assert urgency_scaling(1) == pytest.approx(0.0)
    assert urgency_scaling(2) > urgency_scaling(1)
    assert urgency_scaling(3) > urgency_scaling(2)


def test_examination_probability_is_always_high_at_rank_one_regardless_of_type():
    for thoroughness in (0.1, 0.5, 0.9):
        assert examination_probability(1, thoroughness, urgency=1) == pytest.approx(1.0)


def test_customer_type_creates_sensible_booking_differences():
    kwargs = dict(S=0.5, price_sensitivity=0.5, trust_sensitivity=0.5, price_fit=0.5, verification_flag=True)
    comparer_p = booking_probability(customer_type="comparer", **kwargs)
    satisficer_p = booking_probability(customer_type="satisficer", **kwargs)
    urgency_driven_p = booking_probability(customer_type="urgency_driven", **kwargs)
    assert comparer_p < satisficer_p < urgency_driven_p


def test_no_customer_hidden_trait_appears_in_interaction_or_draw_columns():
    forbidden = {"customer_type", "price_sensitivity", "trust_sensitivity", "comparison_thoroughness"}
    assert not (set(INTERACTION_COLUMNS) & forbidden)
    assert not (set(BEHAVIOR_DRAW_COLUMNS) & forbidden)


def test_examination_probability_does_not_take_suitability_or_true_traits():
    import inspect
    params = set(inspect.signature(examination_probability).parameters)
    for forbidden in ("s", "true_competence", "true_reliability", "true_specialization"):
        assert forbidden not in {p.lower() for p in params}


# ---------------------------------------------------------------------------
# H. Suitability influence
# ---------------------------------------------------------------------------

def test_contact_probability_depends_on_suitability():
    kwargs = dict(price_sensitivity=0.5, trust_sensitivity=0.5, price_fit=0.5, category_match_score=1.0, verification_flag=True)
    assert contact_probability(S=0.9, **kwargs) != contact_probability(S=0.1, **kwargs)


def test_booking_probability_depends_on_suitability():
    kwargs = dict(price_sensitivity=0.5, trust_sensitivity=0.5, price_fit=0.5, verification_flag=True, customer_type="satisficer")
    assert booking_probability(S=0.9, **kwargs) != booking_probability(S=0.1, **kwargs)


def test_completion_probability_depends_on_suitability_and_reliability():
    assert completion_probability(true_reliability=0.5, S=0.9) != completion_probability(true_reliability=0.5, S=0.1)
    assert completion_probability(true_reliability=0.9, S=0.5) != completion_probability(true_reliability=0.1, S=0.5)


def test_behavior_remains_stochastic_never_a_hard_s_threshold():
    """Section 26: never `contact/booking/completion = S > threshold`.
    Even S at the extremes must stay strictly inside (0, 1) -- both a
    highly suitable and a barely suitable worker retain a real chance of
    either outcome."""
    kwargs = dict(price_sensitivity=0.5, trust_sensitivity=0.5, price_fit=0.5, category_match_score=1.0, verification_flag=True)
    for S in (0.0, 1.0):
        p = contact_probability(S=S, **kwargs)
        assert PROB_FLOOR <= p <= PROB_CEIL
        assert 0.0 < p < 1.0

    booking_kwargs = dict(price_sensitivity=0.5, trust_sensitivity=0.5, price_fit=0.5, verification_flag=True, customer_type="satisficer")
    for S in (0.0, 1.0):
        p = booking_probability(S=S, **booking_kwargs)
        assert PROB_FLOOR <= p <= PROB_CEIL

    for S in (0.0, 1.0):
        p = completion_probability(true_reliability=0.5, S=S)
        assert PROB_FLOOR <= p <= PROB_CEIL


def test_highly_suitable_worker_can_fail_and_moderately_suitable_worker_can_succeed():
    """Direct demonstration of meaningful stochastic overlap: over many
    trials, a high-S worker sometimes fails contact and a mid-S worker
    sometimes succeeds."""
    kwargs = dict(price_sensitivity=0.5, trust_sensitivity=0.5, price_fit=0.5, category_match_score=1.0, verification_flag=True)
    high_p = contact_probability(S=0.95, **kwargs)
    mid_p = contact_probability(S=0.55, **kwargs)

    rng = np.random.default_rng(2024)
    high_failures = sum(1 for _ in range(500) if rng.random() >= high_p)
    mid_successes = sum(1 for _ in range(500) if rng.random() < mid_p)
    assert high_failures > 0
    assert mid_successes > 0


# ---------------------------------------------------------------------------
# I / J. Reproducibility and RNG independence
# ---------------------------------------------------------------------------

def _make_small_world_frames(world_seed=555, n_workers=8, n_tasks=6):
    from simulator.customer_gen import generate_observable_customers
    from simulator.hidden_state import generate_hidden_customers
    from simulator.task_gen import generate_observable_tasks
    from simulator.worker_gen import generate_observable_workers
    from simulator.suitability import compute_suitability
    from simulator.exposure_policy import generate_exposure

    taxonomy = {
        "categories": [{"category_id": "plumbing"}, {"category_id": "electrical"}],
        "sub_skills": [
            {"skill_id": "plumbing_a", "category_id": "plumbing"},
            {"skill_id": "electrical_a", "category_id": "electrical"},
        ],
        "crosscutting_skills": [],
        "bridge_skills": [{"skill_id": "bridge_x", "grants_categories": ["plumbing", "electrical"]}],
        "task_types": [
            {"task_type_id": "leaking_pipe", "category_weights": {"plumbing": 1.0}, "difficulty_tag": "medium"},
        ],
    }
    zones = {"zones": [
        {"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"},
        {"zone_id": "z2", "name": "Z2", "lat": 13.0, "long": 77.5, "density_tier": "medium"},
    ]}
    world_config = {"n_workers": n_workers, "n_customers": 5, "n_tasks": n_tasks, "window_days": 60}

    hidden_workers = generate_hidden_workers(world_seed, n_workers, taxonomy)
    observable_workers = generate_observable_workers(hidden_workers, world_seed, taxonomy, zones, world_config)
    hidden_customers = generate_hidden_customers(world_seed, world_config["n_customers"])
    observable_customers = generate_observable_customers(hidden_customers, world_seed, zones, world_config)
    hidden_tasks = generate_hidden_tasks(world_seed, n_tasks, taxonomy)
    observable_tasks = generate_observable_tasks(hidden_tasks, world_seed, taxonomy, observable_customers, world_config)
    suitability = compute_suitability(
        world_seed, "test_world", hidden_workers, observable_workers, hidden_tasks, observable_tasks,
        taxonomy, zones, detour_factor=1.3,
    )
    exposure = generate_exposure(
        world_seed, observable_tasks, observable_workers, taxonomy, zones,
        detour_factor=1.3, epsilon=0.2, top_n=3,
    )
    return dict(
        world_seed=world_seed, observable_tasks=observable_tasks, observable_workers=observable_workers,
        hidden_workers=hidden_workers, hidden_customers=hidden_customers, suitability=suitability,
        exposure=exposure, taxonomy=taxonomy,
    )


def test_generate_behavior_reproducible_for_same_seed_and_inputs():
    frames = _make_small_world_frames()
    interactions_a, draws_a = generate_behavior(
        frames["world_seed"], frames["observable_tasks"], frames["observable_workers"],
        frames["hidden_workers"], frames["hidden_customers"], frames["suitability"],
        frames["exposure"], frames["taxonomy"],
    )
    interactions_b, draws_b = generate_behavior(
        frames["world_seed"], frames["observable_tasks"], frames["observable_workers"],
        frames["hidden_workers"], frames["hidden_customers"], frames["suitability"],
        frames["exposure"], frames["taxonomy"],
    )
    assert dataframes_logically_equal(interactions_a, interactions_b, primary_key=["task_id", "worker_id"])
    assert dataframes_logically_equal(draws_a, draws_b, primary_key=["task_id", "worker_id", "stage"])


def test_behavior_spawn_key_is_the_canonical_namespace_8():
    assert BEHAVIOR_SPAWN_KEY == (8,)


def test_behavior_is_independent_of_heavy_upstream_namespace_consumption():
    """Mirrors test_suitability.py / test_exposure_policy.py's analogous
    check: heavily perturbing namespaces (1) and (5) elsewhere in the same
    process must not change a single behavior-generation outcome."""
    frames = _make_small_world_frames()

    _ = generate_hidden_workers(frames["world_seed"], 3, frames["taxonomy"])
    _ = generate_hidden_tasks(frames["world_seed"], 3, frames["taxonomy"])
    interactions_a, draws_a = generate_behavior(
        frames["world_seed"], frames["observable_tasks"], frames["observable_workers"],
        frames["hidden_workers"], frames["hidden_customers"], frames["suitability"],
        frames["exposure"], frames["taxonomy"],
    )

    _ = generate_hidden_workers(frames["world_seed"], 400, frames["taxonomy"])
    _ = generate_hidden_tasks(frames["world_seed"], 400, frames["taxonomy"])
    interactions_b, draws_b = generate_behavior(
        frames["world_seed"], frames["observable_tasks"], frames["observable_workers"],
        frames["hidden_workers"], frames["hidden_customers"], frames["suitability"],
        frames["exposure"], frames["taxonomy"],
    )

    assert dataframes_logically_equal(interactions_a, interactions_b, primary_key=["task_id", "worker_id"])
    assert dataframes_logically_equal(draws_a, draws_b, primary_key=["task_id", "worker_id", "stage"])


# ---------------------------------------------------------------------------
# K. Observable boundary
# ---------------------------------------------------------------------------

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


def test_behavior_model_does_not_import_features_models_evaluation():
    source = BEHAVIOR_MODEL_SOURCE.read_text()
    for prefix in ("features", "models", "evaluation", "demo"):
        assert f"import {prefix}" not in source and f"from {prefix}" not in source


def test_behavior_model_is_covered_by_the_existing_leakage_test():
    text = (REPO_ROOT / "tests" / "test_no_leakage_imports.py").read_text()
    assert '"simulator.behavior_model"' in text


def test_behavior_model_never_references_ground_truth_path_outside_prose():
    source = BEHAVIOR_MODEL_SOURCE.read_text()
    tree = ast.parse(source)
    module_docstring = ast.get_docstring(tree, clean=False)
    if module_docstring:
        source = source.replace(module_docstring, "", 1)
    assert "ground_truth" not in source


def test_interaction_columns_carry_no_hidden_or_suitability_fields():
    forbidden_substrings = ("hidden", "true_", "suitability", "propensity")
    for col in INTERACTION_COLUMNS:
        for forbidden in forbidden_substrings:
            assert forbidden not in col.lower(), col


def test_interaction_schema_matches_canonical_columns_exactly():
    assert set(INTERACTION_COLUMNS) == {
        "interaction_id", "task_id", "worker_id", "rank_position", "funnel_depth",
        "booking_outcome", "rating", "viewed_at", "contacted_at", "booked_at",
        "completed_at", "policy_id",
    }


def test_behavior_draw_schema_matches_canonical_columns_exactly():
    assert set(BEHAVIOR_DRAW_COLUMNS) == {
        "task_id", "worker_id", "stage", "draw_probability", "outcome", "customer_rule_fired",
    }


# ---------------------------------------------------------------------------
# L. Exposure integration
# ---------------------------------------------------------------------------

def test_only_shown_workers_get_interaction_rows():
    frames = _make_small_world_frames()
    interactions, _ = generate_behavior(
        frames["world_seed"], frames["observable_tasks"], frames["observable_workers"],
        frames["hidden_workers"], frames["hidden_customers"], frames["suitability"],
        frames["exposure"], frames["taxonomy"],
    )
    exposed_pairs = set(zip(frames["exposure"]["task_id"], frames["exposure"]["worker_id"]))
    interaction_pairs = set(zip(interactions["task_id"], interactions["worker_id"]))
    assert interaction_pairs == exposed_pairs
    assert len(interactions) == len(frames["exposure"])


def test_rank_position_matches_exposure_rank():
    frames = _make_small_world_frames()
    interactions, _ = generate_behavior(
        frames["world_seed"], frames["observable_tasks"], frames["observable_workers"],
        frames["hidden_workers"], frames["hidden_customers"], frames["suitability"],
        frames["exposure"], frames["taxonomy"],
    )
    merged = interactions.merge(
        frames["exposure"], on=["task_id", "worker_id"], suffixes=("_interaction", "_exposure")
    )
    assert (merged["rank_position_interaction"] == merged["rank_position_exposure"]).all()


def test_policy_id_matches_exposure_policy():
    frames = _make_small_world_frames()
    interactions, _ = generate_behavior(
        frames["world_seed"], frames["observable_tasks"], frames["observable_workers"],
        frames["hidden_workers"], frames["hidden_customers"], frames["suitability"],
        frames["exposure"], frames["taxonomy"],
    )
    merged = interactions.merge(
        frames["exposure"], on=["task_id", "worker_id"], suffixes=("_interaction", "_exposure")
    )
    assert (merged["policy_id_interaction"] == merged["policy_id_exposure"]).all()


def test_exposure_propensity_is_not_present_in_interaction_columns():
    assert "propensity" not in INTERACTION_COLUMNS


def test_generate_behavior_does_not_recompute_exposure():
    """Section 17: behavior_model.py must not import exposure_policy or
    candidate_filter -- it only consumes the already-generated exposure
    DataFrame handed to it."""
    imported = _imported_modules(BEHAVIOR_MODEL_SOURCE)
    assert "simulator.exposure_policy" not in imported
    assert "simulator.candidate_filter" not in imported


# ---------------------------------------------------------------------------
# Persistence round trip
# ---------------------------------------------------------------------------

def test_interactions_and_behavior_draws_persistence_round_trip(tmp_path):
    frames = _make_small_world_frames()
    interactions, draws = generate_behavior(
        frames["world_seed"], frames["observable_tasks"], frames["observable_workers"],
        frames["hidden_workers"], frames["hidden_customers"], frames["suitability"],
        frames["exposure"], frames["taxonomy"],
    )
    assert len(interactions) > 0
    assert len(draws) > 0

    world_id = "test_world"
    observable_root = tmp_path / "observable"
    ground_truth_root = tmp_path / "ground_truth"

    interactions_written_path = write_interactions(interactions, world_id, observable_root=observable_root)
    draws_written_path = write_behavior_draws(draws, world_id, ground_truth_root=ground_truth_root)

    assert interactions_written_path == interactions_path(world_id, observable_root)
    assert draws_written_path == behavior_draws_path(world_id, ground_truth_root)

    round_tripped_interactions = read_interactions(world_id, observable_root=observable_root)
    round_tripped_draws = read_behavior_draws(world_id, ground_truth_root=ground_truth_root)

    assert dataframes_logically_equal(interactions, round_tripped_interactions, primary_key=["task_id", "worker_id"])
    assert dataframes_logically_equal(draws, round_tripped_draws, primary_key=["task_id", "worker_id", "stage"])


# ---------------------------------------------------------------------------
# Empty-input edge case
# ---------------------------------------------------------------------------

def test_generate_behavior_handles_empty_exposure():
    frames = _make_small_world_frames()
    empty_exposure = frames["exposure"].iloc[0:0]
    interactions, draws = generate_behavior(
        frames["world_seed"], frames["observable_tasks"], frames["observable_workers"],
        frames["hidden_workers"], frames["hidden_customers"], frames["suitability"],
        empty_exposure, frames["taxonomy"],
    )
    assert len(interactions) == 0
    assert len(draws) == 0
    assert list(interactions.columns) == list(INTERACTION_COLUMNS)
    assert list(draws.columns) == list(BEHAVIOR_DRAW_COLUMNS)
