"""
Tests for simulator/behavior_model.py: the stochastic customer behavior
cascade (canonical-architecture.md Section 13) and its generation-side
orchestration into the canonical interactions/behavior_draws tables.
"""

import ast
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulator.behavior_model import (
    BEHAVIOR_DRAW_COLUMNS,
    BEHAVIOR_DRAW_STAGES,
    BEHAVIOR_SPAWN_KEY,
    INTERACTION_COLUMNS,
    KeyedGenerationDrawSource,
    KeyedReplayDrawSource,
    PROB_CEIL,
    PROB_FLOOR,
    STAGE_SEED_INDEX,
    SequentialDrawSource,
    _extract_id_int,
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
    canonicalize_dataframe,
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

    def for_stage(self, worker_id, stage):
        """RNG plumbing (approved design): run_cascade now calls
        rng.for_stage(worker_id, stage) before every draw. _ScriptedRNG
        models the SequentialDrawSource contract -- ignore worker_id/stage
        and hand back the same scripted stream -- so every existing
        structural test above keeps its exact scripted draw order/meaning."""
        return self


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
    # RNG plumbing (approved design): run_cascade's `rng` argument is now the
    # for_stage-exposing draw-source abstraction, not a raw Generator --
    # SequentialDrawSource is the behavior-preserving adapter for exactly
    # this kind of direct real-Generator usage.
    rng = SequentialDrawSource(np.random.default_rng(99))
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


# ---------------------------------------------------------------------------
# M. RNG plumbing -- _extract_id_int (RNG Plumbing Design Review, approved)
# ---------------------------------------------------------------------------

def test_extract_id_int_worker_and_task_examples():
    assert _extract_id_int("worker_000001") == 1
    assert _extract_id_int("task_000042") == 42
    assert _extract_id_int("worker_000123") == 123


@pytest.mark.parametrize("bad_id", [
    "worker", "worker_", "worker_abc", "worker_00x1", "", "worker-000001", 12345, None,
])
def test_extract_id_int_rejects_malformed_ids_loudly(bad_id):
    with pytest.raises(ValueError):
        _extract_id_int(bad_id)


def test_extract_id_int_is_stable_across_repeated_calls():
    assert _extract_id_int("worker_000007") == _extract_id_int("worker_000007")


def test_extract_id_int_matches_the_real_id_generators():
    """Cross-checked against the actual generators, not just hand-written
    examples -- hidden_state.generate_worker_ids/generate_task_ids."""
    from simulator.hidden_state import generate_task_ids, generate_worker_ids
    workers = generate_worker_ids(5)
    tasks = generate_task_ids(5)
    assert [_extract_id_int(w) for w in workers] == [1, 2, 3, 4, 5]
    assert [_extract_id_int(t) for t in tasks] == [1, 2, 3, 4, 5]


def _source_without_docstring(func) -> str:
    """Same technique test_behavior_model_never_references_ground_truth_path_
    outside_prose (above) uses for the module docstring, applied to a single
    function: strip its own docstring before a substring search, so prose
    that legitimately MENTIONS a forbidden term (e.g. explaining why
    hash() is not used) doesn't trip a check meant to catch actual usage."""
    import inspect

    source = inspect.getsource(func)
    tree = ast.parse(source)
    docstring = ast.get_docstring(tree.body[0], clean=False)
    return source.replace(docstring, "", 1) if docstring else source


def test_extract_id_int_never_uses_python_hash():
    assert "hash(" not in _source_without_docstring(_extract_id_int)


# ---------------------------------------------------------------------------
# N. RNG plumbing -- STAGE_SEED_INDEX
# ---------------------------------------------------------------------------

def test_stage_seed_index_covers_exactly_the_six_stochastic_stages():
    assert set(STAGE_SEED_INDEX.keys()) == {
        "examination", "view", "contact", "booking_decision", "completion", "rating",
    }


def test_stage_seed_index_values_are_unique_named_ints():
    values = list(STAGE_SEED_INDEX.values())
    assert len(values) == len(set(values))
    assert all(isinstance(v, int) and not isinstance(v, bool) for v in values)


def test_stage_seed_index_is_a_superset_of_the_persisted_draw_stages():
    """The 4 BEHAVIOR_DRAW_STAGES that produce a persisted behavior_draws
    row must all be covered, plus completion/rating which draw randomness
    but are never logged as a draw row."""
    assert set(BEHAVIOR_DRAW_STAGES) <= set(STAGE_SEED_INDEX.keys())
    assert set(STAGE_SEED_INDEX.keys()) - set(BEHAVIOR_DRAW_STAGES) == {"completion", "rating"}


# ---------------------------------------------------------------------------
# O. RNG plumbing -- SequentialDrawSource (generation-time adapter)
# ---------------------------------------------------------------------------

def test_sequential_draw_source_always_returns_the_wrapped_generator():
    rng = np.random.default_rng(42)
    source = SequentialDrawSource(rng)
    assert source.for_stage("worker_000001", "examination") is rng
    assert source.for_stage("worker_000002", "rating") is rng
    assert source.for_stage("anyone", "any_stage") is rng


def test_sequential_draw_source_ignores_worker_stage_arguments_entirely():
    """The core guarantee: for_stage's arguments must have zero effect on
    which draw comes next -- a pure pass-through, proving SequentialDrawSource
    cannot change generation-time draw ordering/values."""
    rng_via_source = np.random.default_rng(7)
    source = SequentialDrawSource(rng_via_source)
    draws_via_source = [
        source.for_stage("w1", "examination").random(),
        source.for_stage("w2", "view").random(),
        source.for_stage("w3", "booking_decision").random(),
        source.for_stage("w1", "completion").random(),
    ]

    rng_direct = np.random.default_rng(7)
    draws_direct = [rng_direct.random() for _ in range(4)]

    assert draws_via_source == draws_direct


# ---------------------------------------------------------------------------
# P. RNG plumbing -- KeyedReplayDrawSource (replay-time adapter)
# ---------------------------------------------------------------------------

def test_keyed_replay_draw_source_is_deterministic():
    a = KeyedReplayDrawSource(world_seed=123, task_id="task_000001")
    b = KeyedReplayDrawSource(world_seed=123, task_id="task_000001")
    assert (
        a.for_stage("worker_000001", "examination").random()
        == b.for_stage("worker_000001", "examination").random()
    )


def test_keyed_replay_draw_source_is_stable_regardless_of_call_order():
    """The central paired-randomness property: a worker's draw at a given
    stage does not depend on what other for_stage() calls happened first --
    directly refutes the sequential-consumption entanglement problem the RNG
    Plumbing Design Review identified."""
    source_first = KeyedReplayDrawSource(world_seed=555, task_id="task_000010")
    draw_called_first = source_first.for_stage("worker_000001", "contact").random()

    source_second = KeyedReplayDrawSource(world_seed=555, task_id="task_000010")
    _ = source_second.for_stage("worker_000099", "examination").random()  # unrelated call first
    _ = source_second.for_stage("worker_000002", "booking_decision").random()  # another unrelated call
    draw_called_later = source_second.for_stage("worker_000001", "contact").random()

    assert draw_called_first == draw_called_later


def test_keyed_replay_draw_source_distinguishes_stages():
    source = KeyedReplayDrawSource(world_seed=9, task_id="task_000005")
    values = {stage: source.for_stage("worker_000001", stage).random() for stage in STAGE_SEED_INDEX}
    assert len(set(values.values())) == len(values)


def test_keyed_replay_draw_source_distinguishes_workers():
    source = KeyedReplayDrawSource(world_seed=9, task_id="task_000005")
    values = {
        w: source.for_stage(w, "examination").random()
        for w in ("worker_000001", "worker_000002", "worker_000003")
    }
    assert len(set(values.values())) == 3


def test_keyed_replay_draw_source_distinguishes_tasks():
    a = KeyedReplayDrawSource(world_seed=9, task_id="task_000001")
    b = KeyedReplayDrawSource(world_seed=9, task_id="task_000002")
    assert (
        a.for_stage("worker_000001", "examination").random()
        != b.for_stage("worker_000001", "examination").random()
    )


def test_keyed_replay_draw_source_constructor_has_no_model_identity_parameter():
    """Model-independence holds BY CONSTRUCTION, not convention -- the
    constructor has no slot a model name/id/order could ever enter."""
    import inspect
    params = set(inspect.signature(KeyedReplayDrawSource.__init__).parameters)
    assert params == {"self", "world_seed", "task_id"}


def test_keyed_replay_draw_source_namespace_distinct_from_generation_namespaces_1_through_8():
    world_seed = 4242
    replay_value = (
        KeyedReplayDrawSource(world_seed, "task_000001")
        .for_stage("worker_000001", "examination")
        .random()
    )
    for spawn_key in range(1, 9):
        seed_seq = np.random.SeedSequence(entropy=world_seed, spawn_key=(spawn_key,))
        generation_value = np.random.default_rng(seed_seq).random()
        assert replay_value != generation_value


def test_keyed_replay_draw_source_never_uses_python_hash():
    import inspect
    source = inspect.getsource(KeyedReplayDrawSource)
    assert "hash(" not in source


# ---------------------------------------------------------------------------
# Q. RNG plumbing -- run_cascade integration
# ---------------------------------------------------------------------------

def test_run_cascade_never_calls_rng_directly_only_through_for_stage():
    """Regression guard for the refactor itself: run_cascade must never call
    rng.random()/rng.normal( directly -- every one of its six stochastic
    draws must be routed through rng.for_stage(worker_id, stage) first.
    Docstring prose is stripped first so its own explanatory mention of
    for_stage doesn't inflate the count of actual call sites."""
    source = _source_without_docstring(run_cascade)
    assert "rng.random()" not in source
    assert "rng.normal(" not in source
    assert source.count(".for_stage(") == 6


def test_run_cascade_works_with_a_real_keyed_replay_draw_source():
    """Sanity: run_cascade must function correctly (not just structurally,
    with the scripted fixture) against a real KeyedReplayDrawSource, not
    only SequentialDrawSource/_ScriptedRNG."""
    shown = make_shown(("worker_000001", 1), ("worker_000002", 2))
    bundle = make_bundle({
        "worker_000001": make_worker_bundle(),
        "worker_000002": make_worker_bundle(),
    })
    rng = KeyedReplayDrawSource(world_seed=100, task_id="task_000001")
    outcome = run_cascade(shown, bundle, rng)

    assert len(outcome["interactions"]) == 2
    assert len(outcome["behavior_draws"]) > 0
    for row in outcome["interactions"]:
        assert row["funnel_depth"] in (0, 1, 2, 3, 4)


# ---------------------------------------------------------------------------
# R. Golden generation compatibility
# ---------------------------------------------------------------------------
#
# M16 (Deterministic Event/RNG Semantics for Stateful Marketplace
# Simulation) INTENTIONALLY changed generate_behavior's realized numeric
# output: it now derives a FRESH KeyedGenerationDrawSource(world_seed,
# task_id) per task instead of threading one shared SequentialDrawSource
# across observable_tasks' row order (module docstring's "RNG" section) --
# a deliberate, disclosed departure from byte-for-byte pre-M16 output,
# needed so a task's draws no longer depend on which order tasks/workers
# happen to be visited in (M15's own discovered contamination, see M16's
# final report). The ORIGINAL golden hashes below (pinned at commit
# 768c356, pre-M16) are kept only as a historical record of what the
# PRE-M16 SequentialDrawSource-based implementation produced -- they are
# NOT expected to match anymore, and no test asserts they still do.
#
# _PRE_M16_GOLDEN_INTERACTIONS_HASH = "f6874e6b1bf90458760147a553e3e65acbf66298633be0e9d67ed1059dbc1f95"
# _PRE_M16_GOLDEN_DRAWS_HASH = "4d54eb73dc6ab122f75771f97f6ee93a96de11c8bb8f353e88cb584caac9a298"
#
# The hashes below are a FRESH baseline captured immediately after the M16
# refactor, using the identical fixture/methodology (_make_small_world_
# frames()'s fixed synthetic world, canonicalize_dataframe + sha256 over a
# stable to_json serialization) -- this test's job is unchanged: catch any
# FUTURE accidental change to generate_behavior's numeric output, now
# relative to the post-M16 baseline rather than the pre-M16 one.

_GOLDEN_INTERACTIONS_HASH = "d2c07e72bb47a1e0b948f07433a573b0ecd1d35b55c214b40db3db8544a654cf"
_GOLDEN_DRAWS_HASH = "fc2119761e16cf87ebb0c89fc0eb70bd48d019dd34ebb5640916e812919e61de"


def _canonical_hash(df: pd.DataFrame, primary_key) -> str:
    canonical = canonicalize_dataframe(df, primary_key)
    payload = canonical.to_json(orient="records", date_format="iso", double_precision=15)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def test_generate_behavior_output_matches_post_m16_golden_hash():
    """If this fails, generate_behavior's numeric output has changed AGAIN
    since the M16 keyed-RNG refactor -- a regression guard against a
    future accidental change, not a claim that this output matches
    anything from before M16 (see section banner above)."""
    frames = _make_small_world_frames()
    interactions, draws = generate_behavior(
        frames["world_seed"], frames["observable_tasks"], frames["observable_workers"],
        frames["hidden_workers"], frames["hidden_customers"], frames["suitability"],
        frames["exposure"], frames["taxonomy"],
    )
    assert _canonical_hash(interactions, ["task_id", "worker_id"]) == _GOLDEN_INTERACTIONS_HASH
    assert _canonical_hash(draws, ["task_id", "worker_id", "stage"]) == _GOLDEN_DRAWS_HASH


# ---------------------------------------------------------------------------
# R2. RNG plumbing -- KeyedGenerationDrawSource (M16 generation-time adapter)
# ---------------------------------------------------------------------------

def test_keyed_generation_draw_source_is_deterministic():
    a = KeyedGenerationDrawSource(world_seed=123, task_id="task_000001")
    b = KeyedGenerationDrawSource(world_seed=123, task_id="task_000001")
    assert (
        a.for_stage("worker_000001", "examination").random()
        == b.for_stage("worker_000001", "examination").random()
    )


def test_keyed_generation_draw_source_is_stable_regardless_of_call_order():
    source_first = KeyedGenerationDrawSource(world_seed=555, task_id="task_000010")
    draw_called_first = source_first.for_stage("worker_000001", "contact").random()

    source_second = KeyedGenerationDrawSource(world_seed=555, task_id="task_000010")
    _ = source_second.for_stage("worker_000099", "examination").random()
    _ = source_second.for_stage("worker_000002", "booking_decision").random()
    draw_called_later = source_second.for_stage("worker_000001", "contact").random()

    assert draw_called_first == draw_called_later


def test_keyed_generation_draw_source_distinguishes_stages():
    source = KeyedGenerationDrawSource(world_seed=9, task_id="task_000005")
    values = {stage: source.for_stage("worker_000001", stage).random() for stage in STAGE_SEED_INDEX}
    assert len(set(values.values())) == len(values)


def test_keyed_generation_draw_source_distinguishes_workers():
    source = KeyedGenerationDrawSource(world_seed=9, task_id="task_000005")
    values = {
        w: source.for_stage(w, "examination").random()
        for w in ("worker_000001", "worker_000002", "worker_000003")
    }
    assert len(set(values.values())) == 3


def test_keyed_generation_draw_source_distinguishes_tasks():
    a = KeyedGenerationDrawSource(world_seed=9, task_id="task_000001")
    b = KeyedGenerationDrawSource(world_seed=9, task_id="task_000002")
    assert (
        a.for_stage("worker_000001", "examination").random()
        != b.for_stage("worker_000001", "examination").random()
    )


def test_keyed_generation_draw_source_never_uses_python_hash():
    import inspect
    source = inspect.getsource(KeyedGenerationDrawSource)
    assert "hash(" not in source


def test_keyed_generation_draw_source_differs_from_keyed_replay_draw_source():
    """The namespace-independence guarantee both docstrings claim: the
    SAME (task_id, worker_id, stage) triple must produce DIFFERENT draws
    under the two classes, since they are rooted at different namespaces
    ((8,...) vs (1000,...)) -- replay's counterfactual independence from
    generation-time outcomes must be completely unaffected by M16."""
    generation_value = (
        KeyedGenerationDrawSource(world_seed=4242, task_id="task_000001")
        .for_stage("worker_000001", "examination")
        .random()
    )
    replay_value = (
        KeyedReplayDrawSource(world_seed=4242, task_id="task_000001")
        .for_stage("worker_000001", "examination")
        .random()
    )
    assert generation_value != replay_value


def test_keyed_generation_draw_source_reordering_tasks_does_not_change_the_draw():
    """The CENTRAL M16 invariant for behavior: a task's draw at a given
    (worker, stage) must be identical regardless of which OTHER tasks were
    constructed/queried first -- directly refutes the sequential-stream
    reordering contamination M15 discovered."""
    value_when_queried_first = (
        KeyedGenerationDrawSource(world_seed=77, task_id="task_000042")
        .for_stage("worker_000001", "booking_decision")
        .random()
    )

    # Simulate a DIFFERENT visitation order: several other tasks "processed" first.
    for other_task_id in ("task_000001", "task_000002", "task_000099", "task_000007"):
        _ = KeyedGenerationDrawSource(world_seed=77, task_id=other_task_id).for_stage(
            "worker_000001", "booking_decision"
        ).random()

    value_when_queried_last = (
        KeyedGenerationDrawSource(world_seed=77, task_id="task_000042")
        .for_stage("worker_000001", "booking_decision")
        .random()
    )
    assert value_when_queried_first == value_when_queried_last


# ---------------------------------------------------------------------------
# S. Critical paired-randomness test: the actual research property
# ---------------------------------------------------------------------------

def test_paired_replay_draws_are_identical_across_ranking_permutations():
    """The property the whole RNG-plumbing redesign exists for: replaying
    the SAME task under two different worker orderings (ranking_A =
    [W1, W2, W3], ranking_B = [W3, W1, W2]) must give each shared worker the
    SAME underlying stochastic realization at each stage, regardless of what
    rank it holds in either ordering or what order for_stage() is invoked in
    (queried here in each ranking's own traversal order, exactly as
    run_cascade would query it)."""
    world_seed = 777
    task_id = "task_000003"
    workers = ["worker_000001", "worker_000002", "worker_000003"]
    stages = list(STAGE_SEED_INDEX.keys())

    source_a = KeyedReplayDrawSource(world_seed, task_id)
    ranking_a_order = ["worker_000001", "worker_000002", "worker_000003"]
    draws_a = {(w, s): source_a.for_stage(w, s).random() for w in ranking_a_order for s in stages}

    source_b = KeyedReplayDrawSource(world_seed, task_id)
    ranking_b_order = ["worker_000003", "worker_000001", "worker_000002"]
    draws_b = {(w, s): source_b.for_stage(w, s).random() for w in ranking_b_order for s in stages}

    for w in workers:
        for s in stages:
            assert draws_a[(w, s)] == draws_b[(w, s)], f"worker={w} stage={s} draw diverged across ranking permutation"


def test_paired_replay_examination_draw_is_identical_across_ranks_while_probability_differs():
    """W1 at rank 1 and W1 at rank 2 must use the SAME underlying stochastic
    realization for examination -- but the PROBABILITY it is compared
    against legitimately differs, since rank is an input to the probability,
    never to the draw/key (RNG decision brief, explicit requirement)."""
    world_seed = 321
    task_id = "task_000009"

    draw_as_rank_1_candidate = KeyedReplayDrawSource(world_seed, task_id).for_stage("worker_000001", "examination").random()
    draw_as_rank_2_candidate = KeyedReplayDrawSource(world_seed, task_id).for_stage("worker_000001", "examination").random()
    assert draw_as_rank_1_candidate == draw_as_rank_2_candidate

    p_rank_1 = examination_probability(1, comparison_thoroughness=0.5, urgency=1)
    p_rank_2 = examination_probability(2, comparison_thoroughness=0.5, urgency=1)
    assert p_rank_1 != p_rank_2


def test_paired_replay_outcomes_may_legitimately_differ_across_rankings():
    """The flip side: run_cascade OUTCOMES are allowed -- expected -- to
    differ between two rankings of the same workers, since rank changes
    examination/view probabilities and booking-pass order. Paired draws
    (previous two tests) are about controlling for incidental RNG-stream
    drift, not about forcing identical outcomes; forcing identical outcomes
    would defeat the entire purpose of comparing rankings."""
    world_seed = 888
    task_id = "task_000007"
    bundle = make_bundle({
        "worker_000001": make_worker_bundle(S=0.9),
        "worker_000002": make_worker_bundle(S=0.5),
        "worker_000003": make_worker_bundle(S=0.5),
    })

    ranking_a = make_shown(("worker_000001", 1), ("worker_000002", 2), ("worker_000003", 3))
    ranking_b = make_shown(("worker_000003", 1), ("worker_000001", 2), ("worker_000002", 3))

    outcome_a = run_cascade(ranking_a, bundle, KeyedReplayDrawSource(world_seed, task_id))
    outcome_b = run_cascade(ranking_b, bundle, KeyedReplayDrawSource(world_seed, task_id))

    assert isinstance(outcome_a["interactions"], list)
    assert isinstance(outcome_b["interactions"], list)
    assert len(outcome_a["interactions"]) == len(outcome_b["interactions"]) == 3


# ---------------------------------------------------------------------------
# T. Namespace independence (supplements tests/test_rng_independence.py,
# which does not yet know about KeyedReplayDrawSource specifically)
# ---------------------------------------------------------------------------

def test_keyed_replay_namespace_is_rooted_at_1000_not_any_generation_spawn_key():
    """Direct check against the literal namespace root, mirroring
    tests/test_rng_independence.py's REPLAY_NAMESPACE = 1000 convention."""
    world_seed = 1
    task_id = "task_000001"
    source = KeyedReplayDrawSource(world_seed=world_seed, task_id=task_id)

    seed_seq = np.random.SeedSequence(
        entropy=world_seed,
        spawn_key=(1000, _extract_id_int(task_id), _extract_id_int("worker_000001"), STAGE_SEED_INDEX["examination"]),
    )
    expected = np.random.default_rng(seed_seq).random()
    actual = source.for_stage("worker_000001", "examination").random()
    assert actual == expected
