"""
Tests for simulator/suitability.py: S(w,q) (canonical-architecture.md
Section 10). Hidden ground truth -- computed only for pairs in a task's
full W(q) (Section 9), never for ineligible workers, never for the whole
worker population, never exposed to features/models.

The literal component formulas/weights implemented in suitability.py are a
PROVISIONAL CALIBRATION CHOICE (canonical-architecture.md Section 32, not
fixed by the architecture -- see the module-level comment block in
simulator/suitability.py for the full list). These tests validate the
*structural* contract (schema, row-set scoping, monotonic component
response, RNG namespace, persistence round trip) rather than pinning exact
numeric outputs to one calibration choice.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulator.candidate_filter import compute_all_candidate_pools, haversine_km, zone_centroids
from simulator.persistence import dataframes_logically_equal, read_suitability, write_suitability
from simulator.suitability import (
    COMPONENT_WEIGHTS,
    NOISE_STD,
    NO_BUDGET_PRICE_FIT,
    SUITABILITY_COLUMNS,
    SUITABILITY_NOISE_SPAWN_KEY,
    _feasibility_term,
    _price_fit_term,
    _specialization_match_term,
    _stage_rng,
    compute_suitability,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Shared small fixtures (mirrors tests/test_candidate_filter.py's convention)
# ---------------------------------------------------------------------------

def make_small_taxonomy() -> dict:
    return {
        "categories": [{"category_id": "plumbing"}, {"category_id": "electrical"}, {"category_id": "carpentry"}],
        "sub_skills": [
            {"skill_id": "plumbing_a", "category_id": "plumbing"},
            {"skill_id": "electrical_a", "category_id": "electrical"},
            {"skill_id": "carpentry_a", "category_id": "carpentry"},
        ],
        "crosscutting_skills": [{"skill_id": "crosscutting_professionalism"}],
        "bridge_skills": [{"skill_id": "bridge_x", "grants_categories": ["plumbing", "electrical"]}],
        "task_types": [
            {"task_type_id": "leaking_pipe", "category_weights": {"plumbing": 1.0}, "difficulty_tag": "medium"},
        ],
    }


def make_zones() -> dict:
    return {
        "zones": [
            {"zone_id": "z1", "name": "Z1", "lat": 12.90, "long": 77.60, "density_tier": "high"},
            {"zone_id": "z2", "name": "Z2", "lat": 13.05, "long": 77.75, "density_tier": "medium"},
        ]
    }


def make_hidden_worker(**overrides) -> dict:
    base = dict(
        worker_id="worker_000001",
        true_specialization_vector=[1.0, 0.0, 0.0],
        true_competence=0.6,
        true_reliability=0.6,
        bio_quality_noise=0.0,
    )
    base.update(overrides)
    return base


def make_observable_worker(**overrides) -> dict:
    base = dict(
        worker_id="worker_000001",
        zone_id="z1",
        service_radius_km=10.0,
        declared_category="plumbing",
        declared_subskill_tags=["plumbing_a"],
        years_experience=5,
        declared_price=500.0,
        verification_flag=True,
        bio_text="x",
        joined_at=pd.Timestamp("2024-01-01"),
    )
    base.update(overrides)
    return base


def make_hidden_task(**overrides) -> dict:
    base = dict(
        task_id="task_000001",
        true_task_type="leaking_pipe",
        true_requirement_vector=[1.0, 0.0, 0.0],
        true_difficulty=0.5,
    )
    base.update(overrides)
    return base


def make_observable_task(**overrides) -> dict:
    base = dict(
        task_id="task_000001",
        customer_id="customer_000001",
        zone_id="z1",
        declared_category="plumbing",
        free_text="x",
        urgency=1,
        budget=np.nan,
        posted_at=pd.Timestamp("2024-01-10"),
    )
    base.update(overrides)
    return base


def hidden_workers_df(*dicts) -> pd.DataFrame:
    return pd.DataFrame(list(dicts))


def observable_workers_df(*dicts) -> pd.DataFrame:
    return pd.DataFrame(list(dicts))


def hidden_tasks_df(*dicts) -> pd.DataFrame:
    return pd.DataFrame(list(dicts))


def observable_tasks_df(*dicts) -> pd.DataFrame:
    return pd.DataFrame(list(dicts))


DETOUR_FACTOR = 1.3
WORLD_SEED = 42
WORLD_ID = "testworld0000001"


def compute(
    hidden_workers, observable_workers, hidden_tasks, observable_tasks,
    taxonomy=None, zones=None, world_seed=WORLD_SEED, world_id=WORLD_ID, detour_factor=DETOUR_FACTOR,
):
    return compute_suitability(
        world_seed,
        world_id,
        hidden_workers,
        observable_workers,
        hidden_tasks,
        observable_tasks,
        taxonomy or make_small_taxonomy(),
        zones or make_zones(),
        detour_factor,
    )


# ---------------------------------------------------------------------------
# 1. Exact suitability schema
# ---------------------------------------------------------------------------

def test_suitability_schema_matches_canonical_columns_exactly():
    df = compute(
        hidden_workers_df(make_hidden_worker()),
        observable_workers_df(make_observable_worker()),
        hidden_tasks_df(make_hidden_task()),
        observable_tasks_df(make_observable_task()),
    )
    assert list(df.columns) == list(SUITABILITY_COLUMNS)
    assert set(SUITABILITY_COLUMNS) == {
        "task_id", "worker_id", "S", "specialization_match_term", "competence_term",
        "reliability_term", "feasibility_term", "price_fit_term", "noise_term", "world_id",
    }


def test_suitability_schema_holds_on_the_empty_w_q_case():
    """No worker is eligible (mismatched category, no bridge) -> zero rows,
    but the empty frame must still carry the canonical column set."""
    df = compute(
        hidden_workers_df(make_hidden_worker()),
        observable_workers_df(make_observable_worker(declared_category="carpentry", declared_subskill_tags=["carpentry_a"])),
        hidden_tasks_df(make_hidden_task()),
        observable_tasks_df(make_observable_task(declared_category="plumbing")),
    )
    assert len(df) == 0
    assert list(df.columns) == list(SUITABILITY_COLUMNS)


# ---------------------------------------------------------------------------
# 2. Suitability rows ONLY for W(q)
# ---------------------------------------------------------------------------

def test_suitability_produces_rows_only_for_w_q_pairs():
    hidden_workers = hidden_workers_df(
        make_hidden_worker(worker_id="w_eligible"),
        make_hidden_worker(worker_id="w_wrong_category"),
    )
    observable_workers = observable_workers_df(
        make_observable_worker(worker_id="w_eligible", declared_category="plumbing", declared_subskill_tags=["plumbing_a"]),
        make_observable_worker(worker_id="w_wrong_category", declared_category="carpentry", declared_subskill_tags=["carpentry_a"]),
    )
    hidden_tasks = hidden_tasks_df(make_hidden_task())
    observable_tasks = observable_tasks_df(make_observable_task(declared_category="plumbing"))

    df = compute(hidden_workers, observable_workers, hidden_tasks, observable_tasks)

    expected_pairs = set(
        zip(
            compute_all_candidate_pools(observable_tasks, observable_workers, make_small_taxonomy(), make_zones(), DETOUR_FACTOR)["task_id"],
            compute_all_candidate_pools(observable_tasks, observable_workers, make_small_taxonomy(), make_zones(), DETOUR_FACTOR)["worker_id"],
        )
    )
    actual_pairs = set(zip(df["task_id"], df["worker_id"]))
    assert actual_pairs == expected_pairs
    assert actual_pairs == {("task_000001", "w_eligible")}


def test_suitability_never_includes_a_worker_who_joined_after_posted_at():
    hidden_workers = hidden_workers_df(make_hidden_worker())
    observable_workers = observable_workers_df(make_observable_worker(joined_at=pd.Timestamp("2024-02-01")))
    hidden_tasks = hidden_tasks_df(make_hidden_task())
    observable_tasks = observable_tasks_df(make_observable_task(posted_at=pd.Timestamp("2024-01-10")))

    df = compute(hidden_workers, observable_workers, hidden_tasks, observable_tasks)
    assert len(df) == 0


def test_suitability_row_count_equals_w_q_size_across_multiple_tasks_and_workers():
    hidden_workers = hidden_workers_df(
        make_hidden_worker(worker_id="w1"),
        make_hidden_worker(worker_id="w2"),
    )
    observable_workers = observable_workers_df(
        make_observable_worker(worker_id="w1", service_radius_km=1000.0),
        make_observable_worker(worker_id="w2", service_radius_km=1000.0),
    )
    hidden_tasks = hidden_tasks_df(
        make_hidden_task(task_id="t1"),
        make_hidden_task(task_id="t2"),
    )
    observable_tasks = observable_tasks_df(
        make_observable_task(task_id="t1", declared_category=None),
        make_observable_task(task_id="t2", declared_category=None),
    )
    df = compute(hidden_workers, observable_workers, hidden_tasks, observable_tasks)
    # null category admits every worker -> full 2x2 cross product
    assert len(df) == 4
    assert set(zip(df["task_id"], df["worker_id"])) == {
        ("t1", "w1"), ("t1", "w2"), ("t2", "w1"), ("t2", "w2"),
    }


# ---------------------------------------------------------------------------
# 3. Same canonical dimensionality/order for true_specialization_vector and
#    true_requirement_vector
# ---------------------------------------------------------------------------

def test_specialization_and_requirement_vectors_share_dimensionality_and_order():
    from simulator.hidden_state import generate_hidden_tasks, generate_hidden_workers

    taxonomy = make_small_taxonomy()
    hidden_workers = generate_hidden_workers(WORLD_SEED, 5, taxonomy)
    hidden_tasks = generate_hidden_tasks(WORLD_SEED, 5, taxonomy)

    n_sub_skills = len(taxonomy["sub_skills"])
    for vec in hidden_workers["true_specialization_vector"]:
        assert len(vec) == n_sub_skills
    for vec in hidden_tasks["true_requirement_vector"]:
        assert len(vec) == n_sub_skills

    # Both are indexed in the same taxonomy sub_skills declaration order --
    # a spec vector concentrated on dim 0 (plumbing_a) and a requirement
    # vector concentrated on dim 0 must be interpreted as the same skill,
    # which is exactly what compute_suitability's raw dot product assumes.
    perfect_spec = [1.0, 0.0, 0.0]
    perfect_req = [1.0, 0.0, 0.0]
    assert _specialization_match_term(perfect_spec, perfect_req, difficulty=0.0) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 4. Specialization matching
# ---------------------------------------------------------------------------

def test_perfectly_aligned_specialization_scores_higher_than_orthogonal():
    aligned = _specialization_match_term([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], difficulty=0.0)
    orthogonal = _specialization_match_term([0.0, 1.0, 0.0], [1.0, 0.0, 0.0], difficulty=0.0)
    assert aligned == pytest.approx(1.0)
    assert orthogonal == pytest.approx(0.0)
    assert aligned > orthogonal


def test_specialization_match_end_to_end_reflects_alignment():
    hidden_workers = hidden_workers_df(
        make_hidden_worker(worker_id="w_aligned", true_specialization_vector=[1.0, 0.0, 0.0]),
        make_hidden_worker(worker_id="w_orthogonal", true_specialization_vector=[0.0, 1.0, 0.0]),
    )
    observable_workers = observable_workers_df(
        make_observable_worker(worker_id="w_aligned", declared_category=None if False else "plumbing"),
        make_observable_worker(worker_id="w_orthogonal", declared_category="plumbing"),
    )
    hidden_tasks = hidden_tasks_df(make_hidden_task(true_requirement_vector=[1.0, 0.0, 0.0], true_difficulty=0.0))
    observable_tasks = observable_tasks_df(make_observable_task(declared_category=None))

    df = compute(hidden_workers, observable_workers, hidden_tasks, observable_tasks).set_index("worker_id")
    assert df.loc["w_aligned", "specialization_match_term"] > df.loc["w_orthogonal", "specialization_match_term"]


# ---------------------------------------------------------------------------
# 5. Difficulty-scaled specialization contribution
# ---------------------------------------------------------------------------

def test_specialization_term_is_unaffected_by_difficulty_for_a_perfect_match():
    low = _specialization_match_term([1.0, 0.0], [1.0, 0.0], difficulty=0.0)
    high = _specialization_match_term([1.0, 0.0], [1.0, 0.0], difficulty=1.0)
    assert low == pytest.approx(1.0)
    assert high == pytest.approx(1.0)


def test_specialization_term_decreases_with_difficulty_for_an_imperfect_match():
    """An imperfect match (raw cosine in (0,1)) is punished more severely as
    difficulty rises -- raw ** (1 + scale*difficulty) is strictly decreasing
    in difficulty for raw in (0,1)."""
    spec = [0.8, 0.6]
    req = [1.0, 0.0]
    term_low_difficulty = _specialization_match_term(spec, req, difficulty=0.0)
    term_mid_difficulty = _specialization_match_term(spec, req, difficulty=0.5)
    term_high_difficulty = _specialization_match_term(spec, req, difficulty=1.0)
    assert term_low_difficulty > term_mid_difficulty > term_high_difficulty


# ---------------------------------------------------------------------------
# 6. Competence contribution
# ---------------------------------------------------------------------------

def test_competence_term_passes_through_true_competence_directly():
    hidden_workers = hidden_workers_df(make_hidden_worker(true_competence=0.9))
    observable_workers = observable_workers_df(make_observable_worker())
    hidden_tasks = hidden_tasks_df(make_hidden_task())
    observable_tasks = observable_tasks_df(make_observable_task())
    df = compute(hidden_workers, observable_workers, hidden_tasks, observable_tasks)
    assert df.iloc[0]["competence_term"] == pytest.approx(0.9)


def test_higher_competence_yields_higher_s_holding_everything_else_fixed():
    hidden_workers = hidden_workers_df(
        make_hidden_worker(worker_id="w_low", true_competence=0.1),
        make_hidden_worker(worker_id="w_high", true_competence=0.9),
    )
    observable_workers = observable_workers_df(
        make_observable_worker(worker_id="w_low"),
        make_observable_worker(worker_id="w_high"),
    )
    hidden_tasks = hidden_tasks_df(make_hidden_task())
    observable_tasks = observable_tasks_df(make_observable_task())
    df = compute(hidden_workers, observable_workers, hidden_tasks, observable_tasks).set_index("worker_id")
    # Strip noise to isolate the deterministic-component comparison.
    s_low = df.loc["w_low", "S"] - df.loc["w_low", "noise_term"]
    s_high = df.loc["w_high", "S"] - df.loc["w_high", "noise_term"]
    assert s_high > s_low


# ---------------------------------------------------------------------------
# 7. Reliability contribution
# ---------------------------------------------------------------------------

def test_reliability_term_passes_through_true_reliability_directly():
    hidden_workers = hidden_workers_df(make_hidden_worker(true_reliability=0.3))
    observable_workers = observable_workers_df(make_observable_worker())
    hidden_tasks = hidden_tasks_df(make_hidden_task())
    observable_tasks = observable_tasks_df(make_observable_task())
    df = compute(hidden_workers, observable_workers, hidden_tasks, observable_tasks)
    assert df.iloc[0]["reliability_term"] == pytest.approx(0.3)


def test_higher_reliability_yields_higher_s_holding_everything_else_fixed():
    hidden_workers = hidden_workers_df(
        make_hidden_worker(worker_id="w_low", true_reliability=0.1),
        make_hidden_worker(worker_id="w_high", true_reliability=0.9),
    )
    observable_workers = observable_workers_df(
        make_observable_worker(worker_id="w_low"),
        make_observable_worker(worker_id="w_high"),
    )
    hidden_tasks = hidden_tasks_df(make_hidden_task())
    observable_tasks = observable_tasks_df(make_observable_task())
    df = compute(hidden_workers, observable_workers, hidden_tasks, observable_tasks).set_index("worker_id")
    s_low = df.loc["w_low", "S"] - df.loc["w_low", "noise_term"]
    s_high = df.loc["w_high", "S"] - df.loc["w_high", "noise_term"]
    assert s_high > s_low


# ---------------------------------------------------------------------------
# 8. Feasibility/distance contribution
# ---------------------------------------------------------------------------

def test_feasibility_term_is_one_at_zero_distance():
    assert _feasibility_term(distance_km=0.0, detour_factor=1.3, service_radius_km=10.0) == pytest.approx(1.0)


def test_feasibility_term_decreases_as_distance_increases():
    near = _feasibility_term(distance_km=1.0, detour_factor=1.3, service_radius_km=10.0)
    far = _feasibility_term(distance_km=6.0, detour_factor=1.3, service_radius_km=10.0)
    assert near > far


def test_feasibility_term_is_clipped_to_zero_never_negative():
    beyond_radius = _feasibility_term(distance_km=100.0, detour_factor=1.3, service_radius_km=10.0)
    assert beyond_radius == pytest.approx(0.0)


def test_feasibility_term_end_to_end_reuses_the_same_distance_definition_as_w_q():
    """feasibility_term's distance/detour/radius computation must be the
    exact same haversine x detour_factor <= service_radius_km definition
    W(q) uses (Section 9) -- so any candidate that IS in W(q) always has a
    feasibility_term in [0,1], never negative (it is, by construction,
    always inside or exactly on the W(q) boundary)."""
    zones = make_zones()
    centroids = zone_centroids(zones)
    z1 = centroids["z1"]
    z2 = centroids["z2"]
    raw_distance = haversine_km(z1[0], z1[1], z2[0], z2[1])

    hidden_workers = hidden_workers_df(make_hidden_worker())
    observable_workers = observable_workers_df(
        make_observable_worker(zone_id="z2", service_radius_km=raw_distance * DETOUR_FACTOR)
    )
    hidden_tasks = hidden_tasks_df(make_hidden_task())
    observable_tasks = observable_tasks_df(make_observable_task(zone_id="z1"))

    df = compute(hidden_workers, observable_workers, hidden_tasks, observable_tasks, zones=zones)
    assert len(df) == 1
    assert df.iloc[0]["feasibility_term"] == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# 9. Price fit
# ---------------------------------------------------------------------------

def test_price_fit_term_is_one_when_price_at_or_under_budget():
    assert _price_fit_term(declared_price=100.0, budget=100.0) == pytest.approx(1.0)
    assert _price_fit_term(declared_price=50.0, budget=100.0) == pytest.approx(1.0)


def test_price_fit_term_decays_as_price_exceeds_budget():
    close = _price_fit_term(declared_price=120.0, budget=100.0)
    far = _price_fit_term(declared_price=400.0, budget=100.0)
    assert 0.0 < far < close < 1.0


def test_price_fit_term_end_to_end_prefers_the_cheaper_worker():
    hidden_workers = hidden_workers_df(
        make_hidden_worker(worker_id="w_cheap"),
        make_hidden_worker(worker_id="w_expensive"),
    )
    observable_workers = observable_workers_df(
        make_observable_worker(worker_id="w_cheap", declared_price=100.0),
        make_observable_worker(worker_id="w_expensive", declared_price=1000.0),
    )
    hidden_tasks = hidden_tasks_df(make_hidden_task())
    observable_tasks = observable_tasks_df(make_observable_task(budget=150.0))
    df = compute(hidden_workers, observable_workers, hidden_tasks, observable_tasks).set_index("worker_id")
    assert df.loc["w_cheap", "price_fit_term"] > df.loc["w_expensive", "price_fit_term"]


# ---------------------------------------------------------------------------
# 10. Nullable budget behavior
# ---------------------------------------------------------------------------

def test_null_budget_uses_the_no_penalty_constant_not_a_crash():
    hidden_workers = hidden_workers_df(make_hidden_worker())
    observable_workers = observable_workers_df(make_observable_worker(declared_price=100000.0))
    hidden_tasks = hidden_tasks_df(make_hidden_task())
    observable_tasks = observable_tasks_df(make_observable_task(budget=np.nan))
    df = compute(hidden_workers, observable_workers, hidden_tasks, observable_tasks)
    assert df.iloc[0]["price_fit_term"] == pytest.approx(NO_BUDGET_PRICE_FIT)


def test_null_budget_is_never_worse_than_the_worst_priced_worker_with_a_budget():
    """Absence of a stated budget is 'no price information to penalize
    against,' not a proxy for a bad price fit -- so it must never score
    below what an expensive worker gets when a budget IS present."""
    hidden_workers = hidden_workers_df(make_hidden_worker())
    observable_workers = observable_workers_df(make_observable_worker(declared_price=100000.0))
    hidden_tasks = hidden_tasks_df(make_hidden_task())
    observable_tasks = observable_tasks_df(make_observable_task(budget=np.nan))
    df = compute(hidden_workers, observable_workers, hidden_tasks, observable_tasks)
    assert df.iloc[0]["price_fit_term"] >= _price_fit_term(100000.0, 100.0)


# ---------------------------------------------------------------------------
# 11. Noise using RNG namespace (6,)
# ---------------------------------------------------------------------------

def test_noise_term_matches_the_named_spawn_key_6_stream():
    hidden_workers = hidden_workers_df(
        make_hidden_worker(worker_id="w1"), make_hidden_worker(worker_id="w2"),
    )
    observable_workers = observable_workers_df(
        make_observable_worker(worker_id="w1", service_radius_km=1000.0),
        make_observable_worker(worker_id="w2", service_radius_km=1000.0),
    )
    hidden_tasks = hidden_tasks_df(make_hidden_task())
    observable_tasks = observable_tasks_df(make_observable_task(declared_category=None))

    df = compute(hidden_workers, observable_workers, hidden_tasks, observable_tasks)

    assert SUITABILITY_NOISE_SPAWN_KEY == (6,)
    expected_rng = _stage_rng(WORLD_SEED, SUITABILITY_NOISE_SPAWN_KEY)
    expected_noise = expected_rng.normal(0.0, NOISE_STD, size=len(df))
    assert np.allclose(df["noise_term"].to_numpy(), expected_noise)


def test_noise_term_differs_across_world_seeds():
    hidden_workers = hidden_workers_df(make_hidden_worker())
    observable_workers = observable_workers_df(make_observable_worker())
    hidden_tasks = hidden_tasks_df(make_hidden_task())
    observable_tasks = observable_tasks_df(make_observable_task())

    df_a = compute(hidden_workers, observable_workers, hidden_tasks, observable_tasks, world_seed=1)
    df_b = compute(hidden_workers, observable_workers, hidden_tasks, observable_tasks, world_seed=2)
    assert df_a.iloc[0]["noise_term"] != pytest.approx(df_b.iloc[0]["noise_term"])


# ---------------------------------------------------------------------------
# 12. S consistency with named component terms
# ---------------------------------------------------------------------------

def test_s_equals_the_weighted_sum_of_named_components_plus_noise():
    hidden_workers = hidden_workers_df(
        make_hidden_worker(worker_id="w1", true_specialization_vector=[0.7, 0.3, 0.0], true_competence=0.4, true_reliability=0.8),
        make_hidden_worker(worker_id="w2", true_specialization_vector=[0.2, 0.9, 0.1], true_competence=0.9, true_reliability=0.2),
    )
    observable_workers = observable_workers_df(
        make_observable_worker(worker_id="w1", declared_price=300.0, service_radius_km=1000.0),
        make_observable_worker(worker_id="w2", declared_price=800.0, service_radius_km=1000.0),
    )
    hidden_tasks = hidden_tasks_df(make_hidden_task(true_requirement_vector=[1.0, 0.0, 0.0], true_difficulty=0.4))
    observable_tasks = observable_tasks_df(make_observable_task(declared_category=None, budget=500.0))

    df = compute(hidden_workers, observable_workers, hidden_tasks, observable_tasks)
    assert len(df) == 2

    reconstructed = (
        COMPONENT_WEIGHTS["specialization_match_term"] * df["specialization_match_term"]
        + COMPONENT_WEIGHTS["competence_term"] * df["competence_term"]
        + COMPONENT_WEIGHTS["reliability_term"] * df["reliability_term"]
        + COMPONENT_WEIGHTS["feasibility_term"] * df["feasibility_term"]
        + COMPONENT_WEIGHTS["price_fit_term"] * df["price_fit_term"]
        + df["noise_term"]
    )
    assert np.allclose(df["S"].to_numpy(), reconstructed.to_numpy())


def test_component_weights_sum_to_one():
    """Provisional calibration choice (equal 0.2 weights, Section 32) --
    documented here as an explicit invariant so a future recalibration that
    breaks it is caught rather than silently shifting S's scale."""
    assert sum(COMPONENT_WEIGHTS.values()) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 13. Persistence round trip
# ---------------------------------------------------------------------------

def test_suitability_persistence_round_trip(tmp_path):
    hidden_workers = hidden_workers_df(
        make_hidden_worker(worker_id="w1"), make_hidden_worker(worker_id="w2"),
    )
    observable_workers = observable_workers_df(
        make_observable_worker(worker_id="w1", service_radius_km=1000.0),
        make_observable_worker(worker_id="w2", service_radius_km=1000.0),
    )
    hidden_tasks = hidden_tasks_df(
        make_hidden_task(task_id="t1"), make_hidden_task(task_id="t2"),
    )
    observable_tasks = observable_tasks_df(
        make_observable_task(task_id="t1", declared_category=None),
        make_observable_task(task_id="t2", declared_category=None),
    )
    df = compute(hidden_workers, observable_workers, hidden_tasks, observable_tasks)
    assert len(df) == 4

    ground_truth_root = tmp_path / "ground_truth"
    written_path = write_suitability(df, WORLD_ID, ground_truth_root=ground_truth_root)
    assert written_path.exists()
    assert written_path.name == "suitability.parquet"
    assert written_path.parent.name == WORLD_ID

    round_tripped = read_suitability(WORLD_ID, ground_truth_root=ground_truth_root)
    assert dataframes_logically_equal(df, round_tripped, primary_key=["task_id", "worker_id"])


def test_no_separate_candidate_pool_parquet_helper_exists():
    """Section 9: W(q) is not persisted as its own table -- the suitability
    row set IS W(q) at generation time. Guard against a future developer
    reintroducing a redundant candidate_pool.parquet writer."""
    import simulator.persistence as persistence_module
    assert not hasattr(persistence_module, "write_candidate_pool")
    assert not hasattr(persistence_module, "candidate_pool_path")


# ---------------------------------------------------------------------------
# 14. Real taxonomy/zones integration
# ---------------------------------------------------------------------------

def test_real_taxonomy_and_zones_end_to_end(project_root):
    from simulator.config_loader import load_and_validate_taxonomy, load_and_validate_zones
    from simulator.customer_gen import generate_observable_customers
    from simulator.hidden_state import generate_hidden_customers, generate_hidden_tasks, generate_hidden_workers
    from simulator.task_gen import generate_observable_tasks
    from simulator.worker_gen import generate_observable_workers

    taxonomy = load_and_validate_taxonomy(project_root / "config" / "taxonomy.yaml")
    zones = load_and_validate_zones(project_root / "config" / "zones.yaml")
    world_seed = 12345
    world_config = {"n_workers": 60, "n_customers": 30, "n_tasks": 120, "window_days": 90}

    hidden_workers = generate_hidden_workers(world_seed, world_config["n_workers"], taxonomy)
    observable_workers = generate_observable_workers(hidden_workers, world_seed, taxonomy, zones, world_config)

    hidden_customers = generate_hidden_customers(world_seed, world_config["n_customers"])
    observable_customers = generate_observable_customers(hidden_customers, world_seed, zones, world_config)

    hidden_tasks = generate_hidden_tasks(world_seed, world_config["n_tasks"], taxonomy)
    observable_tasks = generate_observable_tasks(hidden_tasks, world_seed, taxonomy, observable_customers, world_config)

    df = compute_suitability(
        world_seed, "real_world_test", hidden_workers, observable_workers,
        hidden_tasks, observable_tasks, taxonomy, zones, detour_factor=1.3,
    )

    assert list(df.columns) == list(SUITABILITY_COLUMNS)
    assert len(df) > 0
    assert np.isfinite(df["S"]).all()
    for col in ("specialization_match_term", "competence_term", "reliability_term", "feasibility_term", "price_fit_term"):
        assert (df[col] >= -1e-9).all() and (df[col] <= 1.0 + 1e-9).all(), col

    expected_pairs = set(
        zip(*[
            compute_all_candidate_pools(observable_tasks, observable_workers, taxonomy, zones, 1.3)[c]
            for c in ("task_id", "worker_id")
        ])
    )
    actual_pairs = set(zip(df["task_id"], df["worker_id"]))
    assert actual_pairs == expected_pairs


# ---------------------------------------------------------------------------
# 15. RNG independence from namespaces (1)-(5)
# ---------------------------------------------------------------------------

def test_suitability_noise_stream_is_independent_of_upstream_generation_stage_consumption():
    """
    Mirrors tests/test_rng_independence.py's core invariant: perturbing how
    much of the worker/customer/task-generation RNG streams (namespaces
    (1)-(5)) are consumed elsewhere in the same process must not change a
    single draw of the suitability noise stream (namespace (6,)), since
    numpy's named spawn_key derivation is content-independent of any other
    namespace's consumption.
    """
    from simulator.hidden_state import generate_hidden_tasks, generate_hidden_workers

    hidden_workers = hidden_workers_df(make_hidden_worker())
    observable_workers = observable_workers_df(make_observable_worker())
    hidden_tasks = hidden_tasks_df(make_hidden_task())
    observable_tasks = observable_tasks_df(make_observable_task())

    # Run A: consume namespaces (1) and (5) lightly beforehand.
    _ = generate_hidden_workers(WORLD_SEED, 3, make_small_taxonomy())
    _ = generate_hidden_tasks(WORLD_SEED, 3, make_small_taxonomy())
    df_a = compute(hidden_workers, observable_workers, hidden_tasks, observable_tasks)

    # Run B: consume namespaces (1) and (5) much more heavily beforehand.
    _ = generate_hidden_workers(WORLD_SEED, 500, make_small_taxonomy())
    _ = generate_hidden_tasks(WORLD_SEED, 500, make_small_taxonomy())
    df_b = compute(hidden_workers, observable_workers, hidden_tasks, observable_tasks)

    assert np.array_equal(df_a["noise_term"].to_numpy(), df_b["noise_term"].to_numpy())
    assert np.array_equal(df_a["S"].to_numpy(), df_b["S"].to_numpy())


def test_suitability_module_does_not_define_its_own_worker_or_task_hidden_generation():
    """Structural guard: suitability.py must consume hidden state produced
    by hidden_state.py's namespaces (1)/(5) via plain DataFrame arguments,
    never re-derive its own worker/task RNG stream under a different key
    (which would silently duplicate or collide with those namespaces)."""
    import inspect

    import simulator.suitability as suitability_module

    source = inspect.getsource(suitability_module)
    assert "spawn_key=(1" not in source.replace(" ", "")
    assert "spawn_key=(5" not in source.replace(" ", "")
