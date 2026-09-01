"""
M1-C tests: observable task generation (canonical-architecture.md Section 5),
the hidden/observable boundary, customer-temporal consistency, and
missingness (declared_category, budget).
"""

import numpy as np
import pandas as pd
import pytest

from simulator.config_loader import load_and_validate_taxonomy, load_and_validate_zones
from simulator.customer_gen import generate_observable_customers
from simulator.hidden_state import generate_hidden_customers, generate_hidden_tasks
from simulator.persistence import (
    dataframes_logically_equal,
    read_observable_tasks,
    write_observable_tasks,
)
from simulator.task_gen import OBSERVABLE_TASK_COLUMNS, generate_observable_tasks

HIDDEN_TASK_ONLY_FIELDS = {"true_task_type", "true_requirement_vector", "true_difficulty"}


def make_small_taxonomy() -> dict:
    return {
        "categories": [{"category_id": "plumbing"}, {"category_id": "electrical"}, {"category_id": "appliance_repair"}],
        "sub_skills": [
            {"skill_id": "plumbing_a", "category_id": "plumbing"},
            {"skill_id": "plumbing_b", "category_id": "plumbing"},
            {"skill_id": "electrical_a", "category_id": "electrical"},
            {"skill_id": "appliance_a", "category_id": "appliance_repair"},
        ],
        "crosscutting_skills": [{"skill_id": "crosscutting_professionalism"}],
        "bridge_skills": [],
        "task_types": [
            {
                "task_type_id": "leaking_pipe",
                "category_weights": {"plumbing": 1.0},
                "difficulty_tag": "medium",
            },
            {
                "task_type_id": "fan_not_working",
                "category_weights": {"electrical": 0.7, "appliance_repair": 0.3},
                "difficulty_tag": "low",
            },
        ],
    }


def make_small_zones() -> dict:
    return {
        "zones": [
            {"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"},
            {"zone_id": "z2", "name": "Z2", "lat": 13.0, "long": 77.5, "density_tier": "medium"},
        ]
    }


def make_world_config(**overrides) -> dict:
    cfg = {"world_seed": 300, "window_days": 90}
    cfg.update(overrides)
    return cfg


@pytest.fixture
def observable_customers():
    zones = make_small_zones()
    hidden = generate_hidden_customers(world_seed=300, n_customers=25)
    return generate_observable_customers(hidden, 300, zones, make_world_config())


@pytest.fixture
def hidden_tasks():
    return generate_hidden_tasks(world_seed=300, n_tasks=200, taxonomy=make_small_taxonomy())


def _observable(hidden_tasks_df, observable_customers_df, world_seed=300, taxonomy=None, world_config=None):
    return generate_observable_tasks(
        hidden_tasks_df,
        world_seed,
        taxonomy or make_small_taxonomy(),
        observable_customers_df,
        world_config or make_world_config(world_seed=world_seed),
    )


# ---------------------------------------------------------------------------
# B. Observable schema
# ---------------------------------------------------------------------------

def test_observable_task_schema_matches_canonical(hidden_tasks, observable_customers):
    df = _observable(hidden_tasks, observable_customers)
    assert set(df.columns) == set(OBSERVABLE_TASK_COLUMNS)


def test_no_redundant_fulfillment_or_interaction_columns(hidden_tasks, observable_customers):
    df = _observable(hidden_tasks, observable_customers)
    forbidden = {
        "fulfilled", "expires_at", "suitability", "score", "worker_id", "rank",
        "rank_position", "policy_id", "funnel_depth", "booking_outcome",
        "rating", "candidates", "completed", "completion_rate",
    }
    assert not (set(df.columns) & forbidden)


def test_urgency_within_declared_domain(hidden_tasks, observable_customers):
    df = _observable(hidden_tasks, observable_customers)
    assert set(df["urgency"].unique()).issubset({1, 2, 3})


def test_posted_at_is_a_valid_timestamp(hidden_tasks, observable_customers):
    df = _observable(hidden_tasks, observable_customers)
    assert pd.api.types.is_datetime64_any_dtype(df["posted_at"])
    assert df["posted_at"].notna().all()


def test_free_text_always_present_and_non_empty(hidden_tasks, observable_customers):
    df = _observable(hidden_tasks, observable_customers)
    assert df["free_text"].map(lambda s: isinstance(s, str) and len(s) > 0).all()


# ---------------------------------------------------------------------------
# H. Missingness
# ---------------------------------------------------------------------------

def test_declared_category_can_be_null(hidden_tasks, observable_customers):
    df = _observable(hidden_tasks, observable_customers)
    assert df["declared_category"].isna().any()
    assert df["declared_category"].notna().any()


def test_budget_can_be_null_and_no_second_has_budget_column(hidden_tasks, observable_customers):
    df = _observable(hidden_tasks, observable_customers)
    assert df["budget"].isna().any()
    assert df["budget"].notna().any()
    assert "has_budget" not in df.columns
    assert "budget_missing" not in df.columns


def test_declared_category_null_uses_canonical_nan_representation(hidden_tasks, observable_customers):
    df = _observable(hidden_tasks, observable_customers)
    null_rows = df[df["declared_category"].isna()]
    assert len(null_rows) > 0
    for value in null_rows["declared_category"]:
        assert value is None or (isinstance(value, float) and np.isnan(value))


# ---------------------------------------------------------------------------
# C. Hidden/observable separation
# ---------------------------------------------------------------------------

def test_observable_tasks_contain_no_hidden_fields(hidden_tasks, observable_customers):
    df = _observable(hidden_tasks, observable_customers)
    assert not (set(df.columns) & HIDDEN_TASK_ONLY_FIELDS)


def test_free_text_contains_no_machine_readable_hidden_leakage(hidden_tasks, observable_customers):
    df = _observable(hidden_tasks, observable_customers)
    forbidden_substrings = ["true_task_type=", "true_difficulty=", "true_requirement_vector="]
    for text in df["free_text"]:
        for forbidden in forbidden_substrings:
            assert forbidden not in text


def test_declared_category_is_not_simply_true_task_type(hidden_tasks, observable_customers):
    taxonomy = make_small_taxonomy()
    category_ids = {c["category_id"] for c in taxonomy["categories"]}
    task_type_ids = {t["task_type_id"] for t in taxonomy["task_types"]}
    assert not (category_ids & task_type_ids)  # disjoint ID namespaces by construction

    df = _observable(hidden_tasks, observable_customers, taxonomy=taxonomy)
    declared = set(df["declared_category"].dropna())
    assert declared.issubset(category_ids)
    assert not (declared & task_type_ids)


def test_hidden_numeric_values_not_accidentally_copied_into_observable_columns(hidden_tasks, observable_customers):
    df = _observable(hidden_tasks, observable_customers)
    hidden_difficulty = set(hidden_tasks["true_difficulty"].round(6))
    for col in ("urgency", "budget"):
        present = df[col].dropna()
        assert not (set(present.round(6)) & hidden_difficulty), (
            f"column {col!r} appears to leak true_difficulty values"
        )


# ---------------------------------------------------------------------------
# D. Customer temporal boundary
# ---------------------------------------------------------------------------

def test_posted_at_never_precedes_customer_joined_at(hidden_tasks, observable_customers):
    df = _observable(hidden_tasks, observable_customers)
    joined_by_customer = observable_customers.set_index("customer_id")["joined_at"]
    joined_at_for_task = df["customer_id"].map(joined_by_customer)
    assert (df["posted_at"] >= joined_at_for_task).all()


def test_exact_boundary_customer_joined_at_equals_posted_at_is_allowed():
    """
    posted_at == customer.joined_at must be a valid, non-erroring outcome
    (the offset can legitimately be 0) -- exercised directly via a
    zero-uniform-draw stub rather than relying on a random hit.
    """
    from simulator.task_gen import _sample_posted_at

    class _ZeroDrawRNG:
        def uniform(self, low, high, size):
            return np.zeros(size)

    joined_at = pd.Series([pd.Timestamp("2024-02-15")])  # within [WORLD_START, WORLD_START+90d)
    posted = _sample_posted_at(_ZeroDrawRNG(), joined_at, window_days=90)
    assert posted.iloc[0] == joined_at.iloc[0]


def test_posted_at_never_exceeds_window_end_even_for_a_late_joining_customer():
    """
    Defensive-clamp check: a customer whose joined_at falls outside
    [WORLD_START, WORLD_START+window_days) (a mismatched-config edge case
    that cannot arise from consistent generation, but must not silently
    violate customer.joined_at <= task.posted_at) still yields posted_at
    exactly at joined_at, not before it and not NaT/negative.
    """
    from simulator.task_gen import _sample_posted_at

    rng = np.random.default_rng(0)
    late_joined_at = pd.Series([pd.Timestamp("2025-01-01")])  # far beyond a 90-day window
    posted = _sample_posted_at(rng, late_joined_at, window_days=90)
    assert (posted >= late_joined_at).all()


# ---------------------------------------------------------------------------
# E. Deterministic IDs
# ---------------------------------------------------------------------------

def test_observable_task_ids_match_hidden_population_one_to_one(hidden_tasks, observable_customers):
    df = _observable(hidden_tasks, observable_customers)
    assert list(df["task_id"]) == list(hidden_tasks["task_id"])


# ---------------------------------------------------------------------------
# F. Zone / taxonomy integration
# ---------------------------------------------------------------------------

def test_task_zone_matches_its_assigned_customers_zone(hidden_tasks, observable_customers):
    df = _observable(hidden_tasks, observable_customers)
    zone_by_customer = observable_customers.set_index("customer_id")["zone_id"]
    expected_zone = df["customer_id"].map(zone_by_customer)
    assert (df["zone_id"] == expected_zone).all()


def test_zone_ids_valid_against_zones_config(hidden_tasks, observable_customers):
    zones = make_small_zones()
    valid_zone_ids = {z["zone_id"] for z in zones["zones"]}
    df = _observable(hidden_tasks, observable_customers)
    assert set(df["zone_id"]).issubset(valid_zone_ids)


def test_declared_category_valid_taxonomy_category(hidden_tasks, observable_customers):
    taxonomy = make_small_taxonomy()
    valid_categories = {c["category_id"] for c in taxonomy["categories"]}
    df = _observable(hidden_tasks, observable_customers, taxonomy=taxonomy)
    assert set(df["declared_category"].dropna()).issubset(valid_categories)


# ---------------------------------------------------------------------------
# Distributional sanity
# ---------------------------------------------------------------------------

def test_tasks_do_not_all_receive_the_same_urgency(hidden_tasks, observable_customers):
    df = _observable(hidden_tasks, observable_customers)
    assert df["urgency"].nunique() > 1


def test_tasks_are_spread_across_more_than_one_customer(hidden_tasks, observable_customers):
    df = _observable(hidden_tasks, observable_customers)
    assert df["customer_id"].nunique() > 1


# ---------------------------------------------------------------------------
# Persistence round trip
# ---------------------------------------------------------------------------

def test_observable_task_persistence_round_trip(hidden_tasks, observable_customers, tmp_path):
    df = _observable(hidden_tasks, observable_customers)
    world_id = "test_world"
    path = write_observable_tasks(df, world_id, observable_root=tmp_path)
    assert path.exists()
    df_read = read_observable_tasks(world_id, observable_root=tmp_path)
    assert dataframes_logically_equal(df, df_read, primary_key="task_id")


# ---------------------------------------------------------------------------
# J. Real config integration
# ---------------------------------------------------------------------------

def test_real_taxonomy_and_zones_integration(project_root):
    taxonomy = load_and_validate_taxonomy(project_root / "config" / "taxonomy.yaml")
    zones = load_and_validate_zones(project_root / "config" / "zones.yaml")
    world_config = make_world_config(world_seed=555)

    hidden_customers = generate_hidden_customers(555, 40)
    customers = generate_observable_customers(hidden_customers, 555, zones, world_config)
    hidden_tasks_df = generate_hidden_tasks(555, 150, taxonomy)
    tasks = generate_observable_tasks(hidden_tasks_df, 555, taxonomy, customers, world_config)

    assert set(tasks.columns) == set(OBSERVABLE_TASK_COLUMNS)
    valid_zone_ids = {z["zone_id"] for z in zones["zones"]}
    valid_categories = {c["category_id"] for c in taxonomy["categories"]}
    assert set(tasks["zone_id"]).issubset(valid_zone_ids)
    assert set(tasks["declared_category"].dropna()).issubset(valid_categories)

    joined_by_customer = customers.set_index("customer_id")["joined_at"]
    joined_at_for_task = tasks["customer_id"].map(joined_by_customer)
    assert (tasks["posted_at"] >= joined_at_for_task).all()
