"""
M1-B tests: hidden customer generation + observable customer emission
(canonical-architecture.md Section 5) and their RNG namespaces (Section 26).
"""

import pandas as pd
import pytest

from simulator.customer_gen import OBSERVABLE_CUSTOMER_COLUMNS, generate_observable_customers
from simulator.hidden_state import CUSTOMER_TYPES, HIDDEN_CUSTOMER_COLUMNS, generate_hidden_customers
from simulator.persistence import (
    dataframes_logically_equal,
    read_hidden_customer_state,
    read_observable_customers,
    write_hidden_customer_state,
    write_observable_customers,
)

HIDDEN_CUSTOMER_ONLY_FIELDS = {
    "customer_type", "price_sensitivity", "trust_sensitivity", "comparison_thoroughness",
}


def make_small_zones() -> dict:
    return {
        "zones": [
            {"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"},
            {"zone_id": "z2", "name": "Z2", "lat": 13.0, "long": 77.5, "density_tier": "medium"},
        ]
    }


def make_world_config(**overrides) -> dict:
    cfg = {"world_seed": 200, "window_days": 90}
    cfg.update(overrides)
    return cfg


# ---------------------------------------------------------------------------
# 14. Hidden schema
# ---------------------------------------------------------------------------

def test_hidden_customer_schema_matches_canonical():
    df = generate_hidden_customers(world_seed=1, n_customers=10)
    assert set(df.columns) == set(HIDDEN_CUSTOMER_COLUMNS)


# ---------------------------------------------------------------------------
# 15. Customer IDs unique
# ---------------------------------------------------------------------------

def test_customer_ids_unique():
    df = generate_hidden_customers(world_seed=1, n_customers=300)
    assert df["customer_id"].is_unique


# ---------------------------------------------------------------------------
# 16. Customer types are exactly the three named types
# ---------------------------------------------------------------------------

def test_customer_types_are_exactly_the_three_named_types():
    assert set(CUSTOMER_TYPES) == {"comparer", "satisficer", "urgency_driven"}
    df = generate_hidden_customers(world_seed=1, n_customers=300)
    assert set(df["customer_type"].unique()).issubset(set(CUSTOMER_TYPES))


def test_all_three_customer_types_actually_appear():
    df = generate_hidden_customers(world_seed=1, n_customers=300)
    assert set(df["customer_type"].unique()) == set(CUSTOMER_TYPES)


# ---------------------------------------------------------------------------
# 17. Behavioral parameters within domain
# ---------------------------------------------------------------------------

def test_customer_behavioral_parameters_within_unit_interval():
    df = generate_hidden_customers(world_seed=1, n_customers=300)
    for col in ("price_sensitivity", "trust_sensitivity", "comparison_thoroughness"):
        assert df[col].between(0.0, 1.0).all()


def test_customer_behavioral_parameters_cluster_around_type_profile():
    """
    Distributional sanity, not an exact-distribution claim: comparers should
    be, on average, more thorough comparison-shoppers than urgency_driven
    customers -- catches a type<->profile wiring bug (e.g. all types
    accidentally sharing one profile).
    """
    df = generate_hidden_customers(world_seed=1, n_customers=1000)
    comparer_mean = df.loc[df["customer_type"] == "comparer", "comparison_thoroughness"].mean()
    urgency_mean = df.loc[df["customer_type"] == "urgency_driven", "comparison_thoroughness"].mean()
    assert comparer_mean > urgency_mean


# ---------------------------------------------------------------------------
# 18-19. Observable schema, no hidden leakage
# ---------------------------------------------------------------------------

def test_observable_customer_schema_matches_canonical():
    hidden = generate_hidden_customers(world_seed=1, n_customers=10)
    df = generate_observable_customers(hidden, 1, make_small_zones(), make_world_config())
    assert set(df.columns) == set(OBSERVABLE_CUSTOMER_COLUMNS)
    assert set(df.columns) == {"customer_id", "zone_id", "joined_at"}


def test_observable_customers_contain_no_hidden_fields():
    hidden = generate_hidden_customers(world_seed=1, n_customers=10)
    df = generate_observable_customers(hidden, 1, make_small_zones(), make_world_config())
    assert not (set(df.columns) & HIDDEN_CUSTOMER_ONLY_FIELDS)


# ---------------------------------------------------------------------------
# 20. IDs match 1:1
# ---------------------------------------------------------------------------

def test_customer_ids_match_one_to_one_between_hidden_and_observable():
    hidden = generate_hidden_customers(world_seed=1, n_customers=25)
    df = generate_observable_customers(hidden, 1, make_small_zones(), make_world_config())
    assert list(df["customer_id"]) == list(hidden["customer_id"])


# ---------------------------------------------------------------------------
# Additional observable sanity
# ---------------------------------------------------------------------------

def test_observable_customer_zone_ids_valid():
    zones = make_small_zones()
    valid_zone_ids = {z["zone_id"] for z in zones["zones"]}
    hidden = generate_hidden_customers(world_seed=1, n_customers=40)
    df = generate_observable_customers(hidden, 1, zones, make_world_config())
    assert set(df["zone_id"]).issubset(valid_zone_ids)
    assert df["zone_id"].nunique() > 1


def test_observable_customer_joined_at_valid():
    hidden = generate_hidden_customers(world_seed=1, n_customers=10)
    df = generate_observable_customers(hidden, 1, make_small_zones(), make_world_config())
    assert pd.api.types.is_datetime64_any_dtype(df["joined_at"])
    assert df["joined_at"].notna().all()


# ---------------------------------------------------------------------------
# Persistence round trips
# ---------------------------------------------------------------------------

def test_hidden_customer_state_persistence_round_trip(tmp_path):
    df = generate_hidden_customers(world_seed=5, n_customers=15)
    world_id = "test_world"
    path = write_hidden_customer_state(df, world_id, ground_truth_root=tmp_path)
    assert path.exists()
    df_read = read_hidden_customer_state(world_id, ground_truth_root=tmp_path)
    assert dataframes_logically_equal(df, df_read, primary_key="customer_id")


def test_observable_customer_persistence_round_trip(tmp_path):
    hidden = generate_hidden_customers(world_seed=5, n_customers=15)
    df = generate_observable_customers(hidden, 5, make_small_zones(), make_world_config())
    world_id = "test_world"
    path = write_observable_customers(df, world_id, observable_root=tmp_path)
    assert path.exists()
    df_read = read_observable_customers(world_id, observable_root=tmp_path)
    assert dataframes_logically_equal(df, df_read, primary_key="customer_id")
