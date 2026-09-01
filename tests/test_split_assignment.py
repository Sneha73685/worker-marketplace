"""
M1-D tests: split.parquet (canonical-architecture.md Sections 5, 20).
Purely deterministic -- no RNG namespace is involved at all.
"""

import numpy as np
import pandas as pd
import pytest

from simulator.config_loader import load_and_validate_taxonomy, load_and_validate_zones
from simulator.customer_gen import generate_observable_customers
from simulator.hidden_state import generate_hidden_customers, generate_hidden_tasks
from simulator.persistence import (
    dataframes_logically_equal,
    read_split_assignment,
    write_split_assignment,
)
from simulator.task_gen import generate_observable_tasks
from simulator.world_builder import WORLD_START, compute_split_assignment


def make_synthetic_tasks(n: int, start: pd.Timestamp = WORLD_START) -> pd.DataFrame:
    """Evenly-spaced synthetic tasks, one per day, task_id in generation order."""
    return pd.DataFrame({
        "task_id": [f"task_{i:06d}" for i in range(1, n + 1)],
        "posted_at": [start + pd.Timedelta(days=i) for i in range(n)],
    })


def make_small_taxonomy() -> dict:
    return {
        "categories": [{"category_id": "plumbing"}],
        "sub_skills": [{"skill_id": "plumbing_a", "category_id": "plumbing"}],
        "crosscutting_skills": [{"skill_id": "crosscutting_professionalism"}],
        "bridge_skills": [],
        "task_types": [
            {"task_type_id": "leaking_pipe", "category_weights": {"plumbing": 1.0}, "difficulty_tag": "medium"},
        ],
    }


def make_small_zones() -> dict:
    return {"zones": [{"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"}]}


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

def test_split_schema_matches_canonical():
    df = compute_split_assignment(make_synthetic_tasks(100))
    assert set(df.columns) == {"task_id", "split_name", "day_index"}


def test_split_names_are_within_the_implemented_domain():
    """
    random_debug's generation mechanics are unspecified by canonical-
    architecture.md and out of scope for M1-D (see world_builder.py's
    compute_split_assignment docstring) -- the temporal strategy this
    function implements only ever emits train/val/test.
    """
    df = compute_split_assignment(make_synthetic_tasks(100))
    assert set(df["split_name"].unique()).issubset({"train", "val", "test"})


# ---------------------------------------------------------------------------
# 60/20/20 proportions
# ---------------------------------------------------------------------------

def test_split_proportions_are_approximately_60_20_20():
    df = compute_split_assignment(make_synthetic_tasks(1000))
    counts = df["split_name"].value_counts()
    assert counts["train"] == 600
    assert counts["val"] == 200
    assert counts["test"] == 200


def test_temporal_ordering_train_precedes_val_precedes_test():
    tasks = make_synthetic_tasks(300)
    split = compute_split_assignment(tasks)
    merged = tasks.merge(split, on="task_id")
    train_max = merged.loc[merged["split_name"] == "train", "posted_at"].max()
    val_min = merged.loc[merged["split_name"] == "val", "posted_at"].min()
    val_max = merged.loc[merged["split_name"] == "val", "posted_at"].max()
    test_min = merged.loc[merged["split_name"] == "test", "posted_at"].min()
    assert train_max <= val_min
    assert val_max <= test_min


# ---------------------------------------------------------------------------
# Tie-break by task_id
# ---------------------------------------------------------------------------

def test_ties_in_posted_at_are_broken_deterministically_by_task_id():
    """
    Every task shares the exact same posted_at -- the split can only be
    determined by the task_id tie-break, and must be identical across
    repeated calls (and match the task_id-sorted order).
    """
    n = 100
    same_time = WORLD_START + pd.Timedelta(hours=3)
    tasks = pd.DataFrame({
        "task_id": [f"task_{i:06d}" for i in range(1, n + 1)],
        "posted_at": [same_time] * n,
    })
    split_a = compute_split_assignment(tasks)
    split_b = compute_split_assignment(tasks)
    assert dataframes_logically_equal(split_a, split_b, primary_key="task_id")

    ordered = split_a.sort_values("task_id").reset_index(drop=True)
    assert list(ordered["split_name"][:60]) == ["train"] * 60
    assert list(ordered["split_name"][60:80]) == ["val"] * 20
    assert list(ordered["split_name"][80:]) == ["test"] * 20


# ---------------------------------------------------------------------------
# day_index
# ---------------------------------------------------------------------------

def test_day_index_zero_on_world_start():
    tasks = pd.DataFrame({"task_id": ["task_000001"], "posted_at": [WORLD_START + pd.Timedelta(hours=5)]})
    df = compute_split_assignment(tasks)
    assert df["day_index"].iloc[0] == 0


def test_day_index_matches_days_since_world_start():
    tasks = pd.DataFrame({
        "task_id": ["task_000001", "task_000002"],
        "posted_at": [WORLD_START + pd.Timedelta(days=5, hours=2), WORLD_START + pd.Timedelta(days=12)],
    })
    df = compute_split_assignment(tasks).set_index("task_id")
    assert df.loc["task_000001", "day_index"] == 5
    assert df.loc["task_000002", "day_index"] == 12


def test_day_index_is_non_negative():
    df = compute_split_assignment(make_synthetic_tasks(200))
    assert (df["day_index"] >= 0).all()


# ---------------------------------------------------------------------------
# Reproducibility (no RNG involved -- purely a function of task content)
# ---------------------------------------------------------------------------

def test_split_assignment_reproducible_given_same_tasks():
    tasks = make_synthetic_tasks(150)
    split_a = compute_split_assignment(tasks)
    split_b = compute_split_assignment(tasks)
    assert dataframes_logically_equal(split_a, split_b, primary_key="task_id")


def test_empty_tasks_raises():
    with pytest.raises(ValueError):
        compute_split_assignment(pd.DataFrame({"task_id": [], "posted_at": []}))


# ---------------------------------------------------------------------------
# Persistence round trip
# ---------------------------------------------------------------------------

def test_split_assignment_persistence_round_trip(tmp_path):
    df = compute_split_assignment(make_synthetic_tasks(120))
    world_id = "test_world"
    path = write_split_assignment(df, world_id, observable_root=tmp_path)
    assert path.exists()
    df_read = read_split_assignment(world_id, observable_root=tmp_path)
    assert dataframes_logically_equal(df, df_read, primary_key="task_id")


# ---------------------------------------------------------------------------
# Real config integration
# ---------------------------------------------------------------------------

def test_real_taxonomy_and_zones_integration(project_root):
    taxonomy = load_and_validate_taxonomy(project_root / "config" / "taxonomy.yaml")
    zones = load_and_validate_zones(project_root / "config" / "zones.yaml")
    world_config = {"world_seed": 900, "window_days": 90}

    hidden_customers = generate_hidden_customers(900, 30)
    customers = generate_observable_customers(hidden_customers, 900, zones, world_config)
    hidden_tasks = generate_hidden_tasks(900, 400, taxonomy)
    tasks = generate_observable_tasks(hidden_tasks, 900, taxonomy, customers, world_config)

    split = compute_split_assignment(tasks)
    assert set(split.columns) == {"task_id", "split_name", "day_index"}
    assert set(split["task_id"]) == set(tasks["task_id"])
    counts = split["split_name"].value_counts(normalize=True)
    assert counts["train"] == pytest.approx(0.6, abs=0.02)
    assert counts["val"] == pytest.approx(0.2, abs=0.02)
    assert counts["test"] == pytest.approx(0.2, abs=0.02)
