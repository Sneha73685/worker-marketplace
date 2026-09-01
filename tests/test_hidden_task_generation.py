"""
M1-C tests: hidden task generation (canonical-architecture.md Section 5)
and its RNG namespace (Section 26).
"""

import numpy as np
import pytest

from simulator.config_loader import load_and_validate_taxonomy
from simulator.hidden_state import (
    HIDDEN_TASK_COLUMNS,
    TASK_GEN_SPAWN_KEY,
    generate_hidden_tasks,
    generate_task_ids,
)
from simulator.persistence import dataframes_logically_equal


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
            {
                "task_type_id": "water_heater_install",
                "category_weights": {"plumbing": 1.0},
                "difficulty_tag": "high",
            },
        ],
    }


@pytest.fixture
def real_taxonomy(project_root) -> dict:
    return load_and_validate_taxonomy(project_root / "config" / "taxonomy.yaml")


# ---------------------------------------------------------------------------
# A. Hidden task schema
# ---------------------------------------------------------------------------

def test_task_gen_namespace_is_5():
    assert TASK_GEN_SPAWN_KEY == (5,)


def test_hidden_task_schema_has_exactly_the_canonical_columns():
    df = generate_hidden_tasks(world_seed=1, n_tasks=20, taxonomy=make_small_taxonomy())
    assert set(df.columns) == set(HIDDEN_TASK_COLUMNS)


def test_task_ids_unique_and_deterministic():
    df = generate_hidden_tasks(world_seed=1, n_tasks=100, taxonomy=make_small_taxonomy())
    assert df["task_id"].is_unique
    assert generate_task_ids(3) == ["task_000001", "task_000002", "task_000003"]


def test_true_task_type_is_a_valid_taxonomy_task_type():
    taxonomy = make_small_taxonomy()
    valid_task_types = {t["task_type_id"] for t in taxonomy["task_types"]}
    df = generate_hidden_tasks(world_seed=1, n_tasks=100, taxonomy=taxonomy)
    assert set(df["true_task_type"]).issubset(valid_task_types)


def test_all_task_types_can_appear():
    taxonomy = make_small_taxonomy()
    valid_task_types = {t["task_type_id"] for t in taxonomy["task_types"]}
    df = generate_hidden_tasks(world_seed=1, n_tasks=300, taxonomy=taxonomy)
    assert set(df["true_task_type"]) == valid_task_types


# ---------------------------------------------------------------------------
# G. Taxonomy integration: requirement vector dimensionality/ordering
# ---------------------------------------------------------------------------

def test_requirement_vector_dimensionality_matches_synthetic_taxonomy():
    taxonomy = make_small_taxonomy()
    df = generate_hidden_tasks(world_seed=1, n_tasks=20, taxonomy=taxonomy)
    assert all(len(v) == len(taxonomy["sub_skills"]) for v in df["true_requirement_vector"])


def test_requirement_vector_dimensionality_matches_real_committed_taxonomy(real_taxonomy):
    expected_dims = len(real_taxonomy["sub_skills"])
    df = generate_hidden_tasks(world_seed=1, n_tasks=20, taxonomy=real_taxonomy)
    assert all(len(v) == expected_dims for v in df["true_requirement_vector"])


def test_requirement_vector_non_negative_and_sums_to_one():
    df = generate_hidden_tasks(world_seed=7, n_tasks=100, taxonomy=make_small_taxonomy())
    for vec in df["true_requirement_vector"]:
        arr = np.asarray(vec)
        assert np.all(arr >= 0.0)
        assert arr.sum() == pytest.approx(1.0, abs=1e-9)


def test_requirement_vector_concentrates_on_task_types_own_categories():
    """
    Distributional sanity, not an exact-distribution claim: a leaking_pipe
    task (100% plumbing) should place most of its requirement mass on
    plumbing sub-skills, not electrical/appliance ones -- catches a
    category_weights-wiring bug.
    """
    taxonomy = make_small_taxonomy()
    sub_skill_ids = [s["skill_id"] for s in taxonomy["sub_skills"]]
    plumbing_idx = [i for i, s in enumerate(taxonomy["sub_skills"]) if s["category_id"] == "plumbing"]

    df = generate_hidden_tasks(world_seed=3, n_tasks=500, taxonomy=taxonomy)
    leaking_pipe_rows = df[df["true_task_type"] == "leaking_pipe"]
    assert len(leaking_pipe_rows) > 0
    plumbing_mass = leaking_pipe_rows["true_requirement_vector"].apply(
        lambda v: sum(v[i] for i in plumbing_idx)
    )
    assert plumbing_mass.mean() > 0.8


# ---------------------------------------------------------------------------
# A. Difficulty domain
# ---------------------------------------------------------------------------

def test_true_difficulty_within_unit_interval():
    df = generate_hidden_tasks(world_seed=1, n_tasks=300, taxonomy=make_small_taxonomy())
    assert df["true_difficulty"].between(0.0, 1.0).all()


def test_true_difficulty_reflects_task_types_difficulty_tag():
    """
    Distributional sanity: water_heater_install (difficulty_tag=high) should
    average a higher true_difficulty than fan_not_working (difficulty_tag=low).
    """
    taxonomy = make_small_taxonomy()
    df = generate_hidden_tasks(world_seed=3, n_tasks=1000, taxonomy=taxonomy)
    high_mean = df.loc[df["true_task_type"] == "water_heater_install", "true_difficulty"].mean()
    low_mean = df.loc[df["true_task_type"] == "fan_not_working", "true_difficulty"].mean()
    assert high_mean > low_mean


# ---------------------------------------------------------------------------
# I. Reproducibility
# ---------------------------------------------------------------------------

def test_same_world_seed_produces_logically_identical_hidden_tasks():
    taxonomy = make_small_taxonomy()
    df_a = generate_hidden_tasks(world_seed=42, n_tasks=80, taxonomy=taxonomy)
    df_b = generate_hidden_tasks(world_seed=42, n_tasks=80, taxonomy=taxonomy)
    assert dataframes_logically_equal(df_a, df_b, primary_key="task_id")


def test_different_world_seeds_produce_different_hidden_tasks():
    taxonomy = make_small_taxonomy()
    df_a = generate_hidden_tasks(world_seed=42, n_tasks=80, taxonomy=taxonomy)
    df_b = generate_hidden_tasks(world_seed=43, n_tasks=80, taxonomy=taxonomy)
    assert not dataframes_logically_equal(df_a, df_b, primary_key="task_id")
