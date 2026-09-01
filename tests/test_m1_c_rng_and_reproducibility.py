"""
M1-C tests: RNG namespace correctness and cross-stage independence for task
generation (canonical-architecture.md Section 26), plus end-to-end
reproducibility across the full worker/customer/task pipeline.
"""

from pathlib import Path

import numpy as np
import pytest

from simulator.customer_gen import generate_observable_customers
from simulator.hidden_state import (
    TASK_GEN_SPAWN_KEY,
    generate_hidden_customers,
    generate_hidden_tasks,
    generate_hidden_workers,
)
from simulator.persistence import dataframes_logically_equal
from simulator.task_gen import generate_observable_tasks
from simulator.worker_gen import generate_observable_workers

REPO_ROOT = Path(__file__).resolve().parent.parent


def make_small_taxonomy() -> dict:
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


def make_small_zones() -> dict:
    return {
        "zones": [
            {"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"},
            {"zone_id": "z2", "name": "Z2", "lat": 13.0, "long": 77.5, "density_tier": "medium"},
        ]
    }


def make_world_config(**overrides) -> dict:
    cfg = {"world_seed": 700, "window_days": 90}
    cfg.update(overrides)
    return cfg


def _build_customers(world_seed, zones, world_config, n=25):
    hidden = generate_hidden_customers(world_seed, n)
    return generate_observable_customers(hidden, world_seed, zones, world_config)


# ---------------------------------------------------------------------------
# Namespace constant
# ---------------------------------------------------------------------------

def test_task_gen_namespace_constant_is_5():
    assert TASK_GEN_SPAWN_KEY == (5,)


# ---------------------------------------------------------------------------
# F. RNG independence: heavy task-RNG consumption must not perturb
# worker/customer streams (namespaces 1-4), and vice versa.
# ---------------------------------------------------------------------------

def test_worker_and_customer_streams_unperturbed_by_task_generation():
    world_seed = 111
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    world_config = make_world_config(world_seed=world_seed)

    hidden_w_a = generate_hidden_workers(world_seed, 30, taxonomy)
    obs_w_a = generate_observable_workers(hidden_w_a, world_seed, taxonomy, zones, world_config)
    customers_a = _build_customers(world_seed, zones, world_config)

    # Heavily consume the task-generation namespace (5,...).
    hidden_tasks = generate_hidden_tasks(world_seed, 500, taxonomy)
    _ = generate_observable_tasks(hidden_tasks, world_seed, taxonomy, customers_a, world_config)

    hidden_w_b = generate_hidden_workers(world_seed, 30, taxonomy)
    obs_w_b = generate_observable_workers(hidden_w_b, world_seed, taxonomy, zones, world_config)
    customers_b = _build_customers(world_seed, zones, world_config)

    assert dataframes_logically_equal(hidden_w_a, hidden_w_b, primary_key="worker_id")
    assert dataframes_logically_equal(obs_w_a, obs_w_b, primary_key="worker_id")
    assert dataframes_logically_equal(customers_a, customers_b, primary_key="customer_id")


def test_task_streams_unperturbed_by_worker_or_customer_generation():
    world_seed = 222
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    world_config = make_world_config(world_seed=world_seed)
    customers = _build_customers(world_seed, zones, world_config)

    hidden_t_a = generate_hidden_tasks(world_seed, 60, taxonomy)
    obs_t_a = generate_observable_tasks(hidden_t_a, world_seed, taxonomy, customers, world_config)

    # Heavily consume worker (1,2) and customer (3,4) namespaces afterwards.
    _ = generate_hidden_workers(world_seed, 400, taxonomy)
    _ = _build_customers(world_seed, zones, world_config, n=400)

    hidden_t_b = generate_hidden_tasks(world_seed, 60, taxonomy)
    obs_t_b = generate_observable_tasks(hidden_t_b, world_seed, taxonomy, customers, world_config)

    assert dataframes_logically_equal(hidden_t_a, hidden_t_b, primary_key="task_id")
    assert dataframes_logically_equal(obs_t_a, obs_t_b, primary_key="task_id")


def test_task_hidden_stream_unperturbed_by_task_observable_emission_consumption():
    world_seed = 333
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    world_config = make_world_config(world_seed=world_seed)
    customers = _build_customers(world_seed, zones, world_config)

    hidden_a = generate_hidden_tasks(world_seed, 60, taxonomy)
    _ = generate_observable_tasks(hidden_a, world_seed, taxonomy, customers, world_config)
    hidden_b = generate_hidden_tasks(world_seed, 60, taxonomy)

    assert dataframes_logically_equal(hidden_a, hidden_b, primary_key="task_id")


def test_other_stage_consumption_does_not_perturb_task_stream():
    """
    Simulates "a later stage's parameters changed" (e.g. suitability-noise
    namespace (6,) consumption) and confirms it never perturbs task
    generation's own (5,) stream.
    """
    world_seed = 444
    taxonomy = make_small_taxonomy()

    hidden_a = generate_hidden_tasks(world_seed, 60, taxonomy)

    other_stage_seq = np.random.SeedSequence(entropy=world_seed, spawn_key=(6,))  # SUITABILITY_NOISE
    _ = np.random.default_rng(other_stage_seq).random(10000)

    hidden_b = generate_hidden_tasks(world_seed, 60, taxonomy)

    assert dataframes_logically_equal(hidden_a, hidden_b, primary_key="task_id")


# ---------------------------------------------------------------------------
# I. Reproducibility
# ---------------------------------------------------------------------------

def test_observable_task_reproducible_for_same_seed():
    world_seed = 42
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    world_config = make_world_config(world_seed=world_seed)
    customers = _build_customers(world_seed, zones, world_config)
    hidden_tasks = generate_hidden_tasks(world_seed, 60, taxonomy)

    df_a = generate_observable_tasks(hidden_tasks, world_seed, taxonomy, customers, world_config)
    df_b = generate_observable_tasks(hidden_tasks, world_seed, taxonomy, customers, world_config)
    assert dataframes_logically_equal(df_a, df_b, primary_key="task_id")


def test_different_seeds_produce_different_task_realizations():
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()

    customers_1 = _build_customers(1, zones, make_world_config(world_seed=1))
    customers_2 = _build_customers(2, zones, make_world_config(world_seed=2))
    hidden_1 = generate_hidden_tasks(1, 60, taxonomy)
    hidden_2 = generate_hidden_tasks(2, 60, taxonomy)
    obs_1 = generate_observable_tasks(hidden_1, 1, taxonomy, customers_1, make_world_config(world_seed=1))
    obs_2 = generate_observable_tasks(hidden_2, 2, taxonomy, customers_2, make_world_config(world_seed=2))

    assert not dataframes_logically_equal(hidden_1, hidden_2, primary_key="task_id")
    assert not dataframes_logically_equal(obs_1, obs_2, primary_key="task_id")


# ---------------------------------------------------------------------------
# Boundary: task_gen.py stays covered by the existing M0 leakage checker,
# and does not itself reference features/models/evaluation/demo.
# ---------------------------------------------------------------------------

def test_task_gen_does_not_reference_features_models_evaluation():
    source = (REPO_ROOT / "simulator" / "task_gen.py").read_text()
    for prefix in ("features", "models", "evaluation", "demo"):
        assert f"import {prefix}" not in source and f"from {prefix}" not in source


def test_task_gen_is_covered_by_the_existing_leakage_test():
    text = (REPO_ROOT / "tests" / "test_no_leakage_imports.py").read_text()
    assert '"simulator.task_gen"' in text
