"""
M1-B tests: RNG namespace correctness, cross-stage independence, and
reproducibility for observable worker emission + hidden/observable customer
generation (canonical-architecture.md Section 26), plus the
hidden/observable physical-separation invariant (Section 6).
"""

from pathlib import Path

import numpy as np
import pytest

from simulator.customer_gen import CUSTOMER_EMIT_SPAWN_KEY, generate_observable_customers
from simulator.hidden_state import (
    CUSTOMER_HIDDEN_SPAWN_KEY,
    generate_hidden_customers,
    generate_hidden_workers,
)
from simulator.persistence import (
    dataframes_logically_equal,
    hidden_worker_state_path,
    observable_workers_path,
    write_hidden_worker_state,
    write_observable_workers,
)
from simulator.worker_gen import WORKER_EMIT_SPAWN_KEY, generate_observable_workers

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
        "task_types": [{"task_type_id": "t1", "category_weights": {"plumbing": 1.0}}],
    }


def make_small_zones() -> dict:
    return {
        "zones": [
            {"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"},
            {"zone_id": "z2", "name": "Z2", "lat": 13.0, "long": 77.5, "density_tier": "medium"},
        ]
    }


def make_world_config(**overrides) -> dict:
    cfg = {"world_seed": 999, "window_days": 90}
    cfg.update(overrides)
    return cfg


# ---------------------------------------------------------------------------
# 21-23. Namespace constants correct
# ---------------------------------------------------------------------------

def test_worker_emit_namespace_is_2():
    assert WORKER_EMIT_SPAWN_KEY == (2,)


def test_customer_hidden_namespace_is_3():
    assert CUSTOMER_HIDDEN_SPAWN_KEY == (3,)


def test_customer_emit_namespace_is_4():
    assert CUSTOMER_EMIT_SPAWN_KEY == (4,)


# ---------------------------------------------------------------------------
# 24. Independence from a future stage's (task generation's) consumption
# ---------------------------------------------------------------------------

def test_worker_and_customer_streams_independent_of_task_gen_consumption():
    world_seed = 555
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    world_config = make_world_config(world_seed=world_seed)

    hidden_w_a = generate_hidden_workers(world_seed, 40, taxonomy)
    obs_w_a = generate_observable_workers(hidden_w_a, world_seed, taxonomy, zones, world_config)
    hidden_c_a = generate_hidden_customers(world_seed, 30)
    obs_c_a = generate_observable_customers(hidden_c_a, world_seed, zones, world_config)

    other_stage_seq = np.random.SeedSequence(entropy=world_seed, spawn_key=(5,))  # TASK_GEN
    _ = np.random.default_rng(other_stage_seq).random(10000)  # simulate a much larger n_tasks

    hidden_w_b = generate_hidden_workers(world_seed, 40, taxonomy)
    obs_w_b = generate_observable_workers(hidden_w_b, world_seed, taxonomy, zones, world_config)
    hidden_c_b = generate_hidden_customers(world_seed, 30)
    obs_c_b = generate_observable_customers(hidden_c_b, world_seed, zones, world_config)

    assert dataframes_logically_equal(hidden_w_a, hidden_w_b, primary_key="worker_id")
    assert dataframes_logically_equal(obs_w_a, obs_w_b, primary_key="worker_id")
    assert dataframes_logically_equal(hidden_c_a, hidden_c_b, primary_key="customer_id")
    assert dataframes_logically_equal(obs_c_a, obs_c_b, primary_key="customer_id")


# ---------------------------------------------------------------------------
# 25. Worker hidden unaffected by observable emission's own consumption
# ---------------------------------------------------------------------------

def test_worker_hidden_unaffected_by_observable_emission_consumption():
    world_seed = 77
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    world_config = make_world_config(world_seed=world_seed)

    hidden_a = generate_hidden_workers(world_seed, 50, taxonomy)
    _ = generate_observable_workers(hidden_a, world_seed, taxonomy, zones, world_config)  # heavy (2,) draw
    hidden_b = generate_hidden_workers(world_seed, 50, taxonomy)

    assert dataframes_logically_equal(hidden_a, hidden_b, primary_key="worker_id")


# ---------------------------------------------------------------------------
# 26. Customer hidden unaffected by customer observable emission's consumption
# ---------------------------------------------------------------------------

def test_customer_hidden_unaffected_by_observable_emission_consumption():
    world_seed = 88
    zones = make_small_zones()
    world_config = make_world_config(world_seed=world_seed)

    hidden_a = generate_hidden_customers(world_seed, 40)
    _ = generate_observable_customers(hidden_a, world_seed, zones, world_config)  # heavy (4,) draw
    hidden_b = generate_hidden_customers(world_seed, 40)

    assert dataframes_logically_equal(hidden_a, hidden_b, primary_key="customer_id")


# ---------------------------------------------------------------------------
# 27-29. Reproducibility for same seed
# ---------------------------------------------------------------------------

def test_observable_worker_reproducible_for_same_seed():
    world_seed = 42
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    world_config = make_world_config(world_seed=world_seed)
    hidden = generate_hidden_workers(world_seed, 50, taxonomy)

    df_a = generate_observable_workers(hidden, world_seed, taxonomy, zones, world_config)
    df_b = generate_observable_workers(hidden, world_seed, taxonomy, zones, world_config)
    assert dataframes_logically_equal(df_a, df_b, primary_key="worker_id")


def test_hidden_customer_reproducible_for_same_seed():
    df_a = generate_hidden_customers(world_seed=42, n_customers=50)
    df_b = generate_hidden_customers(world_seed=42, n_customers=50)
    assert dataframes_logically_equal(df_a, df_b, primary_key="customer_id")


def test_observable_customer_reproducible_for_same_seed():
    world_seed = 42
    zones = make_small_zones()
    world_config = make_world_config(world_seed=world_seed)
    hidden = generate_hidden_customers(world_seed, 50)

    df_a = generate_observable_customers(hidden, world_seed, zones, world_config)
    df_b = generate_observable_customers(hidden, world_seed, zones, world_config)
    assert dataframes_logically_equal(df_a, df_b, primary_key="customer_id")


# ---------------------------------------------------------------------------
# 30. Different seeds -> different populations
# ---------------------------------------------------------------------------

def test_different_seeds_produce_different_worker_and_customer_populations():
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()

    hidden_w_1 = generate_hidden_workers(1, 50, taxonomy)
    hidden_w_2 = generate_hidden_workers(2, 50, taxonomy)
    obs_w_1 = generate_observable_workers(hidden_w_1, 1, taxonomy, zones, make_world_config(world_seed=1))
    obs_w_2 = generate_observable_workers(hidden_w_2, 2, taxonomy, zones, make_world_config(world_seed=2))
    assert not dataframes_logically_equal(obs_w_1, obs_w_2, primary_key="worker_id")

    hidden_c_1 = generate_hidden_customers(1, 50)
    hidden_c_2 = generate_hidden_customers(2, 50)
    assert not dataframes_logically_equal(hidden_c_1, hidden_c_2, primary_key="customer_id")

    obs_c_1 = generate_observable_customers(hidden_c_1, 1, zones, make_world_config(world_seed=1))
    obs_c_2 = generate_observable_customers(hidden_c_2, 2, zones, make_world_config(world_seed=2))
    assert not dataframes_logically_equal(obs_c_1, obs_c_2, primary_key="customer_id")


# ---------------------------------------------------------------------------
# 31. Hidden/observable physical separation
# ---------------------------------------------------------------------------

def test_hidden_and_observable_worker_outputs_are_written_to_physically_separate_directories(tmp_path):
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    world_config = make_world_config()
    world_id = "test_world"

    hidden = generate_hidden_workers(999, 10, taxonomy)
    obs = generate_observable_workers(hidden, 999, taxonomy, zones, world_config)

    ground_truth_root = tmp_path / "ground_truth"
    observable_root = tmp_path / "observable"
    write_hidden_worker_state(hidden, world_id, ground_truth_root=ground_truth_root)
    write_observable_workers(obs, world_id, observable_root=observable_root)

    hidden_path = hidden_worker_state_path(world_id, ground_truth_root)
    observable_path = observable_workers_path(world_id, observable_root)

    assert hidden_path.exists() and observable_path.exists()
    assert str(ground_truth_root) not in str(observable_path)
    assert str(observable_root) not in str(hidden_path)


# ---------------------------------------------------------------------------
# 32-33. Boundary: observable generation stays free of features/models/eval,
# and the existing M0 leakage checker already covers the new modules.
# ---------------------------------------------------------------------------

def test_worker_and_customer_gen_source_does_not_reference_features_models_evaluation():
    forbidden_prefixes = ("features", "models", "evaluation", "demo")
    for relative in ("simulator/worker_gen.py", "simulator/customer_gen.py"):
        source = (REPO_ROOT / relative).read_text()
        for prefix in forbidden_prefixes:
            assert f"import {prefix}" not in source and f"from {prefix}" not in source, (
                f"{relative} appears to reference {prefix!r}"
            )


def test_worker_and_customer_gen_are_covered_by_the_existing_leakage_test():
    """
    worker_gen.py/customer_gen.py must already be members of the M0 leakage
    checker's forbidden-module set (tests/test_no_leakage_imports.py), so
    features/models/demo/evaluation importing them is caught by the existing
    test without needing a second forbidden-module list here.
    """
    text = (REPO_ROOT / "tests" / "test_no_leakage_imports.py").read_text()
    assert '"simulator.worker_gen"' in text
    assert '"simulator.customer_gen"' in text
