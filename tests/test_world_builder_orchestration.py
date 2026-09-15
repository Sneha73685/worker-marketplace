"""
M1-D tests: build_world() orchestration (canonical-architecture.md Section 8,
worker/customer/task portion), tying M1-A/B/C's generation functions
together and persisting the full M1 artifact set (Section 30's M1 row).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulator.config_loader import load_and_validate_taxonomy, load_and_validate_zones
from simulator.hidden_state import generate_hidden_workers
from simulator.persistence import (
    behavior_draws_path,
    dataframes_logically_equal,
    hidden_customer_state_path,
    hidden_task_state_path,
    hidden_worker_state_path,
    interactions_path,
    observable_customers_path,
    observable_tasks_path,
    observable_workers_path,
    split_assignment_path,
    suitability_path,
    world_meta_path,
)
from simulator.world_builder import build_world, compute_world_id

REPO_ROOT = Path(__file__).resolve().parent.parent

HIDDEN_WORKER_ONLY_FIELDS = {"true_specialization_vector", "true_competence", "true_reliability", "bio_quality_noise"}
HIDDEN_CUSTOMER_ONLY_FIELDS = {"customer_type", "price_sensitivity", "trust_sensitivity", "comparison_thoroughness"}
HIDDEN_TASK_ONLY_FIELDS = {"true_task_type", "true_requirement_vector", "true_difficulty"}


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
    cfg = {
        "world_seed": 800, "n_workers": 40, "n_customers": 25, "n_tasks": 150,
        "window_days": 90, "detour_factor": 1.3,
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


# ---------------------------------------------------------------------------
# Return value / persisted artifacts
# ---------------------------------------------------------------------------

def test_build_world_returns_all_expected_tables(tmp_path):
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    world_config = make_world_config()

    result = build_world(world_config["world_seed"], world_config, taxonomy, zones, **_roots(tmp_path))

    expected_keys = {
        "world_id", "hidden_workers", "observable_workers", "hidden_customers",
        "observable_customers", "hidden_tasks", "observable_tasks",
        "split_assignment", "world_meta", "suitability",
        "exposure", "interactions", "behavior_draws",
    }
    assert set(result.keys()) == expected_keys
    assert len(result["observable_workers"]) == world_config["n_workers"]
    assert len(result["observable_customers"]) == world_config["n_customers"]
    assert len(result["observable_tasks"]) == world_config["n_tasks"]


def test_build_world_persists_every_m1_artifact_to_the_correct_location(tmp_path):
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    world_config = make_world_config()
    roots = _roots(tmp_path)

    result = build_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)
    world_id = result["world_id"]

    expected_paths = [
        hidden_worker_state_path(world_id, roots["ground_truth_root"]),
        observable_workers_path(world_id, roots["observable_root"]),
        hidden_customer_state_path(world_id, roots["ground_truth_root"]),
        observable_customers_path(world_id, roots["observable_root"]),
        hidden_task_state_path(world_id, roots["ground_truth_root"]),
        observable_tasks_path(world_id, roots["observable_root"]),
        split_assignment_path(world_id, roots["observable_root"]),
        world_meta_path(world_id, roots["cache_root"]),
        suitability_path(world_id, roots["ground_truth_root"]),
        interactions_path(world_id, roots["observable_root"]),
        behavior_draws_path(world_id, roots["ground_truth_root"]),
    ]
    for path in expected_paths:
        assert path.exists(), f"missing artifact: {path}"


def test_build_world_world_id_matches_compute_world_id(tmp_path):
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    world_config = make_world_config()

    result = build_world(world_config["world_seed"], world_config, taxonomy, zones, **_roots(tmp_path))
    expected_world_id = compute_world_id(world_config["world_seed"], world_config, taxonomy, zones)
    assert result["world_id"] == expected_world_id
    assert result["world_meta"]["config_hash"] == expected_world_id


# ---------------------------------------------------------------------------
# Hidden/observable separation preserved end-to-end
# ---------------------------------------------------------------------------

def test_observable_tables_contain_no_hidden_fields(tmp_path):
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    world_config = make_world_config()

    result = build_world(world_config["world_seed"], world_config, taxonomy, zones, **_roots(tmp_path))

    assert not (set(result["observable_workers"].columns) & HIDDEN_WORKER_ONLY_FIELDS)
    assert not (set(result["observable_customers"].columns) & HIDDEN_CUSTOMER_ONLY_FIELDS)
    assert not (set(result["observable_tasks"].columns) & HIDDEN_TASK_ONLY_FIELDS)


def test_hidden_and_observable_artifacts_are_physically_separate(tmp_path):
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    world_config = make_world_config()
    roots = _roots(tmp_path)

    build_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)

    assert str(roots["ground_truth_root"]) not in str(roots["observable_root"])
    assert str(roots["observable_root"]) not in str(roots["ground_truth_root"])
    ground_truth_files = list(roots["ground_truth_root"].rglob("*.parquet"))
    observable_files = list(roots["observable_root"].rglob("*.parquet"))
    assert len(ground_truth_files) == 5  # workers, customers, tasks hidden state, suitability, behavior_draws
    assert len(observable_files) == 5  # workers, customers, tasks, split, interactions


# ---------------------------------------------------------------------------
# RNG independence: build_world's own construction must not perturb any
# per-stage output relative to calling the generation functions directly.
# ---------------------------------------------------------------------------

def test_build_world_worker_hidden_output_matches_calling_the_stage_function_directly(tmp_path):
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    world_config = make_world_config()

    result = build_world(world_config["world_seed"], world_config, taxonomy, zones, **_roots(tmp_path))
    direct = generate_hidden_workers(world_config["world_seed"], world_config["n_workers"], taxonomy)

    assert dataframes_logically_equal(result["hidden_workers"], direct, primary_key="worker_id")


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def test_build_world_reproducible_for_same_seed_and_config(tmp_path):
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    world_config = make_world_config()

    result_a = build_world(
        world_config["world_seed"], world_config, taxonomy, zones,
        ground_truth_root=tmp_path / "a" / "ground_truth",
        observable_root=tmp_path / "a" / "observable",
        cache_root=tmp_path / "a" / "cache",
    )
    result_b = build_world(
        world_config["world_seed"], world_config, taxonomy, zones,
        ground_truth_root=tmp_path / "b" / "ground_truth",
        observable_root=tmp_path / "b" / "observable",
        cache_root=tmp_path / "b" / "cache",
    )

    assert result_a["world_id"] == result_b["world_id"]
    for key, primary_key in [
        ("hidden_workers", "worker_id"), ("observable_workers", "worker_id"),
        ("hidden_customers", "customer_id"), ("observable_customers", "customer_id"),
        ("hidden_tasks", "task_id"), ("observable_tasks", "task_id"),
        ("split_assignment", "task_id"),
        ("suitability", ["task_id", "worker_id"]),
        ("exposure", ["task_id", "worker_id"]),
        ("interactions", ["task_id", "worker_id"]),
        ("behavior_draws", ["task_id", "worker_id", "stage"]),
    ]:
        assert dataframes_logically_equal(result_a[key], result_b[key], primary_key=primary_key), key

    # world_meta's content-derived fields match; generation_timestamp legitimately differs.
    assert result_a["world_meta"]["config_hash"] == result_b["world_meta"]["config_hash"]
    assert result_a["world_meta"]["world_seed"] == result_b["world_meta"]["world_seed"]


def test_build_world_different_seed_produces_different_world(tmp_path):
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()

    result_1 = build_world(
        1, make_world_config(world_seed=1), taxonomy, zones,
        ground_truth_root=tmp_path / "s1" / "ground_truth",
        observable_root=tmp_path / "s1" / "observable",
        cache_root=tmp_path / "s1" / "cache",
    )
    result_2 = build_world(
        2, make_world_config(world_seed=2), taxonomy, zones,
        ground_truth_root=tmp_path / "s2" / "ground_truth",
        observable_root=tmp_path / "s2" / "observable",
        cache_root=tmp_path / "s2" / "cache",
    )

    assert result_1["world_id"] != result_2["world_id"]
    assert not dataframes_logically_equal(
        result_1["observable_workers"], result_2["observable_workers"], primary_key="worker_id"
    )


# ---------------------------------------------------------------------------
# M14 Worker Capacity & Availability -- opt-in, backward-compatible branch
# ---------------------------------------------------------------------------

def test_build_world_worker_capacity_absent_or_disabled_never_calls_the_new_module(tmp_path, monkeypatch):
    """The real backward-compatibility guarantee: when worker_capacity is
    absent, or present with enabled=False, build_world's disabled branch
    must never even import/call generate_marketplace_with_capacity -- the
    exact original generate_exposure + generate_behavior call sequence
    runs untouched. (A cross-config output-equality test would be invalid
    here: world_id is a hash of the FULL config dict per compute_world_id,
    so merely adding an explicit worker_capacity={"enabled": False} block
    legitimately changes world_id -- and therefore the suitability noise
    term seeded from it -- even though the capacity mechanism itself never
    runs. That is intentional cache-invalidation behavior, not something
    to assert equal.)"""
    import simulator.worker_capacity as worker_capacity_module

    called = {"count": 0}
    original = worker_capacity_module.generate_marketplace_with_capacity

    def _spy(*args, **kwargs):
        called["count"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(worker_capacity_module, "generate_marketplace_with_capacity", _spy)

    taxonomy = make_small_taxonomy()
    zones = make_small_zones()

    absent = make_world_config()
    assert "worker_capacity" not in absent
    build_world(absent["world_seed"], absent, taxonomy, zones, **_roots(tmp_path / "absent"))
    assert called["count"] == 0

    explicit_disabled = make_world_config(worker_capacity={"enabled": False})
    build_world(explicit_disabled["world_seed"], explicit_disabled, taxonomy, zones, **_roots(tmp_path / "disabled"))
    assert called["count"] == 0

    enabled = make_world_config(worker_capacity={"enabled": True, "min": 1, "max": 2})
    build_world(enabled["world_seed"], enabled, taxonomy, zones, **_roots(tmp_path / "enabled"))
    assert called["count"] == 1


def test_build_world_capacity_enabled_produces_a_distinct_world_id(tmp_path):
    """Requirement: an availability-enabled config must produce a
    DIFFERENT world_id than the disabled/absent equivalent (same seed) --
    verified via the existing, unmodified compute_world_id hash, never a
    new world-identity algorithm."""
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    disabled_cfg = make_world_config()
    enabled_cfg = make_world_config(worker_capacity={"enabled": True, "min": 1, "max": 2})

    disabled_id = compute_world_id(disabled_cfg["world_seed"], disabled_cfg, taxonomy, zones)
    enabled_id = compute_world_id(enabled_cfg["world_seed"], enabled_cfg, taxonomy, zones)
    assert disabled_id != enabled_id


def test_build_world_capacity_enabled_is_reproducible(tmp_path):
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    world_config = make_world_config(worker_capacity={"enabled": True, "min": 1, "max": 2, "commitment_duration_days": 2})

    result_a = build_world(
        world_config["world_seed"], world_config, taxonomy, zones,
        ground_truth_root=tmp_path / "a" / "ground_truth", observable_root=tmp_path / "a" / "observable",
        cache_root=tmp_path / "a" / "cache",
    )
    result_b = build_world(
        world_config["world_seed"], world_config, taxonomy, zones,
        ground_truth_root=tmp_path / "b" / "ground_truth", observable_root=tmp_path / "b" / "observable",
        cache_root=tmp_path / "b" / "cache",
    )

    assert result_a["world_id"] == result_b["world_id"]
    for key, primary_key in [
        ("observable_workers", "worker_id"), ("observable_tasks", "task_id"),
        ("suitability", ["task_id", "worker_id"]), ("exposure", ["task_id", "worker_id"]),
        ("interactions", ["task_id", "worker_id"]), ("behavior_draws", ["task_id", "worker_id", "stage"]),
    ]:
        assert dataframes_logically_equal(result_a[key], result_b[key], primary_key=primary_key), key


def test_build_world_capacity_enabled_returns_same_table_shape_as_disabled(tmp_path):
    """The enabled path's return-dict must have the exact same keys as the
    disabled path -- verified directly against test_build_world_returns_
    all_expected_tables's own expected-keys set."""
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    world_config = make_world_config(worker_capacity={"enabled": True, "min": 1, "max": 2})

    result = build_world(world_config["world_seed"], world_config, taxonomy, zones, **_roots(tmp_path))
    expected_keys = {
        "world_id", "hidden_workers", "observable_workers", "hidden_customers",
        "observable_customers", "hidden_tasks", "observable_tasks",
        "split_assignment", "world_meta", "suitability",
        "exposure", "interactions", "behavior_draws",
    }
    assert set(result.keys()) == expected_keys
    assert len(result["interactions"]) == len(result["exposure"])


def test_build_world_capacity_enabled_never_exceeds_capacity_for_any_worker(tmp_path):
    """A global, world-scale invariant check: at no point should a single
    worker be BOOKED for more overlapping tasks than the smallest possible
    capacity (min) could ever allow, i.e. every worker's own recorded
    bookings, sorted by booked_at, never have MORE than `max` mutually
    overlapping [booked_at, booked_at + duration) windows -- a coarse but
    real end-to-end sanity check on the whole generated world, not just
    the unit-level CapacityState tests."""
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    duration_days = 2
    world_config = make_world_config(
        n_workers=15, n_tasks=120,
        worker_capacity={"enabled": True, "min": 1, "max": 1, "commitment_duration_days": duration_days},
    )
    result = build_world(world_config["world_seed"], world_config, taxonomy, zones, **_roots(tmp_path))
    interactions = result["interactions"]
    bookings = interactions[interactions["funnel_depth"] >= 3].sort_values("booked_at")

    duration = pd.Timedelta(days=duration_days)
    for worker_id, group in bookings.groupby("worker_id"):
        booked_ats = group["booked_at"].tolist()
        for i in range(len(booked_ats) - 1):
            # capacity=1 for EVERY worker -- consecutive bookings for the
            # SAME worker must never overlap at all.
            assert booked_ats[i] + duration <= booked_ats[i + 1], (
                f"worker {worker_id!r} has overlapping bookings at capacity=1: "
                f"{booked_ats[i]} + {duration} > {booked_ats[i + 1]}"
            )


# ---------------------------------------------------------------------------
# Import boundary
# ---------------------------------------------------------------------------

def test_world_builder_does_not_reference_features_models_evaluation():
    source = (REPO_ROOT / "simulator" / "world_builder.py").read_text()
    for prefix in ("features", "models", "evaluation", "demo"):
        assert f"import {prefix}" not in source and f"from {prefix}" not in source


def test_world_builder_is_covered_by_the_existing_leakage_test():
    text = (REPO_ROOT / "tests" / "test_no_leakage_imports.py").read_text()
    assert '"simulator.world_builder"' in text


# ---------------------------------------------------------------------------
# Real config integration
# ---------------------------------------------------------------------------

def test_real_taxonomy_and_zones_end_to_end(project_root, tmp_path):
    taxonomy = load_and_validate_taxonomy(project_root / "config" / "taxonomy.yaml")
    zones = load_and_validate_zones(project_root / "config" / "zones.yaml")
    world_config = {
        "world_seed": 950, "n_workers": 100, "n_customers": 60, "n_tasks": 500,
        "window_days": 90, "detour_factor": 1.3,
        "exposure_top_n": 5, "baseline_policy_epsilon": 0.15,
    }

    result = build_world(950, world_config, taxonomy, zones, **_roots(tmp_path))

    assert len(result["observable_workers"]) == 100
    assert len(result["observable_tasks"]) == 500
    assert len(result["split_assignment"]) == 500
    assert len(result["suitability"]) > 0
    assert set(result["suitability"]["task_id"]).issubset(set(result["observable_tasks"]["task_id"]))

    assert len(result["interactions"]) > 0
    assert len(result["interactions"]) == len(result["exposure"])
    assert set(result["interactions"]["task_id"]).issubset(set(result["observable_tasks"]["task_id"]))
    assert result["interactions"].groupby("task_id")["funnel_depth"].apply(lambda s: (s >= 3).sum() <= 1).all()

    joined_by_customer = result["observable_customers"].set_index("customer_id")["joined_at"]
    joined_at_for_task = result["observable_tasks"]["customer_id"].map(joined_by_customer)
    assert (result["observable_tasks"]["posted_at"] >= joined_at_for_task).all()

    counts = result["split_assignment"]["split_name"].value_counts(normalize=True)
    assert counts["train"] == pytest.approx(0.6, abs=0.02)


def test_no_exposure_only_parquet_is_ever_persisted(tmp_path):
    """Section 18 of the behavior-cascade milestone: exposure is an
    intermediate in-memory artifact only -- no exposure.parquet file is
    ever written, under either store root."""
    taxonomy = make_small_taxonomy()
    zones = make_small_zones()
    world_config = make_world_config()
    roots = _roots(tmp_path)

    build_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)

    all_files = list(roots["ground_truth_root"].rglob("*.parquet")) + list(roots["observable_root"].rglob("*.parquet"))
    assert not any("exposure" in f.name for f in all_files)
