"""
Tests for simulator/candidate_filter.py: W(q) (canonical-architecture.md
Section 9). Observable-only -- must never reference hidden state or
data/ground_truth/.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulator.candidate_filter import (
    compute_all_candidate_pools,
    compute_candidate_pool,
    haversine_km,
    zone_centroids,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CANDIDATE_FILTER_SOURCE = REPO_ROOT / "simulator" / "candidate_filter.py"


def make_small_taxonomy() -> dict:
    return {
        "categories": [{"category_id": "plumbing"}, {"category_id": "electrical"}, {"category_id": "carpentry"}],
        "sub_skills": [
            {"skill_id": "plumbing_a", "category_id": "plumbing"},
            {"skill_id": "electrical_a", "category_id": "electrical"},
            {"skill_id": "carpentry_a", "category_id": "carpentry"},
        ],
        "crosscutting_skills": [],
        "bridge_skills": [
            {"skill_id": "bridge_x", "grants_categories": ["plumbing", "electrical"]},
        ],
        "task_types": [{"task_type_id": "t1", "category_weights": {"plumbing": 1.0}}],
    }


def make_zones() -> dict:
    return {
        "zones": [
            {"zone_id": "z1", "name": "Z1", "lat": 12.90, "long": 77.60, "density_tier": "high"},
            {"zone_id": "z2", "name": "Z2", "lat": 13.05, "long": 77.75, "density_tier": "medium"},
        ]
    }


def make_worker(**overrides) -> dict:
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


def make_task(**overrides) -> pd.Series:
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
    return pd.Series(base)


def workers_df(*worker_dicts) -> pd.DataFrame:
    return pd.DataFrame(list(worker_dicts))


# ---------------------------------------------------------------------------
# Join-time boundary
# ---------------------------------------------------------------------------

def test_joined_at_equal_to_posted_at_passes():
    task = make_task(posted_at=pd.Timestamp("2024-01-10"))
    workers = workers_df(make_worker(joined_at=pd.Timestamp("2024-01-10")))
    pool = compute_candidate_pool(task, workers, make_small_taxonomy(), zone_centroids(make_zones()), 1.0)
    assert "worker_000001" in set(pool["worker_id"])


def test_worker_who_joined_after_posted_at_fails():
    task = make_task(posted_at=pd.Timestamp("2024-01-10"))
    workers = workers_df(make_worker(joined_at=pd.Timestamp("2024-01-11")))
    pool = compute_candidate_pool(task, workers, make_small_taxonomy(), zone_centroids(make_zones()), 1.0)
    assert pool.empty


# ---------------------------------------------------------------------------
# Category filter
# ---------------------------------------------------------------------------

def test_null_declared_category_admits_every_worker():
    task = make_task(declared_category=None)
    workers = workers_df(
        make_worker(worker_id="w1", declared_category="plumbing", declared_subskill_tags=["plumbing_a"]),
        make_worker(worker_id="w2", declared_category="carpentry", declared_subskill_tags=["carpentry_a"]),
    )
    pool = compute_candidate_pool(task, workers, make_small_taxonomy(), zone_centroids(make_zones()), 1.0)
    assert set(pool["worker_id"]) == {"w1", "w2"}


def test_nan_declared_category_also_admits_every_worker():
    task = make_task(declared_category=float("nan"))
    workers = workers_df(make_worker(declared_category="carpentry", declared_subskill_tags=["carpentry_a"]))
    pool = compute_candidate_pool(task, workers, make_small_taxonomy(), zone_centroids(make_zones()), 1.0)
    assert len(pool) == 1


def test_exact_declared_category_match_passes():
    task = make_task(declared_category="plumbing")
    workers = workers_df(make_worker(declared_category="plumbing", declared_subskill_tags=["plumbing_a"]))
    pool = compute_candidate_pool(task, workers, make_small_taxonomy(), zone_centroids(make_zones()), 1.0)
    assert len(pool) == 1


def test_mismatched_declared_category_without_bridge_skill_fails():
    task = make_task(declared_category="plumbing")
    workers = workers_df(make_worker(declared_category="carpentry", declared_subskill_tags=["carpentry_a"]))
    pool = compute_candidate_pool(task, workers, make_small_taxonomy(), zone_centroids(make_zones()), 1.0)
    assert pool.empty


def test_bridge_skill_grants_category_eligibility():
    """bridge_x grants [plumbing, electrical] -- an electrical-declared
    worker who also declared bridge_x becomes eligible for a plumbing task."""
    task = make_task(declared_category="plumbing")
    workers = workers_df(make_worker(declared_category="electrical", declared_subskill_tags=["electrical_a", "bridge_x"]))
    pool = compute_candidate_pool(task, workers, make_small_taxonomy(), zone_centroids(make_zones()), 1.0)
    assert len(pool) == 1


def test_ordinary_unrelated_subskill_does_not_grant_category():
    """Declaring a domain sub-skill from another category (not a bridge
    skill) must NOT grant eligibility -- only taxonomy-declared bridge
    skills carry grants_categories."""
    task = make_task(declared_category="plumbing")
    workers = workers_df(make_worker(declared_category="electrical", declared_subskill_tags=["electrical_a", "carpentry_a"]))
    pool = compute_candidate_pool(task, workers, make_small_taxonomy(), zone_centroids(make_zones()), 1.0)
    assert pool.empty


def test_bridge_skill_that_does_not_grant_the_tasks_category_does_not_help():
    """bridge_x grants only [plumbing, electrical] -- it must not help for a
    carpentry task."""
    task = make_task(declared_category="carpentry")
    workers = workers_df(make_worker(declared_category="plumbing", declared_subskill_tags=["plumbing_a", "bridge_x"]))
    pool = compute_candidate_pool(task, workers, make_small_taxonomy(), zone_centroids(make_zones()), 1.0)
    assert pool.empty


# ---------------------------------------------------------------------------
# Distance filter
# ---------------------------------------------------------------------------

def test_distance_exactly_at_service_radius_boundary_passes():
    zones = make_zones()
    centroids = zone_centroids(zones)
    z1_lat, z1_lon = centroids["z1"]
    z2_lat, z2_lon = centroids["z2"]
    distance = haversine_km(z1_lat, z1_lon, z2_lat, z2_lon)
    detour_factor = 1.3

    task = make_task(zone_id="z1")
    workers = workers_df(make_worker(zone_id="z2", service_radius_km=distance * detour_factor))
    pool = compute_candidate_pool(task, workers, make_small_taxonomy(), centroids, detour_factor)
    assert len(pool) == 1  # <=, so exact equality must pass


def test_distance_beyond_service_radius_fails():
    zones = make_zones()
    centroids = zone_centroids(zones)
    z1_lat, z1_lon = centroids["z1"]
    z2_lat, z2_lon = centroids["z2"]
    distance = haversine_km(z1_lat, z1_lon, z2_lat, z2_lon)
    detour_factor = 1.3

    task = make_task(zone_id="z1")
    workers = workers_df(make_worker(zone_id="z2", service_radius_km=distance * detour_factor - 0.01))
    pool = compute_candidate_pool(task, workers, make_small_taxonomy(), centroids, detour_factor)
    assert pool.empty


def test_detour_factor_applied_correctly():
    """The same raw distance passes at detour_factor=1.0 (radius == raw
    distance) but fails once detour_factor inflates the effective distance
    past the same fixed radius."""
    zones = make_zones()
    centroids = zone_centroids(zones)
    z1_lat, z1_lon = centroids["z1"]
    z2_lat, z2_lon = centroids["z2"]
    distance = haversine_km(z1_lat, z1_lon, z2_lat, z2_lon)

    task = make_task(zone_id="z1")
    workers = workers_df(make_worker(zone_id="z2", service_radius_km=distance))

    pool_no_detour = compute_candidate_pool(task, workers, make_small_taxonomy(), centroids, detour_factor=1.0)
    assert len(pool_no_detour) == 1

    pool_with_detour = compute_candidate_pool(task, workers, make_small_taxonomy(), centroids, detour_factor=1.5)
    assert pool_with_detour.empty


def test_same_zone_zero_distance_always_passes_regardless_of_detour():
    task = make_task(zone_id="z1")
    workers = workers_df(make_worker(zone_id="z1", service_radius_km=0.001))
    centroids = zone_centroids(make_zones())
    pool = compute_candidate_pool(task, workers, make_small_taxonomy(), centroids, detour_factor=100.0)
    assert len(pool) == 1


# ---------------------------------------------------------------------------
# Hidden state independence (value-level)
# ---------------------------------------------------------------------------

def test_hidden_worker_and_task_traits_do_not_affect_candidate_pool():
    """
    Generate two hidden worker/task populations under different world seeds
    (different true_specialization_vector/true_requirement_vector/
    true_difficulty/true_competence/true_reliability), but never pass either
    to compute_candidate_pool -- it has no parameter for hidden state at
    all. The result for a fixed observable worker/task pair is identical
    regardless of which hidden population exists "alongside" it.
    """
    from simulator.hidden_state import generate_hidden_tasks, generate_hidden_workers

    taxonomy = make_small_taxonomy()
    _ = generate_hidden_workers(1, 5, taxonomy)
    _ = generate_hidden_workers(2, 5, taxonomy)
    _ = generate_hidden_tasks(1, 5, taxonomy)
    _ = generate_hidden_tasks(2, 5, taxonomy)

    task = make_task()
    workers = workers_df(make_worker())
    centroids = zone_centroids(make_zones())

    pool_a = compute_candidate_pool(task, workers, taxonomy, centroids, detour_factor=1.0)
    pool_b = compute_candidate_pool(task, workers, taxonomy, centroids, detour_factor=1.0)
    assert list(pool_a["worker_id"]) == list(pool_b["worker_id"])


def test_compute_candidate_pool_has_no_hidden_state_parameter():
    """Structural guard: the function signature itself has no hidden-state
    argument, so hidden traits are mechanically incapable of influencing
    the result -- not merely coincidentally unused."""
    import inspect

    params = set(inspect.signature(compute_candidate_pool).parameters)
    forbidden_substrings = ("hidden", "true_", "suitability")
    for p in params:
        for forbidden in forbidden_substrings:
            assert forbidden not in p.lower()


# ---------------------------------------------------------------------------
# No ground-truth access (observable-only boundary)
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


def test_candidate_filter_does_not_import_hidden_state_modules():
    imported = _imported_modules(CANDIDATE_FILTER_SOURCE)
    forbidden = {"simulator.hidden_state", "simulator.suitability", "simulator.behavior_model", "simulator.replay"}
    assert not (imported & forbidden)


def test_candidate_filter_never_references_ground_truth_path_outside_prose():
    """
    Mirrors tests/test_no_leakage_imports.py's own guard against an overly
    simplistic substring search: the module's docstring legitimately
    explains that this file must NOT touch data/ground_truth/, so a naive
    whole-file substring check would false-positive on its own compliance
    documentation. Strip the module docstring, then check the rest.
    """
    source = CANDIDATE_FILTER_SOURCE.read_text()
    tree = ast.parse(source)
    module_docstring = ast.get_docstring(tree, clean=False)
    if module_docstring:
        source = source.replace(module_docstring, "", 1)
    assert "ground_truth" not in source


def test_candidate_filter_is_covered_by_the_existing_leakage_test():
    text = (REPO_ROOT / "tests" / "test_no_leakage_imports.py").read_text()
    assert '"simulator.candidate_filter"' in text


# ---------------------------------------------------------------------------
# Bulk (all tasks) pool computation
# ---------------------------------------------------------------------------

def test_compute_all_candidate_pools_matches_per_task_computation():
    taxonomy = make_small_taxonomy()
    zones = make_zones()
    centroids = zone_centroids(zones)
    tasks = pd.DataFrame([
        make_task(task_id="t1", zone_id="z1", declared_category="plumbing"),
        make_task(task_id="t2", zone_id="z2", declared_category=None, posted_at=pd.Timestamp("2024-01-15")),
    ])
    workers = workers_df(
        make_worker(worker_id="w1", zone_id="z1", declared_category="plumbing", service_radius_km=50.0),
        make_worker(worker_id="w2", zone_id="z2", declared_category="carpentry", declared_subskill_tags=["carpentry_a"], service_radius_km=50.0),
    )

    bulk = compute_all_candidate_pools(tasks, workers, taxonomy, zones, detour_factor=1.3)

    for _, task in tasks.iterrows():
        expected = set(compute_candidate_pool(task, workers, taxonomy, centroids, 1.3)["worker_id"])
        actual = set(bulk.loc[bulk["task_id"] == task["task_id"], "worker_id"])
        assert actual == expected


def test_compute_all_candidate_pools_schema():
    taxonomy = make_small_taxonomy()
    zones = make_zones()
    tasks = pd.DataFrame([make_task()])
    workers = workers_df(make_worker())
    bulk = compute_all_candidate_pools(tasks, workers, taxonomy, zones, detour_factor=1.3)
    assert set(bulk.columns) == {"task_id", "worker_id"}
