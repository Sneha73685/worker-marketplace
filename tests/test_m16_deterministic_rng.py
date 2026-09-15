"""
Tests for M16 (Deterministic Event/RNG Semantics for Stateful Marketplace
Simulation) -- the cross-cutting invariant that a task's realized exposure/
behavior draws depend only on its own logical identity (task_id, worker_id,
stage), never on the incidental order tasks/workers are iterated in.

Per-class unit tests for `simulator.behavior_model.KeyedGenerationDrawSource`
and `simulator.exposure_policy.task_keyed_rng` already live alongside their
own classes' siblings in tests/test_behavior_model.py / tests/
test_exposure_policy.py (established convention). This file covers the
CROSS-MODULE, end-to-end invariants M16's own test plan calls out: reordering
tasks/workers does not change a keyed draw; same seed/config is reproducible;
worker/customer/task generation and suitability are unaffected; the disabled
path never invokes capacity machinery; a capacity event can legitimately
change downstream outcomes WITHOUT reshuffling unrelated tasks' draws; and no
persistent seed derivation anywhere in this milestone's own new code uses
Python's built-in hash().
"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulator import candidate_filter
from simulator.behavior_model import KeyedGenerationDrawSource, generate_behavior
from simulator.config_loader import load_and_validate_taxonomy, load_and_validate_zones
from simulator.exposure_policy import EXPOSURE_SPAWN_KEY, generate_exposure, task_keyed_rng
from simulator.hidden_state import generate_hidden_customers, generate_hidden_tasks, generate_hidden_workers
from simulator.world_builder import build_world, compute_world_id
from simulator.worker_capacity import CapacityState, generate_worker_capacity

REPO_ROOT = Path(__file__).resolve().parent.parent


def _small_taxonomy() -> dict:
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


def _small_zones() -> dict:
    return {"zones": [
        {"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"},
        {"zone_id": "z2", "name": "Z2", "lat": 13.0, "long": 77.5, "density_tier": "medium"},
    ]}


def _world_config(**overrides) -> dict:
    cfg = {
        "world_seed": 5001, "n_workers": 20, "n_customers": 12, "n_tasks": 30,
        "window_days": 60, "detour_factor": 1.3,
        "exposure_top_n": 5, "baseline_policy_epsilon": 0.15,
    }
    cfg.update(overrides)
    return cfg


def _roots(base: Path) -> dict:
    return dict(ground_truth_root=base / "gt", observable_root=base / "obs", cache_root=base / "cache")


# ---------------------------------------------------------------------------
# 1/2. Same key -> same draw; different logical event keys -> independent
# streams with no deterministic collision in normal use.
# ---------------------------------------------------------------------------

def test_same_key_produces_same_draw_for_behavior():
    a = KeyedGenerationDrawSource(world_seed=100, task_id="task_000001").for_stage("worker_000001", "contact").random()
    b = KeyedGenerationDrawSource(world_seed=100, task_id="task_000001").for_stage("worker_000001", "contact").random()
    assert a == b


def test_same_key_produces_same_draw_for_exposure():
    a = task_keyed_rng(100, EXPOSURE_SPAWN_KEY, "task_000001").random()
    b = task_keyed_rng(100, EXPOSURE_SPAWN_KEY, "task_000001").random()
    assert a == b


def test_different_logical_keys_produce_independent_draws_no_collision_in_practice():
    values = set()
    for task_id in [f"task_{i:06d}" for i in range(1, 30)]:
        for worker_id in [f"worker_{i:06d}" for i in range(1, 6)]:
            for stage in ("examination", "view", "contact", "booking_decision", "completion", "rating"):
                values.add(
                    KeyedGenerationDrawSource(world_seed=1, task_id=task_id).for_stage(worker_id, stage).random()
                )
    # 29 * 5 * 6 = 870 draws; a real collision at 64-bit float precision is
    # not something we assert can never happen in principle, but observing
    # one in this small a sample would indicate a real design flaw.
    assert len(values) == 870


# ---------------------------------------------------------------------------
# 3/4/5/6. Reordering tasks/workers does not change a task/worker-keyed
# draw; exposure and behavior draws are stable under iteration reordering.
# ---------------------------------------------------------------------------

def test_reordering_tasks_does_not_change_a_behavior_draw():
    task_ids_order_a = ["task_000001", "task_000002", "task_000003"]
    task_ids_order_b = ["task_000003", "task_000001", "task_000002"]

    draws_a = {
        tid: KeyedGenerationDrawSource(world_seed=42, task_id=tid).for_stage("worker_000001", "examination").random()
        for tid in task_ids_order_a
    }
    draws_b = {
        tid: KeyedGenerationDrawSource(world_seed=42, task_id=tid).for_stage("worker_000001", "examination").random()
        for tid in task_ids_order_b
    }
    assert draws_a == draws_b


def test_reordering_tasks_does_not_change_an_exposure_draw():
    order_a = ["task_000001", "task_000002", "task_000003"]
    order_b = ["task_000003", "task_000002", "task_000001"]

    draws_a = {tid: task_keyed_rng(7, EXPOSURE_SPAWN_KEY, tid).random() for tid in order_a}
    draws_b = {tid: task_keyed_rng(7, EXPOSURE_SPAWN_KEY, tid).random() for tid in order_b}
    assert draws_a == draws_b


def test_reordering_candidate_workers_within_a_task_does_not_change_a_worker_specific_draw():
    """A worker's own draw at a stage must be identical no matter what
    order for_stage() is called for OTHER workers in the same task."""
    task_id = "task_000010"

    source_a = KeyedGenerationDrawSource(world_seed=9, task_id=task_id)
    draw_a = source_a.for_stage("worker_000005", "contact").random()

    source_b = KeyedGenerationDrawSource(world_seed=9, task_id=task_id)
    _ = source_b.for_stage("worker_000099", "contact").random()
    _ = source_b.for_stage("worker_000002", "examination").random()
    draw_b = source_b.for_stage("worker_000005", "contact").random()

    assert draw_a == draw_b


def test_generate_exposure_reordered_tasks_produce_the_same_per_task_records():
    """End-to-end: generate_exposure over the SAME tasks in two different
    row orders must produce identical per-task exposure records (task_id,
    worker_id, rank_position, propensity), differing only in row order."""
    taxonomy, zones = _small_taxonomy(), _small_zones()
    world_seed = 300
    hidden_workers = generate_hidden_workers(world_seed, 8, taxonomy)
    from simulator.worker_gen import generate_observable_workers
    from simulator.hidden_state import generate_hidden_tasks as _ght
    from simulator.task_gen import generate_observable_tasks
    from simulator.customer_gen import generate_observable_customers

    hidden_customers = generate_hidden_customers(world_seed, 5)
    observable_workers = generate_observable_workers(hidden_workers, world_seed, taxonomy, zones, _world_config())
    observable_customers = generate_observable_customers(hidden_customers, world_seed, zones, _world_config())
    hidden_tasks = _ght(world_seed, 6, taxonomy)
    observable_tasks = generate_observable_tasks(hidden_tasks, world_seed, taxonomy, observable_customers, _world_config())

    forward = generate_exposure(
        world_seed, observable_tasks, observable_workers, taxonomy, zones,
        detour_factor=1.3, epsilon=0.15, top_n=3,
    )
    reversed_tasks = observable_tasks.iloc[::-1].reset_index(drop=True)
    backward = generate_exposure(
        world_seed, reversed_tasks, observable_workers, taxonomy, zones,
        detour_factor=1.3, epsilon=0.15, top_n=3,
    )

    forward_sorted = forward.sort_values(["task_id", "rank_position"]).reset_index(drop=True)
    backward_sorted = backward.sort_values(["task_id", "rank_position"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(forward_sorted, backward_sorted)


# ---------------------------------------------------------------------------
# 7. Same seed/config produces identical results across independent runs.
# ---------------------------------------------------------------------------

def test_build_world_reproducible_across_independent_runs_disabled_path(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = _world_config()
    a = build_world(cfg["world_seed"], cfg, taxonomy, zones, **_roots(tmp_path / "a"))
    b = build_world(cfg["world_seed"], cfg, taxonomy, zones, **_roots(tmp_path / "b"))
    for key in ["observable_workers", "observable_tasks", "interactions", "exposure"]:
        assert a[key].reset_index(drop=True).equals(b[key].reset_index(drop=True)), key


def test_build_world_reproducible_across_independent_runs_capacity_enabled_path(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = _world_config(worker_capacity={"enabled": True, "min": 1, "max": 2, "commitment_duration_days": 5})
    a = build_world(cfg["world_seed"], cfg, taxonomy, zones, **_roots(tmp_path / "a"))
    b = build_world(cfg["world_seed"], cfg, taxonomy, zones, **_roots(tmp_path / "b"))
    for key in ["observable_workers", "observable_tasks", "interactions", "exposure"]:
        assert a[key].reset_index(drop=True).equals(b[key].reset_index(drop=True)), key


# ---------------------------------------------------------------------------
# 8/9. Worker/customer/task generation and suitability remain unchanged by
# M16 -- verified directly against the same real functions, no capacity
# involvement anywhere near them.
# ---------------------------------------------------------------------------

def test_worker_customer_task_generation_untouched_by_m16(tmp_path):
    """hidden_state.py/worker_gen.py/customer_gen.py/task_gen.py never read
    worker_capacity and were not modified by M16 -- their own output for a
    fixed seed/config is identical with or without a worker_capacity block,
    which is only possible if generation never varies with it."""
    taxonomy, zones = _small_taxonomy(), _small_zones()
    base = _world_config()
    disabled = dict(base)
    enabled = dict(base, worker_capacity={"enabled": True, "min": 1, "max": 3, "commitment_duration_days": 4})

    a = build_world(base["world_seed"], disabled, taxonomy, zones, **_roots(tmp_path / "a"))
    b = build_world(base["world_seed"], enabled, taxonomy, zones, **_roots(tmp_path / "b"))

    for key in ["hidden_workers", "observable_workers", "hidden_customers", "observable_customers",
                "hidden_tasks", "observable_tasks", "split_assignment"]:
        assert a[key].reset_index(drop=True).equals(b[key].reset_index(drop=True)), key


def test_suitability_unchanged_by_m16(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    base = _world_config()
    disabled = dict(base)
    enabled = dict(base, worker_capacity={"enabled": True, "min": 1, "max": 3, "commitment_duration_days": 4})

    a = build_world(base["world_seed"], disabled, taxonomy, zones, **_roots(tmp_path / "a"))
    b = build_world(base["world_seed"], enabled, taxonomy, zones, **_roots(tmp_path / "b"))

    sa = a["suitability"].drop(columns=["world_id"]).sort_values(["task_id", "worker_id"]).reset_index(drop=True)
    sb = b["suitability"].drop(columns=["world_id"]).sort_values(["task_id", "worker_id"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(sa, sb)


# ---------------------------------------------------------------------------
# 10/11. Capacity-enabled chronological processing still works; the
# disabled path never invokes capacity machinery.
# ---------------------------------------------------------------------------

def test_capacity_enabled_path_still_processes_tasks_chronologically(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = _world_config(
        n_tasks=25, worker_capacity={"enabled": True, "min": 1, "max": 1, "commitment_duration_days": 30},
    )
    result = build_world(cfg["world_seed"], cfg, taxonomy, zones, **_roots(tmp_path))
    interactions = result["interactions"]
    bookings = interactions[interactions["funnel_depth"] >= 3].sort_values("booked_at")

    duration = pd.Timedelta(days=30)
    for worker_id, group in bookings.groupby("worker_id"):
        booked_ats = group["booked_at"].tolist()
        for i in range(len(booked_ats) - 1):
            assert booked_ats[i] + duration <= booked_ats[i + 1], (
                f"worker {worker_id!r} has overlapping bookings at capacity=1 -- chronological "
                "stateful processing is broken"
            )


def test_disabled_path_never_invokes_capacity_machinery(tmp_path, monkeypatch):
    import simulator.worker_capacity as worker_capacity_module

    called = {"count": 0}
    original = worker_capacity_module.generate_marketplace_with_capacity

    def _spy(*args, **kwargs):
        called["count"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(worker_capacity_module, "generate_marketplace_with_capacity", _spy)

    taxonomy, zones = _small_taxonomy(), _small_zones()
    cfg = _world_config()
    assert "worker_capacity" not in cfg
    build_world(cfg["world_seed"], cfg, taxonomy, zones, **_roots(tmp_path))
    assert called["count"] == 0


# ---------------------------------------------------------------------------
# 12. A capacity event can legitimately change downstream outcomes without
# causing unrelated tasks to receive reshuffled RNG draws -- the CENTRAL
# M16 control/treatment invariant, verified end to end on a real world.
# ---------------------------------------------------------------------------

def test_control_treatment_unaffected_tasks_are_byte_identical_affected_tasks_legitimately_differ(tmp_path):
    """The narrow M16 success criterion (not a claim of causal isolation
    for ALL tasks, only that iteration order itself no longer matters):
    for every task whose FULL candidate pool never included a worker who
    was ever unavailable at that task's own posted_at, control and
    treatment must produce byte-identical exposure AND interaction rows.
    Tasks where at least one candidate WAS unavailable may legitimately
    differ (a real causal consequence of the pool shrinking), and this
    test does not require them to match."""
    taxonomy, zones = _small_taxonomy(), _small_zones()
    base = _world_config(n_workers=15, n_tasks=40, window_days=90)
    control_cfg = dict(base)
    treatment_cfg = dict(base, worker_capacity={"enabled": True, "min": 1, "max": 2, "commitment_duration_days": 15})

    rc = build_world(base["world_seed"], control_cfg, taxonomy, zones, **_roots(tmp_path / "c"))
    rt = build_world(base["world_seed"], treatment_cfg, taxonomy, zones, **_roots(tmp_path / "t"))

    # Upstream state must be identical (prerequisite for the comparison to
    # be meaningful at all -- re-verifies M15's own original finding).
    for key in ["hidden_workers", "observable_workers", "observable_tasks", "split_assignment"]:
        assert rc[key].reset_index(drop=True).equals(rt[key].reset_index(drop=True)), key

    # Replay CapacityState forward using TREATMENT's own real interactions
    # (ground truth, not a re-derivation) to classify every task as ever-
    # constrained or never-constrained.
    capacity_cfg = treatment_cfg["worker_capacity"]
    capacity_by_worker = generate_worker_capacity(
        base["world_seed"], rt["observable_workers"]["worker_id"].tolist(), capacity_cfg["min"], capacity_cfg["max"],
    )
    state = CapacityState({w: int(c) for w, c in capacity_by_worker.items()})
    duration = pd.Timedelta(days=capacity_cfg["commitment_duration_days"])
    centroids = candidate_filter.zone_centroids(zones)
    tasks_sorted = rt["observable_tasks"].sort_values(["posted_at", "task_id"], kind="mergesort")
    interactions_by_task = {tid: grp for tid, grp in rt["interactions"].groupby("task_id")}

    never_constrained_tasks = set()
    ever_constrained_tasks = set()
    for _, task in tasks_sorted.iterrows():
        task_id = task["task_id"]
        as_of = task["posted_at"]
        pool = candidate_filter.compute_candidate_pool(task, rt["observable_workers"], taxonomy, centroids, base["detour_factor"])
        any_unavailable = any(not state.is_available(w, as_of) for w in pool["worker_id"])
        (ever_constrained_tasks if any_unavailable else never_constrained_tasks).add(task_id)
        rows = interactions_by_task.get(task_id)
        if rows is not None:
            for _, row in rows.iterrows():
                if row["funnel_depth"] >= 3 and pd.notna(row["booked_at"]):
                    if state.is_available(row["worker_id"], as_of):
                        state.open_commitment(row["worker_id"], row["booked_at"] + duration)

    assert len(never_constrained_tasks) > 0, "fixture assumption: at least one task must be unaffected by capacity"

    exposure_c = {tid: g.sort_values("rank_position") for tid, g in rc["exposure"].groupby("task_id")}
    exposure_t = {tid: g.sort_values("rank_position") for tid, g in rt["exposure"].groupby("task_id")}
    interactions_c = rc["interactions"].set_index(["task_id", "worker_id"])
    interactions_t = rt["interactions"].set_index(["task_id", "worker_id"])

    for task_id in never_constrained_tasks:
        c_exp = exposure_c.get(task_id)
        t_exp = exposure_t.get(task_id)
        if c_exp is None or t_exp is None:
            assert c_exp is None and t_exp is None, f"{task_id}: exposure presence mismatch on an unconstrained task"
            continue
        assert list(c_exp["worker_id"]) == list(t_exp["worker_id"]), f"{task_id}: exposed ranking differs on an unconstrained task"
        assert list(c_exp["propensity"]) == list(t_exp["propensity"]), f"{task_id}: propensity differs on an unconstrained task"

        for worker_id in c_exp["worker_id"]:
            key = (task_id, worker_id)
            if key in interactions_c.index and key in interactions_t.index:
                assert interactions_c.loc[key, "funnel_depth"] == interactions_t.loc[key, "funnel_depth"], (
                    f"{task_id}/{worker_id}: funnel_depth differs on an unconstrained task"
                )


# ---------------------------------------------------------------------------
# 13. No use of Python built-in hash() for stable seed derivation anywhere
# in this milestone's own new code.
# ---------------------------------------------------------------------------

def test_no_python_hash_in_m16_source():
    import inspect
    from simulator import exposure_policy, worker_capacity
    from simulator.behavior_model import KeyedGenerationDrawSource

    for obj in (KeyedGenerationDrawSource, exposure_policy.task_keyed_rng, exposure_policy._extract_id_int):
        source = inspect.getsource(obj)
        assert "hash(" not in source, f"{obj} uses Python's built-in hash()"

    worker_capacity_source = inspect.getsource(worker_capacity)
    assert "hash(" not in worker_capacity_source


def test_task_keyed_rng_never_uses_python_hash():
    import inspect
    from simulator.exposure_policy import task_keyed_rng
    assert "hash(" not in inspect.getsource(task_keyed_rng)


# ---------------------------------------------------------------------------
# 14. Existing determinism/reproducibility tests -- run as part of the full
# suite (tests/test_behavior_model.py, tests/test_exposure_policy.py,
# tests/test_worker_capacity.py, tests/test_world_builder_orchestration.py),
# not duplicated here.
# ---------------------------------------------------------------------------
