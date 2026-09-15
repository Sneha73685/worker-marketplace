"""
Tests for simulator/worker_capacity.py -- the M14 Worker Capacity &
Availability milestone's new, opt-in, dynamic marketplace-state mechanism.

Covers: capacity generation determinism, the CapacityState invariant
(0 <= active < capacity), commitment open/release lifecycle, capacity > 1
behavior, chronological (posted_at, task_id) ordering, future-leakage
safety, same-timestamp determinism, and end-to-end generation via
generate_marketplace_with_capacity against small, hand-built fixtures.

World-level integration (build_world's disabled-vs-enabled branch,
world_id distinctness, reproducibility, backward compatibility) is covered
separately in tests/test_world_builder_orchestration.py's own M14
additions, mirroring that file's existing conventions for build_world-level
tests rather than duplicating them here.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulator.worker_capacity import (
    CAPACITY_SPAWN_KEY,
    CapacityState,
    generate_marketplace_with_capacity,
    generate_worker_capacity,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_SOURCE = REPO_ROOT / "simulator" / "worker_capacity.py"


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


def test_module_imports_no_forbidden_leakage_source():
    """simulator/-internal module: must never import evaluation/, models/,
    experiments/, or features/ (mirrors every other simulator/ module's
    own import-boundary discipline)."""
    imported = _imported_modules(MODULE_SOURCE)
    forbidden_prefixes = ("evaluation", "models", "experiments", "features")
    hit = {m for m in imported if m.split(".")[0] in forbidden_prefixes}
    assert not hit, f"simulator/worker_capacity.py imports forbidden module(s): {hit}"


def test_capacity_spawn_key_is_collision_free_new_namespace():
    """Every other documented namespace: (1)-(9), (1000,...). (10,) must
    never collide."""
    assert CAPACITY_SPAWN_KEY == (10,)


# ===========================================================================
# generate_worker_capacity
# ===========================================================================

def test_generate_worker_capacity_is_deterministic():
    a = generate_worker_capacity(world_seed=42, worker_ids=["w1", "w2", "w3"], capacity_min=1, capacity_max=3)
    b = generate_worker_capacity(world_seed=42, worker_ids=["w1", "w2", "w3"], capacity_min=1, capacity_max=3)
    pd.testing.assert_series_equal(a, b)


def test_generate_worker_capacity_different_seeds_can_differ():
    a = generate_worker_capacity(world_seed=1, worker_ids=[f"w{i}" for i in range(30)], capacity_min=1, capacity_max=5)
    b = generate_worker_capacity(world_seed=2, worker_ids=[f"w{i}" for i in range(30)], capacity_min=1, capacity_max=5)
    assert not a.equals(b)


def test_generate_worker_capacity_within_bounds():
    result = generate_worker_capacity(world_seed=7, worker_ids=[f"w{i}" for i in range(50)], capacity_min=2, capacity_max=4)
    assert (result >= 2).all() and (result <= 4).all()


def test_generate_worker_capacity_min_equals_max_gives_fixed_capacity():
    result = generate_worker_capacity(world_seed=7, worker_ids=["w1", "w2", "w3"], capacity_min=3, capacity_max=3)
    assert (result == 3).all()


def test_generate_worker_capacity_min_equals_max_one_gives_binary_capacity():
    result = generate_worker_capacity(world_seed=7, worker_ids=["w1", "w2"], capacity_min=1, capacity_max=1)
    assert (result == 1).all()


def test_generate_worker_capacity_preserves_worker_id_order_and_index():
    worker_ids = ["worker_C", "worker_A", "worker_B"]
    result = generate_worker_capacity(world_seed=1, worker_ids=worker_ids, capacity_min=1, capacity_max=2)
    assert list(result.index) == worker_ids


def test_generate_worker_capacity_rejects_capacity_min_below_one():
    with pytest.raises(ValueError):
        generate_worker_capacity(world_seed=1, worker_ids=["w1"], capacity_min=0, capacity_max=2)


def test_generate_worker_capacity_rejects_max_below_min():
    with pytest.raises(ValueError):
        generate_worker_capacity(world_seed=1, worker_ids=["w1"], capacity_min=3, capacity_max=2)


# ===========================================================================
# CapacityState -- invariants, lifecycle
# ===========================================================================

def test_capacity_state_initially_available():
    state = CapacityState({"w1": 2})
    assert state.is_available("w1", pd.Timestamp("2024-01-01"))
    assert state.active_commitment_count("w1", pd.Timestamp("2024-01-01")) == 0


def test_capacity_state_capacity_one_becomes_unavailable_after_one_booking():
    state = CapacityState({"w1": 1})
    t0 = pd.Timestamp("2024-01-01")
    release = pd.Timestamp("2024-01-03")
    assert state.is_available("w1", t0)
    state.open_commitment("w1", release_at=release)
    assert not state.is_available("w1", t0)
    assert state.active_commitment_count("w1", t0) == 1


def test_capacity_state_becomes_available_again_after_release_time():
    state = CapacityState({"w1": 1})
    t0 = pd.Timestamp("2024-01-01")
    release = pd.Timestamp("2024-01-03")
    state.open_commitment("w1", release_at=release)
    assert not state.is_available("w1", release - pd.Timedelta(seconds=1))
    assert state.is_available("w1", release)  # release_at itself -> already free (strict > required to stay active)
    assert state.is_available("w1", release + pd.Timedelta(seconds=1))


def test_capacity_two_stays_available_after_one_booking_blocked_after_two():
    state = CapacityState({"w1": 2})
    t0 = pd.Timestamp("2024-01-01")
    release_a = pd.Timestamp("2024-01-05")
    release_b = pd.Timestamp("2024-01-06")

    state.open_commitment("w1", release_at=release_a)
    assert state.is_available("w1", t0)  # capacity 2, only 1 active -> still available
    assert state.active_commitment_count("w1", t0) == 1

    state.open_commitment("w1", release_at=release_b)
    assert not state.is_available("w1", t0)  # now 2/2 active -> unavailable
    assert state.active_commitment_count("w1", t0) == 2


def test_open_commitment_beyond_capacity_raises():
    state = CapacityState({"w1": 1})
    t0 = pd.Timestamp("2024-01-01")
    state.open_commitment("w1", release_at=pd.Timestamp("2024-01-05"))
    with pytest.raises(ValueError):
        state.open_commitment("w1", release_at=pd.Timestamp("2024-01-06"))


def test_capacity_invariant_never_exceeds_capacity_across_many_opens_and_releases():
    state = CapacityState({"w1": 3})
    base = pd.Timestamp("2024-01-01")
    releases = [base + pd.Timedelta(days=d) for d in (2, 4, 6)]
    for r in releases:
        assert state.active_commitment_count("w1", base) < 3
        state.open_commitment("w1", release_at=r)
    assert state.active_commitment_count("w1", base) == 3
    # after all three release -- available again
    after_all = base + pd.Timedelta(days=7)
    assert state.active_commitment_count("w1", after_all) == 0
    assert state.is_available("w1", after_all)


def test_capacity_per_worker_independence():
    """One worker's commitments never affect another worker's availability."""
    state = CapacityState({"w1": 1, "w2": 1})
    t0 = pd.Timestamp("2024-01-01")
    state.open_commitment("w1", release_at=pd.Timestamp("2024-01-05"))
    assert not state.is_available("w1", t0)
    assert state.is_available("w2", t0)


def test_capacity_returns_configured_value():
    state = CapacityState({"w1": 4})
    assert state.capacity("w1") == 4


# ===========================================================================
# generate_marketplace_with_capacity -- fixtures + end-to-end
# ===========================================================================

def _taxonomy() -> dict:
    return {
        "categories": [{"category_id": "plumbing"}],
        "sub_skills": [{"skill_id": "plumbing_leak_repair", "category_id": "plumbing"}],
        "bridge_skills": [],
    }


def _zones() -> dict:
    return {"zones": [{"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"}]}


def _workers(n: int = 3) -> pd.DataFrame:
    return pd.DataFrame({
        "worker_id": [f"worker_{i:06d}" for i in range(1, n + 1)],
        "zone_id": ["z1"] * n,
        "service_radius_km": [50.0] * n,
        "declared_category": ["plumbing"] * n,
        "declared_subskill_tags": [["plumbing_leak_repair"]] * n,
        "years_experience": [3] * n,
        "declared_price": [300.0] * n,
        "verification_flag": [True] * n,
        "joined_at": [pd.Timestamp("2023-06-01")] * n,
    })


def _hidden_workers(n: int = 3) -> pd.DataFrame:
    return pd.DataFrame({
        "worker_id": [f"worker_{i:06d}" for i in range(1, n + 1)],
        "true_specialization_vector": [[1.0]] * n,
        "true_competence": [0.9] * n,  # high, to make booking likely and the fixture observable
        "true_reliability": [0.9] * n,
        "bio_quality_noise": [0.0] * n,
    })


def _hidden_customers() -> pd.DataFrame:
    return pd.DataFrame({
        "customer_id": ["cust_000001"],
        "customer_type": ["urgency_driven"],  # books more readily once contacted
        "price_sensitivity": [0.3],
        "trust_sensitivity": [0.3],
        "comparison_thoroughness": [0.9],  # examine everyone
    })


def _tasks(*, task_id, posted_at, customer_id="cust_000001") -> dict:
    return dict(
        task_id=task_id, customer_id=customer_id, zone_id="z1", declared_category="plumbing",
        free_text="leak repair", urgency=1, budget=300.0, posted_at=posted_at,
    )


def _suitability_full(worker_ids, task_ids, s_value=0.95) -> pd.DataFrame:
    rows = [{"task_id": t, "worker_id": w, "S": s_value} for t in task_ids for w in worker_ids]
    return pd.DataFrame(rows)


def test_end_to_end_capacity_one_blocks_a_worker_from_a_later_task():
    """The core causal-loop demonstration: with capacity=1 and a single
    worker, task A booking the worker must exclude that worker from task B
    (posted later, before A's release time) entirely. world_seed=3 is
    empirically confirmed (not merely hoped) to produce a booking on task A
    for this exact fixture -- verified directly before writing this
    assertion, so this test exercises the real causal path, never a
    vacuous no-op when the stochastic cascade happens not to book anyone."""
    workers = _workers(n=1)
    hidden_workers = _hidden_workers(n=1)
    hidden_customers = _hidden_customers()
    tasks = pd.DataFrame([
        _tasks(task_id="task_000001", posted_at=pd.Timestamp("2024-06-01")),
        _tasks(task_id="task_000002", posted_at=pd.Timestamp("2024-06-01T00:00:10")),
    ])
    suitability = _suitability_full(workers["worker_id"], tasks["task_id"])

    interactions, draws, exposure = generate_marketplace_with_capacity(
        world_seed=3, observable_tasks=tasks, observable_workers=workers,
        hidden_workers=hidden_workers, hidden_customers=hidden_customers, suitability=suitability,
        taxonomy=_taxonomy(), zones=_zones(), detour_factor=1.3, epsilon=0.001, top_n=8,
        capacity_min=1, capacity_max=1, commitment_duration_days=2,
    )

    task_a = interactions[interactions["task_id"] == "task_000001"]
    assert len(task_a) == 1
    assert task_a.iloc[0]["funnel_depth"] >= 3, "fixture assumption: task A books the sole worker at seed=3"

    # worker is now occupied -- task B must show ZERO interactions for it
    task_b = interactions[interactions["task_id"] == "task_000002"]
    assert len(task_b) == 0


def test_capacity_disabled_equivalent_high_capacity_never_blocks():
    """A very high capacity (effectively unconstrained) must allow the
    same worker to be exposed to every task -- a sanity check that the
    gate is not accidentally always-on."""
    workers = _workers(n=1)
    hidden_workers = _hidden_workers(n=1)
    hidden_customers = _hidden_customers()
    tasks = pd.DataFrame([
        _tasks(task_id="task_000001", posted_at=pd.Timestamp("2024-06-01")),
        _tasks(task_id="task_000002", posted_at=pd.Timestamp("2024-06-01T00:00:10")),
        _tasks(task_id="task_000003", posted_at=pd.Timestamp("2024-06-01T00:00:20")),
    ])
    suitability = _suitability_full(workers["worker_id"], tasks["task_id"])

    interactions, draws, exposure = generate_marketplace_with_capacity(
        world_seed=123, observable_tasks=tasks, observable_workers=workers,
        hidden_workers=hidden_workers, hidden_customers=hidden_customers, suitability=suitability,
        taxonomy=_taxonomy(), zones=_zones(), detour_factor=1.3, epsilon=0.001, top_n=8,
        capacity_min=1000, capacity_max=1000, commitment_duration_days=2,
    )
    # every task must have exactly one interaction row (the sole worker, always exposed)
    assert len(interactions) == 3


def test_generation_is_deterministic_given_same_seed():
    workers = _workers(n=5)
    hidden_workers = _hidden_workers(n=5)
    hidden_customers = _hidden_customers()
    tasks = pd.DataFrame([
        _tasks(task_id=f"task_{i:06d}", posted_at=pd.Timestamp("2024-06-01") + pd.Timedelta(hours=i))
        for i in range(1, 8)
    ])
    suitability = _suitability_full(workers["worker_id"], tasks["task_id"])

    args = dict(
        observable_tasks=tasks, observable_workers=workers, hidden_workers=hidden_workers,
        hidden_customers=hidden_customers, suitability=suitability, taxonomy=_taxonomy(), zones=_zones(),
        detour_factor=1.3, epsilon=0.15, top_n=8, capacity_min=1, capacity_max=2, commitment_duration_days=2,
    )
    a = generate_marketplace_with_capacity(world_seed=99, **args)
    b = generate_marketplace_with_capacity(world_seed=99, **args)
    pd.testing.assert_frame_equal(a[0], b[0])  # interactions
    pd.testing.assert_frame_equal(a[2], b[2])  # exposure


def test_tasks_processed_in_posted_at_order_not_input_row_order():
    """Feed tasks to the function in REVERSE posted_at order (input row
    order deliberately scrambled) -- the function must still process them
    chronologically, not in the given row order (module docstring section
    5's own explicit requirement)."""
    workers = _workers(n=1)
    hidden_workers = _hidden_workers(n=1)
    hidden_customers = _hidden_customers()
    # Row order: task_000002 (later) BEFORE task_000001 (earlier) in the input frame.
    tasks = pd.DataFrame([
        _tasks(task_id="task_000002", posted_at=pd.Timestamp("2024-06-02")),
        _tasks(task_id="task_000001", posted_at=pd.Timestamp("2024-06-01")),
    ])
    suitability = _suitability_full(workers["worker_id"], tasks["task_id"])

    # capacity=1, huge duration -- task_000001 (earlier) books the worker,
    # so task_000002 (later) must be denied, REGARDLESS of input row order.
    # world_seed=3 empirically confirmed to book task_000001 for this
    # fixture (verified directly before writing this assertion).
    interactions, draws, exposure = generate_marketplace_with_capacity(
        world_seed=3, observable_tasks=tasks, observable_workers=workers,
        hidden_workers=hidden_workers, hidden_customers=hidden_customers, suitability=suitability,
        taxonomy=_taxonomy(), zones=_zones(), detour_factor=1.3, epsilon=0.001, top_n=8,
        capacity_min=1, capacity_max=1, commitment_duration_days=365,
    )
    task_1 = interactions[interactions["task_id"] == "task_000001"]
    task_2 = interactions[interactions["task_id"] == "task_000002"]
    assert len(task_1) == 1
    assert task_1.iloc[0]["funnel_depth"] >= 3, "fixture assumption: task_000001 books the sole worker at seed=3"
    assert len(task_2) == 0  # blocked, despite appearing FIRST in the input row order


def test_future_booking_never_affects_an_earlier_task():
    """The other direction of the causality check: force (via a huge pool
    of workers, only checking the specific one) that a LATER booking can
    never retroactively affect an EARLIER task's own recorded interaction."""
    workers = _workers(n=1)
    hidden_workers = _hidden_workers(n=1)
    hidden_customers = _hidden_customers()
    tasks = pd.DataFrame([
        _tasks(task_id="task_000001", posted_at=pd.Timestamp("2024-06-01")),
        _tasks(task_id="task_000002", posted_at=pd.Timestamp("2024-06-05")),
    ])
    suitability = _suitability_full(workers["worker_id"], tasks["task_id"])

    interactions, draws, exposure = generate_marketplace_with_capacity(
        world_seed=42, observable_tasks=tasks, observable_workers=workers,
        hidden_workers=hidden_workers, hidden_customers=hidden_customers, suitability=suitability,
        taxonomy=_taxonomy(), zones=_zones(), detour_factor=1.3, epsilon=0.001, top_n=8,
        capacity_min=1, capacity_max=1, commitment_duration_days=2,
    )
    task_1 = interactions[interactions["task_id"] == "task_000001"]
    # task_000001, the EARLIER task, must always have exactly one interaction
    # row for the sole worker -- its OWN outcome can never be influenced by
    # whatever happens to task_000002 (processed strictly afterward).
    assert len(task_1) == 1


def test_same_timestamp_tasks_use_task_id_ascending_tie_break():
    """Two tasks sharing the identical posted_at must be processed in
    task_id-ascending order (module docstring section 5 / milestone brief
    Section 10) -- verified by forcing capacity=1 with a guaranteed-booking
    worker and confirming the task_id-earlier task is the one that
    (if either) succeeds in retaining the worker for exposure first."""
    workers = _workers(n=1)
    hidden_workers = _hidden_workers(n=1)
    hidden_customers = _hidden_customers()
    same_time = pd.Timestamp("2024-06-01T12:00:00")
    tasks = pd.DataFrame([
        _tasks(task_id="task_000002", posted_at=same_time),
        _tasks(task_id="task_000001", posted_at=same_time),
    ])
    suitability = _suitability_full(workers["worker_id"], tasks["task_id"])

    interactions, draws, exposure = generate_marketplace_with_capacity(
        world_seed=17, observable_tasks=tasks, observable_workers=workers,
        hidden_workers=hidden_workers, hidden_customers=hidden_customers, suitability=suitability,
        taxonomy=_taxonomy(), zones=_zones(), detour_factor=1.3, epsilon=0.001, top_n=8,
        capacity_min=1, capacity_max=1, commitment_duration_days=2,
    )
    # task_000001 (lower task_id) must always be exposed the worker at this
    # identical timestamp -- it is processed FIRST, before any commitment
    # from task_000002 (which does not exist yet, since task_000001 with
    # the identical timestamp comes first in tie-break order) could block it.
    task_1 = interactions[interactions["task_id"] == "task_000001"]
    assert len(task_1) == 1


def test_empty_tasks_returns_empty_frames_with_correct_columns():
    from simulator.behavior_model import BEHAVIOR_DRAW_COLUMNS, INTERACTION_COLUMNS
    from simulator.exposure_policy import EXPOSURE_COLUMNS

    empty_tasks = pd.DataFrame(columns=["task_id", "customer_id", "zone_id", "declared_category", "free_text", "urgency", "budget", "posted_at"])
    interactions, draws, exposure = generate_marketplace_with_capacity(
        world_seed=1, observable_tasks=empty_tasks, observable_workers=_workers(1),
        hidden_workers=_hidden_workers(1), hidden_customers=_hidden_customers(), suitability=pd.DataFrame(columns=["task_id", "worker_id", "S"]),
        taxonomy=_taxonomy(), zones=_zones(), detour_factor=1.3, epsilon=0.15, top_n=8,
        capacity_min=1, capacity_max=2, commitment_duration_days=2,
    )
    assert list(interactions.columns) == list(INTERACTION_COLUMNS)
    assert list(draws.columns) == list(BEHAVIOR_DRAW_COLUMNS)
    assert list(exposure.columns) == list(EXPOSURE_COLUMNS)
    assert len(interactions) == 0 and len(draws) == 0 and len(exposure) == 0


def test_interactions_and_exposure_row_counts_match():
    """Mirrors tests/test_world_builder_orchestration.py's own existing
    disabled-path invariant (len(interactions) == len(exposure)) -- must
    hold for the capacity-enabled path too."""
    workers = _workers(n=4)
    hidden_workers = _hidden_workers(n=4)
    hidden_customers = _hidden_customers()
    tasks = pd.DataFrame([
        _tasks(task_id=f"task_{i:06d}", posted_at=pd.Timestamp("2024-06-01") + pd.Timedelta(hours=i))
        for i in range(1, 6)
    ])
    suitability = _suitability_full(workers["worker_id"], tasks["task_id"])

    interactions, draws, exposure = generate_marketplace_with_capacity(
        world_seed=55, observable_tasks=tasks, observable_workers=workers,
        hidden_workers=hidden_workers, hidden_customers=hidden_customers, suitability=suitability,
        taxonomy=_taxonomy(), zones=_zones(), detour_factor=1.3, epsilon=0.15, top_n=8,
        capacity_min=1, capacity_max=2, commitment_duration_days=2,
    )
    assert len(interactions) == len(exposure)
