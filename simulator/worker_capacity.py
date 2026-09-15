"""
simulator/worker_capacity.py

M14 Worker Capacity & Availability milestone: the first genuinely DYNAMIC,
cross-task marketplace state in this simulator. Every prior generation
stage (hidden_state.py, worker_gen.py, customer_gen.py, task_gen.py,
suitability.py) computes a value ONCE, independent of any other task's
outcome; `exposure_policy.generate_exposure`/`behavior_model.generate_behavior`
process every task independently too (M13's own audit finding: "the entire
funnel is effectively customer-driven... workers are passive scored
objects"). This module is the first place a worker's own PAST marketplace
OUTCOME (being booked) causally constrains a LATER task's candidate
eligibility -- entirely opt-in, entirely additive, and entirely disabled by
default (see `generate_marketplace_with_capacity`'s own docstring for the
backward-compatibility guarantee).

===============================================================================
DESIGN DECISIONS (read before modifying)
===============================================================================

1. CAPACITY SEMANTICS: a worker's capacity is a fixed, per-worker POSITIVE
   INTEGER (never binary-only, never a separately-typed concept) -- drawn
   ONCE per world from `Uniform{capacity_min, ..., capacity_max}` (inclusive
   integers), deterministically, from a NEW, collision-free RNG namespace
   (see `CAPACITY_SPAWN_KEY` below). Setting `capacity_min == capacity_max`
   degenerates to a fixed/homogeneous capacity; setting both to 1 degenerates
   to the "binary available/unavailable" case -- no separate code path is
   needed for either, the general integer formulation covers all three
   cases named in the milestone brief's own Section 2 Q1 without branching.

2. WHERE CAPACITY LIVES: nowhere in `simulator/hidden_state.py` and nowhere
   on the OBSERVABLE worker table. A worker's own capacity LIMIT is
   generation-time-only state, analogous in spirit to a hidden trait
   (`true_competence`/`true_reliability`) -- it is never written to
   `observable_workers`, never persisted as its own column, and never
   directly read by `features/`. Its BEHAVIORAL CONSEQUENCE (which workers
   get exposed/booked, and when) is fully observable through the ordinary
   `interactions.parquet` table, exactly mirroring how hidden competence/
   reliability are unobservable directly but their consequences (completion
   outcomes) are observable -- see module docstring section 6 below for why
   this means NO new persisted table or column is required at all.

3. OCCUPANCY WINDOW / RELEASE RULE: a commitment opens the instant a
   candidate is BOOKED (`funnel_depth >= 3`, i.e. the same threshold
   `evaluation.ips.extract_reward`'s own `RewardKind.BOOKING` already uses)
   and releases at `booked_at + commitment_duration`, where
   `commitment_duration` is a single fixed, explicitly-configured
   `pd.Timedelta` (`commitment_duration_days`, world_config-driven, never a
   magic number) -- applied IDENTICALLY regardless of whether the booking
   ultimately completes successfully or not. WHY IDENTICAL FOR BOTH
   OUTCOMES: `simulator/behavior_model.py::run_cascade` already computes a
   completion-stage timestamp offset (`_stage_offset("completion", ...)`)
   ONLY when completion succeeds -- a failed completion (`booking_outcome
   == "not_completed"`) leaves `completed_at` as `NaT` in the existing,
   UNCHANGED interaction-row schema (verified directly in behavior_model.py;
   this module never writes to or reads `completed_at` for its own release-
   time computation, and never changes that existing NaT-on-failure
   convention). A worker who takes on a job and it ultimately fails to
   complete was still OCCUPIED attempting it for the same real-world
   duration as a successful one -- there is no principled reason a failed
   outcome should free up capacity any faster, and inventing a SEPARATE,
   shorter "abandoned" duration would be exactly the kind of unnecessary
   scheduling complexity Section 19 of the milestone brief forbids. This
   release-time computation is entirely LOCAL to this module (a plain
   `booked_at + duration` addition) -- it duplicates no formula from
   `behavior_model.py` and requires no change to that file at all.

4. AVAILABILITY GATE LOCATION -- EXPOSURE STAGE, NOT CANDIDATE-POOL/
   SUITABILITY (milestone brief Section 4, Option B): `simulator.
   candidate_filter.compute_candidate_pool` (W(q)) and `simulator.
   suitability.compute_suitability` (S(w,q), the hidden ground-truth
   oracle target used throughout the entire M8-M12 evaluation chain) are
   BOTH computed exactly as before -- this module never touches either.
   Capacity gates only which of the ALREADY-COMPUTED W(q) pool members are
   passed into `exposure_policy.apply_exposure_policy`. This is a
   deliberate choice: S(w,q) represents INTRINSIC fit/quality (Section 10
   of canonical-architecture.md), which must remain independent of a
   moment-specific availability state, or every oracle-ranking evaluation
   in the frozen M8-M12 chain would need to be re-litigated for what "the
   candidate universe" even means. Gating at exposure keeps `suitability.
   parquet`'s row set, and therefore every existing oracle/estimator
   definition in `evaluation/`, completely unaffected in shape or meaning
   -- only the OBSERVABLE, BEHAVIORAL side of the marketplace (who actually
   gets shown, contacted, and booked) becomes capacity-aware.

5. TASK ORDERING: tasks are processed in (`posted_at` ascending, `task_id`
   ascending) order -- verified empirically (see this milestone's own
   report) that `simulator.task_gen.generate_observable_tasks` assigns
   `task_id` by GENERATION INDEX, independent of the later, independently-
   sampled `posted_at` draw, so `task_id` order is NOT posted_at order
   today. `exposure_policy.generate_exposure`/`behavior_model.
   generate_behavior`'s EXISTING batch functions process tasks in whatever
   row order `observable_tasks` already has (task_id/generation-index
   order) -- UNCHANGED for the capacity-DISABLED path (see
   `simulator.world_builder.build_world`'s own branch, which never touches
   that call for `availability_enabled=False`). This module's own
   orchestration re-sorts ONLY its own local copy of `observable_tasks`
   before iterating; it never mutates or reorders `observable_tasks` itself
   for any other caller.

6. NO NEW PERSISTED TABLE OR COLUMN: an available-as-of-t query is fully,
   deterministically reconstructible from `interactions.parquet`'s own
   `worker_id`/`funnel_depth`/`booked_at` columns (already persisted,
   unchanged schema) plus the world's own `commitment_duration_days`
   config value -- exactly the property canonical-architecture.md Section
   19/this milestone's own Section 16 asks to be verified before adding new
   persisted state ("prefer not to persist ephemeral generation state if it
   can be deterministically reconstructed"). `features/point_in_time.py`'s
   new `worker_active_commitment_count` primitive (this milestone) performs
   exactly this reconstruction, PIT-safely, from data that is already
   observable and already persisted -- see that module for the feature
   itself; this module only PRODUCES the underlying interactions during
   generation, it does not expose a feature-layer API.

7. RNG: exactly ONE new namespace, `CAPACITY_SPAWN_KEY = (10,)` -- verified
   collision-free against every namespace already documented anywhere in
   this codebase: (1) worker-hidden, (2) worker-emit, (3) customer-hidden,
   (4) customer-emit, (5) task-gen, (6) suitability, (7) baseline exposure,
   (8) behavior, (9) M14-B softmax-top-1 exposure variant (an UNRELATED,
   already-frozen M8-M15-chain mechanism that happens to share this
   milestone's "M14" label by coincidence -- see this milestone's own final
   report for an explicit note on the naming collision), (1000, task_id,
   worker_id, stage) replay. Capacity STATE TRANSITIONS themselves (opening/
   releasing a commitment) consume NO randomness at all -- they are a
   deterministic function of already-random booking outcomes the existing
   `(7,)`/`(8,)` streams already produce; the only NEW random draw this
   milestone introduces is each worker's own fixed capacity LIMIT.

   M16 UPDATE (Deterministic Event/RNG Semantics for Stateful Marketplace
   Simulation): this function's own exposure/behavior draws (namespaces
   (7,) and (8,), NOT (10,) -- the capacity draw itself is unaffected) were
   originally threaded through ONE shared sequential stream each, across
   this function's own `(posted_at, task_id)` visitation order -- while the
   disabled path's `generate_exposure`/`generate_behavior` thread their
   OWN shared sequential streams across native `task_id` order. Sharing
   two DIFFERENT visitation orders against the "one shared sequential
   stream" design silently reassigned which draw landed on which task --
   M15's own discovered contamination. M16 fixed this by deriving a FRESH,
   task-keyed Generator per task for both exposure
   (`exposure_policy.task_keyed_rng`) and behavior (`simulator.
   behavior_model.KeyedGenerationDrawSource`) -- the IDENTICAL derivation
   `generate_exposure`/`generate_behavior` themselves now use, so a task
   unaffected by capacity draws the SAME numbers in both paths regardless
   of iteration order. See M16's own final report for the full design and
   the disclosed, intentional change to realized numeric output.

WHY THIS MODULE DUPLICATES `_stage_rng` RATHER THAN IMPORTING IT: `_stage_rng`
is a private (`_`-prefixed) helper independently duplicated ALREADY in
`hidden_state.py`, `worker_gen.py`, `customer_gen.py`, `task_gen.py`,
`suitability.py`, and `exposure_policy.py` -- this module continues that
exact, already-established "small self-contained duplicate, never a cross-
module private import" convention, not inventing a new one.

Nothing outside `simulator/` may import this module directly except via
`simulator.world_builder`'s own orchestration call (canonical-architecture.md
Section 4) -- enforced by tests/test_no_leakage_imports.py exactly like
every other simulator/-internal module.
"""

from typing import Sequence

import numpy as np
import pandas as pd

from simulator import candidate_filter, exposure_policy
from simulator.behavior_model import (
    BEHAVIOR_DRAW_COLUMNS,
    INTERACTION_COLUMNS,
    KeyedGenerationDrawSource,
    build_task_hidden_state_bundle,
    run_cascade,
)

#: New, collision-free namespace -- see module docstring section 7.
CAPACITY_SPAWN_KEY = (10,)

#: The booking-threshold funnel_depth, duplicated as a literal here for the
#: identical reason every other module in this codebase duplicates it
#: (evaluation.ips.extract_reward's own RewardKind.BOOKING, features.
#: point_in_time.completion_rate's own booking-population filter) --
#: simulator/ must never import evaluation/, and this module needs its own
#: reference to the same canonical threshold, never a redefinition of it.
BOOKING_FUNNEL_DEPTH_THRESHOLD = 3


def _stage_rng(world_seed: int, spawn_key: tuple) -> np.random.Generator:
    seed_seq = np.random.SeedSequence(entropy=world_seed, spawn_key=spawn_key)
    return np.random.default_rng(seed_seq)


def generate_worker_capacity(
    world_seed: int, worker_ids: Sequence[str], capacity_min: int, capacity_max: int,
) -> pd.Series:
    """
    Each worker's fixed, per-world capacity limit -- `Uniform{capacity_min,
    ..., capacity_max}` (inclusive integers), drawn once, deterministically,
    from the `(10,)` namespace. `capacity_min == capacity_max` degenerates
    to a fixed/homogeneous capacity for every worker (module docstring
    section 1) -- no special-case branch needed, the general formula covers
    it. Raises `ValueError` if `capacity_min < 1` or `capacity_max <
    capacity_min` -- a capacity of 0 would make every worker permanently
    unavailable, which is never a meaningful configuration (module
    docstring's own "capacity >= 1" invariant, milestone brief Section 7).

    Returns a `pd.Series` indexed by worker_id (same order as `worker_ids`),
    named "capacity", dtype int64.
    """
    if not isinstance(capacity_min, (int, np.integer)) or isinstance(capacity_min, bool) or capacity_min < 1:
        raise ValueError(f"generate_worker_capacity: capacity_min must be an integer >= 1, got {capacity_min!r}")
    if not isinstance(capacity_max, (int, np.integer)) or isinstance(capacity_max, bool) or capacity_max < capacity_min:
        raise ValueError(
            f"generate_worker_capacity: capacity_max must be an integer >= capacity_min ({capacity_min!r}), "
            f"got {capacity_max!r}"
        )

    worker_ids = list(worker_ids)
    rng = _stage_rng(world_seed, CAPACITY_SPAWN_KEY)
    capacities = rng.integers(capacity_min, capacity_max + 1, size=len(worker_ids), dtype=np.int64)
    return pd.Series(capacities, index=pd.Index(worker_ids, name="worker_id"), name="capacity")


class CapacityState:
    """
    Minimal, explicit, deterministic commitment-tracking state (milestone
    brief Section 7: "use an explicit state representation rather than
    scattering counters across unrelated functions... do not create an
    elaborate scheduling framework"). Holds, per worker, its fixed capacity
    limit and the RELEASE TIMESTAMPS of its currently-open commitments
    (never more entries than the worker's own capacity -- see `open_
    commitment`'s own invariant-enforcement).

    LAZY RELEASE: a commitment is not proactively "expired" by any
    background process -- `is_available`/`active_commitment_count` each
    prune any of a worker's own commitments whose release time is `<=
    as_of` before answering, exactly once, at query time. This is correct
    ONLY when every caller queries with a NON-DECREASING sequence of
    `as_of` values per worker across the lifetime of one `CapacityState`
    instance -- guaranteed by `generate_marketplace_with_capacity`'s own
    strict (posted_at, task_id) processing order (module docstring section
    5), and is this class's own documented calling contract, not
    independently re-validated here (mirrors `features.point_in_time.
    smoothed_reputation`'s own "the caller supplies as_of, this function
    trusts it" discipline).

    INVARIANT (milestone brief Section 7): `0 <= active_commitment_count(w,
    as_of) <= capacity[w]` for every worker `w` and every query time
    `as_of`, at all times -- enforced structurally by `open_commitment`
    refusing to open a commitment beyond capacity, never merely documented.
    """

    def __init__(self, capacity_by_worker: dict):
        self._capacity = dict(capacity_by_worker)
        self._release_times: dict = {worker_id: [] for worker_id in self._capacity}

    def _prune(self, worker_id: str, as_of: pd.Timestamp) -> None:
        times = self._release_times[worker_id]
        if times:
            self._release_times[worker_id] = [t for t in times if t > as_of]

    def active_commitment_count(self, worker_id: str, as_of: pd.Timestamp) -> int:
        self._prune(worker_id, as_of)
        return len(self._release_times[worker_id])

    def is_available(self, worker_id: str, as_of: pd.Timestamp) -> bool:
        """`active_commitment_count(worker_id, as_of) < capacity[worker_id]`
        -- the milestone brief's own default availability rule (Section 7)."""
        return self.active_commitment_count(worker_id, as_of) < self._capacity[worker_id]

    def open_commitment(self, worker_id: str, release_at: pd.Timestamp) -> None:
        """
        Records one new active commitment for `worker_id`, releasing at
        `release_at`. Raises `ValueError` if the worker is already at full
        capacity AT THE TIME this is called (no implicit `as_of`-based
        pruning is applied here -- the caller must have already confirmed
        availability via `is_available` immediately beforehand, exactly
        like every other "caller enforces the invariant, this method
        enforces it structurally too" pairing in this codebase, e.g.
        `models.reward_booking.BookingRewardModel.fit`'s own explicit
        empty-input guard) -- never silently exceeds the capacity invariant.
        """
        current = len(self._release_times[worker_id])
        if current >= self._capacity[worker_id]:
            raise ValueError(
                f"CapacityState.open_commitment: worker_id {worker_id!r} is already at full capacity "
                f"({current}/{self._capacity[worker_id]}) -- caller must check is_available() first"
            )
        self._release_times[worker_id].append(release_at)

    def capacity(self, worker_id: str) -> int:
        return self._capacity[worker_id]


def generate_marketplace_with_capacity(
    world_seed: int,
    observable_tasks: pd.DataFrame,
    observable_workers: pd.DataFrame,
    hidden_workers: pd.DataFrame,
    hidden_customers: pd.DataFrame,
    suitability: pd.DataFrame,
    taxonomy: dict,
    zones: dict,
    detour_factor: float,
    epsilon: float,
    top_n: int,
    capacity_min: int,
    capacity_max: int,
    commitment_duration_days: float,
    policy_id: str = exposure_policy.DEFAULT_POLICY_ID,
):
    """
    The capacity-AWARE replacement for the disabled path's two SEPARATE
    batch calls (`exposure_policy.generate_exposure` then `behavior_model.
    generate_behavior`) -- called ONLY from `simulator.world_builder.
    build_world` when `world_config["worker_capacity"]["enabled"]` is
    `True` (module docstring section 4/5). The disabled path's own two
    calls remain byte-for-byte unchanged and are never touched by this
    function or by importing this module.

    ONE INTERLEAVED PASS, IN (posted_at, task_id) ORDER (module docstring
    section 5): for each task, in turn -- (1) compute W(q) via `simulator.
    candidate_filter.compute_candidate_pool`, UNCHANGED, capacity-
    independent; (2) filter to the subset currently `CapacityState.
    is_available` as of this task's own `posted_at` (module docstring
    section 4's exposure-stage gate); (3) run `exposure_policy.
    apply_exposure_policy` over exactly that available subset; (4) run the
    behavior cascade (`build_task_hidden_state_bundle` + `run_cascade`,
    both UNCHANGED, imported directly from `behavior_model.py`) over the
    resulting exposure; (5) for every row reaching `funnel_depth >=
    BOOKING_FUNNEL_DEPTH_THRESHOLD`, open a commitment releasing at
    `booked_at + commitment_duration_days` (module docstring section 3).
    Steps (1)-(5) for one task never read any information from a LATER
    task in this order (module docstring section 5's ordering IS the
    causality guarantee -- there is no separate leakage check to perform
    beyond "process in this exact order and never look ahead," which this
    function's single top-to-bottom loop structurally cannot violate).

    Returns `(interactions_df, behavior_draws_df, exposure_df)` -- the
    identical THREE pieces of information `simulator.world_builder.
    build_world`'s disabled path already assembles from its own two
    separate calls (`generate_exposure`'s own return value as `exposure_df`,
    `generate_behavior`'s own two return values as `interactions_df`/
    `behavior_draws_df`), so the caller's own return-dict shape is
    unaffected by which path was taken (verified directly against tests/
    test_world_builder_orchestration.py's own `len(result["interactions"])
    == len(result["exposure"])` invariant, which this function's own
    `exposure_df` satisfies identically to the disabled path's).
    """
    if len(observable_tasks) == 0:
        empty_interactions = pd.DataFrame(columns=INTERACTION_COLUMNS)
        empty_draws = pd.DataFrame(columns=BEHAVIOR_DRAW_COLUMNS)
        empty_exposure = pd.DataFrame(columns=exposure_policy.EXPOSURE_COLUMNS)
        return empty_interactions, empty_draws, empty_exposure

    ordered_tasks = observable_tasks.sort_values(["posted_at", "task_id"], kind="mergesort").reset_index(drop=True)
    centroids = candidate_filter.zone_centroids(zones)

    capacity_by_worker = generate_worker_capacity(world_seed, observable_workers["worker_id"], capacity_min, capacity_max)
    state = CapacityState(capacity_by_worker.to_dict())
    duration = pd.Timedelta(days=commitment_duration_days)

    hidden_workers_idx = hidden_workers.set_index("worker_id")
    observable_workers_idx = observable_workers.set_index("worker_id")
    hidden_customers_idx = hidden_customers.set_index("customer_id")
    suitability_by_pair = {
        (t, w): s for t, w, s in zip(suitability["task_id"], suitability["worker_id"], suitability["S"])
    }

    all_interactions = []
    all_draws = []
    all_exposure = []
    interaction_counter = 0
    # A stable, deterministic, sufficiently-wide ID scheme: an upper bound
    # on the TOTAL exposure rows any capacity-enabled world could ever
    # produce (every task's shown-list is at most top_n) -- computed
    # upfront, unlike the disabled path's own len(exposure)-based width,
    # because this path's actual final exposure count is not known until
    # generation completes (module docstring section 5: exposure here is
    # itself a per-task, capacity-dependent OUTCOME, not a precomputed
    # input). Always >= the disabled path's own id_width for the same
    # (n_tasks, top_n), so interaction_id remains a fixed-width, sortable
    # string exactly like the disabled path's own convention.
    id_width = max(6, len(str(len(ordered_tasks) * top_n)))

    for _, task in ordered_tasks.iterrows():
        task_id = task["task_id"]
        as_of = task["posted_at"]

        pool = candidate_filter.compute_candidate_pool(task, observable_workers, taxonomy, centroids, detour_factor)
        if len(pool) == 0:
            continue

        available_mask = pool["worker_id"].apply(lambda worker_id: state.is_available(worker_id, as_of))
        available_pool = pool.loc[available_mask]
        if len(available_pool) == 0:
            continue

        # M16: a FRESH, task-keyed exposure Generator per task (never a
        # stream shared across this loop's own (posted_at, task_id) order)
        # -- see exposure_policy.task_keyed_rng's own docstring. This is
        # the exact fix for the RNG-reordering contamination M15's
        # control/treatment diagnostic discovered: a task's exposure draw
        # now depends only on its own task_id, so it is identical to the
        # disabled path's own draw for that task whenever that task is not
        # itself capacity-constrained (both paths derive from the same
        # task_keyed_rng call), regardless of which order either path
        # visits tasks in.
        exposure_rng = exposure_policy.task_keyed_rng(world_seed, exposure_policy.EXPOSURE_SPAWN_KEY, task_id)
        exposure_records = exposure_policy.apply_exposure_policy(
            task, available_pool, taxonomy, centroids, detour_factor, epsilon, top_n, policy_id, exposure_rng,
        )
        if len(exposure_records) == 0:
            continue
        all_exposure.append(exposure_records)

        customer_row = hidden_customers_idx.loc[task["customer_id"]]
        shown_worker_ids = exposure_records["worker_id"].tolist()
        bundle = build_task_hidden_state_bundle(
            task, customer_row, shown_worker_ids, hidden_workers_idx, observable_workers_idx, suitability_by_pair, taxonomy,
        )
        # M16: a FRESH, task-keyed behavior draw source per task -- the
        # SAME KeyedGenerationDrawSource simulator.behavior_model.
        # generate_behavior itself now uses (namespace (8,)), so a task
        # unaffected by capacity draws IDENTICAL behavior outcomes in both
        # the disabled and enabled paths.
        behavior_rng = KeyedGenerationDrawSource(world_seed, task_id)
        outcome = run_cascade(exposure_records[["worker_id", "rank_position"]], bundle, behavior_rng)

        policy_id_by_worker = dict(zip(exposure_records["worker_id"], exposure_records["policy_id"]))
        for row in outcome["interactions"]:
            interaction_counter += 1
            all_interactions.append({
                "interaction_id": f"interaction_{interaction_counter:0{id_width}d}",
                "task_id": task_id,
                "worker_id": row["worker_id"],
                "rank_position": row["rank_position"],
                "funnel_depth": row["funnel_depth"],
                "booking_outcome": row["booking_outcome"],
                "rating": row["rating"],
                "viewed_at": row["viewed_at"],
                "contacted_at": row["contacted_at"],
                "booked_at": row["booked_at"],
                "completed_at": row["completed_at"],
                "policy_id": policy_id_by_worker[row["worker_id"]],
            })
            if row["funnel_depth"] >= BOOKING_FUNNEL_DEPTH_THRESHOLD and pd.notna(row["booked_at"]):
                state.open_commitment(row["worker_id"], row["booked_at"] + duration)
        for draw in outcome["behavior_draws"]:
            all_draws.append({"task_id": task_id, **draw})

    interactions_df = pd.DataFrame(all_interactions, columns=INTERACTION_COLUMNS)
    draws_df = pd.DataFrame(all_draws, columns=BEHAVIOR_DRAW_COLUMNS)
    exposure_df = (
        pd.concat(all_exposure, ignore_index=True) if all_exposure else pd.DataFrame(columns=exposure_policy.EXPOSURE_COLUMNS)
    )
    return interactions_df, draws_df, exposure_df
