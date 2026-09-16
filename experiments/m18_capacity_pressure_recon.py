"""
experiments/m18_capacity_pressure_recon.py

M18 (Capacity-Pressure Sensitivity Reconnaissance) -- NOT a recommendation
evaluation. M17 established that the canonical configuration (capacity
min=2/max=4, commitment_duration_days=2, 60 workers/150 tasks/90-day
window) produces almost no capacity pressure: exactly 1 constrained
opportunity across 20 seeds, and the resulting `worker_active_commitment_
count` feature is too sparse (~3-4% nonzero) for the frozen LightGBM
`min_child_samples=20` to ever split on.

THE QUESTION THIS MODULE ANSWERS: what parameter regime produces
meaningful, plausible worker-capacity utilization, using ONLY existing
world-config knobs, with the smallest possible causal footprint on
everything else in the marketplace (worker/task/customer generation,
suitability, candidate filtering, exposure/behavior probabilities)? This
module measures PRESSURE ONLY -- no oracle, no IPS/SNIPS/DR, no T0/B0/B1,
no LightGBM. Recommendation-quality evaluation is explicitly deferred to a
later milestone, once a pressure regime is chosen on marketplace grounds
alone.

===============================================================================
GROUNDING: WHY commitment_duration_days IS THE FIRST LEVER INVESTIGATED
===============================================================================

Before choosing any value, the real (uncapacitated) control worlds for
seeds 301-303 were inspected directly (see this milestone's own final
report for the numbers): only ~29-33 of 60 workers ever get booked at all,
11-17 of them get booked 2+ times, and for those repeat-booked workers the
inter-booking gap has p25 ~5-9 days, median ~13-17 days, p75 ~26-35 days.
At the canonical `commitment_duration_days=2`, only gaps shorter than 2
days ever overlap -- a tiny fraction of the observed gap distribution,
which is exactly why M17 found near-zero pressure. Lengthening the
occupancy window alone, with capacity min/max and everything else held
fixed, should capture a growing share of these REAL, already-occurring
gaps as "still active" -- without touching worker/task/customer
generation, suitability, candidate filtering
(`simulator.candidate_filter.compute_candidate_pool` never reads
`worker_capacity`), or any behavior probability (`simulator.
behavior_model` never reads it either). This is `simulator.worker_capacity`'s
own documented design (module docstring, design decision 4): capacity
gates ONLY which already-computed W(q) members reach `apply_exposure_
policy`. Capacity min/max (a SECOND, only slightly larger-footprint lever
-- it also reshapes each worker's OWN availability-ceiling heterogeneity,
still never touching suitability) is investigated second, at a duration
fixed from the first sweep's own findings. Temporal density (n_workers/
n_tasks/window_days) is deliberately NOT swept here -- per this milestone's
own design principle, it has by far the largest causal footprint (it
changes candidate-pool density, exposure competition, booking rates, and
training-population composition simultaneously) and is reserved as a
last resort only if A and B both prove inadequate, which the findings
below show they do not.

===============================================================================
REUSE DISCIPLINE
===============================================================================

  - World construction: `experiments.run_single.acquire_world` -- UNMODIFIED.
  - Capacity mechanism itself: `simulator.worker_capacity.
    generate_worker_capacity`/`CapacityState` -- UNMODIFIED, called
    read-only, exactly mirroring `experiments.m15_capacity_evaluation.
    compute_capacity_pressure_stats`'s own established replay pattern (that
    function itself is also reused directly below for the core pressure
    counts -- never reimplemented).
  - Candidate pool: `simulator.candidate_filter.compute_candidate_pool`/
    `compute_all_candidate_pools` -- UNMODIFIED.
  - Exposure reconstruction: `experiments.run_multi.
    compute_world_actual_exposure` (control) and `experiments.m15_capacity_
    evaluation.compute_world_actual_exposure_capacity_aware` (treatment) --
    UNMODIFIED, both already M16-correct (event-keyed).
  - PIT-safe feature: `features.point_in_time.worker_active_commitment_count`
    -- UNMODIFIED, called directly with THIS world's own real
    `commitment_duration_days` (never the frozen `DEFAULT_COMMITMENT_
    DURATION_DAYS=2` that `experiments.run_single.build_split_feature_frame`
    silently substitutes -- see below, "WHY NOT `build_split_feature_frame`").
  - Config builders: `experiments.m15_capacity_evaluation.
    CANONICAL_BASE_WORLD_CONFIG`/`control_world_config` -- UNMODIFIED,
    reused verbatim. `treatment_world_config` itself is NOT reused (it
    hardcodes M15/M17's own fixed min=2/max=4/duration=2) -- this module
    defines its own `pressure_treatment_world_config`, identical in SHAPE,
    parameterized over the axes this milestone actually varies.

WHY NOT `experiments.run_single.build_split_feature_frame` FOR THE
COMMITMENT-COUNT FEATURE: `experiments.m15_capacity_evaluation`'s own module
docstring already documents that `build_split_feature_frame`'s
`FeatureBuildContext` never threads a per-world `commitment_duration_days`
value, so `worker_active_commitment_count` always uses ITS OWN frozen
default (2 days) through that path regardless of what a world's actual
configured duration is. M15/M17 could ignore this because they fixed
duration=2 for every treatment world (so the default happened to be
correct). M18 deliberately VARIES duration, so using `build_split_feature_
frame` here would silently mis-align the feature's assumed occupancy window
from the true generation-time window for every non-default duration -- a
self-inflicted confound. This module therefore calls `features.point_in_
time.worker_active_commitment_count` directly, passing each world's own
real `commitment_duration_days` explicitly, for every tested configuration.

NO RECOMMENDER EVALUATION: this module imports no `models/`, no `evaluation.
oracle_metrics`/`ips`/`dr`/`policy_evaluation`/`significance`. Verified by
`tests/test_m18_capacity_pressure_recon.py::test_module_imports_no_recommender_evaluation_code`.
"""

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from evaluation.funnel_metrics import load_ground_truth
from experiments.m15_capacity_evaluation import (
    CANONICAL_BASE_WORLD_CONFIG,
    CapacityPressureStats,
    compute_capacity_pressure_stats,
    compute_world_actual_exposure_capacity_aware,
    control_world_config,
)
from experiments.run_multi import compute_world_actual_exposure
from experiments.run_single import acquire_world
from features.point_in_time import worker_active_commitment_count
from simulator import candidate_filter
from simulator.worker_capacity import CapacityState, generate_worker_capacity

# ---------------------------------------------------------------------------
# Config builder -- mirrors experiments.m15_capacity_evaluation.
# treatment_world_config's own shape exactly, parameterized over the axes
# this milestone varies (that function itself is NOT modified: M15/M17's
# own fixed-value version is frozen, completed, already-reviewed work).
# ---------------------------------------------------------------------------

RECON_SEEDS: tuple = (301, 302, 303)
M18_RUN_ROOT = "runs/m18_capacity_pressure_recon"


def pressure_treatment_world_config(
    world_seed: int,
    *,
    capacity_min: int,
    capacity_max: int,
    commitment_duration_days: float,
    base: dict = CANONICAL_BASE_WORLD_CONFIG,
) -> dict:
    cfg = dict(base)
    cfg["world_seed"] = world_seed
    cfg["worker_capacity"] = {
        "enabled": True,
        "min": capacity_min,
        "max": capacity_max,
        "commitment_duration_days": commitment_duration_days,
    }
    return cfg


# ---------------------------------------------------------------------------
# CRN sanity check -- generalized sibling of `experiments.m17_capacity_
# clean_evaluation.run_crn_diagnostic` for an ARBITRARY treatment config
# (that function itself is not reused/modified: it is hardwired to M15/M17's
# own fixed capacity values via `experiments.m15_capacity_evaluation.
# treatment_world_config`). Same checks, same underlying reused primitives
# (`acquire_world`, `load_ground_truth`, `compute_world_actual_exposure`,
# `compute_world_actual_exposure_capacity_aware`, `CapacityState`, `generate_
# worker_capacity`, `candidate_filter`), never reimplemented.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CRNSanityResult:
    world_seed: int
    control_world_id: str
    treatment_world_id: str
    upstream_identical: bool
    n_tasks: int
    n_never_constrained_tasks: int
    n_ever_constrained_tasks: int
    n_never_constrained_exposure_mismatches: int
    n_never_constrained_interaction_mismatches: int


def _classify_tasks_by_constraint(treatment_world, treatment_cfg: dict, taxonomy: dict, zones: dict) -> tuple:
    """Single forward `CapacityState` replay pass -- returns
    `(never_constrained_task_ids, ever_constrained_task_ids,
    workers_ever_unavailable)`, all as sets. The third element is collected
    in the SAME pass (never a second, redundant replay)."""
    worker_capacity_cfg = treatment_cfg["worker_capacity"]
    capacity_by_worker = generate_worker_capacity(
        treatment_cfg["world_seed"], treatment_world.workers["worker_id"].tolist(),
        worker_capacity_cfg["min"], worker_capacity_cfg["max"],
    )
    centroids = candidate_filter.zone_centroids(zones)
    detour_factor = treatment_cfg["detour_factor"]
    duration = pd.Timedelta(days=worker_capacity_cfg["commitment_duration_days"])
    state = CapacityState({w: int(c) for w, c in capacity_by_worker.items()})

    tasks_sorted = treatment_world.tasks.sort_values(["posted_at", "task_id"], kind="mergesort")
    interactions_by_task = {tid: grp for tid, grp in treatment_world.interactions.groupby("task_id")}

    never_constrained, ever_constrained, workers_affected = set(), set(), set()
    for _, task in tasks_sorted.iterrows():
        task_id = task["task_id"]
        as_of = task["posted_at"]
        pool = candidate_filter.compute_candidate_pool(task, treatment_world.workers, taxonomy, centroids, detour_factor)
        unavailable = [w for w in pool["worker_id"] if not state.is_available(w, as_of)]
        (ever_constrained if unavailable else never_constrained).add(task_id)
        workers_affected.update(unavailable)

        rows = interactions_by_task.get(task_id)
        if rows is not None:
            for _, row in rows.iterrows():
                if row["funnel_depth"] >= 3 and pd.notna(row["booked_at"]):
                    state.open_commitment(row["worker_id"], row["booked_at"] + duration)

    return never_constrained, ever_constrained, workers_affected


def run_crn_sanity_check(
    world_seed: int, treatment_cfg: dict, taxonomy: dict, zones: dict, *,
    ground_truth_root: str, observable_root: str, cache_root: str,
) -> CRNSanityResult:
    control_cfg = control_world_config(world_seed, base=dict(
        {k: v for k, v in treatment_cfg.items() if k not in ("worker_capacity",)}
    ))
    control_world = acquire_world(
        world_seed, control_cfg, taxonomy, zones,
        ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
    )
    treatment_world = acquire_world(
        world_seed, treatment_cfg, taxonomy, zones,
        ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
    )

    upstream_identical = True
    for key in ("workers", "customers", "tasks", "split_assignment"):
        a, b = getattr(control_world, key), getattr(treatment_world, key)
        if not a.reset_index(drop=True).equals(b.reset_index(drop=True)):
            upstream_identical = False

    control_gt = load_ground_truth(control_world.world_id, ground_truth_root=ground_truth_root)
    treatment_gt = load_ground_truth(treatment_world.world_id, ground_truth_root=ground_truth_root)
    if not control_gt.hidden_workers.reset_index(drop=True).equals(treatment_gt.hidden_workers.reset_index(drop=True)):
        upstream_identical = False
    if control_gt.suitability_by_pair != treatment_gt.suitability_by_pair:
        upstream_identical = False

    never_constrained, ever_constrained, _ = _classify_tasks_by_constraint(treatment_world, treatment_cfg, taxonomy, zones)

    exposures_control = compute_world_actual_exposure(control_world, world_seed, taxonomy, zones, control_cfg)
    exposures_treatment = compute_world_actual_exposure_capacity_aware(treatment_world, world_seed, taxonomy, zones, treatment_cfg)
    interactions_control = control_world.interactions.set_index(["task_id", "worker_id"])
    interactions_treatment = treatment_world.interactions.set_index(["task_id", "worker_id"])

    n_exposure_mismatches = 0
    n_interaction_mismatches = 0
    for task_id in never_constrained:
        exp_c = exposures_control.get(task_id)
        exp_t = exposures_treatment.get(task_id)
        c_ranking = exp_c.exposed_ranking if exp_c is not None else ()
        t_ranking = exp_t.exposed_ranking if exp_t is not None else ()
        c_props = dict(zip(exp_c.exposure_records["worker_id"], exp_c.exposure_records["propensity"])) if exp_c is not None else {}
        t_props = dict(zip(exp_t.exposure_records["worker_id"], exp_t.exposure_records["propensity"])) if exp_t is not None else {}
        if c_ranking != t_ranking or c_props != t_props:
            n_exposure_mismatches += 1
            continue
        for worker_id in c_ranking:
            key = (task_id, worker_id)
            c_depth = int(interactions_control.loc[key, "funnel_depth"]) if key in interactions_control.index else None
            t_depth = int(interactions_treatment.loc[key, "funnel_depth"]) if key in interactions_treatment.index else None
            if c_depth != t_depth:
                n_interaction_mismatches += 1

    return CRNSanityResult(
        world_seed=world_seed,
        control_world_id=control_world.world_id,
        treatment_world_id=treatment_world.world_id,
        upstream_identical=upstream_identical,
        n_tasks=len(treatment_world.tasks),
        n_never_constrained_tasks=len(never_constrained),
        n_ever_constrained_tasks=len(ever_constrained),
        n_never_constrained_exposure_mismatches=n_exposure_mismatches,
        n_never_constrained_interaction_mismatches=n_interaction_mismatches,
    )


# ---------------------------------------------------------------------------
# Pressure reconnaissance -- the core measurement this milestone exists to
# produce. Every metric is either read directly from `experiments.m15_
# capacity_evaluation.compute_capacity_pressure_stats` (reused unmodified)
# or computed read-only from already-persisted `world.interactions` plus
# the same `CapacityState`/`generate_worker_capacity` replay that function
# itself uses -- never a new simulator mechanism.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PressureReconResult:
    config_label: str
    world_seed: int
    control_world_id: str
    treatment_world_id: str
    capacity_min: int
    capacity_max: int
    capacity_mean: float
    commitment_duration_days: float
    n_workers: int
    n_tasks: int
    n_bookings: int
    n_constrained_opportunities: int
    n_tasks_affected: int
    n_workers_affected: int
    fraction_tasks_affected: float
    fraction_opportunities_blocked: float
    total_candidate_opportunities: int
    # Peak concurrent active commitments reached by each worker (0 if never
    # booked), summarized ACROSS the n_workers workers.
    peak_active_commitments_mean: float
    peak_active_commitments_median: float
    peak_active_commitments_p90: float
    peak_active_commitments_p95: float
    peak_active_commitments_max: float
    # Time-based utilization: for each worker, the fraction of the
    # observation window during which they hold at least one active
    # commitment (union of [booked_at, booked_at+duration) intervals,
    # clipped to the window), summarized ACROSS workers.
    utilization_mean: float
    utilization_median: float
    utilization_p90: float
    utilization_p95: float
    utilization_max: float
    # worker_active_commitment_count, computed via features.point_in_time
    # with THIS world's own real duration, over every (task, worker) pair
    # in the FULL candidate population (every task's W(q), not a train/test
    # split -- no modeling happens in this milestone).
    commitment_feature_n: int
    commitment_feature_fraction_zero: float
    commitment_feature_fraction_nonzero: float
    commitment_feature_mean: float
    commitment_feature_median: float
    commitment_feature_p90: float
    commitment_feature_p95: float
    commitment_feature_p99: float
    commitment_feature_max: float
    # Exposure consequences (ever-constrained tasks only).
    n_tasks_with_changed_exposed_set: int
    n_tasks_with_propensity_only_change: int
    mean_propensity_change_on_affected_tasks: float
    max_propensity_change_on_affected_tasks: float


def _peak_active_commitments_and_utilization(
    treatment_world, treatment_cfg: dict, window_days: int,
) -> tuple:
    """Per-worker PEAK concurrent commitment count and union-of-intervals
    occupied duration, computed directly from `world.interactions`' own
    `booked_at` column plus this world's own `commitment_duration_days` --
    a plain interval-overlap calculation, deliberately NOT routed through
    `CapacityState` (that class's `open_commitment` assumes its caller has
    already confirmed availability via a preceding `is_available` call,
    which triggers its own lazy pruning as a side effect -- module
    docstring's own documented calling contract; a bare chronological
    replay of already-realized bookings, with no interleaved `is_available`
    calls, would violate that contract and raise `ValueError` on stale,
    never-pruned commitments). Every real booking already satisfies the
    generation-time capacity invariant by construction (M14's own
    `generate_marketplace_with_capacity` gates exposure on availability
    before any booking can occur), so this function needs no gating logic
    at all -- only counting. Returns
    (peak_by_worker: dict, utilization_by_worker: dict)."""
    worker_ids = treatment_world.workers["worker_id"].tolist()
    duration = pd.Timedelta(days=treatment_cfg["worker_capacity"]["commitment_duration_days"])

    bookings = treatment_world.interactions.loc[
        (treatment_world.interactions["funnel_depth"] >= 3) & treatment_world.interactions["booked_at"].notna()
    ]

    peak_by_worker = {w: 0 for w in worker_ids}
    intervals_by_worker = {w: [] for w in worker_ids}
    for worker_id, group in bookings.groupby("worker_id"):
        intervals = [(booked_at, booked_at + duration) for booked_at in group["booked_at"]]
        intervals_by_worker[worker_id] = intervals
        # Classic sweep-line max-overlap: +1 at each interval start, -1 at
        # each interval end, running sum peaks at maximum concurrency.
        events = sorted([(s, 1) for s, _ in intervals] + [(e, -1) for _, e in intervals])
        running = 0
        peak = 0
        for _, delta in events:
            running += delta
            peak = max(peak, running)
        peak_by_worker[worker_id] = peak

    window_start = treatment_world.tasks["posted_at"].min()
    window_end = window_start + pd.Timedelta(days=window_days)
    utilization_by_worker = {}
    for worker_id, intervals in intervals_by_worker.items():
        if not intervals:
            utilization_by_worker[worker_id] = 0.0
            continue
        clipped = [(max(s, window_start), min(e, window_end)) for s, e in intervals]
        clipped = [(s, e) for s, e in clipped if e > s]
        clipped.sort()
        merged = []
        for s, e in clipped:
            if merged and s <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        occupied_seconds = sum((e - s).total_seconds() for s, e in merged)
        window_seconds = (window_end - window_start).total_seconds()
        utilization_by_worker[worker_id] = occupied_seconds / window_seconds if window_seconds > 0 else 0.0

    return peak_by_worker, utilization_by_worker


def _percentile_stats(values: Sequence[float]) -> dict:
    arr = np.asarray(list(values), dtype=float)
    if len(arr) == 0:
        nan = float("nan")
        return dict(mean=nan, median=nan, p90=nan, p95=nan, max=nan)
    return dict(
        mean=float(np.mean(arr)), median=float(np.percentile(arr, 50)),
        p90=float(np.percentile(arr, 90)), p95=float(np.percentile(arr, 95)), max=float(np.max(arr)),
    )


def _commitment_feature_over_full_population(
    world, world_config: dict, taxonomy: dict, zones: dict,
) -> dict:
    """`worker_active_commitment_count`, computed with THIS world's own
    real `commitment_duration_days` (module docstring, "WHY NOT build_
    split_feature_frame"), over every (task_id, worker_id) pair in the
    FULL candidate population (`candidate_filter.compute_all_candidate_
    pools`, reused unmodified) -- no train/test split, since no model is
    fit in this milestone."""
    duration = world_config["worker_capacity"]["commitment_duration_days"]
    pairs = candidate_filter.compute_all_candidate_pools(
        world.tasks, world.workers, taxonomy, zones, world_config["detour_factor"],
    )
    tasks_idx = world.tasks.set_index("task_id")
    worker_ids_all = world.workers["worker_id"].tolist()

    values = []
    for task_id, group in pairs.groupby("task_id"):
        as_of = tasks_idx.loc[task_id, "posted_at"]
        counts = worker_active_commitment_count(world.interactions, group["worker_id"].tolist(), as_of, duration)
        values.extend(counts.tolist())

    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0:
        nan = float("nan")
        return dict(n=0, fraction_zero=nan, fraction_nonzero=nan, mean=nan, median=nan, p90=nan, p95=nan, p99=nan, max=nan)
    return dict(
        n=n,
        fraction_zero=float((values == 0).mean()),
        fraction_nonzero=float((values != 0).mean()),
        mean=float(values.mean()),
        median=float(np.percentile(values, 50)),
        p90=float(np.percentile(values, 90)),
        p95=float(np.percentile(values, 95)),
        p99=float(np.percentile(values, 99)),
        max=float(values.max()),
    )


def _exposure_consequences(
    control_world, treatment_world, treatment_cfg: dict, world_seed: int, taxonomy: dict, zones: dict,
    ever_constrained_tasks: set,
) -> dict:
    """For tasks classified as ever-constrained (module-level replay,
    already computed by the caller), compares the CONTROL exposure
    reconstruction (`experiments.run_multi.compute_world_actual_exposure`,
    unmodified) against the TREATMENT one (`experiments.m15_capacity_
    evaluation.compute_world_actual_exposure_capacity_aware`, unmodified)
    -- both already M16-correct. Splits into: tasks whose SHOWN worker set
    changed outright, vs. tasks whose shown set is identical but at least
    one shown worker's propensity changed (the pool-size-denominator
    effect documented in M17's seed-318 case study)."""
    control_cfg = control_world_config(world_seed, base=dict(
        {k: v for k, v in treatment_cfg.items() if k != "worker_capacity"}
    ))
    exposures_control = compute_world_actual_exposure(control_world, world_seed, taxonomy, zones, control_cfg)
    exposures_treatment = compute_world_actual_exposure_capacity_aware(treatment_world, world_seed, taxonomy, zones, treatment_cfg)

    n_changed_set = 0
    n_propensity_only = 0
    propensity_diffs = []
    for task_id in ever_constrained_tasks:
        exp_c = exposures_control.get(task_id)
        exp_t = exposures_treatment.get(task_id)
        c_ranking = exp_c.exposed_ranking if exp_c is not None else ()
        t_ranking = exp_t.exposed_ranking if exp_t is not None else ()
        if set(c_ranking) != set(t_ranking):
            n_changed_set += 1
            continue
        c_props = dict(zip(exp_c.exposure_records["worker_id"], exp_c.exposure_records["propensity"])) if exp_c is not None else {}
        t_props = dict(zip(exp_t.exposure_records["worker_id"], exp_t.exposure_records["propensity"])) if exp_t is not None else {}
        diffs = [abs(c_props[w] - t_props[w]) for w in c_props if w in t_props]
        if diffs and any(d > 0 for d in diffs):
            n_propensity_only += 1
            propensity_diffs.extend(diffs)

    return dict(
        n_tasks_with_changed_exposed_set=n_changed_set,
        n_tasks_with_propensity_only_change=n_propensity_only,
        mean_propensity_change_on_affected_tasks=float(np.mean(propensity_diffs)) if propensity_diffs else float("nan"),
        max_propensity_change_on_affected_tasks=float(np.max(propensity_diffs)) if propensity_diffs else float("nan"),
    )


def run_pressure_recon(
    config_label: str,
    world_seed: int,
    *,
    capacity_min: int,
    capacity_max: int,
    commitment_duration_days: float,
    taxonomy: dict,
    zones: dict,
    ground_truth_root: str,
    observable_root: str,
    cache_root: str,
    base: dict = CANONICAL_BASE_WORLD_CONFIG,
) -> PressureReconResult:
    """`base` overrides `CANONICAL_BASE_WORLD_CONFIG` -- used only by this
    module's own tests, to run on a small fixture world; the real M18
    reconnaissance (`main` below) always uses the canonical 60/40/150
    world, per this milestone's own "same canonical base configuration"
    instruction."""
    treatment_cfg = pressure_treatment_world_config(
        world_seed, capacity_min=capacity_min, capacity_max=capacity_max,
        commitment_duration_days=commitment_duration_days, base=base,
    )
    control_cfg = control_world_config(world_seed, base=base)
    roots = dict(ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root)

    control_world = acquire_world(world_seed, control_cfg, taxonomy, zones, **roots)
    treatment_world = acquire_world(world_seed, treatment_cfg, taxonomy, zones, **roots)

    pressure: CapacityPressureStats = compute_capacity_pressure_stats(treatment_world, treatment_cfg, taxonomy, zones)

    never_constrained, ever_constrained, workers_affected = _classify_tasks_by_constraint(
        treatment_world, treatment_cfg, taxonomy, zones,
    )

    total_opportunities = int(
        candidate_filter.compute_all_candidate_pools(
            treatment_world.tasks, treatment_world.workers, taxonomy, zones, treatment_cfg["detour_factor"],
        ).shape[0]
    )

    peak_by_worker, utilization_by_worker = _peak_active_commitments_and_utilization(
        treatment_world, treatment_cfg, treatment_cfg["window_days"],
    )
    peak_stats = _percentile_stats(peak_by_worker.values())
    util_stats = _percentile_stats(utilization_by_worker.values())

    commitment_feature_stats = _commitment_feature_over_full_population(treatment_world, treatment_cfg, taxonomy, zones)

    exposure_consequences = _exposure_consequences(
        control_world, treatment_world, treatment_cfg, world_seed, taxonomy, zones, ever_constrained,
    )

    return PressureReconResult(
        config_label=config_label,
        world_seed=world_seed,
        control_world_id=control_world.world_id,
        treatment_world_id=treatment_world.world_id,
        capacity_min=pressure.capacity_min,
        capacity_max=pressure.capacity_max,
        capacity_mean=pressure.capacity_mean,
        commitment_duration_days=commitment_duration_days,
        n_workers=pressure.n_workers,
        n_tasks=pressure.n_tasks,
        n_bookings=pressure.n_bookings,
        n_constrained_opportunities=pressure.n_constrained_opportunities,
        n_tasks_affected=pressure.n_tasks_affected,
        n_workers_affected=len(workers_affected),
        fraction_tasks_affected=pressure.fraction_tasks_affected,
        fraction_opportunities_blocked=(pressure.n_constrained_opportunities / total_opportunities) if total_opportunities else float("nan"),
        total_candidate_opportunities=total_opportunities,
        peak_active_commitments_mean=peak_stats["mean"],
        peak_active_commitments_median=peak_stats["median"],
        peak_active_commitments_p90=peak_stats["p90"],
        peak_active_commitments_p95=peak_stats["p95"],
        peak_active_commitments_max=peak_stats["max"],
        utilization_mean=util_stats["mean"],
        utilization_median=util_stats["median"],
        utilization_p90=util_stats["p90"],
        utilization_p95=util_stats["p95"],
        utilization_max=util_stats["max"],
        commitment_feature_n=commitment_feature_stats["n"],
        commitment_feature_fraction_zero=commitment_feature_stats["fraction_zero"],
        commitment_feature_fraction_nonzero=commitment_feature_stats["fraction_nonzero"],
        commitment_feature_mean=commitment_feature_stats["mean"],
        commitment_feature_median=commitment_feature_stats["median"],
        commitment_feature_p90=commitment_feature_stats["p90"],
        commitment_feature_p95=commitment_feature_stats["p95"],
        commitment_feature_p99=commitment_feature_stats["p99"],
        commitment_feature_max=commitment_feature_stats["max"],
        n_tasks_with_changed_exposed_set=exposure_consequences["n_tasks_with_changed_exposed_set"],
        n_tasks_with_propensity_only_change=exposure_consequences["n_tasks_with_propensity_only_change"],
        mean_propensity_change_on_affected_tasks=exposure_consequences["mean_propensity_change_on_affected_tasks"],
        max_propensity_change_on_affected_tasks=exposure_consequences["max_propensity_change_on_affected_tasks"],
    )
