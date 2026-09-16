"""
experiments/m17_capacity_clean_evaluation.py

M17 (Clean Re-Evaluation of Worker Capacity Under Deterministic Event-Keyed
RNG) -- re-asks M15's own question ("does the M14 worker-capacity mechanism
create a genuinely useful, learnable historical signal for recommendation?")
now that M16 (Deterministic Event/RNG Semantics for Stateful Marketplace
Simulation) has removed the task-iteration-order contamination M15's own
diagnostic discovered in its control/treatment comparison.

===============================================================================
WHY THIS IS A THIN WRAPPER, NOT A NEW EVALUATOR
===============================================================================

`experiments.m15_capacity_evaluation` already IS the M16-compatible
evaluator -- verified by inspection before writing a single line of this
module, per this milestone's own "first inspect, then decide" instruction.
Concretely:

  - `CANONICAL_BASE_WORLD_CONFIG`/`CANONICAL_SEEDS`/`CAPACITY_MIN`/
    `CAPACITY_MAX`/`CAPACITY_COMMITMENT_DURATION_DAYS` in that module are
    ALREADY byte-identical to this milestone's own control/treatment
    configuration and seed range (n_workers=60, n_customers=40, n_tasks=150,
    window_days=90, detour_factor=1.3, exposure_top_n=8,
    baseline_policy_epsilon=0.15, capacity min=2/max=4/duration=2, seeds
    301-320) -- verified by `_assert_config_matches_m17_spec` below, run at
    import time, so any future drift in either module fails loudly rather
    than silently invalidating this milestone's comparability claim.
  - `run_m15_seed`/`run_m15` already compute every quantity this milestone's
    spec asks for (capacity pressure, commitment-feature diagnostics, T0
    oracle-ranking summaries against both oracles, BASE-vs-CAPACITY feature
    ablation, IPS/SNIPS/DR-vs-oracle diagnostics) for both control and
    treatment, per seed.
  - Critically, `experiments.m15_capacity_evaluation`'s own module docstring
    already documents an "M16 UPDATE" pass: `compute_world_actual_exposure_
    capacity_aware` (the treatment-side exposure reconstruction this
    module's estimator diagnostics depend on) was already updated to derive
    the same `exposure_policy.task_keyed_rng`-keyed Generator per task that
    `simulator.worker_capacity.generate_marketplace_with_capacity` itself
    now uses -- verified directly by the ALREADY-PASSING
    `tests/test_m15_capacity_evaluation.py::
    test_capacity_aware_exposure_replay_matches_build_world_exactly` and
    `experiments.run_multi.compute_world_actual_exposure`'s own matching
    M16 update (control-side reconstruction) -- so BOTH exposure
    reconstructions this milestone's estimator diagnostics rely on already
    match real, keyed, M16-era simulator output. There is no stale
    sequential-stream reconstruction left anywhere in this pipeline.

CONSEQUENCE: this module reuses `experiments.m15_capacity_evaluation`'s
config builders and `run_m15_seed`/`run_m15` UNCHANGED (imported directly,
never copied) for the actual per-seed computation. What this module adds,
additively, is M17-SPECIFIC:

  1. A CRN diagnostic that reconstructs actual exposure for BOTH conditions
     and classifies every task as capacity-"never-constrained" or "ever-
     constrained" against the treatment world's own real interactions (the
     exact invariant `tests/test_m16_deterministic_rng.py::
     test_control_treatment_unaffected_tasks_are_byte_identical_affected_
     tasks_legitimately_differ` already verifies on a small fixture world --
     this module re-runs the identical check on the REAL canonical 60/40/150
     world for a handful of seeds, never inventing a new causal-
     identification framework).
  2. `worker_active_commitment_count` percentile diagnostics
     (median/p90/p95/p99) that `compute_commitment_feature_diagnostics`
     itself does not report (it reports fraction_zero/fraction_nonzero/
     mean/max only) -- computed by reusing the SAME `build_split_feature_
     frame("M14_CAPACITY", ...)` call M15's own diagnostic already makes,
     never a second feature-computation path.
  3. Report assembly and persistence under `runs/m17_capacity_clean/`,
     entirely separate from `runs/m15/` and `runs/m15_capacity_evaluation/`.

Nothing in `experiments.m15_capacity_evaluation`, `simulator.worker_capacity`,
`simulator.exposure_policy`, `simulator.behavior_model`, `experiments.
run_multi`, or any other frozen M8-M16 module is modified by this milestone.
"""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from evaluation.funnel_metrics import load_ground_truth
from experiments.m15_capacity_evaluation import (
    CANONICAL_BASE_WORLD_CONFIG,
    CANONICAL_SEEDS,
    CAPACITY_COMMITMENT_DURATION_DAYS,
    CAPACITY_MAX,
    CAPACITY_MIN,
    ESTIMATOR_TARGET_POLICY_NAMES,
    SeedResult,
    compute_world_actual_exposure_capacity_aware,
    control_world_config,
    paired_delta_report,
    run_m15,
    run_m15_seed,
    treatment_world_config,
)
from experiments.run_multi import compute_world_actual_exposure
from experiments.run_single import acquire_world, build_split_feature_frame, tasks_for_split
from features.feature_sets import fit_price_fallback_state
from simulator import candidate_filter
from simulator.worker_capacity import CapacityState, generate_worker_capacity

# ---------------------------------------------------------------------------
# M17 config/seed identity -- verified equal to M15's own, never redefined.
# ---------------------------------------------------------------------------

M17_SEEDS: tuple = CANONICAL_SEEDS  # 301..320
M17_CRN_DIAGNOSTIC_SEEDS: tuple = (301, 302, 303)
M17_RUN_ROOT = "runs/m17_capacity_clean"

MODEL_CONFIGS: dict = {
    "b0": {"model_type": "b0", "model_seed": 0},
    "b1": {"model_type": "b1", "model_seed": 0, "weights": {
        "distance_ratio": 1.0, "category_match": 2.0, "lexical_overlap": 1.0,
        "years_experience": 0.25, "price_fit": 1.0, "verification_flag": 0.25,
        "smoothed_reputation": 0.5,
    }},
    "naive_booking": {"model_type": "naive_booking", "model_seed": 0},
}


def _assert_config_matches_m17_spec() -> None:
    base = CANONICAL_BASE_WORLD_CONFIG
    assert base["n_workers"] == 60
    assert base["n_customers"] == 40
    assert base["n_tasks"] == 150
    assert base["window_days"] == 90
    assert base["detour_factor"] == 1.3
    assert base["exposure_top_n"] == 8
    assert base["baseline_policy_epsilon"] == 0.15
    assert CAPACITY_MIN == 2
    assert CAPACITY_MAX == 4
    assert CAPACITY_COMMITMENT_DURATION_DAYS == 2
    assert M17_SEEDS == tuple(range(301, 321))
    assert len(M17_SEEDS) == 20


_assert_config_matches_m17_spec()


# ---------------------------------------------------------------------------
# 1. CRN diagnostic -- reuses the M16 exposure-reconstruction functions and
# CapacityState replay verbatim; adds only task classification (never-
# constrained vs ever-constrained) and the never-constrained-task exact
# comparison, on the REAL canonical world (not a small fixture).
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CRNDiagnosticResult:
    world_seed: int
    control_world_id: str
    treatment_world_id: str
    upstream_identical: bool
    n_tasks: int
    n_never_constrained_tasks: int
    n_ever_constrained_tasks: int
    n_never_constrained_exposure_mismatches: int
    n_never_constrained_interaction_mismatches: int
    mismatch_examples: tuple  # up to 5 (task_id, description) tuples, empty when clean


def _classify_tasks_by_constraint(
    treatment_world, treatment_cfg: dict, taxonomy: dict, zones: dict,
) -> tuple:
    """Replays `CapacityState` forward through the TREATMENT world's own
    real interactions, exactly mirroring `experiments.m15_capacity_
    evaluation.compute_capacity_pressure_stats`'s own replay loop -- the
    only difference is this returns the two task_id SETS (never-constrained/
    ever-constrained) rather than only their counts, since the CRN
    diagnostic needs to know WHICH tasks to compare exactly."""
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

    never_constrained, ever_constrained = set(), set()
    for _, task in tasks_sorted.iterrows():
        task_id = task["task_id"]
        as_of = task["posted_at"]
        pool = candidate_filter.compute_candidate_pool(task, treatment_world.workers, taxonomy, centroids, detour_factor)
        any_unavailable = any(not state.is_available(w, as_of) for w in pool["worker_id"])
        (ever_constrained if any_unavailable else never_constrained).add(task_id)

        rows = interactions_by_task.get(task_id)
        if rows is not None:
            for _, row in rows.iterrows():
                if row["funnel_depth"] >= 3 and pd.notna(row["booked_at"]):
                    state.open_commitment(row["worker_id"], row["booked_at"] + duration)

    return never_constrained, ever_constrained


def run_crn_diagnostic(
    world_seed: int,
    taxonomy: dict,
    zones: dict,
    *,
    ground_truth_root: str,
    observable_root: str,
    cache_root: str,
    base: dict = None,
) -> CRNDiagnosticResult:
    """`base` overrides `CANONICAL_BASE_WORLD_CONFIG` -- used only by this
    module's own tests to run the identical check on a small fixture world;
    the real M17 diagnostic (`main` below) always uses the canonical
    60/40/150 world (leaves `base` at its default)."""
    kwargs = {} if base is None else {"base": base}
    control_cfg = control_world_config(world_seed, **kwargs)
    treatment_cfg = treatment_world_config(world_seed, **kwargs)

    control_world = acquire_world(
        world_seed, control_cfg, taxonomy, zones,
        ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
    )
    treatment_world = acquire_world(
        world_seed, treatment_cfg, taxonomy, zones,
        ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
    )

    # A. Upstream state identical (hidden + observable + split + suitability).
    upstream_identical = True
    for key in ("workers", "customers", "tasks", "split_assignment"):
        a, b = getattr(control_world, key), getattr(treatment_world, key)
        if not a.reset_index(drop=True).equals(b.reset_index(drop=True)):
            upstream_identical = False

    control_gt = load_ground_truth(control_world.world_id, ground_truth_root=ground_truth_root)
    treatment_gt = load_ground_truth(treatment_world.world_id, ground_truth_root=ground_truth_root)
    if not control_gt.hidden_workers.reset_index(drop=True).equals(treatment_gt.hidden_workers.reset_index(drop=True)):
        upstream_identical = False
    if not control_gt.hidden_customers.reset_index(drop=True).equals(treatment_gt.hidden_customers.reset_index(drop=True)):
        upstream_identical = False
    if control_gt.suitability_by_pair != treatment_gt.suitability_by_pair:
        upstream_identical = False

    # B/C/D. Task classification + never-constrained-task exact comparison,
    # via the SAME M16-keyed exposure reconstructions M15's own estimator
    # diagnostics already use -- never a new reconstruction.
    never_constrained, ever_constrained = _classify_tasks_by_constraint(
        treatment_world, treatment_cfg, taxonomy, zones,
    )

    exposures_control = compute_world_actual_exposure(control_world, world_seed, taxonomy, zones, control_cfg)
    exposures_treatment = compute_world_actual_exposure_capacity_aware(
        treatment_world, world_seed, taxonomy, zones, treatment_cfg,
    )
    interactions_control = control_world.interactions.set_index(["task_id", "worker_id"])
    interactions_treatment = treatment_world.interactions.set_index(["task_id", "worker_id"])

    n_exposure_mismatches = 0
    n_interaction_mismatches = 0
    mismatch_examples = []

    for task_id in never_constrained:
        exp_c = exposures_control.get(task_id)
        exp_t = exposures_treatment.get(task_id)
        c_ranking = exp_c.exposed_ranking if exp_c is not None else ()
        t_ranking = exp_t.exposed_ranking if exp_t is not None else ()
        c_props = dict(zip(exp_c.exposure_records["worker_id"], exp_c.exposure_records["propensity"])) if exp_c is not None else {}
        t_props = dict(zip(exp_t.exposure_records["worker_id"], exp_t.exposure_records["propensity"])) if exp_t is not None else {}

        if c_ranking != t_ranking or c_props != t_props:
            n_exposure_mismatches += 1
            if len(mismatch_examples) < 5:
                mismatch_examples.append((task_id, f"exposure differs: control={c_ranking} treatment={t_ranking}"))
            continue

        for worker_id in c_ranking:
            key = (task_id, worker_id)
            c_row = interactions_control.loc[key] if key in interactions_control.index else None
            t_row = interactions_treatment.loc[key] if key in interactions_treatment.index else None
            c_depth = None if c_row is None else int(c_row["funnel_depth"])
            t_depth = None if t_row is None else int(t_row["funnel_depth"])
            if c_depth != t_depth:
                n_interaction_mismatches += 1
                if len(mismatch_examples) < 5:
                    mismatch_examples.append(
                        (task_id, f"funnel_depth differs for {worker_id}: control={c_depth} treatment={t_depth}")
                    )

    return CRNDiagnosticResult(
        world_seed=world_seed,
        control_world_id=control_world.world_id,
        treatment_world_id=treatment_world.world_id,
        upstream_identical=upstream_identical,
        n_tasks=len(treatment_world.tasks),
        n_never_constrained_tasks=len(never_constrained),
        n_ever_constrained_tasks=len(ever_constrained),
        n_never_constrained_exposure_mismatches=n_exposure_mismatches,
        n_never_constrained_interaction_mismatches=n_interaction_mismatches,
        mismatch_examples=tuple(mismatch_examples),
    )


def run_crn_diagnostics(
    seeds: Sequence[int], taxonomy: dict, zones: dict, *,
    ground_truth_root: str, observable_root: str, cache_root: str,
) -> list:
    return [
        run_crn_diagnostic(
            seed, taxonomy, zones,
            ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
        )
        for seed in seeds
    ]


def crn_diagnostic_is_clean(results: Sequence[CRNDiagnosticResult]) -> bool:
    """The STOP/GO gate: clean iff every seed's upstream state matches AND
    no never-constrained task ever disagrees between control and treatment
    -- exactly this milestone's own "no iteration-order contamination"
    success criterion, never a looser or stricter bar than that."""
    return all(
        r.upstream_identical and r.n_never_constrained_exposure_mismatches == 0
        and r.n_never_constrained_interaction_mismatches == 0
        for r in results
    )


# ---------------------------------------------------------------------------
# 2. worker_active_commitment_count percentile diagnostics -- reuses the
# SAME build_split_feature_frame("M14_CAPACITY", ...) call M15's own
# compute_commitment_feature_diagnostics makes; adds only percentiles that
# function does not itself report.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CommitmentCountPercentiles:
    world_seed: int
    n: int
    median: float
    p90: float
    p95: float
    p99: float
    max_value: float


def compute_commitment_count_percentiles(world, world_config: dict, taxonomy: dict, zones: dict, fitted_price_state: dict) -> CommitmentCountPercentiles:
    test_tasks = tasks_for_split(world, "test")
    frame = build_split_feature_frame(
        "M14_CAPACITY", test_tasks, world, taxonomy, zones, world_config["detour_factor"], fitted_price_state,
    )
    values = frame["worker_active_commitment_count"]
    if len(values) == 0:
        nan = float("nan")
        return CommitmentCountPercentiles(world_seed=world_config["world_seed"], n=0, median=nan, p90=nan, p95=nan, p99=nan, max_value=nan)
    return CommitmentCountPercentiles(
        world_seed=world_config["world_seed"],
        n=len(values),
        median=float(np.percentile(values, 50)),
        p90=float(np.percentile(values, 90)),
        p95=float(np.percentile(values, 95)),
        p99=float(np.percentile(values, 99)),
        max_value=float(values.max()),
    )


# ---------------------------------------------------------------------------
# 3. Report assembly -- pure aggregation over `SeedResult`s that `run_m15`
# already produces, plus the M17-only diagnostics above. No new statistical
# procedure: every paired delta below is `experiments.m15_capacity_
# evaluation.paired_delta_report` (itself `evaluation.oracle_metrics.
# paired_differences` plus a plain SE/CI), called on per-seed scalars
# already present on each SeedResult.
# ---------------------------------------------------------------------------

_ORACLE_METRICS = ("mean_kendall_tau", "top1_agreement_rate", "mean_regret", "mean_ndcg_at_5")
_ESTIMATOR_METRICS = ("ips_mae", "snips_mae", "dr_mae", "support_rate", "effective_sample_size", "maximum_weight")


def _oracle_paired_deltas(results: Sequence[SeedResult], control_attr: str, treatment_attr: str) -> dict:
    return {
        metric: paired_delta_report(
            {r.world_seed: getattr(getattr(r, treatment_attr), metric) for r in results},
            {r.world_seed: getattr(getattr(r, control_attr), metric) for r in results},
        )
        for metric in _ORACLE_METRICS
    }


def _ablation_deltas(results: Sequence[SeedResult]) -> dict:
    return {
        metric: paired_delta_report(
            {r.world_seed: getattr(r.ablation_capacity, metric) for r in results},
            {r.world_seed: getattr(r.ablation_base, metric) for r in results},
        )
        for metric in _ORACLE_METRICS
    }


def _estimator_deltas(results: Sequence[SeedResult]) -> dict:
    out = {}
    for policy_name in ESTIMATOR_TARGET_POLICY_NAMES:
        out[policy_name] = {
            metric: paired_delta_report(
                {r.world_seed: getattr(r.treatment_estimator[policy_name], metric) for r in results},
                {r.world_seed: getattr(r.control_estimator[policy_name], metric) for r in results},
            )
            for metric in _ESTIMATOR_METRICS
        }
    return out


def _capacity_pressure_summary(results: Sequence[SeedResult]) -> dict:
    fractions = [r.capacity_pressure.fraction_tasks_affected for r in results]
    n_affected = [r.capacity_pressure.n_tasks_affected for r in results]
    n_constrained_opps = [r.capacity_pressure.n_constrained_opportunities for r in results]
    n_bookings = [r.capacity_pressure.n_bookings for r in results]
    return {
        "per_seed": [
            {
                "world_seed": r.world_seed,
                "capacity_min": r.capacity_pressure.capacity_min,
                "capacity_max": r.capacity_pressure.capacity_max,
                "capacity_mean": r.capacity_pressure.capacity_mean,
                "capacity_counts": dict(r.capacity_pressure.capacity_counts),
                "n_bookings": r.capacity_pressure.n_bookings,
                "n_constrained_opportunities": r.capacity_pressure.n_constrained_opportunities,
                "n_tasks_affected": r.capacity_pressure.n_tasks_affected,
                "fraction_tasks_affected": r.capacity_pressure.fraction_tasks_affected,
            }
            for r in results
        ],
        "fraction_tasks_affected_mean": float(np.mean(fractions)),
        "fraction_tasks_affected_max": float(np.max(fractions)),
        "n_tasks_affected_mean": float(np.mean(n_affected)),
        "n_constrained_opportunities_mean": float(np.mean(n_constrained_opps)),
        "n_bookings_mean": float(np.mean(n_bookings)),
    }


def _commitment_feature_summary(results: Sequence[SeedResult], percentile_results: Sequence[CommitmentCountPercentiles]) -> dict:
    pctl_by_seed = {p.world_seed: p for p in percentile_results}
    rows = []
    for r in results:
        cf = r.commitment_feature
        pctl = pctl_by_seed.get(r.world_seed)
        rows.append({
            "world_seed": r.world_seed,
            "n_candidate_rows": cf.n_candidate_rows,
            "fraction_zero": cf.fraction_zero,
            "fraction_nonzero": cf.fraction_nonzero,
            "mean_value": cf.mean_value,
            "max_value": cf.max_value,
            "median": pctl.median if pctl else float("nan"),
            "p90": pctl.p90 if pctl else float("nan"),
            "p95": pctl.p95 if pctl else float("nan"),
            "p99": pctl.p99 if pctl else float("nan"),
            "mean_value_given_exposed": cf.mean_value_given_exposed,
            "mean_value_given_not_exposed": cf.mean_value_given_not_exposed,
            "mean_value_given_booked": cf.mean_value_given_booked,
            "mean_value_given_not_booked": cf.mean_value_given_not_booked,
        })
    fraction_nonzero_vals = [row["fraction_nonzero"] for row in rows if not math.isnan(row["fraction_nonzero"])]
    return {
        "per_seed": rows,
        "fraction_nonzero_mean_across_seeds": float(np.mean(fraction_nonzero_vals)) if fraction_nonzero_vals else float("nan"),
    }


def build_m17_report(
    seed_results: Sequence[SeedResult],
    crn_results: Sequence[CRNDiagnosticResult],
    percentile_results: Sequence[CommitmentCountPercentiles],
) -> dict:
    return {
        "control_config": control_world_config(seed_results[0].world_seed) if seed_results else None,
        "treatment_config": treatment_world_config(seed_results[0].world_seed) if seed_results else None,
        "seeds": [r.world_seed for r in seed_results],
        "n_seeds": len(seed_results),
        "crn_diagnostic": {
            "seeds": [r.world_seed for r in crn_results],
            "clean": crn_diagnostic_is_clean(crn_results),
            "per_seed": [asdict(r) for r in crn_results],
        },
        "capacity_pressure": _capacity_pressure_summary(seed_results),
        "commitment_feature": _commitment_feature_summary(seed_results, percentile_results),
        "t0_behavioral_value_deltas": _oracle_paired_deltas(seed_results, "control_behavioral_value", "treatment_behavioral_value"),
        "t0_suitability_deltas": _oracle_paired_deltas(seed_results, "control_suitability", "treatment_suitability"),
        "feature_ablation_deltas": _ablation_deltas(seed_results),
        "estimator_deltas": _estimator_deltas(seed_results),
        "world_ids": [
            {"world_seed": r.world_seed, "control_world_id": r.control_world_id, "treatment_world_id": r.treatment_world_id}
            for r in seed_results
        ],
    }


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"not JSON serializable: {value!r}")


def write_m17_report(report: dict, run_root: str = M17_RUN_ROOT) -> Path:
    path = Path(run_root) / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(report, f, indent=2, sort_keys=True, default=_json_default)
    return path


# ---------------------------------------------------------------------------
# Driver -- CRN diagnostic first; only proceeds to the full 20-seed run if
# it is clean (this milestone's own explicit STOP condition).
# ---------------------------------------------------------------------------

def main(
    *,
    ground_truth_root: str = "data/ground_truth",
    observable_root: str = "data/observable",
    cache_root: str = "data/cache/worlds",
    run_root: str = M17_RUN_ROOT,
) -> dict:
    from simulator.config_loader import load_and_validate_taxonomy, load_and_validate_zones

    taxonomy = load_and_validate_taxonomy("config/taxonomy.yaml")
    zones = load_and_validate_zones("config/zones.yaml")

    print(f"[M17] Running CRN diagnostic on seeds {M17_CRN_DIAGNOSTIC_SEEDS}...")
    crn_results = run_crn_diagnostics(
        M17_CRN_DIAGNOSTIC_SEEDS, taxonomy, zones,
        ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
    )
    for r in crn_results:
        print(
            f"[M17] seed {r.world_seed}: upstream_identical={r.upstream_identical} "
            f"never_constrained={r.n_never_constrained_tasks} ever_constrained={r.n_ever_constrained_tasks} "
            f"exposure_mismatches={r.n_never_constrained_exposure_mismatches} "
            f"interaction_mismatches={r.n_never_constrained_interaction_mismatches}"
        )
        for tid, desc in r.mismatch_examples:
            print(f"[M17]   MISMATCH {tid}: {desc}")

    if not crn_diagnostic_is_clean(crn_results):
        print("[M17] CRN diagnostic FAILED -- stopping before the 20-seed benchmark.")
        report = {"crn_diagnostic": {"clean": False, "per_seed": [asdict(r) for r in crn_results]}}
        write_m17_report(report, run_root=run_root)
        return report

    print(f"[M17] CRN diagnostic clean. Running full evaluation on seeds {M17_SEEDS}...")
    seed_results = run_m15(
        M17_SEEDS, taxonomy, zones, MODEL_CONFIGS,
        ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
    )

    percentile_results = []
    for r in seed_results:
        treatment_cfg = treatment_world_config(r.world_seed)
        treatment_world = acquire_world(
            r.world_seed, treatment_cfg, taxonomy, zones,
            ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
        )
        price_state = fit_price_fallback_state(treatment_world.tasks, treatment_world.split_assignment)
        percentile_results.append(
            compute_commitment_count_percentiles(treatment_world, treatment_cfg, taxonomy, zones, price_state)
        )

    report = build_m17_report(seed_results, crn_results, percentile_results)
    path = write_m17_report(report, run_root=run_root)
    print(f"[M17] Report written to {path}")
    return report


if __name__ == "__main__":
    main()
