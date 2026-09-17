"""
experiments/m21_capacity_feature_diagnostics.py

M21 (Diagnostics: Why Does worker_active_commitment_count Get Used by
LightGBM Without Improving Oracle Ranking?) -- a DIAGNOSTIC study, not a
new evaluation. M20 established that under the corrected 14-day PIT
propagation, the capacity feature enters 17/20 fitted CAPACITY models
(mean importance 1.66%), yet the BASE-vs-CAPACITY oracle-ranking delta is
indistinguishable from zero (Kendall tau mean Delta=-0.0197, 95% CI
[-0.0397, 0.0002], crossing zero). This module investigates WHY, without
tuning anything, changing the pressure regime, or introducing a new model.

===============================================================================
REUSE DISCIPLINE -- REBUILDING ONLY WHAT M20's OWN PERSISTED ARTIFACTS LACK
===============================================================================

`runs/m20_capacity_evaluation/{report,per_seed_results}.json` already carry
every SUMMARY statistic M20 computed (pressure, CRN, oracle/ablation/
estimator summaries, feature importances, world IDs) -- `load_m20_report`/
`load_m20_per_seed_results` below just read them; per-seed stability
analysis (this module's Section 5) uses ONLY these, no world is rebuilt.

What M20 did NOT persist (row-level feature frames, fitted-model tree
structure) must be recomputed here -- but "recompute" means calling
`experiments.run_single.acquire_world` with the EXACT SAME config builders
M20 used (`experiments.m20_capacity_evaluation.m20_treatment_world_config`,
`experiments.m15_capacity_evaluation.control_world_config`), which is a
CACHE HIT (same `world_seed` + `world_config` + taxonomy/zones content
hash => same `world_id` => `simulator.persistence`'s existing cache-
validity check reads the already-persisted tables straight off disk,
generating nothing new) as long as the repository's `generation_code_
commit` has not changed since M20 ran -- verified explicitly by `verify_
world_ids_match_m20` below, which asserts every recomputed `world_id`
equals the one recorded in M20's own `world_ids` list before any
diagnostic proceeds. If that assertion ever fails, this module refuses to
continue rather than silently analyzing a DIFFERENT experiment.

Feature frames are rebuilt via the exact M20 pipeline (`experiments.
reward_training_data.build_reward_training_frame`/`experiments.run_single.
build_split_feature_frame`, both called with `commitment_duration_days=14`
via the M20-A/B fix), never a second, independently-written feature-
construction path. The CAPACITY ablation model is refit via the SAME
`models.m10_history_lgbm_ranker.M10HistoryLGBMRanker(feature_names=
FEATURE_SETS["M14_CAPACITY"])` + `ABLATION_MODEL_SEED` M20 itself used --
deterministic, so this reproduces the IDENTICAL fitted model M20 already
scored (never a new model, never a new hyperparameter).

No simulator/model/evaluation code is modified. No new pressure regime,
duration, split, epsilon, or reward is introduced. This module answers a
MECHANISM question about an already-computed result; it does not compute
a new result to act on.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import json
import numpy as np
import pandas as pd

from experiments.m15_capacity_evaluation import ABLATION_MODEL_SEED, control_world_config
from experiments.m20_capacity_evaluation import M20_RUN_ROOT, M20_SEEDS, m20_treatment_world_config
from experiments.reward_training_data import build_reward_training_frame
from experiments.run_single import acquire_world, tasks_for_split
from features.feature_sets import FEATURE_SETS, fit_price_fallback_state
from models.m10_history_lgbm_ranker import M10HistoryLGBMRanker

M21_RUN_ROOT = "runs/m21_capacity_feature_diagnostics"
M21_SEEDS: tuple = M20_SEEDS
CAPACITY_FEATURES: tuple = FEATURE_SETS["M14_CAPACITY"]
CAPACITY_FEATURE_NAME = "worker_active_commitment_count"


# ---------------------------------------------------------------------------
# 0. Load M20's own persisted artifacts -- no world rebuilding for these.
# ---------------------------------------------------------------------------

def load_m20_report(run_root: str = M20_RUN_ROOT) -> dict:
    with (Path(run_root) / "report.json").open() as f:
        return json.load(f)


def load_m20_per_seed_results(run_root: str = M20_RUN_ROOT) -> list:
    with (Path(run_root) / "per_seed_results.json").open() as f:
        return json.load(f)


def verify_world_ids_match_m20(
    seeds: Sequence[int], taxonomy: dict, zones: dict, *,
    ground_truth_root: str, observable_root: str, cache_root: str,
    m20_per_seed: list = None,
) -> None:
    """Refuses to proceed if a recomputed world_id ever differs from what
    M20 recorded -- the explicit guard this milestone's own brief requires
    before reusing/rebuilding anything."""
    if m20_per_seed is None:
        m20_per_seed = load_m20_per_seed_results()
    expected = {row["world_seed"]: (row["control_world_id"], row["treatment_world_id"]) for row in m20_per_seed}
    roots = dict(ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root)
    for seed in seeds:
        control_cfg = control_world_config(seed)
        treatment_cfg = m20_treatment_world_config(seed)
        control_world = acquire_world(seed, control_cfg, taxonomy, zones, **roots)
        treatment_world = acquire_world(seed, treatment_cfg, taxonomy, zones, **roots)
        exp_control, exp_treatment = expected[seed]
        if control_world.world_id != exp_control or treatment_world.world_id != exp_treatment:
            raise RuntimeError(
                f"M21: world_id mismatch at seed {seed} -- recomputed "
                f"({control_world.world_id}, {treatment_world.world_id}) != M20's own recorded "
                f"({exp_control}, {exp_treatment}). Refusing to run diagnostics against a "
                f"different experiment than M20's."
            )


# ---------------------------------------------------------------------------
# 1. Rebuild the exact M20 feature frames (train + reward-labeled test),
# pooled across seeds with a `world_seed` column -- the ONE recomputation
# this module needs, via the unmodified M20 pipeline.
# ---------------------------------------------------------------------------

def build_pooled_capacity_frames(
    seeds: Sequence[int], taxonomy: dict, zones: dict, *,
    ground_truth_root: str, observable_root: str, cache_root: str,
) -> tuple:
    """Returns `(train_pooled, test_pooled)` -- both are `M14_CAPACITY`
    feature frames (task_id, worker_id, 10 features, booking_reward),
    built via `build_reward_training_frame` for BOTH the train split
    (M20's own ablation training population) and the test split (reward-
    labeled here for THIS module's own future-booking analysis -- M20
    itself never needed a labeled test frame, since oracle-ranking
    evaluation only needs SCORES compared against the oracle, not observed
    rewards; `build_reward_training_frame` is fully generic over which
    split's tasks it is given, so calling it on `tasks_for_split(world,
    "test")` is not a new code path, just a new argument), each tagged
    with a `world_seed` column for pooled/per-seed analysis."""
    roots = dict(ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root)
    train_frames, test_frames = [], []
    for seed in seeds:
        treatment_cfg = m20_treatment_world_config(seed)
        world = acquire_world(seed, treatment_cfg, taxonomy, zones, **roots)
        price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
        duration = treatment_cfg["worker_capacity"]["commitment_duration_days"]

        train_frame = build_reward_training_frame(
            world, taxonomy, zones, treatment_cfg["detour_factor"], price_state,
            tasks_for_split(world, "train"), feature_set="M14_CAPACITY", commitment_duration_days=duration,
        )
        test_frame = build_reward_training_frame(
            world, taxonomy, zones, treatment_cfg["detour_factor"], price_state,
            tasks_for_split(world, "test"), feature_set="M14_CAPACITY", commitment_duration_days=duration,
        )
        train_frame = train_frame.assign(world_seed=seed)
        test_frame = test_frame.assign(world_seed=seed)
        train_frames.append(train_frame)
        test_frames.append(test_frame)

    return pd.concat(train_frames, ignore_index=True), pd.concat(test_frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 2. Feature semantics audit -- traced directly from simulator/worker_
# capacity.py and features/point_in_time.py (read, never modified), plus
# one empirical verification: the feature must never exceed a worker's own
# drawn capacity limit on a capacity-enabled world.
# ---------------------------------------------------------------------------

FEATURE_SEMANTICS_AUDIT = {
    "commitment_opens": (
        "The instant a candidate is BOOKED (funnel_depth >= 3, "
        "simulator.worker_capacity.BOOKING_FUNNEL_DEPTH_THRESHOLD), "
        "identically whether the booking later completes or not."
    ),
    "commitment_becomes_active_for_the_feature": (
        "Strictly AFTER booked_at (booked_at < as_of, exclusive) -- at "
        "as_of == booked_at exactly, the feature reports 0 for that "
        "booking (verified: tests/test_point_in_time.py::"
        "test_worker_active_commitment_count_release_boundary_is_strictly_exclusive)."
    ),
    "commitment_expires": (
        "Exactly at booked_at + commitment_duration_days, exclusive -- at "
        "as_of == booked_at + duration exactly, the feature no longer "
        "counts it (same boundary test)."
    ),
    "completed_vs_failed_release": (
        "IDENTICAL -- simulator.worker_capacity's own design decision 3: "
        "the occupancy window applies the same regardless of "
        "booking_outcome (completed/not_completed). A failed completion "
        "never releases capacity early."
    ),
    "availability_relationship": (
        "A worker is available for exposure iff "
        "active_commitment_count(w, as_of) < capacity[w] (CapacityState."
        "is_available) -- capacity[w] is drawn once per world from "
        "Uniform{capacity_min,...,capacity_max}, never observed directly "
        "by the feature or by any model."
    ),
    "can_the_feature_exceed_capacity": (
        "Not on a capacity-ENABLED world: CapacityState.open_commitment "
        "structurally raises ValueError if a worker is already at full "
        "capacity, so the realized interactions log can never contain "
        "more concurrently-active bookings for a worker than their own "
        "capacity limit. The feature (features.point_in_time.worker_"
        "active_commitment_count) is reconstructed purely from booked_at "
        "timestamps and does not itself know capacity[w] -- verified "
        "empirically below (per-worker max feature value <= their own "
        "drawn capacity)."
    ),
    "computed_at_exact_prediction_timestamp": (
        "Yes -- as_of = task['posted_at'] for the task actually being "
        "scored, the same convention every other point_in_time.py "
        "primitive uses (e.g. smoothed_reputation's own as_of=ctx.task"
        "['posted_at'])."
    ),
}


def verify_feature_never_exceeds_capacity(
    seeds: Sequence[int], taxonomy: dict, zones: dict, *,
    ground_truth_root: str, observable_root: str, cache_root: str,
) -> dict:
    from simulator.worker_capacity import generate_worker_capacity
    roots = dict(ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root)
    violations = []
    for seed in seeds:
        treatment_cfg = m20_treatment_world_config(seed)
        world = acquire_world(seed, treatment_cfg, taxonomy, zones, **roots)
        wc = treatment_cfg["worker_capacity"]
        capacity_by_worker = generate_worker_capacity(seed, world.workers["worker_id"].tolist(), wc["min"], wc["max"])

        price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
        frame = build_reward_training_frame(
            world, taxonomy, zones, treatment_cfg["detour_factor"], price_state,
            tasks_for_split(world, "test"), feature_set="M14_CAPACITY", commitment_duration_days=wc["commitment_duration_days"],
        )
        max_by_worker = frame.groupby("worker_id")[CAPACITY_FEATURE_NAME].max()
        for worker_id, observed_max in max_by_worker.items():
            if observed_max > capacity_by_worker[worker_id]:
                violations.append((seed, worker_id, float(observed_max), int(capacity_by_worker[worker_id])))
    return {"n_seeds_checked": len(seeds), "n_violations": len(violations), "violations": violations[:10]}


# ---------------------------------------------------------------------------
# 3. Feature redundancy -- pairwise correlations among the 10 M14_CAPACITY
# features on the pooled TEST population.
# ---------------------------------------------------------------------------

def compute_feature_correlations(pooled_frame: pd.DataFrame) -> dict:
    numeric_cols = [c for c in CAPACITY_FEATURES]
    sub = pooled_frame[numeric_cols].astype(float)
    pearson = sub.corr(method="pearson")
    spearman = sub.corr(method="spearman")
    commitment_pearson = pearson[CAPACITY_FEATURE_NAME].drop(CAPACITY_FEATURE_NAME).sort_values(key=abs, ascending=False)
    commitment_spearman = spearman[CAPACITY_FEATURE_NAME].drop(CAPACITY_FEATURE_NAME).sort_values(key=abs, ascending=False)
    return {
        "pearson_full": pearson.round(4).to_dict(),
        "spearman_full": spearman.round(4).to_dict(),
        "commitment_count_pearson_with_others": commitment_pearson.round(4).to_dict(),
        "commitment_count_spearman_with_others": commitment_spearman.round(4).to_dict(),
    }


# ---------------------------------------------------------------------------
# 4. Future-booking-outcome relationship -- booking_reward (this same
# (task, worker) pair's own, strictly-later, booking outcome) as a
# function of the commitment-count value AT SCORING TIME. Never uses
# future information to construct the feature (the feature itself is
# already PIT-safe by construction, see Section 2) -- this only looks at
# whether a LATER, already-observed outcome correlates with it.
# ---------------------------------------------------------------------------

def compute_future_booking_by_bucket(frame: pd.DataFrame) -> dict:
    bucketed = frame[CAPACITY_FEATURE_NAME].clip(upper=4).astype(int)  # 4+ bucket, matches observed max~4
    grouped = frame.groupby(bucketed)["booking_reward"].agg(["mean", "count", "sum"])
    grouped = grouped.rename(columns={"mean": "booking_rate", "sum": "n_bookings"})
    return grouped.to_dict(orient="index")


# ---------------------------------------------------------------------------
# 5. Conditional / incremental signal -- simple stratification by an
# existing M10_HISTORY activity proxy (completion_rate, tertiles), then
# commitment-count zero-vs-nonzero within each stratum. No new model.
# ---------------------------------------------------------------------------

def compute_conditional_booking_rate(frame: pd.DataFrame, activity_feature: str = "completion_rate") -> dict:
    valid = frame.dropna(subset=[activity_feature])
    try:
        activity_bucket = pd.qcut(valid[activity_feature], q=3, duplicates="drop")
    except ValueError:
        return {"error": f"could not form tertiles of {activity_feature} (insufficient distinct values)"}
    commitment_nonzero = (valid[CAPACITY_FEATURE_NAME] > 0)
    grouped = valid.groupby([activity_bucket, commitment_nonzero])["booking_reward"].agg(["mean", "count"])
    grouped.index = grouped.index.set_names([activity_feature + "_tertile", "commitment_count_nonzero"])
    return {str(k): {"booking_rate": float(v["mean"]), "n": int(v["count"])} for k, v in grouped.iterrows()}


# ---------------------------------------------------------------------------
# 6. Train vs test distribution.
# ---------------------------------------------------------------------------

def _distribution_stats(values: np.ndarray) -> dict:
    n = len(values)
    if n == 0:
        nan = float("nan")
        return dict(n=0, fraction_zero=nan, fraction_nonzero=nan, mean=nan, median=nan, p90=nan, p95=nan, p99=nan, max=nan)
    return dict(
        n=n, fraction_zero=float((values == 0).mean()), fraction_nonzero=float((values != 0).mean()),
        mean=float(values.mean()), median=float(np.percentile(values, 50)),
        p90=float(np.percentile(values, 90)), p95=float(np.percentile(values, 95)),
        p99=float(np.percentile(values, 99)), max=float(values.max()),
    )


def compute_train_test_distribution(train_pooled: pd.DataFrame, test_pooled: pd.DataFrame) -> dict:
    return {
        "train": _distribution_stats(train_pooled[CAPACITY_FEATURE_NAME].to_numpy(dtype=float)),
        "test": _distribution_stats(test_pooled[CAPACITY_FEATURE_NAME].to_numpy(dtype=float)),
    }


# ---------------------------------------------------------------------------
# 7. Worker-level concentration -- within each seed (worker_id is not a
# stable identity across seeds' independently-generated hidden state), the
# share of nonzero commitment-count ROWS contributed by the workers who
# ever show a nonzero value, plus their completion_rate/smoothed_
# reputation relative to zero-commitment workers.
# ---------------------------------------------------------------------------

def compute_worker_concentration(frame: pd.DataFrame) -> dict:
    per_seed_results = []
    for seed, group in frame.groupby("world_seed"):
        nonzero_mask = group[CAPACITY_FEATURE_NAME] > 0
        nonzero_workers = group.loc[nonzero_mask, "worker_id"].unique()
        n_workers_total = group["worker_id"].nunique()
        worker_sums = group.groupby("worker_id")[CAPACITY_FEATURE_NAME].sum().sort_values(ascending=False)
        total_mass = worker_sums.sum()
        top_share = (worker_sums.head(max(1, len(worker_sums) // 5)).sum() / total_mass) if total_mass > 0 else float("nan")

        mean_completion_rate_nonzero = group.loc[nonzero_mask, "completion_rate"].mean() if nonzero_mask.any() else float("nan")
        mean_completion_rate_zero = group.loc[~nonzero_mask, "completion_rate"].mean() if (~nonzero_mask).any() else float("nan")
        mean_reputation_nonzero = group.loc[nonzero_mask, "smoothed_reputation"].mean() if nonzero_mask.any() else float("nan")
        mean_reputation_zero = group.loc[~nonzero_mask, "smoothed_reputation"].mean() if (~nonzero_mask).any() else float("nan")

        per_seed_results.append({
            "world_seed": int(seed),
            "n_workers_with_nonzero_commitment_count": len(nonzero_workers),
            "n_workers_total_in_frame": n_workers_total,
            "top_20pct_worker_share_of_nonzero_mass": float(top_share),
            "mean_completion_rate_commitment_nonzero": float(mean_completion_rate_nonzero),
            "mean_completion_rate_commitment_zero": float(mean_completion_rate_zero),
            "mean_reputation_commitment_nonzero": float(mean_reputation_nonzero),
            "mean_reputation_commitment_zero": float(mean_reputation_zero),
        })
    return {"per_seed": per_seed_results}


# ---------------------------------------------------------------------------
# 8. Per-seed stability -- reuses M20's OWN persisted per-seed results,
# never rebuilt.
# ---------------------------------------------------------------------------

def compute_per_seed_stability(m20_per_seed: list) -> dict:
    rows = []
    for r in m20_per_seed:
        kendall_delta = r["ablation_capacity"]["mean_kendall_tau"] - r["ablation_base"]["mean_kendall_tau"]
        top1_delta = r["ablation_capacity"]["top1_agreement_rate"] - r["ablation_base"]["top1_agreement_rate"]
        regret_delta = r["ablation_capacity"]["mean_regret"] - r["ablation_base"]["mean_regret"]
        ndcg_delta = r["ablation_capacity"]["mean_ndcg_at_5"] - r["ablation_base"]["mean_ndcg_at_5"]
        rows.append({
            "world_seed": r["world_seed"],
            "commitment_importance": r["ablation_capacity_feature_importance"].get(CAPACITY_FEATURE_NAME, float("nan")),
            "kendall_delta": kendall_delta,
            "top1_delta": top1_delta,
            "regret_delta": regret_delta,
            "ndcg_delta": ndcg_delta,
            "fraction_tasks_affected": r["capacity_pressure"]["fraction_tasks_affected"],
            "actual_training_prevalence": r["training_frame_commitment"]["actual"]["fraction_nonzero"],
        })
    df = pd.DataFrame(rows)
    correlations = {}
    if len(df) >= 3:
        correlations["importance_vs_kendall_delta"] = float(df["commitment_importance"].corr(df["kendall_delta"]))
        correlations["pressure_vs_kendall_delta"] = float(df["fraction_tasks_affected"].corr(df["kendall_delta"]))
        correlations["importance_vs_pressure"] = float(df["commitment_importance"].corr(df["fraction_tasks_affected"]))
    return {"per_seed": df.to_dict(orient="records"), "correlations": correlations}


# ---------------------------------------------------------------------------
# 9. LightGBM split behavior -- refit the EXACT CAPACITY ablation model
# M20 already fit (same seed, same data), then inspect its own booster's
# tree structure. Never a new model, never a new hyperparameter.
# ---------------------------------------------------------------------------

def _node_depths(trees_df: pd.DataFrame) -> dict:
    """Depth (root=0) of every node in one tree, derived from parent_index
    links (LightGBM's own trees_to_dataframe does not expose depth
    directly) -- a plain, self-contained graph walk, not a modeling
    choice."""
    parent_of = dict(zip(trees_df["node_index"], trees_df["parent_index"]))
    depth_cache = {}

    def depth(node_index):
        if node_index in depth_cache:
            return depth_cache[node_index]
        parent = parent_of.get(node_index)
        if parent is None or (isinstance(parent, float) and np.isnan(parent)):
            depth_cache[node_index] = 0
        else:
            depth_cache[node_index] = depth(parent) + 1
        return depth_cache[node_index]

    return {node_index: depth(node_index) for node_index in trees_df["node_index"]}


def refit_capacity_model_and_inspect_splits(
    world_seed: int, taxonomy: dict, zones: dict, *,
    ground_truth_root: str, observable_root: str, cache_root: str,
) -> dict:
    roots = dict(ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root)
    treatment_cfg = m20_treatment_world_config(world_seed)
    world = acquire_world(world_seed, treatment_cfg, taxonomy, zones, **roots)
    price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
    train_frame = build_reward_training_frame(
        world, taxonomy, zones, treatment_cfg["detour_factor"], price_state,
        tasks_for_split(world, "train"), feature_set="M14_CAPACITY",
        commitment_duration_days=treatment_cfg["worker_capacity"]["commitment_duration_days"],
    )
    ranker = M10HistoryLGBMRanker(feature_names=CAPACITY_FEATURES)
    ranker.fit(train_frame, train_frame["task_id"], ABLATION_MODEL_SEED)
    if ranker._model is None:
        return {"world_seed": world_seed, "n_splits_on_commitment_count": 0, "note": "single-class training data, no model fit"}

    trees_df = ranker._model.booster_.trees_to_dataframe()
    split_rows = trees_df[trees_df["split_feature"] == CAPACITY_FEATURE_NAME]
    if len(split_rows) == 0:
        return {"world_seed": world_seed, "n_splits_on_commitment_count": 0}

    all_depths = _node_depths(trees_df)
    depths = [all_depths[idx] for idx in split_rows["node_index"]]
    return {
        "world_seed": world_seed,
        "n_splits_on_commitment_count": len(split_rows),
        "n_total_splits": int((trees_df["split_feature"].notna()).sum()),
        "depths": depths,
        "mean_depth": float(np.mean(depths)),
        "min_depth": int(np.min(depths)),
        "thresholds": split_rows["threshold"].astype(float).round(3).tolist(),
        "split_gains": split_rows["split_gain"].astype(float).round(4).tolist(),
        "counts": split_rows["count"].astype(int).tolist() if "count" in split_rows.columns else None,
    }


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------

def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, pd.Interval):
        return str(value)
    raise TypeError(f"not JSON serializable: {value!r}")


def write_m21_report(report: dict, run_root: str = M21_RUN_ROOT) -> Path:
    path = Path(run_root) / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(report, f, indent=2, sort_keys=True, default=_json_default)
    return path


def main(
    *,
    ground_truth_root: str = "data/ground_truth",
    observable_root: str = "data/observable",
    cache_root: str = "data/cache/worlds",
    run_root: str = M21_RUN_ROOT,
    seeds: Sequence[int] = M21_SEEDS,
) -> dict:
    from simulator.config_loader import load_and_validate_taxonomy, load_and_validate_zones

    taxonomy = load_and_validate_taxonomy("config/taxonomy.yaml")
    zones = load_and_validate_zones("config/zones.yaml")
    roots = dict(ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root)

    m20_report = load_m20_report()
    m20_per_seed = load_m20_per_seed_results()

    print("[M21] Verifying world IDs match M20 exactly...")
    verify_world_ids_match_m20(seeds, taxonomy, zones, m20_per_seed=m20_per_seed, **roots)
    print("[M21] World IDs verified -- reusing M20's exact worlds.")

    print("[M21] Building pooled M14_CAPACITY feature frames (train + test)...")
    train_pooled, test_pooled = build_pooled_capacity_frames(seeds, taxonomy, zones, **roots)

    print("[M21] Computing feature correlations...")
    correlations = compute_feature_correlations(test_pooled)

    print("[M21] Computing future-booking-by-bucket (train and test)...")
    future_booking_train = compute_future_booking_by_bucket(train_pooled)
    future_booking_test = compute_future_booking_by_bucket(test_pooled)

    print("[M21] Computing conditional booking rate...")
    conditional_completion = compute_conditional_booking_rate(test_pooled, "completion_rate")
    conditional_contact = compute_conditional_booking_rate(test_pooled, "contact_booking_conversion")

    print("[M21] Computing train/test distribution...")
    train_test_dist = compute_train_test_distribution(train_pooled, test_pooled)

    print("[M21] Computing worker concentration...")
    concentration = compute_worker_concentration(test_pooled)

    print("[M21] Computing per-seed stability from M20's own results...")
    stability = compute_per_seed_stability(m20_per_seed)

    print("[M21] Verifying feature never exceeds capacity...")
    capacity_bound_check = verify_feature_never_exceeds_capacity(seeds, taxonomy, zones, **roots)

    print("[M21] Refitting CAPACITY models to inspect split behavior (reproduces M20's own fits)...")
    split_behavior = [
        refit_capacity_model_and_inspect_splits(seed, taxonomy, zones, **roots) for seed in seeds
    ]

    report = {
        "seeds": list(seeds),
        "feature_semantics_audit": FEATURE_SEMANTICS_AUDIT,
        "capacity_bound_check": capacity_bound_check,
        "feature_correlations": correlations,
        "future_booking_by_bucket": {"train": future_booking_train, "test": future_booking_test},
        "conditional_booking_rate": {"by_completion_rate": conditional_completion, "by_contact_booking_conversion": conditional_contact},
        "train_test_distribution": train_test_dist,
        "worker_concentration": concentration,
        "per_seed_stability": stability,
        "split_behavior": split_behavior,
        "m20_report_reference": {
            "feature_ablation_deltas": m20_report["feature_ablation_deltas"],
            "feature_importance": m20_report["feature_importance"],
        },
    }
    path = write_m21_report(report, run_root=run_root)
    print(f"[M21] Report written to {path}")
    return report


if __name__ == "__main__":
    main()
