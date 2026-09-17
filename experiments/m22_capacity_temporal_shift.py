"""
experiments/m22_capacity_temporal_shift.py

M22 (Temporal Train/Test Distribution Shift Diagnostic): does the train/
test prevalence shift M21 found in `worker_active_commitment_count`
(15.4% train vs 22.1% test) plausibly contribute to M20's observed
negative-leaning CAPACITY-vs-BASE Kendall-tau delta? A DIAGNOSTIC study --
no model, split, duration, or pressure regime is changed; no causal claim
is made; the canonical M20 60/20/20 temporal split remains the one and
only reference experiment throughout.

===============================================================================
REUSE DISCIPLINE
===============================================================================

  - World identity/config: `experiments.m20_capacity_evaluation.
    m20_treatment_world_config`, `experiments.m15_capacity_evaluation.
    control_world_config` -- UNMODIFIED, the exact M20 config builders.
  - World-ID verification, pooled-frame construction, worker-concentration,
    and the LightGBM refit/inspect helper: `experiments.m21_capacity_
    feature_diagnostics.{verify_world_ids_match_m20, build_pooled_capacity_
    frames, compute_worker_concentration, refit_capacity_model_and_inspect_
    splits}` -- UNMODIFIED, reused directly (M21's own module docstring
    already establishes these reproduce M20's exact worlds/fits; M22 does
    not re-verify a second time beyond the one additional importance-match
    check in Section 7 below, which compares the refit's OWN
    `feature_importances_` against M20's persisted per-seed value before
    trusting anything derived from the refit).
  - `experiments.reward_training_data.build_reward_training_frame` /
    `experiments.run_single.build_split_feature_frame` (via M21's pooled-
    frame builder) -- the exact M20 feature-construction path, called with
    `commitment_duration_days=14`, never a second path.

NEW IN THIS MODULE (everything M21 did not already compute): binning
exposure-selected training/evaluation examples by normalized task-posted
time (a plain `(posted_at - window_start) / window_days` calculation, not
a new feature or mechanism), per-seed train/test prevalence-gap
statistics, the outlier-seed comparison table, the temporal-confound
correlation, and train/test integer-count support counts. All of these are
read-only descriptive computations over already-built feature frames.
"""

from pathlib import Path
from typing import Sequence

import json
import numpy as np
import pandas as pd

from experiments.m15_capacity_evaluation import control_world_config
from experiments.m20_capacity_evaluation import M20_RUN_ROOT
from experiments.m21_capacity_feature_diagnostics import (
    CAPACITY_FEATURE_NAME,
    M21_SEEDS,
    build_pooled_capacity_frames,
    compute_worker_concentration,
    load_m20_per_seed_results,
    load_m20_report,
    refit_capacity_model_and_inspect_splits,
    verify_world_ids_match_m20,
)
from experiments.m20_capacity_evaluation import m20_treatment_world_config
from experiments.run_single import acquire_world, tasks_for_split

M22_RUN_ROOT = "runs/m22_capacity_temporal_shift"
M22_SEEDS: tuple = M21_SEEDS
OUTLIER_SEEDS: tuple = (310, 311, 312, 314)

#: The four features M22's brief asks to compare -- the capacity feature
#: plus three existing M10_HISTORY history/activity features, chosen by
#: the milestone brief itself as the negative-control comparison set.
COMPARISON_FEATURES: tuple = (
    CAPACITY_FEATURE_NAME, "contact_booking_conversion", "completion_rate", "smoothed_reputation",
)


# ---------------------------------------------------------------------------
# Shared small helper -- a self-contained duplicate of `experiments.m21_
# capacity_feature_diagnostics`'s own private `_distribution_stats`
# (never a cross-module private import, per this codebase's established
# convention).
# ---------------------------------------------------------------------------

def _distribution_stats(values: np.ndarray) -> dict:
    n = len(values)
    if n == 0:
        nan = float("nan")
        return dict(n=0, fraction_zero=nan, fraction_nonzero=nan, mean=nan, median=nan,
                    p75=nan, p90=nan, p95=nan, p99=nan, max=nan)
    return dict(
        n=n, fraction_zero=float((values == 0).mean()), fraction_nonzero=float((values != 0).mean()),
        mean=float(values.mean()), median=float(np.percentile(values, 50)),
        p75=float(np.percentile(values, 75)), p90=float(np.percentile(values, 90)),
        p95=float(np.percentile(values, 95)), p99=float(np.percentile(values, 99)),
        max=float(values.max()),
    )


# ---------------------------------------------------------------------------
# 1. Temporal distribution summary (+ Section 8's negative control) --
# same computation, for 4 features, per seed and pooled.
# ---------------------------------------------------------------------------

def compute_temporal_distribution_summary(train_pooled: pd.DataFrame, test_pooled: pd.DataFrame, features: Sequence[str]) -> dict:
    result = {"pooled": {}, "per_seed": {}}
    for feature in features:
        result["pooled"][feature] = {
            "train": _distribution_stats(train_pooled[feature].to_numpy(dtype=float)),
            "test": _distribution_stats(test_pooled[feature].to_numpy(dtype=float)),
        }
        per_seed_rows = []
        for seed in sorted(train_pooled["world_seed"].unique()):
            train_seed = train_pooled.loc[train_pooled["world_seed"] == seed, feature].to_numpy(dtype=float)
            test_seed = test_pooled.loc[test_pooled["world_seed"] == seed, feature].to_numpy(dtype=float)
            per_seed_rows.append({
                "world_seed": int(seed),
                "train": _distribution_stats(train_seed),
                "test": _distribution_stats(test_seed),
            })
        result["per_seed"][feature] = per_seed_rows
    return result


# ---------------------------------------------------------------------------
# 2/5. Combined (train+test) frame WITH task-time attached -- needed for
# prevalence-over-time binning and the temporal-confound correlation.
# Reuses the exact M20 feature-construction path (via M21's builder is
# per-split only, so this function calls the same underlying primitives
# directly on the FULL set of exposure-selected examples across BOTH
# splits, tagged with each row's own split_name and normalized task time
# -- never a new feature computation, only a join against already-
# available `world.tasks`/`world.split_assignment` columns).
# ---------------------------------------------------------------------------

def build_time_tagged_frame(
    seeds: Sequence[int], taxonomy: dict, zones: dict, *,
    ground_truth_root: str, observable_root: str, cache_root: str,
) -> pd.DataFrame:
    from experiments.reward_training_data import build_reward_training_frame
    from features.feature_sets import fit_price_fallback_state

    roots = dict(ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root)
    frames = []
    for seed in seeds:
        treatment_cfg = m20_treatment_world_config(seed)
        world = acquire_world(seed, treatment_cfg, taxonomy, zones, **roots)
        price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
        duration = treatment_cfg["worker_capacity"]["commitment_duration_days"]

        all_tasks = pd.concat([tasks_for_split(world, "train"), tasks_for_split(world, "test")], ignore_index=True)
        frame = build_reward_training_frame(
            world, taxonomy, zones, treatment_cfg["detour_factor"], price_state,
            all_tasks, feature_set="M14_CAPACITY", commitment_duration_days=duration,
        )
        tasks_idx = world.tasks.set_index("task_id")
        split_idx = world.split_assignment.set_index("task_id")["split_name"]
        posted_at = frame["task_id"].map(tasks_idx["posted_at"])
        window_start = world.tasks["posted_at"].min()
        window_days = treatment_cfg["window_days"]
        normalized_time = (posted_at - window_start).dt.total_seconds() / (window_days * 86400.0)

        frame = frame.assign(
            world_seed=seed,
            split_name=frame["task_id"].map(split_idx),
            normalized_task_time=normalized_time,
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def compute_prevalence_by_task_time(time_tagged_frame: pd.DataFrame, feature: str = CAPACITY_FEATURE_NAME, n_bins: int = 10) -> dict:
    frame = time_tagged_frame.copy()
    frame["time_bin"] = pd.cut(frame["normalized_task_time"].clip(0, 1), bins=n_bins, labels=False, include_lowest=True)
    grouped = frame.groupby("time_bin").agg(
        n=(feature, "size"),
        fraction_nonzero=(feature, lambda s: float((s != 0).mean())),
        mean_value=(feature, "mean"),
    )
    # Where the 60/20/20 split boundary falls, in bin units, for reference
    # only -- never used to alter anything, purely descriptive.
    split_boundary_by_bin = (
        frame.groupby("time_bin")["split_name"].value_counts(normalize=True).unstack(fill_value=0.0)
    )
    return {
        "n_bins": n_bins,
        "prevalence_by_bin": grouped.to_dict(orient="index"),
        "split_composition_by_bin": split_boundary_by_bin.round(3).to_dict(orient="index"),
    }


def compute_temporal_confound(time_tagged_frame: pd.DataFrame, features: Sequence[str]) -> dict:
    result = {}
    for feature in features:
        corr = float(time_tagged_frame[feature].astype(float).corr(time_tagged_frame["normalized_task_time"]))
        by_bin = compute_prevalence_by_task_time(time_tagged_frame, feature)
        result[feature] = {"correlation_with_normalized_task_time": corr, "prevalence_by_bin": by_bin["prevalence_by_bin"]}
    return result


# ---------------------------------------------------------------------------
# 3. Per-seed shift metrics vs M20's own per-seed Kendall/top-1/regret/
# NDCG deltas and feature importance -- descriptive correlations only,
# n=20, explicitly labeled as such.
# ---------------------------------------------------------------------------

def compute_per_seed_shift_vs_kendall(train_pooled: pd.DataFrame, test_pooled: pd.DataFrame, m20_per_seed: list) -> dict:
    m20_by_seed = {row["world_seed"]: row for row in m20_per_seed}
    rows = []
    for seed in sorted(train_pooled["world_seed"].unique()):
        train_vals = train_pooled.loc[train_pooled["world_seed"] == seed, CAPACITY_FEATURE_NAME].to_numpy(dtype=float)
        test_vals = test_pooled.loc[test_pooled["world_seed"] == seed, CAPACITY_FEATURE_NAME].to_numpy(dtype=float)
        train_prevalence = float((train_vals != 0).mean()) if len(train_vals) else float("nan")
        test_prevalence = float((test_vals != 0).mean()) if len(test_vals) else float("nan")
        m20_row = m20_by_seed[seed]
        kendall_delta = m20_row["ablation_capacity"]["mean_kendall_tau"] - m20_row["ablation_base"]["mean_kendall_tau"]
        top1_delta = m20_row["ablation_capacity"]["top1_agreement_rate"] - m20_row["ablation_base"]["top1_agreement_rate"]
        regret_delta = m20_row["ablation_capacity"]["mean_regret"] - m20_row["ablation_base"]["mean_regret"]
        ndcg_delta = m20_row["ablation_capacity"]["mean_ndcg_at_5"] - m20_row["ablation_base"]["mean_ndcg_at_5"]
        rows.append({
            "world_seed": int(seed),
            "train_prevalence": train_prevalence,
            "test_prevalence": test_prevalence,
            "prevalence_gap": test_prevalence - train_prevalence,
            "prevalence_ratio": (test_prevalence / train_prevalence) if train_prevalence > 0 else float("nan"),
            "mean_train_count": float(train_vals.mean()) if len(train_vals) else float("nan"),
            "mean_test_count": float(test_vals.mean()) if len(test_vals) else float("nan"),
            "kendall_delta": kendall_delta,
            "top1_delta": top1_delta,
            "regret_delta": regret_delta,
            "ndcg_delta": ndcg_delta,
            "commitment_importance": m20_row["ablation_capacity_feature_importance"].get(CAPACITY_FEATURE_NAME, float("nan")),
        })
    df = pd.DataFrame(rows)
    correlations = {}
    if len(df) >= 3:
        correlations = {
            "prevalence_gap_vs_kendall_delta": float(df["prevalence_gap"].corr(df["kendall_delta"])),
            "prevalence_ratio_vs_kendall_delta": float(df["prevalence_ratio"].corr(df["kendall_delta"])),
            "train_prevalence_vs_kendall_delta": float(df["train_prevalence"].corr(df["kendall_delta"])),
            "test_prevalence_vs_kendall_delta": float(df["test_prevalence"].corr(df["kendall_delta"])),
        }
    return {"per_seed": df.to_dict(orient="records"), "correlations_n20_descriptive_only": correlations}


# ---------------------------------------------------------------------------
# 4. Outlier-seed investigation -- compares the 4 named seeds against the
# other 16 on EXACTLY the diagnostics this milestone's own brief predefines
# (prevalence gap, worker concentration, count distribution, tasks
# affected, exposed-set changes, feature importance, split count). No
# free-form search for an explanatory feature.
# ---------------------------------------------------------------------------

def investigate_outlier_seeds(
    per_seed_shift: dict, worker_concentration: dict, m20_per_seed: list, split_behavior: list,
    outlier_seeds: Sequence[int] = OUTLIER_SEEDS,
) -> dict:
    shift_by_seed = {row["world_seed"]: row for row in per_seed_shift["per_seed"]}
    concentration_by_seed = {row["world_seed"]: row for row in worker_concentration["per_seed"]}
    m20_by_seed = {row["world_seed"]: row for row in m20_per_seed}
    split_by_seed = {row["world_seed"]: row for row in split_behavior}

    def _row_for(seed):
        shift = shift_by_seed[seed]
        conc = concentration_by_seed.get(seed, {})
        m20_row = m20_by_seed[seed]
        split_row = split_by_seed.get(seed, {})
        return {
            "world_seed": seed,
            "prevalence_gap": shift["prevalence_gap"],
            "prevalence_ratio": shift["prevalence_ratio"],
            "worker_top20pct_share_of_nonzero_mass": conc.get("top_20pct_worker_share_of_nonzero_mass"),
            "n_workers_with_nonzero_commitment_count": conc.get("n_workers_with_nonzero_commitment_count"),
            "n_tasks_affected": m20_row["capacity_pressure"]["n_tasks_affected"],
            "n_tasks_with_changed_exposed_set": m20_row["exposure_consequences"]["n_tasks_with_changed_exposed_set"],
            "commitment_importance": shift["commitment_importance"],
            "n_splits_on_commitment_count": split_row.get("n_splits_on_commitment_count"),
            "kendall_delta": shift["kendall_delta"],
        }

    outlier_rows = [_row_for(s) for s in outlier_seeds]
    other_seeds = [s for s in shift_by_seed if s not in outlier_seeds]
    other_rows = [_row_for(s) for s in other_seeds]

    def _mean_of(rows, key):
        vals = [r[key] for r in rows if r[key] is not None and not (isinstance(r[key], float) and np.isnan(r[key]))]
        return float(np.mean(vals)) if vals else float("nan")

    comparison_keys = [
        "prevalence_gap", "prevalence_ratio", "worker_top20pct_share_of_nonzero_mass",
        "n_workers_with_nonzero_commitment_count", "n_tasks_affected", "n_tasks_with_changed_exposed_set",
        "commitment_importance", "n_splits_on_commitment_count",
    ]
    means_comparison = {
        key: {"outlier_seeds_mean": _mean_of(outlier_rows, key), "other_seeds_mean": _mean_of(other_rows, key)}
        for key in comparison_keys
    }
    return {"outlier_rows": outlier_rows, "other_seeds_mean_comparison": means_comparison}


# ---------------------------------------------------------------------------
# 6. Train/test integer-count support.
# ---------------------------------------------------------------------------

def compute_train_test_support(train_pooled: pd.DataFrame, test_pooled: pd.DataFrame) -> dict:
    train_counts = train_pooled[CAPACITY_FEATURE_NAME].astype(int).value_counts()
    test_counts = test_pooled[CAPACITY_FEATURE_NAME].astype(int).value_counts()
    n_train, n_test = len(train_pooled), len(test_pooled)
    result = {}
    for count_value in (0, 1, 2, 3):
        train_freq = int(train_counts.get(count_value, 0))
        test_freq = int(test_counts.get(count_value, 0))
        result[str(count_value)] = {
            "train_frequency": train_freq,
            "test_frequency": test_freq,
            "train_share": (train_freq / n_train) if n_train else float("nan"),
            "test_share": (test_freq / n_test) if n_test else float("nan"),
        }
    return result


# ---------------------------------------------------------------------------
# 7. LightGBM relationship -- reuse M21's refit/inspect helper, but
# EXPLICITLY verify the refit's own feature_importances_ matches M20's
# persisted value before trusting anything derived from it.
# ---------------------------------------------------------------------------

def verify_refit_matches_m20_and_collect_split_behavior(
    seeds: Sequence[int], taxonomy: dict, zones: dict, m20_per_seed: list, *,
    ground_truth_root: str, observable_root: str, cache_root: str,
    tolerance: float = 1e-9,
) -> list:
    from experiments.m20_capacity_evaluation import m20_capacity_ablation_feature_importance, _m20_fit_and_score_ablation_arm
    from features.feature_sets import fit_price_fallback_state

    roots = dict(ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root)
    m20_by_seed = {row["world_seed"]: row for row in m20_per_seed}
    results = []
    for seed in seeds:
        treatment_cfg = m20_treatment_world_config(seed)
        world = acquire_world(seed, treatment_cfg, taxonomy, zones, **roots)
        price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
        duration = treatment_cfg["worker_capacity"]["commitment_duration_days"]
        _score_frame, ranker = _m20_fit_and_score_ablation_arm(
            "M14_CAPACITY", world, treatment_cfg, taxonomy, zones, price_state, commitment_duration_days=duration,
        )
        refit_importance = m20_capacity_ablation_feature_importance(ranker)
        m20_importance = m20_by_seed[seed]["ablation_capacity_feature_importance"]
        max_diff = max(
            (abs(refit_importance.get(k, 0.0) - m20_importance.get(k, 0.0)) for k in m20_importance), default=0.0,
        )
        matches = max_diff <= tolerance
        split_behavior = refit_capacity_model_and_inspect_splits(seed, taxonomy, zones, **roots)
        results.append({**split_behavior, "refit_matches_m20_importance": matches, "max_importance_diff": max_diff})
    return results


def relate_split_behavior_to_shift_and_delta(split_behavior: list, per_seed_shift: dict) -> dict:
    shift_by_seed = {row["world_seed"]: row for row in per_seed_shift["per_seed"]}
    rows = []
    for row in split_behavior:
        seed = row["world_seed"]
        shift = shift_by_seed.get(seed, {})
        rows.append({
            "world_seed": seed,
            "n_splits_on_commitment_count": row.get("n_splits_on_commitment_count", 0),
            "mean_depth": row.get("mean_depth"),
            "train_prevalence": shift.get("train_prevalence"),
            "test_prevalence": shift.get("test_prevalence"),
            "kendall_delta": shift.get("kendall_delta"),
        })
    return {"per_seed": rows}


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
    if isinstance(value, (tuple, set)):
        return list(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(f"not JSON serializable: {value!r}")


def write_m22_report(report: dict, run_root: str = M22_RUN_ROOT) -> Path:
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
    run_root: str = M22_RUN_ROOT,
    seeds: Sequence[int] = M22_SEEDS,
) -> dict:
    from simulator.config_loader import load_and_validate_taxonomy, load_and_validate_zones

    taxonomy = load_and_validate_taxonomy("config/taxonomy.yaml")
    zones = load_and_validate_zones("config/zones.yaml")
    roots = dict(ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root)

    m20_per_seed = load_m20_per_seed_results()

    print("[M22] Verifying world IDs match M20 exactly...")
    verify_world_ids_match_m20(seeds, taxonomy, zones, m20_per_seed=m20_per_seed, **roots)
    print("[M22] Verified.")

    print("[M22] Building pooled train/test frames (M21's exact pipeline)...")
    train_pooled, test_pooled = build_pooled_capacity_frames(seeds, taxonomy, zones, **roots)

    print("[M22] 1/8: temporal distribution summary + negative control...")
    distribution_summary = compute_temporal_distribution_summary(train_pooled, test_pooled, COMPARISON_FEATURES)

    print("[M22] 2/5: building time-tagged combined frame, prevalence-over-time, temporal confound...")
    time_tagged = build_time_tagged_frame(seeds, taxonomy, zones, **roots)
    prevalence_over_time = compute_prevalence_by_task_time(time_tagged, CAPACITY_FEATURE_NAME)
    temporal_confound = compute_temporal_confound(time_tagged, COMPARISON_FEATURES)

    print("[M22] 3: per-seed shift vs Kendall delta...")
    per_seed_shift = compute_per_seed_shift_vs_kendall(train_pooled, test_pooled, m20_per_seed)

    print("[M22] worker concentration (reused from M21)...")
    worker_concentration = compute_worker_concentration(test_pooled)

    print("[M22] 7: refitting + verifying against M20, collecting split behavior...")
    split_behavior = verify_refit_matches_m20_and_collect_split_behavior(seeds, taxonomy, zones, m20_per_seed, **roots)
    all_match = all(row["refit_matches_m20_importance"] for row in split_behavior)
    print(f"[M22] refit-matches-M20 for all seeds: {all_match}")
    split_vs_shift = relate_split_behavior_to_shift_and_delta(split_behavior, per_seed_shift)

    print("[M22] 4: outlier-seed investigation...")
    outliers = investigate_outlier_seeds(per_seed_shift, worker_concentration, m20_per_seed, split_behavior)

    print("[M22] 6: train/test integer-count support...")
    support = compute_train_test_support(train_pooled, test_pooled)

    report = {
        "seeds": list(seeds),
        "refit_verification_all_seeds_match_m20": all_match,
        "temporal_distribution_summary": distribution_summary,
        "prevalence_over_time": prevalence_over_time,
        "temporal_confound": temporal_confound,
        "per_seed_shift_vs_kendall_delta": per_seed_shift,
        "outlier_seed_investigation": outliers,
        "train_test_support": support,
        "split_behavior": split_behavior,
        "split_behavior_vs_shift_and_delta": split_vs_shift,
    }
    path = write_m22_report(report, run_root=run_root)
    print(f"[M22] Report written to {path}")
    return report


if __name__ == "__main__":
    main()
