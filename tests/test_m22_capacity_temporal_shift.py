"""
Tests for experiments/m22_capacity_temporal_shift.py -- the temporal
train/test distribution-shift diagnostic built on M20's (corrected,
duration=14) worlds and M21's already-tested pooled-frame/refit machinery.
Focused on: shape/correctness of each new computation, the outlier-seed
comparison, train/test support counting, and the refit-matches-M20
verification this module's own Section 7 relies on.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.m21_capacity_feature_diagnostics import (
    build_pooled_capacity_frames,
    compute_worker_concentration,
    load_m20_per_seed_results,
    verify_world_ids_match_m20,
)
from experiments.m22_capacity_temporal_shift import (
    COMPARISON_FEATURES,
    M22_RUN_ROOT,
    M22_SEEDS,
    OUTLIER_SEEDS,
    build_time_tagged_frame,
    compute_per_seed_shift_vs_kendall,
    compute_prevalence_by_task_time,
    compute_temporal_confound,
    compute_temporal_distribution_summary,
    compute_train_test_support,
    investigate_outlier_seeds,
    relate_split_behavior_to_shift_and_delta,
    verify_refit_matches_m20_and_collect_split_behavior,
    write_m22_report,
)


def _real_taxonomy_zones() -> tuple:
    from simulator.config_loader import load_and_validate_taxonomy, load_and_validate_zones
    return load_and_validate_taxonomy("config/taxonomy.yaml"), load_and_validate_zones("config/zones.yaml")


REAL_ROOTS = dict(ground_truth_root="data/ground_truth", observable_root="data/observable", cache_root="data/cache/worlds")
SMOKE_SEEDS = (301, 302, 310)


# ---------------------------------------------------------------------------
# A. Config/seed identity
# ---------------------------------------------------------------------------

def test_m22_seeds_match_m21_and_m20():
    from experiments.m20_capacity_evaluation import M20_SEEDS
    assert M22_SEEDS == M20_SEEDS
    assert M22_SEEDS == tuple(range(301, 321))


def test_m22_run_root_is_distinct():
    assert M22_RUN_ROOT == "runs/m22_capacity_temporal_shift"


def test_outlier_seeds_match_m21_finding():
    assert OUTLIER_SEEDS == (310, 311, 312, 314)


# ---------------------------------------------------------------------------
# B. World-id reuse (re-verifies the M21 guard still holds for M22's own
# seed subset -- world identity is a property of the config, not of which
# module is asking)
# ---------------------------------------------------------------------------

def test_world_ids_still_match_m20_for_m22_seeds():
    taxonomy, zones = _real_taxonomy_zones()
    m20_per_seed = load_m20_per_seed_results()
    verify_world_ids_match_m20(SMOKE_SEEDS, taxonomy, zones, m20_per_seed=m20_per_seed, **REAL_ROOTS)


# ---------------------------------------------------------------------------
# C. Temporal distribution summary
# ---------------------------------------------------------------------------

def test_temporal_distribution_summary_shape():
    taxonomy, zones = _real_taxonomy_zones()
    train_pooled, test_pooled = build_pooled_capacity_frames(SMOKE_SEEDS, taxonomy, zones, **REAL_ROOTS)
    result = compute_temporal_distribution_summary(train_pooled, test_pooled, COMPARISON_FEATURES)

    assert set(result["pooled"].keys()) == set(COMPARISON_FEATURES)
    for feature in COMPARISON_FEATURES:
        assert "train" in result["pooled"][feature] and "test" in result["pooled"][feature]
        assert result["pooled"][feature]["train"]["n"] == len(train_pooled)
        assert result["pooled"][feature]["test"]["n"] == len(test_pooled)
    assert len(result["per_seed"][COMPARISON_FEATURES[0]]) == len(SMOKE_SEEDS)


# ---------------------------------------------------------------------------
# D. Time-tagged frame / prevalence-over-time / temporal confound
# ---------------------------------------------------------------------------

def test_build_time_tagged_frame_has_normalized_time_in_unit_range():
    taxonomy, zones = _real_taxonomy_zones()
    frame = build_time_tagged_frame(SMOKE_SEEDS, taxonomy, zones, **REAL_ROOTS)
    assert "normalized_task_time" in frame.columns
    assert "split_name" in frame.columns
    assert frame["normalized_task_time"].min() >= -1e-6
    assert frame["normalized_task_time"].max() <= 1.0 + 1e-6
    assert set(frame["split_name"].dropna().unique()).issubset({"train", "val", "test"})


def test_prevalence_by_task_time_bins_cover_all_rows():
    taxonomy, zones = _real_taxonomy_zones()
    frame = build_time_tagged_frame(SMOKE_SEEDS, taxonomy, zones, **REAL_ROOTS)
    result = compute_prevalence_by_task_time(frame, n_bins=5)
    total_n = sum(v["n"] for v in result["prevalence_by_bin"].values())
    assert total_n == len(frame)
    for stats in result["prevalence_by_bin"].values():
        assert 0.0 <= stats["fraction_nonzero"] <= 1.0


def test_temporal_confound_reports_all_comparison_features():
    taxonomy, zones = _real_taxonomy_zones()
    frame = build_time_tagged_frame(SMOKE_SEEDS, taxonomy, zones, **REAL_ROOTS)
    result = compute_temporal_confound(frame, COMPARISON_FEATURES)
    assert set(result.keys()) == set(COMPARISON_FEATURES)
    for feature in COMPARISON_FEATURES:
        corr = result[feature]["correlation_with_normalized_task_time"]
        assert -1.0 <= corr <= 1.0 or corr != corr  # NaN allowed for a near-constant feature


# ---------------------------------------------------------------------------
# E. Per-seed shift vs Kendall delta -- descriptive correlations, n small
# in this smoke test but the computation itself must be correct
# ---------------------------------------------------------------------------

def test_per_seed_shift_vs_kendall_uses_m20_own_deltas():
    taxonomy, zones = _real_taxonomy_zones()
    train_pooled, test_pooled = build_pooled_capacity_frames(SMOKE_SEEDS, taxonomy, zones, **REAL_ROOTS)
    m20_per_seed = load_m20_per_seed_results()
    result = compute_per_seed_shift_vs_kendall(train_pooled, test_pooled, m20_per_seed)

    assert len(result["per_seed"]) == len(SMOKE_SEEDS)
    for row in result["per_seed"]:
        assert 0.0 <= row["train_prevalence"] <= 1.0
        assert 0.0 <= row["test_prevalence"] <= 1.0
        assert row["prevalence_gap"] == pytest.approx(row["test_prevalence"] - row["train_prevalence"])
    assert "prevalence_gap_vs_kendall_delta" in result["correlations_n20_descriptive_only"]


# ---------------------------------------------------------------------------
# F. Refit verification -- the SAFETY property Section 7 depends on
# ---------------------------------------------------------------------------

def test_refit_matches_m20_persisted_importance():
    taxonomy, zones = _real_taxonomy_zones()
    m20_per_seed = load_m20_per_seed_results()
    results = verify_refit_matches_m20_and_collect_split_behavior(
        (301, 302), taxonomy, zones, m20_per_seed, **REAL_ROOTS,
    )
    assert len(results) == 2
    for row in results:
        assert bool(row["refit_matches_m20_importance"]), (
            f"seed {row['world_seed']}: refit importance diverged from M20's persisted value "
            f"(max_diff={row['max_importance_diff']}) -- Section 7's split-behavior claims would be untrustworthy"
        )


def test_relate_split_behavior_to_shift_and_delta_joins_correctly():
    taxonomy, zones = _real_taxonomy_zones()
    train_pooled, test_pooled = build_pooled_capacity_frames(SMOKE_SEEDS, taxonomy, zones, **REAL_ROOTS)
    m20_per_seed = load_m20_per_seed_results()
    per_seed_shift = compute_per_seed_shift_vs_kendall(train_pooled, test_pooled, m20_per_seed)
    split_behavior = verify_refit_matches_m20_and_collect_split_behavior(SMOKE_SEEDS, taxonomy, zones, m20_per_seed, **REAL_ROOTS)
    joined = relate_split_behavior_to_shift_and_delta(split_behavior, per_seed_shift)
    assert len(joined["per_seed"]) == len(SMOKE_SEEDS)
    for row in joined["per_seed"]:
        assert "train_prevalence" in row and "kendall_delta" in row


# ---------------------------------------------------------------------------
# G. Outlier-seed investigation
# ---------------------------------------------------------------------------

def test_investigate_outlier_seeds_returns_named_seeds_only():
    taxonomy, zones = _real_taxonomy_zones()
    train_pooled, test_pooled = build_pooled_capacity_frames((301, 310, 311), taxonomy, zones, **REAL_ROOTS)
    m20_per_seed = load_m20_per_seed_results()
    per_seed_shift = compute_per_seed_shift_vs_kendall(train_pooled, test_pooled, m20_per_seed)
    conc = compute_worker_concentration(test_pooled)
    split_behavior = verify_refit_matches_m20_and_collect_split_behavior((301, 310, 311), taxonomy, zones, m20_per_seed, **REAL_ROOTS)

    result = investigate_outlier_seeds(per_seed_shift, conc, m20_per_seed, split_behavior, outlier_seeds=(310, 311))
    seeds_returned = {row["world_seed"] for row in result["outlier_rows"]}
    assert seeds_returned == {310, 311}
    assert "other_seeds_mean_comparison" in result


# ---------------------------------------------------------------------------
# H. Train/test integer-count support
# ---------------------------------------------------------------------------

def test_train_test_support_shares_sum_to_at_most_one():
    taxonomy, zones = _real_taxonomy_zones()
    train_pooled, test_pooled = build_pooled_capacity_frames(SMOKE_SEEDS, taxonomy, zones, **REAL_ROOTS)
    result = compute_train_test_support(train_pooled, test_pooled)
    assert set(result.keys()) == {"0", "1", "2", "3"}
    train_share_sum = sum(v["train_share"] for v in result.values())
    test_share_sum = sum(v["test_share"] for v in result.values())
    assert train_share_sum <= 1.0 + 1e-6
    assert test_share_sum <= 1.0 + 1e-6


# ---------------------------------------------------------------------------
# I. No counterfactual resplit -- guard against accidentally introducing one
# ---------------------------------------------------------------------------

def test_module_never_calls_a_random_or_rebalancing_split_function():
    import inspect
    import experiments.m22_capacity_temporal_shift as m22
    source = inspect.getsource(m22)
    forbidden = ("train_test_split", "shuffle", "resample", "oversample", "undersample", "sample(")
    for term in forbidden:
        assert term not in source, f"m22_capacity_temporal_shift.py must not reference {term!r}"


# ---------------------------------------------------------------------------
# J. Report persistence
# ---------------------------------------------------------------------------

def test_write_m22_report_persists_json(tmp_path):
    report = {"seeds": [301, 302], "note": "smoke"}
    path = write_m22_report(report, run_root=str(tmp_path / "m22out"))
    assert path.exists()
    import json
    with path.open() as f:
        loaded = json.load(f)
    assert loaded["seeds"] == [301, 302]
