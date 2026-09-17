"""
Tests for experiments/m21_capacity_feature_diagnostics.py -- a diagnostic
study over the ALREADY-COMPUTED M20 result. Focused on: the world-id
verification guard (the module must refuse to proceed against a different
experiment than M20's), the pooled-frame builder's shape/columns, each
diagnostic function's basic correctness on small controlled inputs, the
depth-computation helper (pure graph logic, tested without a real LightGBM
fit for speed/determinism), and report persistence.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.m21_capacity_feature_diagnostics import (
    CAPACITY_FEATURE_NAME,
    CAPACITY_FEATURES,
    M21_RUN_ROOT,
    M21_SEEDS,
    _distribution_stats,
    _node_depths,
    build_pooled_capacity_frames,
    compute_conditional_booking_rate,
    compute_feature_correlations,
    compute_future_booking_by_bucket,
    compute_per_seed_stability,
    compute_train_test_distribution,
    compute_worker_concentration,
    load_m20_per_seed_results,
    load_m20_report,
    verify_world_ids_match_m20,
    write_m21_report,
)
from experiments.m20_capacity_evaluation import M20_SEEDS
from features.feature_sets import FEATURE_SETS


def _real_taxonomy_zones() -> tuple:
    from simulator.config_loader import load_and_validate_taxonomy, load_and_validate_zones
    return load_and_validate_taxonomy("config/taxonomy.yaml"), load_and_validate_zones("config/zones.yaml")


REAL_ROOTS = dict(ground_truth_root="data/ground_truth", observable_root="data/observable", cache_root="data/cache/worlds")


# ---------------------------------------------------------------------------
# A. Config/seed identity and M20 artifact loading
# ---------------------------------------------------------------------------

def test_m21_seeds_match_m20():
    assert M21_SEEDS == M20_SEEDS
    assert M21_SEEDS == tuple(range(301, 321))


def test_m21_run_root_is_distinct_from_m20():
    assert M21_RUN_ROOT == "runs/m21_capacity_feature_diagnostics"


def test_load_m20_report_and_per_seed_results_have_20_seeds():
    report = load_m20_report()
    per_seed = load_m20_per_seed_results()
    assert report["n_seeds"] == 20
    assert len(per_seed) == 20
    assert {row["world_seed"] for row in per_seed} == set(range(301, 321))


def test_capacity_feature_present_only_in_capacity_set():
    assert CAPACITY_FEATURE_NAME not in FEATURE_SETS["M10_HISTORY"]
    assert CAPACITY_FEATURE_NAME in FEATURE_SETS["M14_CAPACITY"]
    assert CAPACITY_FEATURES == FEATURE_SETS["M14_CAPACITY"]


# ---------------------------------------------------------------------------
# B. World-id verification guard -- the CORE safety property this
# milestone's brief requires before any diagnostic proceeds.
# ---------------------------------------------------------------------------

def test_verify_world_ids_match_m20_passes_on_real_m20_seeds():
    taxonomy, zones = _real_taxonomy_zones()
    m20_per_seed = load_m20_per_seed_results()
    # Should not raise for the real, already-computed M20 seeds.
    verify_world_ids_match_m20((301, 302), taxonomy, zones, m20_per_seed=m20_per_seed, **REAL_ROOTS)


def test_verify_world_ids_match_m20_raises_on_a_tampered_record():
    taxonomy, zones = _real_taxonomy_zones()
    m20_per_seed = load_m20_per_seed_results()
    tampered = [dict(row) for row in m20_per_seed if row["world_seed"] == 301]
    tampered[0]["treatment_world_id"] = "not_a_real_world_id"
    with pytest.raises(RuntimeError, match="world_id mismatch"):
        verify_world_ids_match_m20((301,), taxonomy, zones, m20_per_seed=tampered, **REAL_ROOTS)


# ---------------------------------------------------------------------------
# C. Pooled frame builder -- shape and columns on real M20 worlds
# ---------------------------------------------------------------------------

def test_build_pooled_capacity_frames_shape():
    taxonomy, zones = _real_taxonomy_zones()
    train_pooled, test_pooled = build_pooled_capacity_frames((301, 302), taxonomy, zones, **REAL_ROOTS)

    expected_cols = {"task_id", "worker_id", "booking_reward", "world_seed", *CAPACITY_FEATURES}
    assert expected_cols.issubset(set(train_pooled.columns))
    assert expected_cols.issubset(set(test_pooled.columns))
    assert set(train_pooled["world_seed"].unique()) == {301, 302}
    assert set(test_pooled["world_seed"].unique()) == {301, 302}
    assert len(train_pooled) > 0
    assert len(test_pooled) > 0


# ---------------------------------------------------------------------------
# D. Diagnostic functions on small, controlled synthetic frames
# ---------------------------------------------------------------------------

def _synthetic_frame(n=200, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    commitment = rng.integers(0, 4, size=n).astype(float)
    completion_rate = np.clip(rng.normal(0.7, 0.1, size=n), 0, 1)
    contact_booking_conversion = np.clip(0.3 * commitment / 3 + rng.normal(0.2, 0.05, size=n), 0, 1)
    booking_reward = (rng.random(n) < (0.1 + 0.02 * commitment)).astype(float)
    return pd.DataFrame({
        "task_id": [f"task_{i:04d}" for i in range(n)],
        "worker_id": [f"worker_{i % 20:04d}" for i in range(n)],
        "world_seed": 999,
        "worker_active_commitment_count": commitment,
        "completion_rate": completion_rate,
        "contact_booking_conversion": contact_booking_conversion,
        "smoothed_reputation": np.clip(rng.normal(3.5, 0.5, size=n), 1, 5),
        "distance_ratio": rng.uniform(0, 1, size=n),
        "category_match": rng.choice([0.0, 0.5, 1.0], size=n),
        "years_experience": rng.uniform(0, 10, size=n),
        "price_fit": rng.uniform(0, 1, size=n),
        "verification_flag": rng.choice([0.0, 1.0], size=n),
        "lexical_overlap": rng.uniform(0, 1, size=n),
        "booking_reward": booking_reward,
    })


def test_compute_feature_correlations_shape_and_self_correlation():
    frame = _synthetic_frame()
    result = compute_feature_correlations(frame)
    assert "commitment_count_pearson_with_others" in result
    assert CAPACITY_FEATURE_NAME not in result["commitment_count_pearson_with_others"]
    assert result["pearson_full"][CAPACITY_FEATURE_NAME][CAPACITY_FEATURE_NAME] == pytest.approx(1.0)


def test_compute_future_booking_by_bucket_counts_sum_to_total():
    frame = _synthetic_frame()
    result = compute_future_booking_by_bucket(frame)
    total_count = sum(v["count"] for v in result.values())
    assert total_count == len(frame)
    for bucket, stats in result.items():
        assert 0.0 <= stats["booking_rate"] <= 1.0


def test_compute_conditional_booking_rate_returns_cells():
    frame = _synthetic_frame(n=300)
    result = compute_conditional_booking_rate(frame, "completion_rate")
    assert len(result) > 0
    for cell in result.values():
        assert "booking_rate" in cell and "n" in cell


def test_compute_train_test_distribution_reports_both_sides():
    train = _synthetic_frame(n=100, seed=1)
    test = _synthetic_frame(n=50, seed=2)
    result = compute_train_test_distribution(train, test)
    assert result["train"]["n"] == 100
    assert result["test"]["n"] == 50
    assert result["train"]["fraction_zero"] + result["train"]["fraction_nonzero"] == pytest.approx(1.0)


def test_compute_worker_concentration_shares_are_valid_fractions():
    frame = _synthetic_frame()
    result = compute_worker_concentration(frame)
    for row in result["per_seed"]:
        share = row["top_20pct_worker_share_of_nonzero_mass"]
        assert 0.0 <= share <= 1.0 or share != share  # NaN allowed if no nonzero mass


def test_compute_per_seed_stability_uses_only_persisted_m20_data():
    """Reuses M20's own already-computed per-seed results -- no world is
    acquired or rebuilt for this diagnostic."""
    m20_per_seed = load_m20_per_seed_results()
    result = compute_per_seed_stability(m20_per_seed)
    assert len(result["per_seed"]) == 20
    assert "importance_vs_kendall_delta" in result["correlations"]
    for row in result["per_seed"]:
        expected_delta = (
            next(r for r in m20_per_seed if r["world_seed"] == row["world_seed"])["ablation_capacity"]["mean_kendall_tau"]
            - next(r for r in m20_per_seed if r["world_seed"] == row["world_seed"])["ablation_base"]["mean_kendall_tau"]
        )
        assert row["kendall_delta"] == pytest.approx(expected_delta)


# ---------------------------------------------------------------------------
# E. Node-depth computation -- pure graph logic, no LightGBM fit needed
# ---------------------------------------------------------------------------

def test_node_depths_on_a_small_synthetic_tree():
    # root -> {A, B}; A -> {A1, A2}
    trees_df = pd.DataFrame({
        "node_index": ["root", "A", "B", "A1", "A2"],
        "parent_index": [np.nan, "root", "root", "A", "A"],
    })
    depths = _node_depths(trees_df)
    assert depths["root"] == 0
    assert depths["A"] == 1
    assert depths["B"] == 1
    assert depths["A1"] == 2
    assert depths["A2"] == 2


# ---------------------------------------------------------------------------
# F. Report persistence
# ---------------------------------------------------------------------------

def test_write_m21_report_persists_json(tmp_path):
    report = {"seeds": [301, 302], "note": "smoke"}
    path = write_m21_report(report, run_root=str(tmp_path / "m21out"))
    assert path.exists()
    import json
    with path.open() as f:
        loaded = json.load(f)
    assert loaded["seeds"] == [301, 302]
