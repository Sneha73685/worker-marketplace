"""
Tests for experiments/m18_capacity_pressure_recon.py -- capacity-pressure
reconnaissance ONLY (no recommender evaluation happens in this milestone).
Config generation, pressure-metric calculation, determinism, control/
treatment setup, and the "no recommender evaluation" / "no frozen-component
modification" guardrails.
"""

import inspect
from pathlib import Path

import pandas as pd
import pytest

from experiments.m18_capacity_pressure_recon import (
    RECON_SEEDS,
    pressure_treatment_world_config,
    run_crn_sanity_check,
    run_pressure_recon,
)
from experiments.m15_capacity_evaluation import CANONICAL_BASE_WORLD_CONFIG, control_world_config
from experiments.run_single import acquire_world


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


def _small_base(**overrides) -> dict:
    cfg = {
        "n_workers": 12, "n_customers": 8, "n_tasks": 50, "window_days": 90,
        "detour_factor": 1.3, "exposure_top_n": 4, "baseline_policy_epsilon": 0.15,
    }
    cfg.update(overrides)
    return cfg


def _roots(base: Path) -> dict:
    return dict(ground_truth_root=str(base / "gt"), observable_root=str(base / "obs"), cache_root=str(base / "cache"))


# ---------------------------------------------------------------------------
# A. Config generation
# ---------------------------------------------------------------------------

def test_pressure_treatment_config_varies_capacity_and_duration():
    cfg = pressure_treatment_world_config(301, capacity_min=1, capacity_max=1, commitment_duration_days=14)
    assert cfg["worker_capacity"] == {"enabled": True, "min": 1, "max": 1, "commitment_duration_days": 14}
    assert cfg["world_seed"] == 301
    for key in ("n_workers", "n_customers", "n_tasks", "window_days", "detour_factor", "exposure_top_n", "baseline_policy_epsilon"):
        assert cfg[key] == CANONICAL_BASE_WORLD_CONFIG[key]


def test_pressure_treatment_config_accepts_a_small_base_override():
    base = _small_base()
    cfg = pressure_treatment_world_config(1, capacity_min=2, capacity_max=4, commitment_duration_days=7, base=base)
    assert cfg["n_workers"] == 12
    assert cfg["worker_capacity"]["commitment_duration_days"] == 7


def test_control_config_has_no_worker_capacity_key_for_pressure_recon():
    cfg = control_world_config(301)
    assert "worker_capacity" not in cfg


# ---------------------------------------------------------------------------
# B. Pressure-metric calculation on a real (small) world -- shape/sanity
# ---------------------------------------------------------------------------

def test_run_pressure_recon_returns_consistent_counts(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    result = run_pressure_recon(
        "test_config", 11,
        capacity_min=1, capacity_max=1, commitment_duration_days=30,
        taxonomy=taxonomy, zones=zones, base=_small_base(), **_roots(tmp_path),
    )
    assert result.n_workers == 12
    assert result.n_tasks == 50
    assert 0 <= result.n_tasks_affected <= result.n_tasks
    assert 0 <= result.n_workers_affected <= result.n_workers
    assert result.n_constrained_opportunities >= result.n_tasks_affected  # each affected task has >=1 opportunity
    assert result.fraction_tasks_affected == pytest.approx(result.n_tasks_affected / result.n_tasks)
    assert 0.0 <= result.fraction_opportunities_blocked <= 1.0 or result.fraction_opportunities_blocked != result.fraction_opportunities_blocked
    assert result.commitment_feature_fraction_zero + result.commitment_feature_fraction_nonzero == pytest.approx(1.0)
    assert result.peak_active_commitments_max >= result.peak_active_commitments_mean >= 0.0
    assert 0.0 <= result.utilization_mean <= 1.0


def test_low_pressure_config_produces_less_or_equal_pressure_than_high_pressure_config(tmp_path):
    """Sanity check on the metric's own DIRECTION: a much longer commitment
    duration at a tighter capacity ceiling must not produce LESS pressure
    than the near-baseline configuration, on the same seed/world size."""
    taxonomy, zones = _small_taxonomy(), _small_zones()
    low = run_pressure_recon(
        "near_baseline", 11, capacity_min=2, capacity_max=4, commitment_duration_days=2,
        taxonomy=taxonomy, zones=zones, base=_small_base(), **_roots(tmp_path),
    )
    high = run_pressure_recon(
        "high_pressure", 11, capacity_min=1, capacity_max=1, commitment_duration_days=30,
        taxonomy=taxonomy, zones=zones, base=_small_base(), **_roots(tmp_path),
    )
    assert high.n_constrained_opportunities >= low.n_constrained_opportunities
    assert high.n_tasks_affected >= low.n_tasks_affected


# ---------------------------------------------------------------------------
# C. Determinism
# ---------------------------------------------------------------------------

def test_run_pressure_recon_is_deterministic_across_independent_calls(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    r1 = run_pressure_recon(
        "det", 22, capacity_min=1, capacity_max=2, commitment_duration_days=14,
        taxonomy=taxonomy, zones=zones, base=_small_base(), **_roots(tmp_path / "a"),
    )
    r2 = run_pressure_recon(
        "det", 22, capacity_min=1, capacity_max=2, commitment_duration_days=14,
        taxonomy=taxonomy, zones=zones, base=_small_base(), **_roots(tmp_path / "b"),
    )
    assert r1.n_constrained_opportunities == r2.n_constrained_opportunities
    assert r1.n_tasks_affected == r2.n_tasks_affected
    assert r1.commitment_feature_mean == r2.commitment_feature_mean
    assert r1.treatment_world_id == r2.treatment_world_id


# ---------------------------------------------------------------------------
# D. CRN sanity check -- control/treatment upstream equivalence, generalized
# over an arbitrary (non-M15/M17-fixed) capacity config
# ---------------------------------------------------------------------------

def test_crn_sanity_check_passes_for_an_arbitrary_pressure_config(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    treatment_cfg = pressure_treatment_world_config(
        33, capacity_min=1, capacity_max=1, commitment_duration_days=20, base=_small_base(),
    )
    result = run_crn_sanity_check(33, treatment_cfg, taxonomy, zones, **_roots(tmp_path))
    assert result.upstream_identical is True
    assert result.n_never_constrained_exposure_mismatches == 0
    assert result.n_never_constrained_interaction_mismatches == 0
    assert result.n_never_constrained_tasks + result.n_ever_constrained_tasks == result.n_tasks


def test_crn_sanity_check_control_and_treatment_are_distinct_worlds(tmp_path):
    taxonomy, zones = _small_taxonomy(), _small_zones()
    treatment_cfg = pressure_treatment_world_config(
        33, capacity_min=2, capacity_max=4, commitment_duration_days=7, base=_small_base(),
    )
    result = run_crn_sanity_check(33, treatment_cfg, taxonomy, zones, **_roots(tmp_path))
    assert result.control_world_id != result.treatment_world_id


# ---------------------------------------------------------------------------
# E. Guardrails: no accidental recommender evaluation, no frozen-file edits
# ---------------------------------------------------------------------------

FORBIDDEN_MODULE_SUBSTRINGS = (
    "models.", "evaluation.oracle_metrics", "evaluation.ips", "evaluation.dr",
    "evaluation.policy_evaluation", "evaluation.significance", "lightgbm",
)


def test_module_imports_no_recommender_evaluation_code():
    import experiments.m18_capacity_pressure_recon as m18
    source = inspect.getsource(m18)
    for forbidden in FORBIDDEN_MODULE_SUBSTRINGS:
        assert forbidden not in source, f"m18_capacity_pressure_recon.py must not reference {forbidden!r}"


def test_module_does_not_import_ranker_or_reward_model_classes():
    import experiments.m18_capacity_pressure_recon as m18
    module_globals = vars(m18)
    forbidden_names = ("M10HistoryLGBMRanker", "BookingRewardModel", "evaluate_oracle_ranking", "evaluate_policy")
    for name in forbidden_names:
        assert name not in module_globals


FROZEN_FILES = (
    "simulator/worker_capacity.py",
    "simulator/behavior_model.py",
    "simulator/exposure_policy.py",
    "simulator/suitability.py",
    "simulator/replay.py",
    "simulator/worker_gen.py",
    "simulator/customer_gen.py",
    "simulator/task_gen.py",
    "canonical-architecture.md",
)


def test_frozen_files_are_not_modified_in_the_working_tree():
    """M18's own hard constraint: this reconnaissance must not touch any of
    the listed frozen simulator/architecture files. Checked via `git diff`
    against HEAD -- passes trivially (no output) when nothing is staged or
    modified there."""
    import subprocess
    repo_root = Path(__file__).resolve().parent.parent
    result = subprocess.run(
        ["git", "diff", "--name-only", "HEAD", "--"] + list(FROZEN_FILES),
        cwd=repo_root, capture_output=True, text=True, check=True,
    )
    changed = [line for line in result.stdout.splitlines() if line.strip()]
    assert changed == [], f"frozen files must not be modified, but git diff shows: {changed}"
