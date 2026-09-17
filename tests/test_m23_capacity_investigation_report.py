"""
Tests for experiments/m23_capacity_investigation_report.py -- the M23
synthesis milestone. M23 only loads and re-aggregates already-persisted
M17-M22 report.json artifacts; it never rebuilds a world or refits a model,
so these tests run entirely against those persisted JSON files and are
fast and deterministic by construction (no `acquire_world`, no LightGBM,
no real taxonomy/zones fixtures).

Focused on: discoverability of expected milestone reports, the M19-bug /
M20-corrected distinction, numerical fidelity against the source reports,
canonical seed ranges, non-mutation of source artifacts, and determinism
of the assembled synthesis.
"""

import ast
import hashlib
import inspect
import json
from pathlib import Path

import pytest

import experiments.m23_capacity_investigation_report as m23
from experiments.m23_capacity_investigation_report import (
    CANONICAL_SEEDS,
    M17_RUN_ROOT,
    M18_RECON_SEEDS,
    M18_RUN_ROOT,
    M19_RUN_ROOT,
    M20_RUN_ROOT,
    M21_RUN_ROOT,
    M22_RUN_ROOT,
    build_chronology,
    build_synthesis,
    compute_split_behavior_summary,
    load_all_reports,
    load_report,
    render_markdown_summary,
    validate_m19_bug_and_m20_fix,
    validate_seed_ranges,
    validate_world_id_and_regime_consistency,
    write_synthesis_report,
)

SOURCE_ROOTS = {
    "M17": M17_RUN_ROOT, "M19": M19_RUN_ROOT, "M20": M20_RUN_ROOT,
    "M21": M21_RUN_ROOT, "M22": M22_RUN_ROOT,
}


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# A. Discoverability of expected milestone reports
# ---------------------------------------------------------------------------

def test_all_required_milestone_reports_are_discoverable():
    for name, root in SOURCE_ROOTS.items():
        report = load_report(root)
        assert report is not None, f"{name} report.json not found under {root} -- required for M23 synthesis"


def test_m18_missing_artifact_is_handled_gracefully_not_as_an_error():
    """M18's report.json is not present in this working tree (gitignored,
    never regenerated per the no-new-pressure-sweep constraint). Loading it
    must return None, never raise, and the synthesis must still succeed."""
    report = load_report(M18_RUN_ROOT)
    assert report is None or isinstance(report, dict)
    reports = load_all_reports()
    synthesis = build_synthesis(reports)
    assert synthesis is not None


def test_load_all_reports_keys():
    reports = load_all_reports()
    assert set(reports.keys()) == {"M17", "M18", "M19", "M20", "M21", "M22"}


# ---------------------------------------------------------------------------
# B. M19 explicitly marked bug-affected; M20 explicitly marked corrected
# ---------------------------------------------------------------------------

def test_m19_chronology_entry_flags_the_bug():
    reports = load_all_reports()
    rows = {row["milestone"]: row for row in build_chronology(reports)}
    m19_row = rows["M19"]
    assert m19_row["status"] == "BUG-AFFECTED -- superseded by M20; not used for any ranking/estimator conclusion."
    assert "BUG" in m19_row["key_finding"]
    assert "duration" in m19_row["key_finding"].lower()


def test_m20_chronology_entry_flags_corrected():
    reports = load_all_reports()
    rows = {row["milestone"]: row for row in build_chronology(reports)}
    assert rows["M20"]["status"].startswith("CORRECTED")


def test_validate_m19_bug_and_m20_fix_confirms_both():
    reports = load_all_reports()
    result = validate_m19_bug_and_m20_fix(reports)
    assert result["status"] == "ok"
    assert result["bug_confirmed_m19_actual_far_below_corrected"] is True
    assert result["fix_confirmed_m20_actual_matches_m19_corrected"] is True
    assert result["m19_actual_buggy_prevalence"] < 0.05
    assert result["m19_corrected_diagnostic_prevalence"] > 0.10
    assert result["m20_actual_corrected_prevalence"] > 0.10


# ---------------------------------------------------------------------------
# C. Key numerical values match persisted source reports exactly
# ---------------------------------------------------------------------------

def test_ranking_outcomes_match_m20_report_verbatim():
    with open(Path(M20_RUN_ROOT) / "report.json") as f:
        m20_raw = json.load(f)
    reports = load_all_reports()
    synthesis = build_synthesis(reports)
    outcomes = synthesis["6_ranking_outcomes"]
    for metric in ("mean_kendall_tau", "mean_ndcg_at_5", "mean_regret", "top1_agreement_rate"):
        raw = m20_raw["feature_ablation_deltas"][metric]
        got = outcomes[metric]
        assert got["mean"] == pytest.approx(raw["mean"])
        assert got["ci95_low"] == pytest.approx(raw["ci95_low"])
        assert got["ci95_high"] == pytest.approx(raw["ci95_high"])
        assert got["n_wins_positive"] == raw["n_positive"]
        assert got["n_losses_negative"] == raw["n_negative"]
        assert got["n_ties_zero"] == raw["n_zero"]


def test_kendall_tau_ci_reported_as_crossing_zero():
    reports = load_all_reports()
    synthesis = build_synthesis(reports)
    kendall = synthesis["6_ranking_outcomes"]["mean_kendall_tau"]
    assert kendall["mean"] < 0
    assert kendall["ci95_low"] < 0.0 < kendall["ci95_high"]
    assert kendall["ci_includes_zero"] is True
    assert kendall["n_wins_positive"] == 7
    assert kendall["n_losses_negative"] == 10
    assert kendall["n_ties_zero"] == 3


def test_model_use_evidence_matches_m20_and_m21():
    with open(Path(M20_RUN_ROOT) / "report.json") as f:
        m20_raw = json.load(f)
    reports = load_all_reports()
    synthesis = build_synthesis(reports)
    evidence = synthesis["5_model_use_evidence"]
    assert evidence["n_models_that_split_on_commitment_count"] == m20_raw["feature_importance"]["n_models_that_split_on_commitment_count"] == 17
    assert evidence["n_models_fit"] == 20
    assert evidence["mean_importance_by_feature_worker_active_commitment_count"] == pytest.approx(
        m20_raw["feature_importance"]["mean_importance_by_feature"]["worker_active_commitment_count"]
    )
    assert evidence["mean_importance_by_feature_worker_active_commitment_count"] == pytest.approx(0.0166326779495237)


def test_split_behavior_summary_reproduces_97_percent_threshold_zero():
    with open(Path(M21_RUN_ROOT) / "report.json") as f:
        m21_raw = json.load(f)
    summary = compute_split_behavior_summary(m21_raw)
    assert summary["n_seeds_with_at_least_one_split_on_commitment_count"] == 17
    assert summary["fraction_zero_threshold"] == pytest.approx(0.9772727272727273)
    assert summary["zero_threshold_splits"] == 344
    assert summary["total_splits_on_commitment_count"] == 352


def test_estimator_outcomes_flag_only_the_small_diagnostics_as_nonzero():
    reports = load_all_reports()
    synthesis = build_synthesis(reports)
    outcomes = synthesis["7_estimator_outcomes"]
    for policy in ("b0", "b1", "naive_booking"):
        for metric in ("dr_mae", "ips_mae", "snips_mae"):
            assert outcomes["mae_metrics"][policy][metric]["ci_includes_zero"] is True
    assert outcomes["small_diagnostics"]["b0_maximum_weight"]["ci_includes_zero"] is False
    assert outcomes["small_diagnostics"]["b1_support_rate"]["ci_includes_zero"] is False


def test_m22_temporal_shift_numbers_match_report():
    with open(Path(M22_RUN_ROOT) / "report.json") as f:
        m22_raw = json.load(f)
    reports = load_all_reports()
    synthesis = build_synthesis(reports)
    shift = synthesis["9_m22_diagnostics"]["temporal_distribution_shift"]
    capacity = m22_raw["temporal_distribution_summary"]["pooled"]["worker_active_commitment_count"]
    assert shift["train_nonzero_prevalence"] == pytest.approx(capacity["train"]["fraction_nonzero"])
    assert shift["test_nonzero_prevalence"] == pytest.approx(capacity["test"]["fraction_nonzero"])
    assert shift["relative_mean_shift"] == pytest.approx(0.54, abs=0.02)
    assert synthesis["9_m22_diagnostics"]["outlier_seeds"] == [310, 311, 312, 314]


# ---------------------------------------------------------------------------
# D. Seed range is 301-320 where applicable
# ---------------------------------------------------------------------------

def test_canonical_seeds_are_301_to_320():
    assert CANONICAL_SEEDS == tuple(range(301, 321))
    assert len(CANONICAL_SEEDS) == 20


def test_m18_recon_seeds_are_the_smaller_301_303_sample():
    assert M18_RECON_SEEDS == (301, 302, 303)


def test_validate_seed_ranges_confirms_all_full_sweep_milestones():
    reports = load_all_reports()
    result = validate_seed_ranges(reports)
    for name in ("M17", "M19", "M20", "M21", "M22"):
        assert result[name]["status"] == "ok", f"{name}: {result[name]}"
        assert result[name]["seeds_match_canonical_301_320"] is True
        assert result[name]["n_seeds"] == 20


def test_validate_world_id_and_regime_consistency_across_m20_m21_m22():
    reports = load_all_reports()
    result = validate_world_id_and_regime_consistency(reports)
    assert result["status"] == "ok"
    assert result["m20_n_worlds"] == 20
    assert result["m20_treatment_worker_capacity"]["commitment_duration_days"] == 14
    assert result["m21_seeds_match_m20"] is True
    assert result["m22_seeds_match_m20"] is True
    assert result["m22_refit_verification_all_seeds_match_m20"] is True


# ---------------------------------------------------------------------------
# E. No accidental modification/recomputation of source artifacts
# ---------------------------------------------------------------------------

def test_running_synthesis_does_not_modify_any_source_report(tmp_path):
    before = {name: _hash_file(Path(root) / "report.json") for name, root in SOURCE_ROOTS.items()}

    reports = load_all_reports()
    synthesis = build_synthesis(reports)
    write_synthesis_report(synthesis, run_root=str(tmp_path / "m23out"))

    after = {name: _hash_file(Path(root) / "report.json") for name, root in SOURCE_ROOTS.items()}
    assert before == after, "M23 must never mutate a source milestone's persisted report.json"


def test_module_never_rebuilds_a_world_or_fits_a_model():
    """Guards against M23 quietly growing a real recomputation path. Checked
    against actual call/import syntax (not prose) so that discussing, e.g.,
    `build_task_feature_frame` by name inside a docstring explaining the M19
    bug does not trip this guard."""
    source = inspect.getsource(m23)
    forbidden_calls = ("acquire_world(", "LGBMRanker(", "generate_worker_capacity(", ".fit(")
    for term in forbidden_calls:
        assert term not in source, f"m23_capacity_investigation_report.py must not call {term!r}"

    tree = ast.parse(source)
    imported_modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
    forbidden_modules = {
        "simulator", "models.m10_history_lgbm_ranker",
        "experiments.reward_training_data", "experiments.run_single",
    }
    hit = {m for m in imported_modules if m in forbidden_modules or m.startswith("simulator.")}
    assert not hit, f"m23_capacity_investigation_report.py must not import: {hit}"


# ---------------------------------------------------------------------------
# F. Determinism
# ---------------------------------------------------------------------------

def test_synthesis_output_is_deterministic_across_repeated_builds():
    reports = load_all_reports()
    first = json.dumps(build_synthesis(reports), sort_keys=True)
    second = json.dumps(build_synthesis(reports), sort_keys=True)
    assert first == second


def test_write_synthesis_report_bytes_are_identical_across_writes(tmp_path):
    reports = load_all_reports()
    synthesis = build_synthesis(reports)
    path_a = write_synthesis_report(synthesis, run_root=str(tmp_path / "run_a"))
    path_b = write_synthesis_report(synthesis, run_root=str(tmp_path / "run_b"))
    assert path_a.read_bytes() == path_b.read_bytes()


def test_markdown_summary_is_deterministic_and_contains_closure_statement():
    reports = load_all_reports()
    synthesis = build_synthesis(reports)
    md_a = render_markdown_summary(synthesis)
    md_b = render_markdown_summary(synthesis)
    assert md_a == md_b
    assert synthesis["14_closure_criteria"]["statement"] in md_a


# ---------------------------------------------------------------------------
# G. Report persistence sanity
# ---------------------------------------------------------------------------

def test_write_synthesis_report_persists_valid_json(tmp_path):
    reports = load_all_reports()
    synthesis = build_synthesis(reports)
    path = write_synthesis_report(synthesis, run_root=str(tmp_path / "m23out"))
    assert path.exists()
    with path.open() as f:
        loaded = json.load(f)
    assert loaded["14_closure_criteria"]["statement"] == synthesis["14_closure_criteria"]["statement"]


def test_synthesis_contains_all_fourteen_sections_plus_validation_and_reproducibility():
    reports = load_all_reports()
    synthesis = build_synthesis(reports)
    expected_prefixes = [f"{i}_" for i in range(1, 15)]
    for prefix in expected_prefixes:
        assert any(key.startswith(prefix) for key in synthesis), f"missing section starting with {prefix!r}"
    assert "validation" in synthesis
    assert "reproducibility" in synthesis
    assert synthesis["reproducibility"]["repository_head"]
    assert len(synthesis["reproducibility"]["repository_head"]) == 40
