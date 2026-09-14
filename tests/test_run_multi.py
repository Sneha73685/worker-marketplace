"""
Tests for experiments/run_multi.py: the M8 multi-run reproducible
experiment harness on top of experiments/run_single.py.

Two tiers, matching tests/test_run_single.py's own established style:

  A. A small REAL generated world (via experiments.run_single.acquire_world,
     written under tmp_path -- never data/) exercising run_multi end to end
     across multiple world seeds and both real model types (B0, B1).

  B. Fast, hand-built EvaluationInput/IPSEstimate fixtures (mirroring
     tests/test_policy_evaluation.py's own local-fixture convention)
     exercising build_seed_level_table/compare_across_seeds precisely,
     without needing a real generated world for every case.

No world data is committed anywhere by these tests; everything lives under
pytest's tmp_path and is discarded after the test session.
"""

import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.harness import (
    ActualExposure,
    CandidateEvaluationRow,
    EvaluationInput,
    TaskEvaluationRecord,
    rank_candidates,
)
from evaluation.ips import RewardKind, compute_ips, compute_snips, model_top1_at_rank1
from evaluation.significance import compare_ips
from experiments.run_multi import (
    MultiRunResult,
    RunKey,
    SeedAggregateComparison,
    build_seed_level_table,
    compare_across_seeds,
    compute_world_actual_exposure,
    run_multi,
    write_run_result,
    write_seed_level_table,
)
from models.b0_nearest import B0Nearest
from models.b1_weighted import B1Weighted
from simulator import persistence

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_MULTI_SOURCE = REPO_ROOT / "experiments" / "run_multi.py"

VALID_B1_WEIGHTS = {
    "distance_ratio": 1.0, "category_match": 2.0, "lexical_overlap": 1.0,
    "years_experience": 0.25, "price_fit": 1.0, "verification_flag": 0.25,
    "smoothed_reputation": 0.5,
}


# ===========================================================================
# Small real-world fixtures (duplicated from tests/test_run_single.py's own
# convention: small, local, self-contained rather than imported)
# ===========================================================================

def make_small_taxonomy() -> dict:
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


def make_small_zones() -> dict:
    return {"zones": [
        {"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"},
        {"zone_id": "z2", "name": "Z2", "lat": 13.0, "long": 77.5, "density_tier": "medium"},
    ]}


def make_world_config(**overrides) -> dict:
    cfg = {
        "world_seed": 800, "n_workers": 15, "n_customers": 10, "n_tasks": 30,
        "window_days": 60, "detour_factor": 1.3,
        "exposure_top_n": 5, "baseline_policy_epsilon": 0.15,
    }
    cfg.update(overrides)
    return cfg


def _roots(tmp_path):
    return dict(
        ground_truth_root=tmp_path / "ground_truth",
        observable_root=tmp_path / "observable",
        cache_root=tmp_path / "cache" / "worlds",
    )


def _model_configs():
    return {
        "b0": {"model_type": "b0", "model_seed": 0},
        "b1": {"model_type": "b1", "model_seed": 0, "weights": VALID_B1_WEIGHTS},
    }


def _run_multi(tmp_path, world_seeds, model_configs=None, **overrides):
    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    world_config.update(overrides)
    return run_multi(
        world_seeds=world_seeds, world_config=world_config, taxonomy=taxonomy, zones=zones,
        model_configs=model_configs if model_configs is not None else _model_configs(),
        top_n=world_config["exposure_top_n"], **_roots(tmp_path),
    )


# ===========================================================================
# RunKey identity
# ===========================================================================

def test_run_key_rejects_empty_model_config_ref():
    with pytest.raises(ValueError):
        RunKey(world_seed=1, model_config_ref="", model_type="b0")


def test_run_key_rejects_non_integer_world_seed():
    with pytest.raises(ValueError):
        RunKey(world_seed="1", model_config_ref="b0", model_type="b0")


def test_run_key_rejects_path_traversal_in_ref():
    with pytest.raises(ValueError):
        RunKey(world_seed=1, model_config_ref="../escape", model_type="b0")


def test_run_multi_rejects_run_key_model_type_mismatch(tmp_path):
    """A model_configs entry whose model_type does not match the key it
    would be given is a caller-error the RunKey/model_config consistency
    check catches -- exercised directly via _validate_run_key_matches_model_config
    through a deliberately malformed model_configs entry."""
    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    from experiments.run_multi import RunKey, _validate_run_key_matches_model_config

    key = RunKey(world_seed=1, model_config_ref="b0", model_type="b1")
    with pytest.raises(ValueError):
        _validate_run_key_matches_model_config(key, {"model_type": "b0", "model_seed": 0})


# ===========================================================================
# Input validation
# ===========================================================================

def test_run_multi_rejects_empty_world_seeds(tmp_path):
    with pytest.raises(ValueError):
        _run_multi(tmp_path, world_seeds=[])


def test_run_multi_rejects_empty_model_configs(tmp_path):
    with pytest.raises(ValueError):
        _run_multi(tmp_path, world_seeds=[800], model_configs={})


def test_run_multi_rejects_duplicate_world_seeds(tmp_path):
    with pytest.raises(ValueError):
        _run_multi(tmp_path, world_seeds=[800, 800, 801])


# ===========================================================================
# TEST 1 -- Cartesian cardinality
# ===========================================================================

def test_run_multi_produces_exactly_n_times_m_results_no_duplicates(tmp_path):
    results = _run_multi(tmp_path, world_seeds=[800, 801, 802])
    assert len(results) == 6

    keys = [(r.key.world_seed, r.key.model_config_ref) for r in results]
    assert len(keys) == len(set(keys))
    assert set(keys) == {
        (seed, ref) for seed in (800, 801, 802) for ref in ("b0", "b1")
    }


# ===========================================================================
# TEST 2 -- Deterministic ordering
# ===========================================================================

def test_run_multi_orders_results_by_caller_seed_order_then_model_config_ref_order(tmp_path):
    model_configs = {"b1": _model_configs()["b1"], "b0": _model_configs()["b0"]}
    results = _run_multi(tmp_path, world_seeds=[802, 800, 801], model_configs=model_configs)
    observed = [(r.key.world_seed, r.key.model_config_ref) for r in results]
    assert observed == [
        (802, "b1"), (802, "b0"),
        (800, "b1"), (800, "b0"),
        (801, "b1"), (801, "b0"),
    ]


# ===========================================================================
# TEST 3 -- Reproducible world identity
# ===========================================================================

def test_run_multi_is_reproducible_across_independent_invocations(tmp_path):
    results_a = _run_multi(tmp_path / "a", world_seeds=[800, 801])
    results_b = _run_multi(tmp_path / "b", world_seeds=[800, 801])

    keys_a = {(r.key.world_seed, r.key.model_config_ref): r.world_id for r in results_a}
    keys_b = {(r.key.world_seed, r.key.model_config_ref): r.world_id for r in results_b}
    assert keys_a == keys_b

    ips_a = {(r.key.world_seed, r.key.model_config_ref): r.evaluation.ips.estimate for r in results_a}
    ips_b = {(r.key.world_seed, r.key.model_config_ref): r.evaluation.ips.estimate for r in results_b}
    for key in ips_a:
        assert ips_a[key] == ips_b[key] or (math.isnan(ips_a[key]) and math.isnan(ips_b[key]))


# ===========================================================================
# MultiRunResult config isolation (M8 code review, Audit 6/§7): a frozen
# dataclass only blocks reassigning result.world_config/.model_config --
# it does not stop a caller from mutating the dict's own contents in
# place. If run_multi stored the caller's own dict reference, later
# mutating that same dict object would silently change what an
# ALREADY-RETURNED MultiRunResult appears to have been run with.
# ===========================================================================

def test_multi_run_result_config_is_isolated_from_later_caller_mutation(tmp_path):
    """Guards the shallow-copy fix specifically: reassigning a TOP-LEVEL
    key on the caller's own config dict, after run_multi has already
    returned, must not retroactively change an already-returned
    MultiRunResult. (A shallow copy does not protect a NESTED structure
    like model_config["weights"] from in-place mutation -- that is
    explicitly out of scope for this fix, per the review, so this test
    only exercises what a shallow copy actually guarantees.)"""
    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    model_configs = _model_configs()
    original_world_config = dict(world_config)
    original_b1_config = dict(model_configs["b1"])

    results = run_multi(
        world_seeds=[800], world_config=world_config, taxonomy=taxonomy, zones=zones,
        model_configs=model_configs, top_n=world_config["exposure_top_n"], **_roots(tmp_path),
    )
    by_ref = {r.key.model_config_ref: r for r in results}

    # Mutate the CALLER's own top-level dict objects after run_multi has
    # already returned -- must not retroactively change any already-
    # returned result.
    world_config["detour_factor"] = 999.0
    model_configs["b1"]["model_seed"] = 999999

    assert by_ref["b1"].world_config == original_world_config
    assert by_ref["b1"].model_config == original_b1_config
    assert by_ref["b1"].world_config is not world_config
    assert by_ref["b1"].model_config is not model_configs["b1"]


# ===========================================================================
# TEST 4 -- Exposure model independence
# ===========================================================================

def test_exposure_is_identical_across_model_configs_at_the_same_world_seed(tmp_path):
    results = _run_multi(tmp_path, world_seeds=[800])
    by_ref = {r.key.model_config_ref: r for r in results}
    b0_exposure, b1_exposure = by_ref["b0"].exposure, by_ref["b1"].exposure

    assert set(b0_exposure) == set(b1_exposure)
    for task_id in b0_exposure:
        exp_a, exp_b = b0_exposure[task_id], b1_exposure[task_id]
        assert exp_a.exposed_ranking == exp_b.exposed_ranking
        assert exp_a.policy_id == exp_b.policy_id
        pd.testing.assert_frame_equal(
            exp_a.exposure_records.reset_index(drop=True),
            exp_b.exposure_records.reset_index(drop=True),
        )


# ===========================================================================
# TEST 5 -- Exposure reuse (computed once per world_seed, not per model)
# ===========================================================================

def test_actual_exposure_is_computed_once_per_world_seed_not_per_model(tmp_path, monkeypatch):
    import experiments.run_multi as run_multi_module

    calls = []
    original = run_multi_module.compute_actual_exposure

    def _spy(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(run_multi_module, "compute_actual_exposure", _spy)

    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    results = run_multi(
        world_seeds=[800, 801], world_config=world_config, taxonomy=taxonomy, zones=zones,
        model_configs=_model_configs(), top_n=world_config["exposure_top_n"], **_roots(tmp_path),
    )
    assert len(results) == 4  # 2 seeds x 2 models

    # compute_actual_exposure is called once per TASK per WORLD SEED --
    # never multiplied by the number of model_configs compared at that seed.
    n_tasks = world_config["n_tasks"]
    assert len(calls) == 2 * n_tasks


# ===========================================================================
# TEST 6 -- model_seed current semantics (B0/B1 no-op), at the run_multi level
# ===========================================================================

def test_different_model_seeds_produce_identical_scores_through_run_multi(tmp_path):
    model_configs = {
        "b1_seed_1": {"model_type": "b1", "model_seed": 1, "weights": VALID_B1_WEIGHTS},
        "b1_seed_2": {"model_type": "b1", "model_seed": 999999, "weights": VALID_B1_WEIGHTS},
    }
    results = _run_multi(tmp_path, world_seeds=[800], model_configs=model_configs)
    by_ref = {r.key.model_config_ref: r for r in results}
    for split_name in ("train", "val", "test"):
        np.testing.assert_array_equal(
            by_ref["b1_seed_1"].run.scores[split_name]["score"].to_numpy(),
            by_ref["b1_seed_2"].run.scores[split_name]["score"].to_numpy(),
        )
    # This documents CURRENT B0/B1 semantics only (models/base.py, README
    # "Reproducibility") -- not a claim that model_seed is permanently inert.


# ===========================================================================
# TEST 9 -- Seed-level table
# ===========================================================================

def test_build_seed_level_table_has_exactly_one_row_per_run_key(tmp_path):
    results = _run_multi(tmp_path, world_seeds=[800, 801])
    table = build_seed_level_table(results)

    assert len(table) == len(results)
    observed = set(zip(table["world_seed"], table["model_config_ref"]))
    expected = {(r.key.world_seed, r.key.model_config_ref) for r in results}
    assert observed == expected

    for _, row in table.iterrows():
        matching = [r for r in results if r.key.world_seed == row["world_seed"] and r.key.model_config_ref == row["model_config_ref"]]
        assert len(matching) == 1
        result = matching[0]
        assert row["world_id"] == result.world_id
        assert row["model_type"] == result.key.model_type
        assert row["task_count"] == result.evaluation.task_count
        assert row["ips_estimate"] == result.evaluation.ips.estimate or (
            math.isnan(row["ips_estimate"]) and math.isnan(result.evaluation.ips.estimate)
        )


def test_build_seed_level_table_raises_on_duplicate_keys(tmp_path):
    results = _run_multi(tmp_path, world_seeds=[800])
    with pytest.raises(ValueError):
        build_seed_level_table(list(results) + [results[0]])


def test_build_seed_level_table_never_forces_undefined_dr_to_zero(tmp_path):
    """dr_estimate must be NaN (never 0.0/None) when DR was not computed
    for a cell -- exercised by hand-building a MultiRunResult stand-in
    whose evaluation.dr is None."""
    results = _run_multi(tmp_path, world_seeds=[800])
    result = results[0]
    stripped = result.__class__(
        key=result.key, world_id=result.world_id, run=result.run, ranking=result.ranking,
        exposure=result.exposure, evaluation=result.evaluation.__class__(
            target_policy_name=result.evaluation.target_policy_name,
            reward_kind=result.evaluation.reward_kind,
            logging_policy_ids=result.evaluation.logging_policy_ids,
            task_count=result.evaluation.task_count,
            observed_funnel=result.evaluation.observed_funnel,
            exposure_metrics=result.evaluation.exposure_metrics,
            ips=result.evaluation.ips,
            snips=result.evaluation.snips,
            dr=None,
        ),
        world_config=result.world_config, model_config=result.model_config,
    )
    table = build_seed_level_table([stripped])
    assert math.isnan(table.iloc[0]["dr_estimate"])


# ===========================================================================
# Hand-built fixtures for cross-seed comparison tests (mirrors
# tests/test_policy_evaluation.py's own local-fixture convention)
# ===========================================================================

def _row(worker_id: str, *, model_score=1.0, model_rank=1, model_shown=True,
         exposed=True, exposure_rank=1, propensity=0.5, interaction=None) -> CandidateEvaluationRow:
    return CandidateEvaluationRow(
        worker_id=worker_id, model_score=model_score, model_rank=model_rank,
        model_shown=model_shown, exposed=exposed, exposure_rank=exposure_rank,
        propensity=propensity, interaction=interaction,
    )


def _record(task_id: str, candidates: tuple, *, policy_id="baseline_v1") -> TaskEvaluationRecord:
    return TaskEvaluationRecord(task_id=task_id, policy_id=policy_id, candidates=candidates)


def _interaction(funnel_depth: int) -> dict:
    return dict(
        worker_id="A", rank_position=1, funnel_depth=funnel_depth,
        booking_outcome=("completed" if funnel_depth >= 3 else None), rating=np.nan,
        viewed_at=pd.NaT, contacted_at=pd.NaT, booked_at=pd.NaT, completed_at=pd.NaT,
    )


def _evaluation_input_with_booking(task_id: str, booked: bool, propensity: float) -> EvaluationInput:
    """One task, one candidate ('A'), supported at rank 1 with a known
    propensity and a known booking outcome -- deterministic IPS/SNIPS."""
    row = _row("A", model_rank=1, exposed=True, exposure_rank=1, propensity=propensity,
               interaction=_interaction(funnel_depth=3 if booked else 0))
    return EvaluationInput(task_records=(_record(task_id, (row,)),))


class _FakeResult:
    """Minimal stand-in presenting exactly the attribute shape
    compare_across_seeds/build_seed_level_table read (`.key.world_seed`,
    `.key.model_config_ref`, `.evaluation.ips`/`.snips`/`.dr`) -- not a real
    MultiRunResult, deliberately, so these tests can hand-control per-seed
    IPS/SNIPS values exactly without a real generated world."""

    def __init__(self, world_seed, model_config_ref, ips=None, snips=None, dr=None):
        self.key = RunKey(world_seed=world_seed, model_config_ref=model_config_ref, model_type="fake")
        self.evaluation = type("Evaluation", (), {"ips": ips, "snips": snips, "dr": dr})()


def _ips_for(task_id: str, booked: bool, propensity: float):
    return compute_ips(_evaluation_input_with_booking(task_id, booked, propensity), reward_kind=RewardKind.BOOKING)


def _snips_for(task_id: str, booked: bool, propensity: float):
    return compute_snips(_evaluation_input_with_booking(task_id, booked, propensity), reward_kind=RewardKind.BOOKING)


# ===========================================================================
# TEST 10 -- Per-seed comparison reuses evaluation.significance verbatim
# ===========================================================================

def test_compare_across_seeds_reuses_compare_ips_exactly():
    # Seed 1: model A books (reward 1, propensity 0.5 -> weighted 2.0), model B does not.
    # Seed 2: model A does not book, model B books.
    result_a_seed1 = _FakeResult(1, "A", ips=_ips_for("t1", booked=True, propensity=0.5))
    result_b_seed1 = _FakeResult(1, "B", ips=_ips_for("t1", booked=False, propensity=0.5))
    result_a_seed2 = _FakeResult(2, "A", ips=_ips_for("t2", booked=False, propensity=0.25))
    result_b_seed2 = _FakeResult(2, "B", ips=_ips_for("t2", booked=True, propensity=0.25))

    results = [result_a_seed1, result_b_seed1, result_a_seed2, result_b_seed2]
    comparison = compare_across_seeds(results, "A", "B", metric="ips")

    expected_seed1 = compare_ips(result_a_seed1.evaluation.ips, result_b_seed1.evaluation.ips,
                                  policy_a_name="A", policy_b_name="B")
    expected_seed2 = compare_ips(result_a_seed2.evaluation.ips, result_b_seed2.evaluation.ips,
                                  policy_a_name="A", policy_b_name="B")

    assert comparison.per_seed == ((1, expected_seed1.estimate), (2, expected_seed2.estimate))
    assert comparison.metric == "ips"
    assert comparison.n_seeds == 2


def test_compare_across_seeds_unknown_metric_raises():
    result_a = _FakeResult(1, "A", ips=_ips_for("t1", booked=True, propensity=0.5))
    result_b = _FakeResult(1, "B", ips=_ips_for("t1", booked=False, propensity=0.5))
    with pytest.raises(ValueError):
        compare_across_seeds([result_a, result_b], "A", "B", metric="not_a_real_metric")


# ===========================================================================
# TEST 11 -- Across-seed descriptive summary
# ===========================================================================

def test_compare_across_seeds_descriptive_summary_matches_hand_computation():
    # Three seeds with EXACT, hand-known IPS point differences: 1.0, 0.0, -1.0
    # (constructed via propensity=1.0 so weighted_reward == reward exactly).
    seeds = [
        (1, True, False),   # A books (contribution 1.0), B does not (0.0) -> diff = 1.0
        (2, False, False),  # neither books -> diff = 0.0
        (3, False, True),   # A does not (0.0), B books (1.0) -> diff = -1.0
    ]
    results = []
    for seed, a_booked, b_booked in seeds:
        # Both policies are evaluated over the SAME task (paired comparison,
        # evaluation.significance's own alignment contract) -- only whether
        # each policy's own target action was booked differs.
        results.append(_FakeResult(seed, "A", ips=_ips_for(f"t{seed}", booked=a_booked, propensity=1.0)))
        results.append(_FakeResult(seed, "B", ips=_ips_for(f"t{seed}", booked=b_booked, propensity=1.0)))

    comparison = compare_across_seeds(results, "A", "B", metric="ips")
    differences = [d for _, d in comparison.per_seed]
    assert differences == pytest.approx([1.0, 0.0, -1.0])

    assert comparison.mean_across_seeds == pytest.approx(np.mean(differences))
    assert comparison.std_across_seeds == pytest.approx(np.std(differences, ddof=1))
    assert comparison.min_across_seeds == pytest.approx(-1.0)
    assert comparison.max_across_seeds == pytest.approx(1.0)
    assert comparison.n_seeds == 3


def test_compare_across_seeds_std_is_nan_for_a_single_seed():
    result_a = _FakeResult(1, "A", ips=_ips_for("t1", booked=True, propensity=1.0))
    result_b = _FakeResult(1, "B", ips=_ips_for("t1", booked=False, propensity=1.0))
    comparison = compare_across_seeds([result_a, result_b], "A", "B", metric="ips")
    assert comparison.n_seeds == 1
    assert math.isnan(comparison.std_across_seeds)


# ===========================================================================
# TEST 12 -- Missing pair fails clearly
# ===========================================================================

def test_compare_across_seeds_missing_pair_for_one_model_raises():
    result_a_seed1 = _FakeResult(1, "A", ips=_ips_for("t1", booked=True, propensity=0.5))
    result_b_seed1 = _FakeResult(1, "B", ips=_ips_for("t1", booked=False, propensity=0.5))
    result_a_seed2 = _FakeResult(2, "A", ips=_ips_for("t2", booked=False, propensity=0.5))
    # B has no result at seed 2 -- must raise, never silently drop seed 2.
    with pytest.raises(ValueError):
        compare_across_seeds([result_a_seed1, result_b_seed1, result_a_seed2], "A", "B", metric="ips")


# ===========================================================================
# TEST 13 -- Unknown metric (duplicate of the above, explicit name for the brief's own numbering)
# ===========================================================================

def test_compare_across_seeds_rejects_metric_outside_ips_snips_dr():
    result_a = _FakeResult(1, "A", ips=_ips_for("t1", booked=True, propensity=0.5))
    result_b = _FakeResult(1, "B", ips=_ips_for("t1", booked=False, propensity=0.5))
    for bad_metric in ("IPS", "ips ", "", None, 42):
        with pytest.raises(ValueError):
            compare_across_seeds([result_a, result_b], "A", "B", metric=bad_metric)


# ===========================================================================
# TEST 14 -- Persistence round-trip
# ===========================================================================

def test_write_run_result_config_json_round_trips_exactly(tmp_path):
    results = _run_multi(tmp_path, world_seeds=[800])
    result = results[0]
    roots = _roots(tmp_path)

    cell_dir = write_run_result(result, "exp1", runs_root=tmp_path / "runs", cache_root=roots["cache_root"])

    import json
    with (cell_dir / "config.json").open() as f:
        loaded = json.load(f)
    assert loaded["world_config"] == result.world_config
    assert loaded["model_config"] == result.model_config

    with (cell_dir / "world_ref.json").open() as f:
        world_ref = json.load(f)
    assert world_ref == {"world_id": result.world_id, "world_seed": result.key.world_seed}


def test_write_run_result_provenance_has_no_forbidden_fields(tmp_path):
    results = _run_multi(tmp_path, world_seeds=[800])
    result = results[0]
    roots = _roots(tmp_path)
    cell_dir = write_run_result(result, "exp1", runs_root=tmp_path / "runs", cache_root=roots["cache_root"])

    import json
    with (cell_dir / "provenance.json").open() as f:
        provenance = json.load(f)

    forbidden = {"hostname", "user", "username", "hardware", "duration", "execution_duration", "environment_hash"}
    assert forbidden.isdisjoint(provenance.keys())
    assert provenance["world_seed"] == result.key.world_seed
    assert provenance["model_config_ref"] == result.key.model_config_ref
    assert provenance["model_type"] == result.key.model_type
    assert provenance["world_id"] == result.world_id


def test_write_seed_level_table_round_trips(tmp_path):
    results = _run_multi(tmp_path, world_seeds=[800, 801])
    table = build_seed_level_table(results)
    path = write_seed_level_table(table, "exp1", runs_root=tmp_path / "runs")
    assert path.exists()
    reloaded = pd.read_parquet(path)
    pd.testing.assert_frame_equal(reloaded, table)


def test_write_run_result_does_not_persist_feature_frames_or_scores(tmp_path):
    """Memory/ownership discipline: the persisted artifact tree must not
    contain a dump of the large per-candidate feature/score frames."""
    results = _run_multi(tmp_path, world_seeds=[800])
    result = results[0]
    roots = _roots(tmp_path)
    cell_dir = write_run_result(result, "exp1", runs_root=tmp_path / "runs", cache_root=roots["cache_root"])

    written_files = {p.name for p in cell_dir.rglob("*") if p.is_file()}
    assert written_files == {
        "config.json", "world_ref.json", "provenance.json",
        "funnel.json", "exposure.json", "policy_evaluation.json",
    }
    for path in cell_dir.rglob("*.parquet"):
        pytest.fail(f"unexpected persisted parquet file in a run-result cell: {path}")


# ===========================================================================
# TEST 15 -- No hidden-state leakage (source-level import boundary)
# ===========================================================================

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


def test_run_multi_never_imports_hidden_state_modules_directly():
    imported = _imported_modules(RUN_MULTI_SOURCE)
    forbidden = {
        "simulator.hidden_state", "simulator.suitability", "simulator.behavior_model",
        "simulator.worker_gen", "simulator.customer_gen", "simulator.task_gen",
    }
    hit = imported & forbidden
    assert not hit, f"experiments/run_multi.py imports forbidden hidden-state module(s): {hit}"


def test_feature_frames_used_for_ranking_carry_no_forbidden_fields(tmp_path):
    """The B0/B1 feature frames run_multi's own ranking/reward-model steps
    consume must pass the SAME leakage boundary every other feature frame
    in this codebase already passes."""
    from features.boundary import validate_feature_frame

    results = _run_multi(tmp_path, world_seeds=[800])
    for result in results:
        for split_name in ("train", "val", "test"):
            validate_feature_frame(result.run.feature_frames[split_name])


# ===========================================================================
# TEST 16 -- Reward-model reuse (one fit per world_seed, train-split only)
# ===========================================================================

def test_reward_model_is_fit_once_per_world_seed_not_per_model_config(tmp_path, monkeypatch):
    import experiments.run_multi as run_multi_module

    calls = []
    original = run_multi_module.build_world_reward_model

    def _spy(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(run_multi_module, "build_world_reward_model", _spy)

    _run_multi(tmp_path, world_seeds=[800, 801])
    assert len(calls) == 2  # once per world_seed, regardless of 2 model_configs each


def test_reward_model_training_frame_uses_only_train_split_tasks(tmp_path, monkeypatch):
    import experiments.run_multi as run_multi_module

    captured = []
    original = run_multi_module.build_reward_training_frame

    def _spy(world, taxonomy, zones, detour_factor, fitted_price_state, split_tasks, **kwargs):
        captured.append(split_tasks)
        return original(world, taxonomy, zones, detour_factor, fitted_price_state, split_tasks, **kwargs)

    monkeypatch.setattr(run_multi_module, "build_reward_training_frame", _spy)

    from experiments.run_single import acquire_world, tasks_for_split

    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    _run_multi(tmp_path, world_seeds=[800])

    assert len(captured) == 1
    world = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **_roots(tmp_path))
    train_task_ids = set(tasks_for_split(world, "train")["task_id"])
    val_test_task_ids = set(tasks_for_split(world, "val")["task_id"]) | set(tasks_for_split(world, "test")["task_id"])
    assert set(captured[0]["task_id"]) <= train_task_ids
    assert set(captured[0]["task_id"]).isdisjoint(val_test_task_ids)


# ===========================================================================
# TEST 17 -- Failure transparency
# ===========================================================================

def test_run_multi_raises_on_a_bad_cell_never_returns_partial_results(tmp_path):
    model_configs = {
        "b0": {"model_type": "b0", "model_seed": 0},
        "unsupported": {"model_type": "m3", "model_seed": 0, "lightgbm_params": {}},
    }
    with pytest.raises(ValueError):
        _run_multi(tmp_path, world_seeds=[800], model_configs=model_configs)


# ===========================================================================
# compute_world_actual_exposure: sanity that it covers every task
# ===========================================================================

def test_compute_world_actual_exposure_covers_every_task(tmp_path):
    from experiments.run_single import acquire_world

    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    world = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **_roots(tmp_path))
    exposures = compute_world_actual_exposure(world, world_config["world_seed"], taxonomy, zones, world_config)
    assert set(exposures.keys()) == set(world.tasks["task_id"])


def test_compute_world_actual_exposure_matches_persisted_interactions_exactly(tmp_path):
    """The critical correctness invariant this whole milestone depends on:
    recomputing exposure via compute_world_actual_exposure must reproduce
    EXACTLY the same (worker_id -> rank_position) assignment for every
    task that world.interactions actually recorded -- otherwise propensity
    would be paired against the wrong historical outcome."""
    from experiments.run_single import acquire_world

    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    world = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **_roots(tmp_path))
    exposures = compute_world_actual_exposure(world, world_config["world_seed"], taxonomy, zones, world_config)

    assert world.interactions["task_id"].nunique() > 0  # sanity: fixture actually has interactions
    for task_id, group in world.interactions.groupby("task_id"):
        actual_rank_by_worker = dict(zip(group["worker_id"], group["rank_position"]))
        recomputed = exposures[task_id].exposure_records
        recomputed_rank_by_worker = dict(zip(recomputed["worker_id"], recomputed["rank_position"]))
        assert actual_rank_by_worker == recomputed_rank_by_worker, f"mismatch for {task_id}"


def test_compute_world_actual_exposure_matches_persisted_interactions_on_cache_hit(tmp_path):
    """Same invariant as test_compute_world_actual_exposure_matches_
    persisted_interactions_exactly, but exercised on the CACHE-HIT path --
    the one previously untested case (M8 code review, Audit 4): a second
    acquire_world call returns world.tasks/world.interactions read back
    from Parquet, not the original in-memory generation-time object, so
    this is the only test that actually verifies the "world.tasks' native
    row order is preserved across a Parquet round-trip" assumption
    compute_world_actual_exposure's RNG-alignment invariant depends on --
    the cache-MISS test above only ever sees the pre-round-trip object,
    where order-matching is trivially true by construction.

    Production exposure/cache logic is intentionally untouched here; this
    turns an already-empirically-verified observation into a permanent
    regression test, per the M8 code review's SHOULD-FIX-SOON item."""
    from experiments.run_single import acquire_world

    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    roots = _roots(tmp_path)

    world_fresh = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)
    # Second call with identical inputs -- same world_id, same cache root,
    # so this must take the cache-HIT branch (world_meta.json already
    # exists with a matching generation_code_commit).
    world_cached = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)
    assert world_cached.world_id == world_fresh.world_id

    # The invariant compute_world_actual_exposure's RNG alignment depends
    # on, made explicit rather than merely assumed: native task order
    # survives the Parquet round-trip.
    assert list(world_cached.tasks["task_id"]) == list(world_fresh.tasks["task_id"])

    exposures = compute_world_actual_exposure(
        world_cached, world_config["world_seed"], taxonomy, zones, world_config,
    )

    assert world_cached.interactions["task_id"].nunique() > 0
    for task_id, group in world_cached.interactions.groupby("task_id"):
        actual_rank_by_worker = dict(zip(group["worker_id"], group["rank_position"]))
        recomputed = exposures[task_id].exposure_records
        recomputed_rank_by_worker = dict(zip(recomputed["worker_id"], recomputed["rank_position"]))
        assert actual_rank_by_worker == recomputed_rank_by_worker, f"cache-hit mismatch for {task_id}"
