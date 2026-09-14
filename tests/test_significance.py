"""
Tests for evaluation/significance.py's STATISTICAL INFERENCE LAYER:
SignificanceEstimate, PolicyComparisonResult, compare_ips, compare_snips,
compare_dr -- plus evaluation/ips.py's new shared per-task contribution
helpers, ips_task_contribution/snips_task_terms.

Core thesis under test: the unit of independence is the TASK, never a
candidate row; task alignment is by task_id (never row position); SNIPS is
bootstrapped as a ratio-of-sums recomputed per replicate, never as a mean
of per-task ratios; the bootstrap RNG is local (never global state) and
the point estimate never depends on it; and no IPS/SNIPS/DR formula is
reimplemented anywhere in significance.py (verified by reusing the exact
existing estimator objects and, for IPS/SNIPS, the exact shared helper
functions those estimators' own scalar computation now routes through).

Per the existing test-suite convention (tests/test_ips.py, tests/test_dr.py),
fixtures are small, local, and self-contained.
"""

import ast
import inspect
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.dr import compute_dr
from evaluation.harness import (
    ActualExposure,
    CandidateEvaluationRow,
    EvaluationInput,
    TaskEvaluationRecord,
    build_task_evaluation_record,
    rank_candidates,
)
from evaluation.ips import (
    compute_ips,
    compute_snips,
    ips_task_contribution,
    model_rank_at_target_rank,
    model_top1_at_rank1,
    snips_task_terms,
)
from evaluation.significance import (
    DEFAULT_CONFIDENCE_LEVEL,
    DEFAULT_N_BOOTSTRAP,
    PolicyComparisonResult,
    SignificanceEstimate,
    compare_dr,
    compare_ips,
    compare_snips,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SIGNIFICANCE_SOURCE = REPO_ROOT / "evaluation" / "significance.py"

_FORBIDDEN_MODULES = {
    "simulator", "simulator.hidden_state", "simulator.suitability", "simulator.world_builder",
    "simulator.behavior_model", "simulator.replay", "simulator.candidate_filter",
    "simulator.exposure_policy", "simulator.worker_gen", "simulator.customer_gen",
    "simulator.task_gen", "simulator.persistence", "simulator.config_loader",
    "experiments", "experiments.run_single", "experiments.reward_training_data",
    "features", "features.feature_sets", "features.point_in_time", "features.boundary",
    "models", "models.b0_nearest", "models.b1_weighted", "models.reward_booking",
}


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


class _ConstantRewardModel:
    def __init__(self, value: float):
        self.value = value
        self.fit_called = False

    def fit(self, *args, **kwargs):  # pragma: no cover -- must never be called
        self.fit_called = True

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        return np.full(len(features), self.value)


# ---------------------------------------------------------------------------
# Local, self-contained fixtures (mirrors tests/test_ips.py, tests/test_dr.py)
# ---------------------------------------------------------------------------

def _ranking(task_id: str, scores: dict, top_n: int):
    frame = pd.DataFrame({
        "task_id": [task_id] * len(scores),
        "worker_id": list(scores.keys()),
        "score": list(scores.values()),
    })
    return rank_candidates(frame, top_n=top_n).task_rankings[0]


def _exposure(task_id: str, exposed_worker_ids: list, *, policy_id="baseline_v1", propensities=None) -> ActualExposure:
    n = len(exposed_worker_ids)
    if propensities is None:
        propensities = [round(1.0 / (i + 2), 4) for i in range(n)]
    records = pd.DataFrame({
        "task_id": [task_id] * n,
        "worker_id": exposed_worker_ids,
        "rank_position": list(range(1, n + 1)),
        "propensity": propensities,
        "policy_id": [policy_id] * n,
    })
    return ActualExposure(
        task_id=task_id, policy_id=policy_id,
        exposed_ranking=tuple(exposed_worker_ids), exposure_records=records,
    )


def _interaction(worker_id: str, funnel_depth: int, **overrides) -> dict:
    base = dict(
        worker_id=worker_id, rank_position=1, funnel_depth=funnel_depth,
        booking_outcome=None, rating=np.nan,
        viewed_at=pd.NaT, contacted_at=pd.NaT, booked_at=pd.NaT, completed_at=pd.NaT,
    )
    base.update(overrides)
    return base


def _task_record(task_id: str, scores: dict, exposed_worker_ids: list, *, top_n=None,
                  policy_id="baseline_v1", propensities=None, interactions=None) -> TaskEvaluationRecord:
    top_n = top_n if top_n is not None else max(len(scores), 1)
    ranking = _ranking(task_id, scores, top_n)
    exposure = _exposure(task_id, exposed_worker_ids, policy_id=policy_id, propensities=propensities)
    return build_task_evaluation_record(ranking, exposure, interactions or [])


def _row(worker_id: str, *, model_score=1.0, model_rank=1, model_shown=True,
         exposed=True, exposure_rank=1, propensity=0.5, interaction=None) -> CandidateEvaluationRow:
    return CandidateEvaluationRow(
        worker_id=worker_id, model_score=model_score, model_rank=model_rank,
        model_shown=model_shown, exposed=exposed, exposure_rank=exposure_rank,
        propensity=propensity, interaction=interaction,
    )


def _record(task_id: str, candidates: tuple, *, policy_id="baseline_v1") -> TaskEvaluationRecord:
    return TaskEvaluationRecord(task_id=task_id, policy_id=policy_id, candidates=candidates)


def _features_for_tasks(pairs: list) -> pd.DataFrame:
    return pd.DataFrame({"task_id": [p[0] for p in pairs], "worker_id": [p[1] for p in pairs]})


def _ips(records, target_policy=model_top1_at_rank1):
    return compute_ips(EvaluationInput(task_records=tuple(records)), target_policy=target_policy)


def _snips(records, target_policy=model_top1_at_rank1):
    return compute_snips(EvaluationInput(task_records=tuple(records)), target_policy=target_policy)


def _dr(records, reward_model, feature_frame, target_policy=model_top1_at_rank1):
    return compute_dr(EvaluationInput(task_records=tuple(records)), reward_model, feature_frame, target_policy=target_policy)


# ===========================================================================
# Import boundary
# ===========================================================================

def test_significance_imports_no_forbidden_modules():
    imported = _imported_modules(SIGNIFICANCE_SOURCE)
    hit = imported & _FORBIDDEN_MODULES
    assert not hit, f"evaluation/significance.py imports forbidden module(s): {hit}"


def test_significance_never_recomputes_exposure_policy_or_propensity():
    source = SIGNIFICANCE_SOURCE.read_text()
    for forbidden in (
        "apply_exposure_policy", "generate_exposure", "compute_rank_propensity", "replay_funnel",
    ):
        assert forbidden not in source


def test_significance_reuses_shared_ips_snips_helpers_not_reimplemented():
    """Guards against a silent second implementation of IPS/SNIPS
    membership rules -- the two functions doing that math must be the
    exact ones imported from evaluation.ips."""
    source = SIGNIFICANCE_SOURCE.read_text()
    assert "from evaluation.ips import" in source
    assert "ips_task_contribution" in source
    assert "snips_task_terms" in source
    # a hallmark of reimplementing IPS's epsilon-mixture math, never
    # legitimate here
    assert "heuristic_rank" not in source
    assert "1 - epsilon" not in source


# ===========================================================================
# API / result structure (1-4)
# ===========================================================================

def _two_supported_tasks():
    record_a = _task_record("task_a", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                             interactions=[_interaction("A", funnel_depth=3)])
    record_b = _task_record("task_b", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.25],
                             interactions=[_interaction("B", funnel_depth=0)])
    return [record_a], [record_b]


def test_compare_ips_returns_policy_comparison_result():
    recs_a, recs_b = _two_supported_tasks()
    # policy A and B must share the SAME task_id population -- rename to match
    recs_b = [_task_record("task_a", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.25],
                            interactions=[_interaction("B", funnel_depth=0)])]
    result = compare_ips(_ips(recs_a), _ips(recs_b), policy_a_name="A", policy_b_name="B")
    assert isinstance(result, PolicyComparisonResult)
    assert isinstance(result.significance, SignificanceEstimate)


def test_result_has_all_required_fields():
    recs_a = [_task_record("task_a", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                            interactions=[_interaction("A", funnel_depth=3)])]
    recs_b = [_task_record("task_a", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.25],
                            interactions=[_interaction("B", funnel_depth=0)])]
    sig = compare_ips(_ips(recs_a), _ips(recs_b), policy_a_name="A", policy_b_name="B").significance
    for field in ("metric_name", "estimate", "standard_error", "confidence_level",
                  "confidence_interval_low", "confidence_interval_high", "n_tasks",
                  "method", "n_bootstrap", "seed", "excluded_task_count", "nan_replicate_count"):
        assert hasattr(sig, field)


def test_metric_identity_per_function():
    recs_a = [_task_record("task_a", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                            interactions=[_interaction("A", funnel_depth=3)])]
    recs_b = [_task_record("task_a", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.25],
                            interactions=[_interaction("B", funnel_depth=3)])]
    ips_result = compare_ips(_ips(recs_a), _ips(recs_b), policy_a_name="A", policy_b_name="B")
    snips_result = compare_snips(_snips(recs_a), _snips(recs_b), policy_a_name="A", policy_b_name="B")
    dr_result = compare_dr(
        _dr(recs_a, _ConstantRewardModel(0.3), _features_for_tasks([("task_a", "A")])),
        _dr(recs_b, _ConstantRewardModel(0.3), _features_for_tasks([("task_a", "B")])),
        policy_a_name="A", policy_b_name="B",
    )
    assert ips_result.metric == "ips" == ips_result.significance.metric_name
    assert snips_result.metric == "snips" == snips_result.significance.metric_name
    assert dr_result.metric == "dr" == dr_result.significance.metric_name


def test_policy_names_preserved():
    recs_a = [_task_record("task_a", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                            interactions=[_interaction("A", funnel_depth=3)])]
    recs_b = [_task_record("task_a", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.25],
                            interactions=[_interaction("B", funnel_depth=3)])]
    result = compare_ips(_ips(recs_a), _ips(recs_b), policy_a_name="top1", policy_b_name="top2")
    assert result.policy_a_name == "top1"
    assert result.policy_b_name == "top2"


# ===========================================================================
# Pairing (5-9)
# ===========================================================================

def test_order_independence():
    recs_a = [
        _task_record("task_1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                      interactions=[_interaction("A", funnel_depth=3)]),
        _task_record("task_2", {"C": 1.0}, exposed_worker_ids=["C"], propensities=[0.4],
                      interactions=[_interaction("C", funnel_depth=0)]),
    ]
    recs_b_in_order = [
        _task_record("task_1", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.25],
                      interactions=[_interaction("B", funnel_depth=0)]),
        _task_record("task_2", {"D": 1.0}, exposed_worker_ids=["D"], propensities=[0.6],
                      interactions=[_interaction("D", funnel_depth=3)]),
    ]
    recs_b_reversed = list(reversed(recs_b_in_order))

    result_in_order = compare_ips(_ips(recs_a), _ips(recs_b_in_order), policy_a_name="A", policy_b_name="B", seed=1)
    result_reversed = compare_ips(_ips(recs_a), _ips(recs_b_reversed), policy_a_name="A", policy_b_name="B", seed=1)
    assert result_in_order.estimate == pytest.approx(result_reversed.estimate)
    assert result_in_order.significance.confidence_interval_low == pytest.approx(result_reversed.significance.confidence_interval_low)


def test_exact_task_id_alignment_by_key():
    """policy A: task_1, task_2. policy B: task_2, task_1 (reversed order)
    -- pairing must still be task_1<->task_1, task_2<->task_2."""
    a1 = _task_record("task_1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                       interactions=[_interaction("A", funnel_depth=3)])
    a2 = _task_record("task_2", {"A2": 1.0}, exposed_worker_ids=["A2"], propensities=[0.5],
                       interactions=[_interaction("A2", funnel_depth=0)])
    b2 = _task_record("task_2", {"B2": 1.0}, exposed_worker_ids=["B2"], propensities=[0.5],
                       interactions=[_interaction("B2", funnel_depth=3)])
    b1 = _task_record("task_1", {"B1": 1.0}, exposed_worker_ids=["B1"], propensities=[0.5],
                       interactions=[_interaction("B1", funnel_depth=0)])

    result = compare_ips(_ips([a1, a2]), _ips([b2, b1]), policy_a_name="A", policy_b_name="B")
    # task_1: A contributes 2.0 (1/0.5), B contributes 0.0 -> d=2.0
    # task_2: A contributes 0.0, B contributes 2.0 -> d=-2.0
    # mean = 0.0 -- proves pairing is by task_id, not position (position-based
    # pairing would give a different, wrong result)
    assert result.estimate == pytest.approx(0.0)


def test_duplicate_task_id_rejected():
    dup = _record("task_1", (_row("A", propensity=0.5, interaction=_interaction("A", funnel_depth=3)),))
    from evaluation.ips import IPSEstimate, TaskIPSEstimate
    from evaluation.ips import compute_task_ips
    good = _ips([_task_record("task_1", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
                               interactions=[_interaction("B", funnel_depth=3)])])
    malformed = IPSEstimate(
        reward_kind=good.reward_kind, estimate=math.nan, numerator=0.0, denominator=0,
        evaluated_count=2, supported_count=0, unsupported_count=0, reward_undefined_count=0,
        positive_propensity_count=0, zero_or_missing_propensity_count=0,
        total_weight=0.0, maximum_weight=math.nan, effective_sample_size=math.nan,
        task_estimates=(compute_task_ips(dup), compute_task_ips(dup)),
    )
    with pytest.raises(ValueError, match="duplicate task_id"):
        compare_ips(malformed, good, policy_a_name="A", policy_b_name="B")


def test_missing_task_rejected():
    recs_a = [
        _task_record("task_1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                      interactions=[_interaction("A", funnel_depth=3)]),
        _task_record("task_2", {"C": 1.0}, exposed_worker_ids=["C"], propensities=[0.4],
                      interactions=[_interaction("C", funnel_depth=0)]),
    ]
    recs_b = [
        _task_record("task_1", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.25],
                      interactions=[_interaction("B", funnel_depth=0)]),
    ]
    with pytest.raises(ValueError, match="do not cover the identical task_id population"):
        compare_ips(_ips(recs_a), _ips(recs_b), policy_a_name="A", policy_b_name="B")


def test_mismatched_population_rejected_even_with_overlap():
    recs_a = [
        _task_record("task_1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                      interactions=[_interaction("A", funnel_depth=3)]),
        _task_record("task_2", {"C": 1.0}, exposed_worker_ids=["C"], propensities=[0.4],
                      interactions=[_interaction("C", funnel_depth=0)]),
    ]
    recs_b = [
        _task_record("task_1", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.25],
                      interactions=[_interaction("B", funnel_depth=0)]),
        _task_record("task_3", {"D": 1.0}, exposed_worker_ids=["D"], propensities=[0.4],
                      interactions=[_interaction("D", funnel_depth=0)]),
    ]
    with pytest.raises(ValueError, match="do not cover the identical task_id population"):
        compare_ips(_ips(recs_a), _ips(recs_b), policy_a_name="A", policy_b_name="B")


# ===========================================================================
# Bootstrap mechanics (10-15)
# ===========================================================================

def _many_tasks(n=8):
    """Varied propensities/outcomes (never a repeating two-value pattern)
    so the bootstrap resample distribution is not degenerate -- needed for
    tests that expect different seeds to plausibly shift percentile
    boundaries."""
    propensities_a = [0.5, 0.2, 0.9, 0.35, 0.6, 0.15, 0.8, 0.45]
    depths_a = [3, 0, 3, 3, 0, 0, 3, 0]
    propensities_b = [0.3, 0.7, 0.25, 0.55, 0.4, 0.65, 0.1, 0.85]
    depths_b = [0, 3, 0, 0, 3, 3, 0, 3]
    records_a, records_b = [], []
    for i in range(n):
        records_a.append(_task_record(f"task_{i}", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[propensities_a[i % 8]],
                                       interactions=[_interaction("A", funnel_depth=depths_a[i % 8])]))
        records_b.append(_task_record(f"task_{i}", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[propensities_b[i % 8]],
                                       interactions=[_interaction("B", funnel_depth=depths_b[i % 8])]))
    return records_a, records_b


def test_deterministic_same_seed_result():
    recs_a, recs_b = _many_tasks()
    r1 = compare_ips(_ips(recs_a), _ips(recs_b), policy_a_name="A", policy_b_name="B", seed=123)
    r2 = compare_ips(_ips(recs_a), _ips(recs_b), policy_a_name="A", policy_b_name="B", seed=123)
    assert r1.significance == r2.significance


def test_different_seeds_can_alter_confidence_interval():
    recs_a, recs_b = _many_tasks()
    r1 = compare_ips(_ips(recs_a), _ips(recs_b), policy_a_name="A", policy_b_name="B", seed=1)
    r2 = compare_ips(_ips(recs_a), _ips(recs_b), policy_a_name="A", policy_b_name="B", seed=2)
    assert r1.estimate == pytest.approx(r2.estimate)  # point estimate unaffected
    bounds_differ = (
        r1.significance.confidence_interval_low != r2.significance.confidence_interval_low
        or r1.significance.confidence_interval_high != r2.significance.confidence_interval_high
    )
    assert bounds_differ


def test_no_global_rng_mutation():
    recs_a, recs_b = _many_tasks()
    state_before = np.random.get_state()
    compare_ips(_ips(recs_a), _ips(recs_b), policy_a_name="A", policy_b_name="B", seed=5)
    state_after = np.random.get_state()
    assert state_before[1].tolist() == state_after[1].tolist()
    assert state_before[2] == state_after[2]


def test_point_estimate_independent_of_seed():
    recs_a, recs_b = _many_tasks()
    estimates = {
        compare_ips(_ips(recs_a), _ips(recs_b), policy_a_name="A", policy_b_name="B", seed=s).estimate
        for s in (1, 2, 3, 999)
    }
    assert len(estimates) == 1  # all identical


def test_n_bootstrap_reflected_in_result():
    recs_a, recs_b = _many_tasks()
    result = compare_ips(_ips(recs_a), _ips(recs_b), policy_a_name="A", policy_b_name="B", n_bootstrap=137)
    assert result.significance.n_bootstrap == 137


def test_default_bootstrap_and_confidence_level_constants():
    assert DEFAULT_N_BOOTSTRAP == 2000
    assert DEFAULT_CONFIDENCE_LEVEL == pytest.approx(0.95)


# ===========================================================================
# Confidence intervals (16-18)
# ===========================================================================

def test_ci_collapses_when_all_differences_identical():
    """Every paired task has the identical d_t=2.0 -- the bootstrap
    distribution is a point mass at 2.0, so the CI collapses to [2.0, 2.0]."""
    records_a, records_b = [], []
    for i in range(5):
        records_a.append(_task_record(f"task_{i}", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                                       interactions=[_interaction("A", funnel_depth=3)]))
        records_b.append(_task_record(f"task_{i}", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
                                       interactions=[_interaction("B", funnel_depth=0)]))
    result = compare_ips(_ips(records_a), _ips(records_b), policy_a_name="A", policy_b_name="B")
    assert result.estimate == pytest.approx(2.0)
    assert result.significance.confidence_interval_low == pytest.approx(2.0)
    assert result.significance.confidence_interval_high == pytest.approx(2.0)
    assert result.significance.standard_error == pytest.approx(0.0)


def test_confidence_level_validation():
    recs_a, recs_b = _many_tasks()
    with pytest.raises(ValueError, match="confidence_level"):
        compare_ips(_ips(recs_a), _ips(recs_b), policy_a_name="A", policy_b_name="B", confidence_level=1.0)
    with pytest.raises(ValueError, match="confidence_level"):
        compare_ips(_ips(recs_a), _ips(recs_b), policy_a_name="A", policy_b_name="B", confidence_level=0.0)


def test_n_bootstrap_validation():
    recs_a, recs_b = _many_tasks()
    with pytest.raises(ValueError, match="n_bootstrap"):
        compare_ips(_ips(recs_a), _ips(recs_b), policy_a_name="A", policy_b_name="B", n_bootstrap=0)


def test_seed_validation():
    recs_a, recs_b = _many_tasks()
    with pytest.raises(ValueError, match="seed"):
        compare_ips(_ips(recs_a), _ips(recs_b), policy_a_name="A", policy_b_name="B", seed=1.5)


def test_ci_contains_point_estimate_for_variable_example():
    records_a, records_b = [], []
    for i, fd_a in enumerate([3, 0, 3, 0, 3, 0, 3, 0]):
        records_a.append(_task_record(f"task_{i}", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                                       interactions=[_interaction("A", funnel_depth=fd_a)]))
        records_b.append(_task_record(f"task_{i}", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
                                       interactions=[_interaction("B", funnel_depth=0)]))
    result = compare_ips(_ips(records_a), _ips(records_b), policy_a_name="A", policy_b_name="B", n_bootstrap=1000)
    assert result.significance.confidence_interval_low <= result.estimate <= result.significance.confidence_interval_high


# ===========================================================================
# IPS (19-25)
# ===========================================================================

def test_ips_exact_hand_calculation():
    """task_1: A supported reward=1 propensity=0.5 -> contribution 2.0.
    task_2: B supported reward=0 propensity=0.25 -> contribution 0.0.
    Paired against a mirror policy with zero contribution everywhere ->
    mean difference = mean([2.0, 0.0]) = 1.0."""
    a1 = _task_record("task_1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                       interactions=[_interaction("A", funnel_depth=3)])
    a2 = _task_record("task_2", {"C": 1.0}, exposed_worker_ids=["C"], propensities=[0.25],
                       interactions=[_interaction("C", funnel_depth=0)])
    b1 = _task_record("task_1", {"B": 2.0, "X": 1.0}, exposed_worker_ids=["X"], top_n=2)  # unsupported
    b2 = _task_record("task_2", {"B2": 2.0, "Y": 1.0}, exposed_worker_ids=["Y"], top_n=2)  # unsupported
    result = compare_ips(_ips([a1, a2]), _ips([b1, b2]), policy_a_name="A", policy_b_name="B")
    assert result.estimate == pytest.approx((2.0 - 0.0 + 0.0 - 0.0) / 2)


def test_ips_supported_target_actions_contribute_actual_weighted_reward():
    a = _task_record("task_1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.4],
                      interactions=[_interaction("A", funnel_depth=3)])
    b = _task_record("task_1", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.4],
                      interactions=[_interaction("B", funnel_depth=0)])
    result = compare_ips(_ips([a]), _ips([b]), policy_a_name="A", policy_b_name="B")
    assert result.estimate == pytest.approx((1.0 / 0.4) - 0.0)


def test_ips_unsupported_targets_contribute_zero():
    a = _task_record("task_1", {"A": 2.0, "X": 1.0}, exposed_worker_ids=["X"], top_n=2)  # A unsupported
    b = _task_record("task_1", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
                      interactions=[_interaction("B", funnel_depth=3)])
    result = compare_ips(_ips([a]), _ips([b]), policy_a_name="A", policy_b_name="B")
    assert result.estimate == pytest.approx(0.0 - 2.0)


def test_ips_reward_undefined_task_excluded_from_pairing():
    a = _task_record("task_1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5], interactions=[])  # reward undefined
    b = _task_record("task_1", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
                      interactions=[_interaction("B", funnel_depth=3)])
    with pytest.raises(ValueError, match="no paired, non-excluded"):
        compare_ips(_ips([a]), _ips([b]), policy_a_name="A", policy_b_name="B")


def test_ips_reward_undefined_task_excluded_but_others_still_compared():
    undefined = _task_record("task_1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5], interactions=[])
    defined_a = _task_record("task_2", {"C": 1.0}, exposed_worker_ids=["C"], propensities=[0.5],
                              interactions=[_interaction("C", funnel_depth=3)])
    b1 = _task_record("task_1", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
                       interactions=[_interaction("B", funnel_depth=3)])
    b2 = _task_record("task_2", {"D": 1.0}, exposed_worker_ids=["D"], propensities=[0.5],
                       interactions=[_interaction("D", funnel_depth=0)])
    result = compare_ips(_ips([undefined, defined_a]), _ips([b1, b2]), policy_a_name="A", policy_b_name="B")
    assert result.significance.excluded_task_count == 1
    assert result.significance.n_tasks == 1
    assert result.estimate == pytest.approx((1.0 / 0.5) - 0.0)  # only task_2's pair


def test_ips_paired_estimate_matches_scalar_difference_when_no_exclusions():
    recs_a, recs_b = _many_tasks()
    ips_a, ips_b = _ips(recs_a), _ips(recs_b)
    result = compare_ips(ips_a, ips_b, policy_a_name="A", policy_b_name="B")
    assert result.estimate == pytest.approx(ips_a.estimate - ips_b.estimate)


def test_ips_task_level_not_candidate_level_bootstrap():
    """A task with 3 candidates still contributes exactly ONE paired
    observation, never 3."""
    record = _record("task_1", (
        _row("A", model_rank=1, exposed=True, exposure_rank=1, propensity=0.4,
             interaction=_interaction("A", funnel_depth=3)),
        _row("B", model_rank=2, exposed=True, exposure_rank=2, propensity=0.9,
             interaction=_interaction("B", funnel_depth=4, booking_outcome="completed", rating=5)),
        _row("C", model_rank=3, exposed=False, exposure_rank=None, propensity=None),
    ))
    other = _task_record("task_1", {"Z": 1.0}, exposed_worker_ids=["Z"], propensities=[0.5],
                          interactions=[_interaction("Z", funnel_depth=0)])
    result = compare_ips(_ips([record]), _ips([other]), policy_a_name="A", policy_b_name="B")
    assert result.significance.n_tasks == 1


# ===========================================================================
# ips_task_contribution / snips_task_terms unit tests (helper correctness)
# ===========================================================================

def test_ips_task_contribution_matches_pooled_estimate():
    recs_a, _ = _many_tasks()
    result = _ips(recs_a)
    contributions = [c for t in result.task_estimates if (c := ips_task_contribution(t)) is not None]
    assert sum(contributions) / len(contributions) == pytest.approx(result.estimate)


def test_snips_task_terms_matches_pooled_numerator_and_weight():
    recs_a, _ = _many_tasks()
    result = _snips(recs_a)
    pairs = [p for t in result.task_estimates if (p := snips_task_terms(t)) is not None]
    assert sum(p[0] for p in pairs) == pytest.approx(result.numerator)
    assert sum(p[1] for p in pairs) == pytest.approx(result.total_weight)


# ===========================================================================
# SNIPS (26-30)
# ===========================================================================

def test_snips_exact_numerator_denominator_comparison():
    a1 = _task_record("task_1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                       interactions=[_interaction("A", funnel_depth=3)])
    a2 = _task_record("task_2", {"C": 1.0}, exposed_worker_ids=["C"], propensities=[0.25],
                       interactions=[_interaction("C", funnel_depth=3)])
    b1 = _task_record("task_1", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
                       interactions=[_interaction("B", funnel_depth=0)])
    b2 = _task_record("task_2", {"D": 1.0}, exposed_worker_ids=["D"], propensities=[0.25],
                       interactions=[_interaction("D", funnel_depth=0)])
    snips_a, snips_b = _snips([a1, a2]), _snips([b1, b2])
    result = compare_snips(snips_a, snips_b, policy_a_name="A", policy_b_name="B")
    assert result.estimate == pytest.approx(snips_a.estimate - snips_b.estimate)


def test_snips_bootstrap_recomputes_ratio_not_mean_of_per_task_ratios():
    """Construct a case where mean-of-per-task-ratios != ratio-of-sums, and
    confirm compare_snips's point estimate matches the ratio-of-sums (the
    correct SNIPS semantics), not the (wrong) mean-of-ratios."""
    a1 = _task_record("task_1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[1.0],
                       interactions=[_interaction("A", funnel_depth=3)])  # weight 1, reward 1 -> ratio contribution 1/1=1
    a2 = _task_record("task_2", {"C": 1.0}, exposed_worker_ids=["C"], propensities=[0.1],
                       interactions=[_interaction("C", funnel_depth=0)])  # weight 10, reward 0 -> ratio contribution 0/10=0
    b1 = _task_record("task_1", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
                       interactions=[_interaction("B", funnel_depth=0)])
    b2 = _task_record("task_2", {"D": 1.0}, exposed_worker_ids=["D"], propensities=[0.5],
                       interactions=[_interaction("D", funnel_depth=0)])

    result = compare_snips(_snips([a1, a2]), _snips([b1, b2]), policy_a_name="A", policy_b_name="B")

    # ratio-of-sums for A: numerator = 1/1.0 + 0/0.1 = 1.0; weight = 1/1.0 + 1/0.1 = 11.0 -> ratio = 1/11
    ratio_of_sums_a = 1.0 / 11.0
    # naive mean-of-per-task-ratios would be mean([1.0, 0.0]) = 0.5 -- WRONG, must not match
    mean_of_ratios_a = 0.5
    assert result.estimate == pytest.approx(ratio_of_sums_a - 0.0)
    assert result.estimate != pytest.approx(mean_of_ratios_a - 0.0)


def test_snips_denominator_zero_behavior():
    """Both tasks unsupported for policy A -> total_weight=0 for A -> NaN
    ratio -> NaN estimate, never a fabricated 0."""
    a1 = _task_record("task_1", {"A": 2.0, "X": 1.0}, exposed_worker_ids=["X"], top_n=2)
    a2 = _task_record("task_2", {"A2": 2.0, "Y": 1.0}, exposed_worker_ids=["Y"], top_n=2)
    b1 = _task_record("task_1", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
                       interactions=[_interaction("B", funnel_depth=3)])
    b2 = _task_record("task_2", {"D": 1.0}, exposed_worker_ids=["D"], propensities=[0.5],
                       interactions=[_interaction("D", funnel_depth=0)])
    result = compare_snips(_snips([a1, a2]), _snips([b1, b2]), policy_a_name="A", policy_b_name="B")
    assert math.isnan(result.estimate)
    assert math.isnan(result.significance.confidence_interval_low)


def test_snips_unsupported_and_reward_undefined_both_contribute_zero_zero():
    """Policy A has THREE tasks: one unsupported, one reward-undefined,
    and one genuinely contributing (reward=1, propensity=0.5) -- the first
    two must contribute NOTHING to A's ratio (proving (0,0) is correctly
    inert for both cases), leaving A's ratio equal to the single
    contributing task's own share."""
    unsupported = _task_record("task_1", {"A": 2.0, "X": 1.0}, exposed_worker_ids=["X"], top_n=2)
    reward_undefined = _task_record("task_2", {"C": 1.0}, exposed_worker_ids=["C"], propensities=[0.5], interactions=[])
    contributing = _task_record("task_3", {"E": 1.0}, exposed_worker_ids=["E"], propensities=[0.5],
                                 interactions=[_interaction("E", funnel_depth=3)])
    b1 = _task_record("task_1", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
                       interactions=[_interaction("B", funnel_depth=3)])
    b2 = _task_record("task_2", {"D": 1.0}, exposed_worker_ids=["D"], propensities=[0.5],
                       interactions=[_interaction("D", funnel_depth=3)])
    b3 = _task_record("task_3", {"F": 1.0}, exposed_worker_ids=["F"], propensities=[0.5],
                       interactions=[_interaction("F", funnel_depth=0)])
    snips_a = _snips([unsupported, reward_undefined, contributing])
    snips_b = _snips([b1, b2, b3])
    result = compare_snips(snips_a, snips_b, policy_a_name="A", policy_b_name="B")
    assert result.significance.excluded_task_count == 0  # every task HAS an identifiable target action
    # A's ratio: numerator = 0+0+2.0 = 2.0, weight = 0+0+2.0 = 2.0 -> ratio 1.0
    # B's ratio: numerator = 2.0+2.0+0 = 4.0, weight = 2.0+2.0+2.0 = 6.0 -> ratio 2/3
    assert result.estimate == pytest.approx(1.0 - (2.0 / 3.0))


def test_snips_task_alignment_same_as_ips():
    recs_a = [_task_record("task_1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                            interactions=[_interaction("A", funnel_depth=3)])]
    recs_b = [_task_record("task_x", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
                            interactions=[_interaction("B", funnel_depth=3)])]
    with pytest.raises(ValueError, match="do not cover the identical task_id population"):
        compare_snips(_snips(recs_a), _snips(recs_b), policy_a_name="A", policy_b_name="B")


# ===========================================================================
# DR (31-36)
# ===========================================================================

def test_dr_exact_hand_calculation():
    """r_hat=0.4, r=1, pi=0.5 -> contribution 1.6 for A; B is a mirror
    unsupported policy with r_hat=0.4 -> contribution 0.4."""
    a = _task_record("task_1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                      interactions=[_interaction("A", funnel_depth=3)])
    b = _task_record("task_1", {"B": 2.0, "X": 1.0}, exposed_worker_ids=["X"], top_n=2)
    dr_a = _dr([a], _ConstantRewardModel(0.4), _features_for_tasks([("task_1", "A")]))
    dr_b = _dr([b], _ConstantRewardModel(0.4), _features_for_tasks([("task_1", "B"), ("task_1", "X")]))
    result = compare_dr(dr_a, dr_b, policy_a_name="A", policy_b_name="B")
    assert result.estimate == pytest.approx(1.6 - 0.4)


def test_dr_supported_correction_term():
    a = _task_record("task_1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                      interactions=[_interaction("A", funnel_depth=3)])
    b = _task_record("task_1", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
                      interactions=[_interaction("B", funnel_depth=1)])
    dr_a = _dr([a], _ConstantRewardModel(0.2), _features_for_tasks([("task_1", "A")]))
    dr_b = _dr([b], _ConstantRewardModel(0.2), _features_for_tasks([("task_1", "B")]))
    expected_a = 0.2 + (1.0 / 0.5) * (1.0 - 0.2)
    expected_b = 0.2 + (1.0 / 0.5) * (0.0 - 0.2)
    result = compare_dr(dr_a, dr_b, policy_a_name="A", policy_b_name="B")
    assert result.estimate == pytest.approx(expected_a - expected_b)


def test_dr_unsupported_uses_r_hat_only():
    a = _task_record("task_1", {"A": 2.0, "X": 1.0}, exposed_worker_ids=["X"], top_n=2)  # A unsupported
    b = _task_record("task_1", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
                      interactions=[_interaction("B", funnel_depth=3)])
    dr_a = _dr([a], _ConstantRewardModel(0.35), _features_for_tasks([("task_1", "A"), ("task_1", "X")]))
    dr_b = _dr([b], _ConstantRewardModel(0.35), _features_for_tasks([("task_1", "B")]))
    result = compare_dr(dr_a, dr_b, policy_a_name="A", policy_b_name="B")
    expected_b = 0.35 + (1.0 / 0.5) * (1.0 - 0.35)
    assert result.estimate == pytest.approx(0.35 - expected_b)


def test_dr_reward_undefined_falls_back_to_model_prediction():
    a = _task_record("task_1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5], interactions=[])
    b = _task_record("task_1", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
                      interactions=[_interaction("B", funnel_depth=3)])
    dr_a = _dr([a], _ConstantRewardModel(0.6), _features_for_tasks([("task_1", "A")]))
    dr_b = _dr([b], _ConstantRewardModel(0.6), _features_for_tasks([("task_1", "B")]))
    result = compare_dr(dr_a, dr_b, policy_a_name="A", policy_b_name="B")
    expected_b = 0.6 + (1.0 / 0.5) * (1.0 - 0.6)
    assert result.estimate == pytest.approx(0.6 - expected_b)


def test_dr_bootstrap_uses_dr_task_level_contributions():
    records_a, records_b = [], []
    for i in range(6):
        records_a.append(_task_record(f"task_{i}", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                                       interactions=[_interaction("A", funnel_depth=3 if i % 2 == 0 else 0)]))
        records_b.append(_task_record(f"task_{i}", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
                                       interactions=[_interaction("B", funnel_depth=0)]))
    dr_a = _dr(records_a, _ConstantRewardModel(0.3), _features_for_tasks([(f"task_{i}", "A") for i in range(6)]))
    dr_b = _dr(records_b, _ConstantRewardModel(0.3), _features_for_tasks([(f"task_{i}", "B") for i in range(6)]))
    result = compare_dr(dr_a, dr_b, policy_a_name="A", policy_b_name="B", n_bootstrap=500)
    assert result.significance.n_tasks == 6
    assert result.significance.confidence_interval_low <= result.estimate <= result.significance.confidence_interval_high


def test_dr_comparison_never_calls_reward_model_fit():
    a = _task_record("task_1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                      interactions=[_interaction("A", funnel_depth=3)])
    b = _task_record("task_1", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
                      interactions=[_interaction("B", funnel_depth=0)])
    model_a, model_b = _ConstantRewardModel(0.3), _ConstantRewardModel(0.3)
    dr_a = _dr([a], model_a, _features_for_tasks([("task_1", "A")]))
    dr_b = _dr([b], model_b, _features_for_tasks([("task_1", "B")]))
    compare_dr(dr_a, dr_b, policy_a_name="A", policy_b_name="B")
    assert model_a.fit_called is False
    assert model_b.fit_called is False


# ===========================================================================
# Regression
# ===========================================================================

def test_existing_ips_hand_computed_arithmetic_unchanged_after_refactor():
    """evaluation/ips.py's _pool_task_estimates was refactored to route
    numerator/total_weight through snips_task_terms -- confirm the exact
    scalar arithmetic from the original IPS milestone is unchanged."""
    record_a = _task_record(
        "task_regress_a", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
        interactions=[_interaction("A", funnel_depth=4, booking_outcome="completed")],
    )
    record_b = _task_record(
        "task_regress_b", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.25],
        interactions=[_interaction("B", funnel_depth=2)],
    )
    record_c = _task_record("task_regress_c", {"C": 2.0, "D": 1.0}, exposed_worker_ids=["D"], top_n=2)
    result = compute_ips(EvaluationInput(task_records=(record_a, record_b, record_c)))
    assert result.numerator == pytest.approx(2.0)
    assert result.denominator == 3
    assert result.estimate == pytest.approx(2.0 / 3.0)


def test_target_policy_can_be_an_alternate_valid_policy():
    policy = model_rank_at_target_rank(2, 1)
    a = _task_record("task_1", {"A": 3.0, "B": 2.0, "C": 1.0}, exposed_worker_ids=["B"], top_n=3, propensities=[0.5],
                      interactions=[_interaction("B", funnel_depth=3)])
    b = _task_record("task_1", {"X": 3.0, "Y": 2.0, "Z": 1.0}, exposed_worker_ids=["Y"], top_n=3, propensities=[0.4],
                      interactions=[_interaction("Y", funnel_depth=0)])
    result = compare_ips(_ips([a], target_policy=policy), _ips([b], target_policy=policy), policy_a_name="A", policy_b_name="B")
    assert result.estimate == pytest.approx((1.0 / 0.5) - 0.0)
