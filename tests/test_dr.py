"""
Tests for evaluation/dr.py's ORDINARY, TASK-LEVEL DOUBLY ROBUST (DR)
estimator: TaskDREstimate, DREstimate, compute_task_dr, compute_dr.

Core thesis under test (see evaluation/dr.py's own module docstring for the
full reasoning): DR reuses IPS's IDENTICAL target-policy/reward/support/
propensity machinery (evaluation.ips) -- the only new ingredient is a
reward-model prediction (r_hat) supplying a baseline for EVERY evaluated
task, supported or not. Supported tasks get r_hat plus a propensity-
weighted residual correction; unsupported tasks (and supported-but-reward-
undefined ones) get r_hat alone -- never a fabricated observed reward.
Normalization is ORDINARY (numerator / evaluated_count), never a SNIPS-style
total-weight denominator.

Per the existing test-suite convention, fixtures are small, local, and
self-contained -- mirroring tests/test_ips.py's own `_ranking`/`_exposure`/
`_interaction`/`_task_record`/`_row`/`_record` helpers (duplicated here
rather than imported, matching this suite's established per-file
convention). `feature_frame` fixtures are minimal (task_id, worker_id [,
extra columns]) DataFrames -- DR never computes features itself, it only
looks up rows by (task_id, worker_id), so a real B1 feature frame is never
required for these tests; two small mock reward models
(`_ConstantRewardModel`, `_LookupRewardModel`) stand in for a real, fitted
`models.reward_booking.BookingRewardModel` throughout.
"""

import ast
import inspect
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.dr import DREstimate, TaskDREstimate, compute_dr, compute_task_dr
from evaluation.harness import (
    ActualExposure,
    CandidateEvaluationRow,
    EvaluationInput,
    TaskEvaluationRecord,
    build_task_evaluation_record,
    rank_candidates,
)
from evaluation.ips import TargetAction, compute_ips, model_rank_at_target_rank, model_top1_at_rank1

REPO_ROOT = Path(__file__).resolve().parent.parent
DR_SOURCE = REPO_ROOT / "evaluation" / "dr.py"

_FORBIDDEN_MODULES = {
    "simulator", "simulator.hidden_state", "simulator.suitability", "simulator.world_builder",
    "simulator.behavior_model", "simulator.replay", "simulator.candidate_filter",
    "simulator.exposure_policy", "simulator.worker_gen", "simulator.customer_gen",
    "simulator.task_gen", "simulator.persistence", "simulator.config_loader",
    "experiments", "experiments.run_single", "models.b0_nearest", "models.b1_weighted",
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


# ---------------------------------------------------------------------------
# Mock reward models -- structural stand-ins for models.base.RewardModel
# ---------------------------------------------------------------------------

class _ConstantRewardModel:
    def __init__(self, value: float):
        self.value = value

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        return np.full(len(features), self.value)


class _LookupRewardModel:
    """r_hat per worker_id, from a plain dict -- never reads any other
    column, proving DR never needs real B1 features for these tests."""

    def __init__(self, mapping: dict):
        self.mapping = mapping

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        return np.array([self.mapping[w] for w in features["worker_id"]])


# ---------------------------------------------------------------------------
# Local, self-contained fixtures (mirrors tests/test_ips.py)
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


def _features_for(*worker_ids) -> pd.DataFrame:
    """Minimal feature_frame covering exactly the given worker_ids, all
    under a single task_id -- extend with explicit task_ids via
    _features_for_tasks when multiple tasks are involved."""
    return pd.DataFrame({"task_id": ["task_x"] * len(worker_ids), "worker_id": list(worker_ids)})


def _features_for_tasks(pairs: list) -> pd.DataFrame:
    """pairs: list of (task_id, worker_id) tuples."""
    return pd.DataFrame({"task_id": [p[0] for p in pairs], "worker_id": [p[1] for p in pairs]})


# ===========================================================================
# Import boundary + no-recomputation source inspection
# ===========================================================================

def test_dr_imports_no_forbidden_modules():
    imported = _imported_modules(DR_SOURCE)
    hit = imported & _FORBIDDEN_MODULES
    assert not hit, f"evaluation/dr.py imports forbidden module(s): {hit}"


def test_dr_never_recomputes_propensity_or_exposure_policy():
    from evaluation import dr

    for func in (dr.compute_task_dr, dr.compute_dr, dr._lookup_target_features):
        source = inspect.getsource(func)
        for forbidden in (
            "compute_rank_propensity", "apply_exposure_policy", "generate_exposure",
            "1 - epsilon", "1-epsilon", "heuristic_rank",
        ):
            assert forbidden not in source, f"{func.__name__} source references forbidden term {forbidden!r}"


def test_dr_no_slate_level_api_exists():
    source = DR_SOURCE.read_text().lower()
    for forbidden_term in ("slate_propensity", "slate_probability", "compute_slate_dr", "joint_propensity"):
        assert forbidden_term not in source


# ===========================================================================
# 1: Empty EvaluationInput
# ===========================================================================

def test_empty_evaluation_input():
    result = compute_dr(EvaluationInput(task_records=()), _ConstantRewardModel(0.3), pd.DataFrame({"task_id": [], "worker_id": []}))
    assert result.evaluated_count == 0
    assert result.denominator == 0
    assert math.isnan(result.estimate)
    assert result.task_estimates == ()


# ===========================================================================
# 2-4, 6: One supported target action, reward 1 / reward 0
# ===========================================================================

def test_one_supported_reward_one_applies_residual_correction():
    record = _task_record("task_x", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                           interactions=[_interaction("A", funnel_depth=3)])
    result = compute_dr(EvaluationInput(task_records=(record,)), _ConstantRewardModel(0.4), _features_for("A"))
    task = result.task_estimates[0]
    assert task.supported is True
    assert task.model_reward == pytest.approx(0.4)
    assert task.observed_reward == pytest.approx(1.0)
    assert task.correction == pytest.approx((1.0 / 0.5) * (1.0 - 0.4))
    assert task.contribution == pytest.approx(0.4 + (1.0 / 0.5) * (1.0 - 0.4))
    assert result.estimate == pytest.approx(task.contribution)


def test_one_supported_reward_zero_applies_residual_correction():
    record = _task_record("task_x", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                           interactions=[_interaction("A", funnel_depth=1)])
    result = compute_dr(EvaluationInput(task_records=(record,)), _ConstantRewardModel(0.4), _features_for("A"))
    task = result.task_estimates[0]
    assert task.observed_reward == pytest.approx(0.0)
    assert task.correction == pytest.approx((1.0 / 0.5) * (0.0 - 0.4))
    assert task.contribution == pytest.approx(0.4 + (1.0 / 0.5) * (0.0 - 0.4))


# ===========================================================================
# 5: Unsupported target action uses model prediction alone
# ===========================================================================

def test_unsupported_target_action_uses_model_prediction_alone():
    record = _task_record("task_x", {"A": 2.0, "B": 1.0}, exposed_worker_ids=["B"], top_n=2)
    result = compute_dr(EvaluationInput(task_records=(record,)), _ConstantRewardModel(0.4), _features_for("A", "B"))
    task = result.task_estimates[0]
    assert task.target_action.worker_id == "A"
    assert task.supported is False
    assert task.propensity is None
    assert task.observed_reward is None
    assert task.correction is None
    assert task.contribution == pytest.approx(0.4)
    assert result.estimate == pytest.approx(0.4)


# ===========================================================================
# 7: Exact hand-computed DR example (Part 18)
# ===========================================================================

def test_exact_hand_computed_dr_example():
    """r_hat=0.4, r=1, pi=0.5 -> 0.4 + (1/0.5)*(1-0.4) = 0.4 + 1.2 = 1.6."""
    record = _task_record("task_x", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                           interactions=[_interaction("A", funnel_depth=3)])
    task = compute_task_dr(record, _ConstantRewardModel(0.4), _features_for("A"))
    assert task.contribution == pytest.approx(1.6)


def test_exact_hand_computed_dr_example_unsupported_no_fake_reward():
    """r_hat=0.4, no observed target action -> contribution = 0.4, never a
    fabricated observed reward of 0 or anything else."""
    record = _task_record("task_x", {"A": 2.0, "B": 1.0}, exposed_worker_ids=["B"], top_n=2)
    task = compute_task_dr(record, _ConstantRewardModel(0.4), _features_for("A", "B"))
    assert task.contribution == pytest.approx(0.4)
    assert task.observed_reward is None


# ===========================================================================
# 8: prediction exactly equals observed reward -> correction zero
# ===========================================================================

def test_prediction_equals_observed_reward_zero_correction():
    record = _task_record("task_x", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.3],
                           interactions=[_interaction("A", funnel_depth=3)])  # observed reward 1.0
    task = compute_task_dr(record, _ConstantRewardModel(1.0), _features_for("A"))
    assert task.correction == pytest.approx(0.0)
    assert task.contribution == pytest.approx(1.0)


# ===========================================================================
# 9: prediction 0 -> DR reduces to IPS for binary reward (Part 19)
# ===========================================================================

def test_prediction_zero_dr_reduces_to_ips():
    record_a = _task_record("task_a", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                             interactions=[_interaction("A", funnel_depth=3)])
    record_b = _task_record("task_b", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.25],
                             interactions=[_interaction("B", funnel_depth=0)])
    record_c = _task_record("task_c", {"C": 2.0, "D": 1.0}, exposed_worker_ids=["D"], top_n=2)  # unsupported
    evaluation_input = EvaluationInput(task_records=(record_a, record_b, record_c))

    dr_result = compute_dr(evaluation_input, _ConstantRewardModel(0.0), _features_for_tasks(
        [("task_a", "A"), ("task_b", "B"), ("task_c", "C")]
    ))
    ips_result = compute_ips(evaluation_input)  # default reward_kind=BOOKING

    assert dr_result.estimate == pytest.approx(ips_result.estimate)
    assert dr_result.numerator == pytest.approx(ips_result.numerator)
    assert dr_result.denominator == ips_result.denominator


# ===========================================================================
# 10: prediction 1 -> verify residual correction
# ===========================================================================

def test_prediction_one_residual_correction():
    """r_hat=1, r=0, pi=0.5 -> correction = (1/0.5)*(0-1) = -2, contribution = 1 - 2 = -1."""
    record = _task_record("task_x", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                           interactions=[_interaction("A", funnel_depth=1)])
    task = compute_task_dr(record, _ConstantRewardModel(1.0), _features_for("A"))
    assert task.correction == pytest.approx(-2.0)
    assert task.contribution == pytest.approx(-1.0)


# ===========================================================================
# 11-13: Multiple tasks / multiple candidates in one task / unequal sizes
# ===========================================================================

def test_multiple_tasks():
    record_a = _task_record("task_a", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                             interactions=[_interaction("A", funnel_depth=3)])
    record_b = _task_record("task_b", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.2],
                             interactions=[_interaction("B", funnel_depth=0)])
    result = compute_dr(
        EvaluationInput(task_records=(record_a, record_b)), _ConstantRewardModel(0.3),
        _features_for_tasks([("task_a", "A"), ("task_b", "B")]),
    )
    assert result.evaluated_count == 2
    expected_a = 0.3 + (1.0 / 0.5) * (1.0 - 0.3)
    expected_b = 0.3 + (1.0 / 0.2) * (0.0 - 0.3)
    assert result.numerator == pytest.approx(expected_a + expected_b)
    assert result.estimate == pytest.approx((expected_a + expected_b) / 2)


def test_multiple_candidates_within_one_task_only_target_matters():
    record = _record("task_x", (
        _row("A", model_rank=1, exposed=True, exposure_rank=1, propensity=0.4,
             interaction=_interaction("A", funnel_depth=3)),
        _row("B", model_rank=2, exposed=True, exposure_rank=2, propensity=0.9,
             interaction=_interaction("B", funnel_depth=4, booking_outcome="completed", rating=5)),
        _row("C", model_rank=3, exposed=False, exposure_rank=None, propensity=None),
    ))
    task = compute_task_dr(record, _LookupRewardModel({"A": 0.4, "B": 0.9, "C": 0.1}), _features_for("A", "B", "C"))
    assert task.target_action.worker_id == "A"
    assert task.model_reward == pytest.approx(0.4)  # B's/C's r_hat never used


def test_unequal_task_sizes():
    record_a = _task_record("task_a", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                             interactions=[_interaction("A", funnel_depth=3)])
    record_b = _task_record("task_b", {"X": 3.0, "Y": 2.0, "Z": 1.0}, exposed_worker_ids=["X", "Y", "Z"],
                             top_n=3, propensities=[0.5, 0.3, 0.2],
                             interactions=[_interaction("X", funnel_depth=4, booking_outcome="completed")])
    result = compute_dr(
        EvaluationInput(task_records=(record_a, record_b)), _ConstantRewardModel(0.2),
        _features_for_tasks([("task_a", "A"), ("task_b", "X")]),
    )
    assert result.evaluated_count == 2


# ===========================================================================
# 14-19: Propensity validation
# ===========================================================================

def test_positive_propensity_accepted():
    record = _record("task_x", (_row("A", propensity=0.6, interaction=_interaction("A", funnel_depth=3)),))
    task = compute_task_dr(record, _ConstantRewardModel(0.3), _features_for("A"))
    assert task.propensity == pytest.approx(0.6)


def test_missing_propensity_raises():
    record = _record("task_x", (_row("A", propensity=None, interaction=_interaction("A", funnel_depth=3)),))
    with pytest.raises(ValueError, match="no propensity recorded"):
        compute_task_dr(record, _ConstantRewardModel(0.3), _features_for("A"))


def test_zero_propensity_raises():
    record = _record("task_x", (_row("A", propensity=0.0, interaction=_interaction("A", funnel_depth=3)),))
    with pytest.raises(ValueError, match="outside the valid range"):
        compute_task_dr(record, _ConstantRewardModel(0.3), _features_for("A"))


def test_negative_propensity_raises():
    record = _record("task_x", (_row("A", propensity=-0.2, interaction=_interaction("A", funnel_depth=3)),))
    with pytest.raises(ValueError, match="outside the valid range"):
        compute_task_dr(record, _ConstantRewardModel(0.3), _features_for("A"))


def test_nan_propensity_raises():
    record = _record("task_x", (_row("A", propensity=float("nan"), interaction=_interaction("A", funnel_depth=3)),))
    with pytest.raises(ValueError, match="non-finite propensity"):
        compute_task_dr(record, _ConstantRewardModel(0.3), _features_for("A"))


def test_propensity_greater_than_one_raises():
    record = _record("task_x", (_row("A", propensity=1.2, interaction=_interaction("A", funnel_depth=3)),))
    with pytest.raises(ValueError, match="outside the valid range"):
        compute_task_dr(record, _ConstantRewardModel(0.3), _features_for("A"))


# ===========================================================================
# 20: No SNIPS normalization
# ===========================================================================

def test_no_snips_normalization():
    record_a = _task_record("task_a", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.9],
                             interactions=[_interaction("A", funnel_depth=3)])
    record_b = _task_record("task_b", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.1],
                             interactions=[_interaction("B", funnel_depth=3)])
    result = compute_dr(
        EvaluationInput(task_records=(record_a, record_b)), _ConstantRewardModel(0.0),
        _features_for_tasks([("task_a", "A"), ("task_b", "B")]),
    )
    assert result.denominator == 2  # evaluated_count, never total inverse-propensity weight
    weight_sum = 1 / 0.9 + 1 / 0.1
    assert result.denominator != pytest.approx(weight_sum)
    assert not hasattr(result, "total_weight")


# ===========================================================================
# 21: No slate-level DR -- covered above via source scan; add a structural
# assertion that TaskDREstimate names only a single (worker, rank) action.
# ===========================================================================

def test_target_action_is_a_single_candidate_never_a_set():
    record = _task_record("task_x", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                           interactions=[_interaction("A", funnel_depth=3)])
    task = compute_task_dr(record, _ConstantRewardModel(0.3), _features_for("A"))
    assert isinstance(task.target_action, TargetAction)
    assert isinstance(task.target_action.worker_id, str)
    assert isinstance(task.target_action.target_rank, int)


# ===========================================================================
# 22-23: Target policy independence from outcome / exposure
# ===========================================================================

def test_target_policy_independent_of_observed_outcome():
    record_no_reward = _record("task_a", (
        _row("A", model_rank=1, exposed=True, exposure_rank=1, propensity=0.5, interaction=None),
        _row("B", model_rank=2, exposed=False, exposure_rank=None, propensity=None),
    ))
    record_big_reward = _record("task_b", (
        _row("A", model_rank=1, exposed=True, exposure_rank=1, propensity=0.5,
             interaction=_interaction("A", funnel_depth=4, booking_outcome="completed", rating=5)),
        _row("B", model_rank=2, exposed=False, exposure_rank=None, propensity=None),
    ))
    assert model_top1_at_rank1(record_no_reward) == model_top1_at_rank1(record_big_reward) == TargetAction("A", 1)


def test_target_policy_independent_of_actual_exposure():
    record_exposed = _record("task_a", (
        _row("A", model_rank=1, exposed=True, exposure_rank=1, propensity=0.5),
        _row("B", model_rank=2, exposed=False, exposure_rank=None, propensity=None),
    ))
    record_not_exposed = _record("task_b", (
        _row("A", model_rank=1, exposed=False, exposure_rank=None, propensity=None),
        _row("B", model_rank=2, exposed=True, exposure_rank=1, propensity=0.5),
    ))
    assert model_top1_at_rank1(record_exposed) == model_top1_at_rank1(record_not_exposed) == TargetAction("A", 1)


# ===========================================================================
# 24: reward model prediction uses target candidate's features, not
# EvaluationInput's own observed interaction data
# ===========================================================================

def test_reward_model_prediction_uses_feature_frame_not_observed_interaction():
    """Two EvaluationInputs differ only in the target candidate's OWN
    observed interaction/reward; the SAME feature_frame (and the SAME
    lookup-based reward model) must produce the IDENTICAL r_hat in both --
    r_hat structurally cannot see the target task's own observed outcome,
    since it is sourced from feature_frame alone."""
    record_bad_outcome = _task_record("task_x", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                                       interactions=[_interaction("A", funnel_depth=0)])
    record_great_outcome = _task_record("task_x", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                                         interactions=[_interaction("A", funnel_depth=4, booking_outcome="completed", rating=5)])
    reward_model = _LookupRewardModel({"A": 0.42})
    task_bad = compute_task_dr(record_bad_outcome, reward_model, _features_for("A"))
    task_great = compute_task_dr(record_great_outcome, reward_model, _features_for("A"))
    assert task_bad.model_reward == task_great.model_reward == pytest.approx(0.42)


# ===========================================================================
# 25: Supported/unsupported counts
# ===========================================================================

def test_supported_unsupported_counts():
    supported = _task_record("task_a", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                              interactions=[_interaction("A", funnel_depth=3)])
    unsupported = _task_record("task_b", {"C": 2.0, "D": 1.0}, exposed_worker_ids=["D"], top_n=2)
    result = compute_dr(
        EvaluationInput(task_records=(supported, unsupported)), _ConstantRewardModel(0.3),
        _features_for_tasks([("task_a", "A"), ("task_b", "C"), ("task_b", "D")]),
    )
    assert result.evaluated_count == 2
    assert result.supported_count == 1
    assert result.unsupported_count == 1


# ===========================================================================
# 26-27: ESS diagnostic / maximum inverse propensity weight
# ===========================================================================

def test_ess_known_case_weights_1_2_3():
    records = [
        _task_record(f"task_{i}", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[p],
                      interactions=[_interaction("A", funnel_depth=3)])
        for i, p in enumerate([1.0, 0.5, 1.0 / 3.0])
    ]
    result = compute_dr(
        EvaluationInput(task_records=tuple(records)), _ConstantRewardModel(0.0),
        _features_for_tasks([(f"task_{i}", "A") for i in range(3)]),
    )
    assert result.effective_sample_size == pytest.approx(36.0 / 14.0)


def test_maximum_weight_is_largest_inverse_propensity():
    records = [
        _task_record(f"task_{i}", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[p],
                      interactions=[_interaction("A", funnel_depth=3)])
        for i, p in enumerate([0.5, 0.2, 0.9])
    ]
    result = compute_dr(
        EvaluationInput(task_records=tuple(records)), _ConstantRewardModel(0.0),
        _features_for_tasks([(f"task_{i}", "A") for i in range(3)]),
    )
    assert result.maximum_weight == pytest.approx(1.0 / 0.2)


# ===========================================================================
# 28: DR decomposition fields present and self-consistent
# ===========================================================================

def test_dr_decomposition_fields_present_and_self_consistent():
    record = _task_record("task_x", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.4],
                           interactions=[_interaction("A", funnel_depth=3)])
    task = compute_task_dr(record, _ConstantRewardModel(0.25), _features_for("A"))
    assert task.model_reward == pytest.approx(0.25)
    assert task.correction == pytest.approx((1.0 / 0.4) * (1.0 - 0.25))
    assert task.contribution == pytest.approx(task.model_reward + task.correction)


# ===========================================================================
# 29: Reward-undefined supported task falls back to model prediction
# ===========================================================================

def test_supported_but_reward_undefined_falls_back_to_model_prediction():
    record = _task_record("task_x", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5], interactions=[])
    task = compute_task_dr(record, _ConstantRewardModel(0.4), _features_for("A"))
    assert task.supported is True
    assert task.reward_undefined is True
    assert task.observed_reward is None
    assert task.correction is None
    assert task.contribution == pytest.approx(0.4)


def test_missing_feature_frame_row_raises():
    record = _task_record("task_x", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                           interactions=[_interaction("A", funnel_depth=3)])
    with pytest.raises(ValueError, match="expected exactly one feature_frame row"):
        compute_task_dr(record, _ConstantRewardModel(0.3), pd.DataFrame({"task_id": [], "worker_id": []}))


# ===========================================================================
# 30: Existing IPS/SNIPS unchanged (regression sanity)
# ===========================================================================

def test_existing_ips_hand_computed_arithmetic_unchanged():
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


# ===========================================================================
# General target policy (model_rank_at_target_rank) with DR
# ===========================================================================

def test_general_target_policy_with_dr():
    policy = model_rank_at_target_rank(2, 1)
    record = _task_record("task_x", {"A": 3.0, "B": 2.0, "C": 1.0}, exposed_worker_ids=["B"], top_n=3,
                           propensities=[0.5], interactions=[_interaction("B", funnel_depth=3)])
    task = compute_task_dr(record, _ConstantRewardModel(0.2), _features_for("A", "B", "C"), target_policy=policy)
    assert task.target_action == TargetAction(worker_id="B", target_rank=1)
    assert task.supported is True
