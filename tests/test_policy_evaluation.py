"""
Tests for evaluation/policy_evaluation.py's COMPARATIVE POLICY EVALUATION
HARNESS: PolicyEvaluationResult, evaluate_policy.

Core thesis under test: `evaluate_policy` is orchestration ONLY -- it
reimplements no estimator, and it guarantees observed funnel metrics,
exposure diagnostics, IPS, SNIPS, and (when a reward model is supplied) DR
all consume the IDENTICAL `EvaluationInput`, `target_policy`, and
`reward_kind`. Target-policy identity ("what policy are we evaluating") is
never confused with logging-policy identity (`TaskEvaluationRecord.
policy_id`, "what policy generated the observed data"). No reward-model
training happens inside the evaluator; no simulator/feature-reconstruction
imports are used anywhere in this module.

Per the existing test-suite convention (tests/test_ips.py, tests/test_dr.py),
fixtures are small, local, and self-contained (duplicated here rather than
imported from another test module).
"""

import ast
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.dr import DREstimate
from evaluation.exposure_metrics import ExposureMetrics
from evaluation.funnel_metrics import FunnelMetrics
from evaluation.harness import (
    ActualExposure,
    CandidateEvaluationRow,
    EvaluationInput,
    TaskEvaluationRecord,
    build_task_evaluation_record,
    rank_candidates,
)
from evaluation.ips import (
    IPSEstimate,
    RewardKind,
    SNIPSEstimate,
    model_rank_at_target_rank,
    model_top1_at_rank1,
)
from evaluation.policy_evaluation import PolicyEvaluationResult, evaluate_policy

REPO_ROOT = Path(__file__).resolve().parent.parent
POLICY_EVAL_SOURCE = REPO_ROOT / "evaluation" / "policy_evaluation.py"

_FORBIDDEN_MODULES = {
    "simulator", "simulator.hidden_state", "simulator.suitability", "simulator.world_builder",
    "simulator.behavior_model", "simulator.replay", "simulator.candidate_filter",
    "simulator.exposure_policy", "simulator.worker_gen", "simulator.customer_gen",
    "simulator.task_gen", "simulator.persistence", "simulator.config_loader",
    "experiments", "experiments.run_single", "models.b0_nearest", "models.b1_weighted",
    "features.feature_sets", "features.point_in_time",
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

    def fit(self, *args, **kwargs):  # pragma: no cover -- must never be called by evaluate_policy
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


# ===========================================================================
# Import boundary (Part 15)
# ===========================================================================

def test_policy_evaluation_imports_no_forbidden_modules():
    imported = _imported_modules(POLICY_EVAL_SOURCE)
    hit = imported & _FORBIDDEN_MODULES
    assert not hit, f"evaluation/policy_evaluation.py imports forbidden module(s): {hit}"


def test_policy_evaluation_only_imports_sanctioned_evaluation_modules():
    imported = _imported_modules(POLICY_EVAL_SOURCE)
    evaluation_imports = {m for m in imported if m == "evaluation" or m.startswith("evaluation.")}
    assert evaluation_imports <= {
        "evaluation.harness", "evaluation.funnel_metrics", "evaluation.exposure_metrics",
        "evaluation.ips", "evaluation.dr",
    }


# ===========================================================================
# 1-6: Presence of each component
# ===========================================================================

def test_empty_evaluation_input():
    result = evaluate_policy(EvaluationInput(task_records=()))
    assert isinstance(result, PolicyEvaluationResult)
    assert result.task_count == 0
    assert isinstance(result.observed_funnel, FunnelMetrics)
    assert isinstance(result.exposure_metrics, ExposureMetrics)
    assert isinstance(result.ips, IPSEstimate)
    assert isinstance(result.snips, SNIPSEstimate)
    assert result.dr is None


def _one_supported_task():
    return _task_record(
        "task_1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
        interactions=[_interaction("A", funnel_depth=3)],
    )


def test_observed_metrics_present_and_reflect_the_input():
    record = _one_supported_task()
    result = evaluate_policy(EvaluationInput(task_records=(record,)))
    assert result.observed_funnel.task_count == 1
    assert result.observed_funnel.counts.candidate_count == 1
    assert result.observed_funnel.counts.exposed_count == 1


def test_exposure_metrics_present_and_reflect_the_input():
    record = _one_supported_task()
    result = evaluate_policy(EvaluationInput(task_records=(record,)))
    assert result.exposure_metrics.task_count == 1
    assert result.exposure_metrics.counts.exposed_count == 1


def test_ips_present():
    record = _one_supported_task()
    result = evaluate_policy(EvaluationInput(task_records=(record,)))
    assert result.ips.numerator == pytest.approx(1.0 / 0.5)


def test_snips_present():
    record = _one_supported_task()
    result = evaluate_policy(EvaluationInput(task_records=(record,)))
    assert result.snips.total_weight == pytest.approx(1.0 / 0.5)


def test_dr_present_when_reward_model_supplied():
    record = _one_supported_task()
    reward_model = _ConstantRewardModel(0.4)
    result = evaluate_policy(
        EvaluationInput(task_records=(record,)),
        reward_model=reward_model, reward_model_feature_frame=_features_for_tasks([("task_1", "A")]),
    )
    assert isinstance(result.dr, DREstimate)
    assert result.dr.task_estimates[0].model_reward == pytest.approx(0.4)


def test_dr_absent_when_reward_model_not_supplied():
    record = _one_supported_task()
    result = evaluate_policy(EvaluationInput(task_records=(record,)))
    assert result.dr is None


# ===========================================================================
# 8-10: Same target policy / reward kind / EvaluationInput passed to all
# ===========================================================================

def test_same_target_policy_used_by_ips_snips_dr():
    record = _task_record("task_1", {"A": 2.0, "B": 1.0}, exposed_worker_ids=["B"], top_n=2)  # A unsupported
    policy = model_rank_at_target_rank(1, 1)
    result = evaluate_policy(
        EvaluationInput(task_records=(record,)), target_policy=policy,
        reward_model=_ConstantRewardModel(0.3), reward_model_feature_frame=_features_for_tasks([("task_1", "A"), ("task_1", "B")]),
    )
    ips_action = result.ips.task_estimates[0].target_action
    snips_action = result.snips.task_estimates[0].target_action
    dr_action = result.dr.task_estimates[0].target_action
    assert ips_action == snips_action == dr_action
    assert ips_action.worker_id == "A"


def test_same_reward_kind_used_by_ips_snips():
    record = _task_record(
        "task_1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
        interactions=[_interaction("A", funnel_depth=4, booking_outcome="completed", rating=5)],
    )
    result = evaluate_policy(EvaluationInput(task_records=(record,)), reward_kind=RewardKind.COMPLETION)
    assert result.ips.reward_kind is RewardKind.COMPLETION
    assert result.snips.reward_kind is RewardKind.COMPLETION
    assert result.ips.numerator == pytest.approx(1.0 / 0.5)  # completed -> reward 1


def test_same_evaluation_input_passed_to_all():
    record = _one_supported_task()
    evaluation_input = EvaluationInput(task_records=(record,))
    result = evaluate_policy(evaluation_input, reward_model=_ConstantRewardModel(0.2), reward_model_feature_frame=_features_for_tasks([("task_1", "A")]))
    assert result.observed_funnel.task_count == 1
    assert result.exposure_metrics.task_count == 1
    assert result.ips.evaluated_count == 1
    assert result.snips.evaluated_count == 1
    assert result.dr.evaluated_count == 1


# ===========================================================================
# 11: EvaluationInput not mutated
# ===========================================================================

def test_evaluation_input_not_mutated():
    record = _one_supported_task()
    evaluation_input = EvaluationInput(task_records=(record,))
    before = evaluation_input.task_records[0].candidates[0]
    evaluate_policy(evaluation_input, reward_model=_ConstantRewardModel(0.2), reward_model_feature_frame=_features_for_tasks([("task_1", "A")]))
    after = evaluation_input.task_records[0].candidates[0]
    assert before == after  # frozen dataclasses -- structural equality proves nothing changed
    assert evaluation_input.task_records[0] is record


# ===========================================================================
# 12-14: Policy identity / reward-kind preservation
# ===========================================================================

def test_target_policy_identity_preserved_default():
    record = _one_supported_task()
    result = evaluate_policy(EvaluationInput(task_records=(record,)))
    assert result.target_policy_name == "model_top1_at_rank1"


def test_target_policy_identity_preserved_explicit_name():
    record = _task_record("task_1", {"A": 2.0, "B": 1.0}, exposed_worker_ids=["B"], top_n=2, propensities=[0.5],
                           interactions=[_interaction("B", funnel_depth=3)])
    policy = model_rank_at_target_rank(2, 1)
    result = evaluate_policy(EvaluationInput(task_records=(record,)), target_policy=policy, target_policy_name="model_rank2_at_rank1")
    assert result.target_policy_name == "model_rank2_at_rank1"


def test_logging_policy_identity_preserved():
    record = _task_record("task_1", {"A": 1.0}, exposed_worker_ids=["A"], policy_id="experimental_v2", propensities=[0.5],
                           interactions=[_interaction("A", funnel_depth=3)])
    result = evaluate_policy(EvaluationInput(task_records=(record,)))
    assert result.logging_policy_ids == frozenset({"experimental_v2"})


def test_logging_policy_ids_distinct_from_target_policy_name():
    """The exposure record's policy_id (logging policy) must never be
    confused with target_policy_name (the policy being evaluated) --
    milestone Part 8."""
    record = _one_supported_task()
    result = evaluate_policy(EvaluationInput(task_records=(record,)))
    assert result.logging_policy_ids == frozenset({"baseline_v1"})
    assert result.target_policy_name != "baseline_v1"
    assert result.target_policy_name == "model_top1_at_rank1"


def test_reward_kind_preserved():
    record = _one_supported_task()
    result = evaluate_policy(EvaluationInput(task_records=(record,)), reward_kind=RewardKind.BOOKING)
    assert result.reward_kind is RewardKind.BOOKING


# ===========================================================================
# 15-16: Model top-1 / alternate target policy
# ===========================================================================

def test_model_top1_target_policy():
    record = _task_record("task_1", {"A": 2.0, "B": 1.0}, exposed_worker_ids=["A"], top_n=2, propensities=[0.5],
                           interactions=[_interaction("A", funnel_depth=3)])
    result = evaluate_policy(EvaluationInput(task_records=(record,)), target_policy=model_top1_at_rank1)
    assert result.ips.task_estimates[0].target_action.worker_id == "A"


def test_alternate_target_policy():
    policy = model_rank_at_target_rank(2, 1)
    record = _task_record("task_1", {"A": 3.0, "B": 2.0, "C": 1.0}, exposed_worker_ids=["B"], top_n=3, propensities=[0.5],
                           interactions=[_interaction("B", funnel_depth=3)])
    result = evaluate_policy(EvaluationInput(task_records=(record,)), target_policy=policy)
    assert result.ips.task_estimates[0].target_action.worker_id == "B"
    assert result.ips.supported_count == 1


# ===========================================================================
# 17-18: IPS/SNIPS numerator/denominator relationship
# ===========================================================================

def test_ips_and_snips_use_identical_numerator():
    record_a = _task_record("task_a", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                             interactions=[_interaction("A", funnel_depth=3)])
    record_b = _task_record("task_b", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.2],
                             interactions=[_interaction("B", funnel_depth=0)])
    result = evaluate_policy(EvaluationInput(task_records=(record_a, record_b)))
    assert result.ips.numerator == pytest.approx(result.snips.numerator)


def test_ips_denominator_differs_from_snips_denominator():
    record_a = _task_record("task_a", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                             interactions=[_interaction("A", funnel_depth=3)])
    record_b = _task_record("task_b", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.1],
                             interactions=[_interaction("B", funnel_depth=3)])
    result = evaluate_policy(EvaluationInput(task_records=(record_a, record_b)))
    assert result.ips.denominator == 2
    assert result.snips.total_weight == pytest.approx(2.0 + 10.0)
    assert result.ips.denominator != pytest.approx(result.snips.total_weight)
    assert result.ips.estimate != pytest.approx(result.snips.estimate)


# ===========================================================================
# 19-20: DR uses same target action / reward extractor as IPS
# ===========================================================================

def test_dr_uses_same_target_action_as_ips():
    record = _task_record("task_1", {"A": 2.0, "B": 1.0}, exposed_worker_ids=["A"], top_n=2, propensities=[0.4],
                           interactions=[_interaction("A", funnel_depth=3)])
    result = evaluate_policy(
        EvaluationInput(task_records=(record,)), reward_model=_ConstantRewardModel(0.1),
        reward_model_feature_frame=_features_for_tasks([("task_1", "A"), ("task_1", "B")]),
    )
    assert result.dr.task_estimates[0].target_action == result.ips.task_estimates[0].target_action


def test_dr_uses_same_reward_extractor_as_ips():
    """DR's observed_reward for a supported task must equal IPS's own
    reward for the identical (task, target worker, BOOKING) triple."""
    record = _task_record("task_1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                           interactions=[_interaction("A", funnel_depth=4, booking_outcome="completed")])
    result = evaluate_policy(
        EvaluationInput(task_records=(record,)), reward_model=_ConstantRewardModel(0.2),
        reward_model_feature_frame=_features_for_tasks([("task_1", "A")]),
    )
    ips_reward = result.ips.task_estimates[0].reward
    dr_reward = result.dr.task_estimates[0].observed_reward
    assert ips_reward == dr_reward == pytest.approx(1.0)


# ===========================================================================
# 21-22: Reward-model prediction supplied explicitly / no training inside
# ===========================================================================

def test_reward_model_prediction_supplied_explicitly_not_recomputed():
    record = _one_supported_task()
    reward_model = _LookupProbeModel({"A": 0.77})
    result = evaluate_policy(
        EvaluationInput(task_records=(record,)), reward_model=reward_model,
        reward_model_feature_frame=_features_for_tasks([("task_1", "A")]),
    )
    assert result.dr.task_estimates[0].model_reward == pytest.approx(0.77)


def test_no_reward_model_training_inside_evaluator():
    record = _one_supported_task()
    reward_model = _ConstantRewardModel(0.3)
    evaluate_policy(
        EvaluationInput(task_records=(record,)), reward_model=reward_model,
        reward_model_feature_frame=_features_for_tasks([("task_1", "A")]),
    )
    assert reward_model.fit_called is False


class _LookupProbeModel:
    def __init__(self, mapping: dict):
        self.mapping = mapping
        self.fit_called = False

    def fit(self, *args, **kwargs):  # pragma: no cover
        self.fit_called = True

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        return np.array([self.mapping[w] for w in features["worker_id"]])


# ===========================================================================
# 23-27: No simulator/feature-reconstruction/hidden-state access -- source
# inspection (mirrors tests/test_ips.py's own convention)
# ===========================================================================

def test_no_simulator_imports():
    imported = _imported_modules(POLICY_EVAL_SOURCE)
    assert not any(m == "simulator" or m.startswith("simulator.") for m in imported)


def test_no_exposure_policy_recomputation_source_inspection():
    source = POLICY_EVAL_SOURCE.read_text()
    for forbidden in ("compute_rank_propensity", "apply_exposure_policy", "generate_exposure"):
        assert forbidden not in source


def test_no_hidden_state_or_suitability_access():
    """Checks actual import SYMBOLS (never the module docstring's prose,
    which legitimately discusses GroundTruth/load_ground_truth to explain
    why oracle evaluation is deferred -- see module docstring section 6)."""
    imported = _imported_modules(POLICY_EVAL_SOURCE)
    forbidden_symbols = {
        "evaluation.funnel_metrics.GroundTruth", "evaluation.funnel_metrics.load_ground_truth",
        "GroundTruth", "load_ground_truth",
    }
    assert imported.isdisjoint(forbidden_symbols)

    for func in (evaluate_policy,):
        import inspect
        source = inspect.getsource(func)
        for forbidden in (
            "true_competence", "true_reliability", "hidden_worker", "hidden_customer",
            "suitability_by_pair", "GroundTruth", "load_ground_truth",
        ):
            assert forbidden not in source


def test_no_feature_reconstruction():
    """This module must never import features.feature_sets/point_in_time
    or build a candidate pool -- it only ever threads an already-built
    feature_frame straight through to compute_dr."""
    imported = _imported_modules(POLICY_EVAL_SOURCE)
    assert not any(m.startswith("features.") for m in imported)
    source = POLICY_EVAL_SOURCE.read_text()
    assert "compute_candidate_pool" not in source
    assert "build_candidate_feature_frame" not in source


# ===========================================================================
# 28: Empty reward model handling
# ===========================================================================

def test_reward_model_none_but_feature_frame_supplied_raises():
    record = _one_supported_task()
    with pytest.raises(ValueError, match="must be supplied together"):
        evaluate_policy(
            EvaluationInput(task_records=(record,)),
            reward_model=None, reward_model_feature_frame=_features_for_tasks([("task_1", "A")]),
        )


def test_reward_model_supplied_but_feature_frame_missing_raises():
    record = _one_supported_task()
    with pytest.raises(ValueError, match="must be supplied together"):
        evaluate_policy(
            EvaluationInput(task_records=(record,)),
            reward_model=_ConstantRewardModel(0.3), reward_model_feature_frame=None,
        )


def test_reward_model_with_non_booking_reward_kind_raises():
    record = _one_supported_task()
    with pytest.raises(ValueError, match="RewardKind.BOOKING"):
        evaluate_policy(
            EvaluationInput(task_records=(record,)), reward_kind=RewardKind.RATING,
            reward_model=_ConstantRewardModel(0.3), reward_model_feature_frame=_features_for_tasks([("task_1", "A")]),
        )


# ===========================================================================
# 29: Unsupported target action
# ===========================================================================

def test_unsupported_target_action_reflected_consistently():
    record = _task_record("task_1", {"A": 2.0, "B": 1.0}, exposed_worker_ids=["B"], top_n=2)
    result = evaluate_policy(
        EvaluationInput(task_records=(record,)), reward_model=_ConstantRewardModel(0.35),
        reward_model_feature_frame=_features_for_tasks([("task_1", "A"), ("task_1", "B")]),
    )
    assert result.ips.unsupported_count == 1
    assert result.snips.unsupported_count == 1
    assert result.dr.unsupported_count == 1
    assert result.dr.task_estimates[0].contribution == pytest.approx(0.35)  # falls back to r_hat


# ===========================================================================
# 30-31: Multiple tasks / unequal task sizes
# ===========================================================================

def test_multiple_tasks():
    record_a = _task_record("task_a", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                             interactions=[_interaction("A", funnel_depth=3)])
    record_b = _task_record("task_b", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.25],
                             interactions=[_interaction("B", funnel_depth=0)])
    result = evaluate_policy(EvaluationInput(task_records=(record_a, record_b)))
    assert result.task_count == 2
    assert result.ips.evaluated_count == 2


def test_unequal_task_sizes():
    record_a = _task_record("task_a", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                             interactions=[_interaction("A", funnel_depth=3)])
    record_b = _task_record("task_b", {"X": 3.0, "Y": 2.0, "Z": 1.0}, exposed_worker_ids=["X", "Y", "Z"], top_n=3,
                             propensities=[0.5, 0.3, 0.2],
                             interactions=[_interaction("X", funnel_depth=4, booking_outcome="completed")])
    result = evaluate_policy(EvaluationInput(task_records=(record_a, record_b)))
    assert result.observed_funnel.counts.candidate_count == 4  # 1 + 3
    assert result.task_count == 2


# ===========================================================================
# 32: Existing estimator tests remain unchanged (regression sanity)
# ===========================================================================

def test_existing_ips_hand_computed_arithmetic_unchanged():
    from evaluation.ips import compute_ips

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


def test_result_fields_are_full_estimator_objects_not_flattened_floats():
    """Part 3: 'Do NOT create a flat dictionary that loses estimator
    decomposition.'"""
    record = _one_supported_task()
    result = evaluate_policy(EvaluationInput(task_records=(record,)))
    assert hasattr(result.ips, "task_estimates")
    assert hasattr(result.snips, "task_estimates")
    assert hasattr(result.observed_funnel, "task_metrics")
    assert hasattr(result.exposure_metrics, "task_metrics")
