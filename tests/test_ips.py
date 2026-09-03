"""
Tests for evaluation/ips.py's ORDINARY (population-normalized) INVERSE
PROPENSITY SCORING estimator AND SELF-NORMALIZED IPS (SNIPS): RewardKind,
extract_reward, TargetAction, TargetPolicy, model_rank_at_target_rank,
model_top1_at_rank1, TaskIPSEstimate, IPSEstimate, SNIPSEstimate,
compute_task_ips, compute_ips, compute_snips.

Core thesis under test (see evaluation/ips.py's own module docstring for
the full reasoning): the evaluation unit is ONE TASK, contributing AT MOST
ONE observation, whose target action is a single (worker, target_rank)
pair derived ONLY from model rank -- never from actual exposure or the
observed reward. "Actual exposure != target policy" for one task does not
invalidate the target policy; it just means that task's indicator is 0.
Candidate-level propensity is not slate propensity: a candidate's own
TaskIPSEstimate never depends on which OTHER candidates share its task.
`estimate = numerator / denominator` (ordinary IPS) is never accidentally
`numerator / total_weight` (SNIPS) -- and conversely, SNIPS's own
`estimate = numerator / total_weight` is never accidentally
`numerator / evaluated_count` (that would be IPS). IPS and SNIPS share the
IDENTICAL target-policy/reward/support/propensity machinery
(`compute_task_ips`); the SNIPS-specific tests below (grouped under their
own banner near the end of this file) exist to prove ONLY the
normalization differs.

Per the existing test-suite convention (tests/test_evaluation_input.py,
tests/test_funnel_metrics.py, tests/test_exposure_metrics.py), fixtures
are small, local, and self-contained. Two fixture styles are used
deliberately: `_task_record`, which builds a `TaskEvaluationRecord` through
the real `evaluation.harness.build_task_evaluation_record` pipeline; and
direct `CandidateEvaluationRow`/`TaskEvaluationRecord` construction
(`_row`/`_record`), used for the malformed/multi-candidate/scientific
cases that need fine control the harness pipeline does not expose (e.g. an
exposed target candidate with an invalid propensity, or several
independently-controlled candidates in one task).
"""

import ast
import inspect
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
    build_task_evaluation_record,
    rank_candidates,
)
from evaluation.ips import (
    IPSEstimate,
    RewardKind,
    SNIPSEstimate,
    TargetAction,
    TaskIPSEstimate,
    compute_ips,
    compute_snips,
    compute_task_ips,
    extract_reward,
    model_rank_at_target_rank,
    model_top1_at_rank1,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
IPS_SOURCE = REPO_ROOT / "evaluation" / "ips.py"

_FORBIDDEN_MODULES = {
    "simulator", "simulator.hidden_state", "simulator.suitability", "simulator.world_builder",
    "simulator.behavior_model", "simulator.replay", "simulator.candidate_filter",
    "simulator.exposure_policy", "simulator.worker_gen", "simulator.customer_gen",
    "simulator.task_gen", "simulator.persistence", "simulator.config_loader",
    "experiments", "models",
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
# Local, self-contained fixtures (mirrors tests/test_exposure_metrics.py)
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
    """Matches simulator.behavior_model.run_cascade's own per-worker
    interaction row shape (no task_id key)."""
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


# ===========================================================================
# Import boundary + no-recomputation source inspection
# ===========================================================================

def test_ips_imports_no_forbidden_modules():
    imported = _imported_modules(IPS_SOURCE)
    hit = imported & _FORBIDDEN_MODULES
    assert not hit, f"evaluation/ips.py imports forbidden module(s): {hit}"


def test_ips_never_recomputes_propensity_or_exposure_policy():
    from evaluation import ips

    for func in (
        ips.compute_task_ips, ips.compute_ips, ips.compute_snips, ips.extract_reward,
        ips.model_rank_at_target_rank, ips._validate_propensity,
    ):
        source = inspect.getsource(func)
        for forbidden in (
            "compute_rank_propensity", "apply_exposure_policy", "generate_exposure",
            "1 - epsilon", "1-epsilon", "heuristic_rank",
        ):
            assert forbidden not in source, f"{func.__name__} source references forbidden term {forbidden!r}"


def test_target_policy_never_reads_exposure_or_interaction_fields():
    """Target policy selection must happen before looking at the observed
    reward or actual exposure (module docstring point 2) -- proven by
    walking the actual AST for attribute ACCESSES (ast.Attribute nodes),
    which the docstring's own prose (which legitimately names these
    fields to explain why they are avoided) can never trip, unlike a raw
    substring search over the whole source text."""
    from evaluation import ips

    source = inspect.getsource(ips.model_rank_at_target_rank)
    tree = ast.parse(source)
    accessed_attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert accessed_attrs.isdisjoint({"exposed", "exposure_rank", "propensity", "interaction"})
    # sanity: the checker actually inspects real attribute access, proven
    # by confirming the attributes it DOES legitimately use are present
    assert accessed_attrs.issuperset({"candidates", "worker_id", "model_rank"})


# ===========================================================================
# 1-2: Empty input / no supported target actions
# ===========================================================================

def test_empty_evaluation_input():
    result = compute_ips(EvaluationInput(task_records=()))
    assert result.evaluated_count == 0
    assert result.denominator == 0
    assert math.isnan(result.estimate)
    assert result.numerator == 0.0
    assert result.task_estimates == ()


def test_no_supported_target_actions():
    """Target action identified but never the observed logging action ->
    denominator is still 1 (the task WAS evaluated), numerator is 0.0
    (defined, not NaN) -- distinct from the empty-input NaN case."""
    record = _task_record("task_1", {"A": 2.0, "B": 1.0}, exposed_worker_ids=["B"], top_n=2)
    result = compute_ips(EvaluationInput(task_records=(record,)))
    assert result.evaluated_count == 1
    assert result.supported_count == 0
    assert result.unsupported_count == 1
    assert result.denominator == 1
    assert result.numerator == 0.0
    assert result.estimate == 0.0


# ===========================================================================
# 3-5: One supported target action, reward 1 / reward 0, known propensity
# ===========================================================================

def test_one_supported_target_action_reward_one():
    record = _task_record(
        "task_2", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.25],
        interactions=[_interaction("A", funnel_depth=3, booking_outcome="not_completed")],
    )
    result = compute_ips(EvaluationInput(task_records=(record,)))
    assert result.supported_count == 1
    assert result.numerator == pytest.approx(1.0 / 0.25)
    assert result.estimate == pytest.approx(4.0)


def test_one_supported_target_action_reward_zero():
    record = _task_record(
        "task_3", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.25],
        interactions=[_interaction("A", funnel_depth=1)],
    )
    result = compute_ips(EvaluationInput(task_records=(record,)))
    assert result.numerator == 0.0
    assert result.estimate == 0.0


def test_known_propensity_case():
    record = _task_record(
        "task_4", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.2],
        interactions=[_interaction("A", funnel_depth=3)],
    )
    task_result = compute_task_ips(record)
    assert task_result.propensity == pytest.approx(0.2)
    assert task_result.weight == pytest.approx(5.0)
    assert task_result.weighted_reward == pytest.approx(5.0)


# ===========================================================================
# 6-7: Multiple target actions, mixed rewards
# ===========================================================================

def test_multiple_target_actions_mixed_rewards():
    record_a = _task_record(
        "task_5", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
        interactions=[_interaction("A", funnel_depth=3)],  # reward 1
    )
    record_b = _task_record(
        "task_6", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.25],
        interactions=[_interaction("B", funnel_depth=0)],  # reward 0
    )
    result = compute_ips(EvaluationInput(task_records=(record_a, record_b)))
    assert result.supported_count == 2
    assert result.numerator == pytest.approx(1.0 / 0.5 + 0.0 / 0.25)
    assert result.denominator == 2
    assert result.estimate == pytest.approx((1.0 / 0.5) / 2)


# ===========================================================================
# 8: Exact hand-computed IPS arithmetic
# ===========================================================================

def test_exact_hand_computed_ips_arithmetic():
    """Three tasks: task A supported, reward 1, propensity 0.5 -> term 2.0.
    task B supported, reward 0, propensity 0.25 -> term 0.0.
    task C unsupported -> term 0.0 (denominator still counts it).
    estimate = (2.0 + 0.0 + 0.0) / 3 = 0.6666..."""
    record_a = _task_record(
        "task_7", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
        interactions=[_interaction("A", funnel_depth=4, booking_outcome="completed")],
    )
    record_b = _task_record(
        "task_8", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.25],
        interactions=[_interaction("B", funnel_depth=2)],
    )
    record_c = _task_record("task_9", {"C": 2.0, "D": 1.0}, exposed_worker_ids=["D"], top_n=2)
    result = compute_ips(EvaluationInput(task_records=(record_a, record_b, record_c)))
    assert result.numerator == pytest.approx(2.0)
    assert result.denominator == 3
    assert result.estimate == pytest.approx(2.0 / 3.0)


# ===========================================================================
# 9-14: Propensity validation
# ===========================================================================

def test_positive_propensity_is_accepted():
    record = _record("task_x", (_row("A", propensity=0.7, interaction=_interaction("A", funnel_depth=3)),))
    result = compute_task_ips(record)
    assert result.propensity == pytest.approx(0.7)


def test_missing_propensity_validation_fails():
    record = _record("task_x", (_row("A", propensity=None, interaction=_interaction("A", funnel_depth=3)),))
    with pytest.raises(ValueError, match="no propensity recorded"):
        compute_task_ips(record)


def test_zero_propensity_validation_fails():
    record = _record("task_x", (_row("A", propensity=0.0, interaction=_interaction("A", funnel_depth=3)),))
    with pytest.raises(ValueError, match="outside the valid range"):
        compute_task_ips(record)


def test_negative_propensity_validation_fails():
    record = _record("task_x", (_row("A", propensity=-0.1, interaction=_interaction("A", funnel_depth=3)),))
    with pytest.raises(ValueError, match="outside the valid range"):
        compute_task_ips(record)


def test_propensity_greater_than_one_validation_fails():
    record = _record("task_x", (_row("A", propensity=1.5, interaction=_interaction("A", funnel_depth=3)),))
    with pytest.raises(ValueError, match="outside the valid range"):
        compute_task_ips(record)


def test_nan_propensity_validation_fails():
    record = _record("task_x", (_row("A", propensity=float("nan"), interaction=_interaction("A", funnel_depth=3)),))
    with pytest.raises(ValueError, match="non-finite propensity"):
        compute_task_ips(record)


# ===========================================================================
# 15: Unsupported target action reporting
# ===========================================================================

def test_unsupported_target_action_is_reported_not_hidden():
    record = _record("task_x", (
        _row("A", model_rank=1, exposed=False, exposure_rank=None, propensity=None),
        _row("B", model_rank=2, exposed=True, exposure_rank=1, propensity=0.6, interaction=_interaction("B", funnel_depth=4)),
    ))
    task_result = compute_task_ips(record)
    assert task_result.target_action == TargetAction(worker_id="A", target_rank=1)
    assert task_result.supported is False
    assert task_result.reward is None
    assert task_result.weighted_reward is None

    aggregate = compute_ips(EvaluationInput(task_records=(record,)))
    assert aggregate.unsupported_count == 1
    assert aggregate.supported_count == 0
    # B's excellent outcome never enters the estimate -- see the "IMPORTANT
    # SCIENTIFIC TEST" section below for the dedicated proof of this.
    assert aggregate.numerator == 0.0


# ===========================================================================
# 16-17: Target policy independence from outcome / exposure
# ===========================================================================

def test_target_policy_does_not_depend_on_observed_outcome():
    base_candidates = (
        _row("A", model_rank=1, exposed=True, exposure_rank=1, propensity=0.5, interaction=None),
        _row("B", model_rank=2, exposed=False, exposure_rank=None, propensity=None),
    )
    record_no_reward = _record("task_x", base_candidates)
    record_big_reward = _record("task_y", (
        _row("A", model_rank=1, exposed=True, exposure_rank=1, propensity=0.5,
             interaction=_interaction("A", funnel_depth=4, booking_outcome="completed", rating=5)),
        _row("B", model_rank=2, exposed=False, exposure_rank=None, propensity=None),
    ))
    action_1 = model_top1_at_rank1(record_no_reward)
    action_2 = model_top1_at_rank1(record_big_reward)
    assert action_1 == action_2 == TargetAction(worker_id="A", target_rank=1)


def test_target_policy_does_not_depend_on_actual_exposure():
    record_exposed = _record("task_x", (
        _row("A", model_rank=1, exposed=True, exposure_rank=1, propensity=0.5),
        _row("B", model_rank=2, exposed=False, exposure_rank=None, propensity=None),
    ))
    record_not_exposed = _record("task_y", (
        _row("A", model_rank=1, exposed=False, exposure_rank=None, propensity=None),
        _row("B", model_rank=2, exposed=True, exposure_rank=1, propensity=0.5),
    ))
    assert model_top1_at_rank1(record_exposed) == model_top1_at_rank1(record_not_exposed) == TargetAction("A", 1)


# ===========================================================================
# 18: Model top-1 versus actual exposure distinction
# ===========================================================================

def test_model_top1_versus_actual_exposure_distinction():
    """Model ranks A first; the logging policy actually exposed B at rank
    1 instead. The target action must still name A (model rank), and must
    be UNsupported (A was not what got logged at rank 1)."""
    record = _task_record("task_10", {"A": 2.0, "B": 1.0}, exposed_worker_ids=["B", "A"], top_n=2)
    task_result = compute_task_ips(record)
    assert task_result.target_action.worker_id == "A"
    assert task_result.supported is False  # A was exposed at rank 2, not rank 1


# ===========================================================================
# 19: Model top-N versus candidate-level action distinction
# ===========================================================================

def test_target_action_is_always_a_single_candidate_never_a_set():
    """A TargetAction names exactly one worker_id and one target_rank --
    there is no slate/set-valued target action anywhere in this API."""
    policy_rank2 = model_rank_at_target_rank(2, 1)
    record = _task_record("task_11", {"A": 3.0, "B": 2.0, "C": 1.0}, exposed_worker_ids=["B"], top_n=3)
    action = policy_rank2(record)
    assert isinstance(action, TargetAction)
    assert isinstance(action.worker_id, str)
    assert isinstance(action.target_rank, int)
    # confirm no dataclass field anywhere claims to represent a slate/set
    import dataclasses
    field_names = {f.name for f in dataclasses.fields(TargetAction)}
    assert field_names == {"worker_id", "target_rank"}


# ===========================================================================
# 20: Multiple candidates within one task
# ===========================================================================

def test_multiple_candidates_within_one_task_only_target_matters():
    record = _record("task_x", (
        _row("A", model_rank=1, exposed=True, exposure_rank=1, propensity=0.4,
             interaction=_interaction("A", funnel_depth=3)),
        _row("B", model_rank=2, exposed=True, exposure_rank=2, propensity=0.9,
             interaction=_interaction("B", funnel_depth=4, booking_outcome="completed", rating=5)),
        _row("C", model_rank=3, exposed=False, exposure_rank=None, propensity=None),
    ))
    result = compute_task_ips(record)
    assert result.target_action.worker_id == "A"
    assert result.reward == pytest.approx(1.0)
    assert result.propensity == pytest.approx(0.4)
    assert result.weighted_reward == pytest.approx(1.0 / 0.4)


# ===========================================================================
# 21-22: Multiple tasks / unequal candidate counts
# ===========================================================================

def test_multiple_tasks_unequal_candidate_counts():
    record_a = _task_record("task_12", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                             interactions=[_interaction("A", funnel_depth=3)])
    record_b = _task_record("task_13", {"X": 3.0, "Y": 2.0, "Z": 1.0}, exposed_worker_ids=["X", "Y", "Z"],
                             top_n=3, propensities=[0.5, 0.3, 0.2],
                             interactions=[_interaction("X", funnel_depth=4, booking_outcome="completed")])
    result = compute_ips(EvaluationInput(task_records=(record_a, record_b)))
    assert result.evaluated_count == 2
    assert result.supported_count == 2
    assert result.numerator == pytest.approx(1.0 / 0.5 + 1.0 / 0.5)


# ===========================================================================
# 23: Aggregate denominator correctness (mix of supported / unsupported /
# reward-undefined)
# ===========================================================================

def test_aggregate_denominator_excludes_only_reward_undefined_supported_tasks():
    supported_defined = _task_record(
        "task_14", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
        interactions=[_interaction("A", funnel_depth=3)],
    )
    supported_reward_undefined = _task_record(
        "task_15", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
        interactions=[],  # exposed at target rank, but no interaction row supplied
    )
    unsupported = _task_record("task_16", {"C": 2.0, "D": 1.0}, exposed_worker_ids=["D"], top_n=2)

    result = compute_ips(EvaluationInput(task_records=(supported_defined, supported_reward_undefined, unsupported)))
    assert result.evaluated_count == 3
    assert result.supported_count == 2
    assert result.unsupported_count == 1
    assert result.reward_undefined_count == 1
    assert result.denominator == 2  # 3 evaluated - 1 reward-undefined
    assert result.estimate == pytest.approx((1.0 / 0.5) / 2)


# ===========================================================================
# 24: No accidental SNIPS normalization
# ===========================================================================

def test_no_accidental_snips_normalization():
    """Two supported tasks with different propensities -> sum(weights) !=
    denominator. estimate must equal numerator/denominator (ordinary IPS),
    never numerator/total_weight (SNIPS)."""
    record_a = _task_record("task_17", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                             interactions=[_interaction("A", funnel_depth=3)])
    record_b = _task_record("task_18", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.1],
                             interactions=[_interaction("B", funnel_depth=3)])
    result = compute_ips(EvaluationInput(task_records=(record_a, record_b)))

    numerator = 1.0 / 0.5 + 1.0 / 0.1
    ips_estimate = numerator / 2
    snips_estimate = numerator / result.total_weight

    assert result.estimate == pytest.approx(ips_estimate)
    assert result.estimate != pytest.approx(snips_estimate)
    assert result.total_weight == pytest.approx(2.0 + 10.0)


# ===========================================================================
# 25: ESS diagnostic -- exact known case
# ===========================================================================

def test_ess_known_case_weights_1_2_3():
    """weights = 1/propensity = [1, 2, 3] -> propensities = [1, 0.5, 1/3].
    ESS = (1+2+3)^2 / (1^2+2^2+3^2) = 36/14."""
    records = [
        _task_record(f"task_ess_{i}", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[p],
                      interactions=[_interaction("A", funnel_depth=3)])
        for i, p in enumerate([1.0, 0.5, 1.0 / 3.0])
    ]
    result = compute_ips(EvaluationInput(task_records=tuple(records)))
    assert result.effective_sample_size == pytest.approx(36.0 / 14.0)


# ===========================================================================
# 26-27: Large inverse propensity weight / zero reward stays zero
# ===========================================================================

def test_large_inverse_propensity_weight_scales_numerator():
    record = _task_record("task_19", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[1e-4],
                           interactions=[_interaction("A", funnel_depth=3)])
    result = compute_ips(EvaluationInput(task_records=(record,)))
    assert result.maximum_weight == pytest.approx(1e4)
    assert result.numerator == pytest.approx(1e4)


def test_zero_reward_remains_zero_even_with_large_weight():
    record = _task_record("task_20", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[1e-4],
                           interactions=[_interaction("A", funnel_depth=0)])
    result = compute_ips(EvaluationInput(task_records=(record,)))
    assert result.numerator == 0.0
    assert result.estimate == 0.0


# ===========================================================================
# 28: Rating reward behavior
# ===========================================================================

def test_rating_reward_defined_only_for_completed_and_rated():
    assert extract_reward(_interaction("A", funnel_depth=4, booking_outcome="completed", rating=4), RewardKind.RATING) == 4.0
    assert extract_reward(_interaction("A", funnel_depth=3, booking_outcome="not_completed"), RewardKind.RATING) is None
    assert extract_reward(_interaction("A", funnel_depth=1), RewardKind.RATING) is None
    assert extract_reward(None, RewardKind.RATING) is None
    # completed but no rating recorded -- still undefined, never coerced to 0
    assert extract_reward(
        _interaction("A", funnel_depth=4, booking_outcome="completed", rating=np.nan), RewardKind.RATING
    ) is None


def test_rating_reward_ips_excludes_undefined_from_denominator():
    completed_rated = _task_record(
        "task_21", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
        interactions=[_interaction("A", funnel_depth=4, booking_outcome="completed", rating=5)],
    )
    completed_not_rated = _task_record(
        "task_22", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
        interactions=[_interaction("B", funnel_depth=4, booking_outcome="completed", rating=np.nan)],
    )
    not_completed = _task_record(
        "task_23", {"C": 1.0}, exposed_worker_ids=["C"], propensities=[0.5],
        interactions=[_interaction("C", funnel_depth=2)],
    )
    result = compute_ips(
        EvaluationInput(task_records=(completed_rated, completed_not_rated, not_completed)),
        reward_kind=RewardKind.RATING,
    )
    assert result.supported_count == 3
    # RATING is undefined whenever booking_outcome != "completed" -- true
    # for BOTH completed_not_rated (completed but no rating recorded) AND
    # not_completed (never reached booking_outcome == "completed" at all).
    assert result.reward_undefined_count == 2
    assert result.denominator == 1  # only completed_rated has a defined rating
    assert result.numerator == pytest.approx(5.0 / 0.5)


# ===========================================================================
# 29-30: Binary booking / completion reward behavior
# ===========================================================================

def test_binary_booking_reward_boundary():
    assert extract_reward(_interaction("A", funnel_depth=2), RewardKind.BOOKING) == 0.0
    assert extract_reward(_interaction("A", funnel_depth=3, booking_outcome="not_completed"), RewardKind.BOOKING) == 1.0
    assert extract_reward(_interaction("A", funnel_depth=4, booking_outcome="completed"), RewardKind.BOOKING) == 1.0
    assert extract_reward(None, RewardKind.BOOKING) is None


def test_binary_completion_reward_boundary():
    assert extract_reward(_interaction("A", funnel_depth=3, booking_outcome="not_completed"), RewardKind.COMPLETION) == 0.0
    assert extract_reward(_interaction("A", funnel_depth=4, booking_outcome="completed"), RewardKind.COMPLETION) == 1.0
    assert extract_reward(None, RewardKind.COMPLETION) is None


# ===========================================================================
# 31: Empty / undefined estimate semantics
# ===========================================================================

def test_estimate_is_nan_when_denominator_is_zero_despite_nonzero_evaluated_count():
    """Every task is supported but reward-undefined -> denominator becomes
    0 even though evaluated_count > 0 -- estimate must be NaN, not 0.0."""
    record = _task_record("task_24", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5], interactions=[])
    result = compute_ips(EvaluationInput(task_records=(record,)))
    assert result.evaluated_count == 1
    assert result.reward_undefined_count == 1
    assert result.denominator == 0
    assert math.isnan(result.estimate)


# ===========================================================================
# 32: Policy ID preservation
# ===========================================================================

def test_policy_id_is_preserved_per_task():
    record = _task_record("task_25", {"A": 1.0}, exposed_worker_ids=["A"], policy_id="policy_v2", propensities=[0.5],
                           interactions=[_interaction("A", funnel_depth=3)])
    result = compute_task_ips(record)
    assert result.policy_id == "policy_v2"


# ===========================================================================
# 33: Existing evaluation behavior remains unchanged
# ===========================================================================

def test_existing_evaluation_input_construction_unaffected():
    ranking = _ranking("task_x", {"A": 2.0, "B": 1.0}, top_n=2)
    exposure = _exposure("task_x", ["B"])
    record = build_task_evaluation_record(ranking, exposure, [])
    rows = {c.worker_id: c for c in record.candidates}
    assert rows["A"].exposed is False and rows["A"].propensity is None
    assert rows["B"].exposed is True and rows["B"].propensity is not None


# ===========================================================================
# IMPORTANT SCIENTIFIC TEST: exposure != target policy does not invalidate
# it; a non-target candidate's outcome must never contribute.
# ===========================================================================

def test_unsupported_task_contributes_zero_and_supported_task_still_uses_its_own_logged_propensity():
    # Task where the target (model top-1) is NOT what the logging policy
    # actually exposed at rank 1 -- unsupported, contributes 0, REGARDLESS
    # of how good the outcome for whoever WAS actually shown at rank 1 was.
    unsupported_task = _record("task_x", (
        _row("A", model_rank=1, exposed=False, exposure_rank=None, propensity=None),
        _row("B", model_rank=2, exposed=True, exposure_rank=1, propensity=0.9,
             interaction=_interaction("B", funnel_depth=4, booking_outcome="completed", rating=5)),
    ))
    # A different task where the SAME target-policy shape (model top-1)
    # WAS actually the observed logging action -- supported, and must use
    # ITS OWN logged propensity, not any value from the unsupported task.
    supported_task = _record("task_y", (
        _row("C", model_rank=1, exposed=True, exposure_rank=1, propensity=0.4,
             interaction=_interaction("C", funnel_depth=3)),
        _row("D", model_rank=2, exposed=False, exposure_rank=None, propensity=None),
    ))

    result = compute_ips(EvaluationInput(task_records=(unsupported_task, supported_task)))

    assert result.unsupported_count == 1
    assert result.supported_count == 1
    # B's completed, 5-star outcome (task_x) never enters the numerator --
    # only C's (task_y) does, weighted by C's own propensity 0.4.
    assert result.numerator == pytest.approx(1.0 / 0.4)
    assert result.denominator == 2
    assert result.estimate == pytest.approx((1.0 / 0.4) / 2)


def test_non_target_candidate_outcome_never_contributes_even_when_target_absent():
    """Even without a competing 'unsupported' framing: a task where the
    target worker isn't in the candidate pool's exposed set at all, but
    ANOTHER exposed candidate has a strong reward -- that reward must not
    leak into the estimate."""
    record = _record("task_z", (
        _row("TARGET", model_rank=1, exposed=False, exposure_rank=None, propensity=None),
        _row("OTHER", model_rank=2, exposed=True, exposure_rank=1, propensity=0.99,
             interaction=_interaction("OTHER", funnel_depth=4, booking_outcome="completed", rating=5)),
    ))
    result = compute_ips(EvaluationInput(task_records=(record,)))
    assert result.numerator == 0.0
    assert result.supported_count == 0


# ===========================================================================
# SLATE WARNING TEST: candidate propensity is not slate propensity
# ===========================================================================

def test_propensity_is_per_candidate_not_per_slate():
    """The target candidate's own worker_id/model_rank/exposure_rank/
    propensity/interaction are identical across two tasks that otherwise
    have a COMPLETELY DIFFERENT set of other exposed/unexposed candidates
    (different count, different worker_ids). compute_task_ips must produce
    an identical result for the target candidate in both cases -- proving
    the estimator only ever reads the ONE matched row, never the
    composition of the rest of the slate, and therefore cannot be
    (mis)interpreted as a whole-slate value estimator."""
    target_row = lambda: _row(  # noqa: E731 -- local, throwaway test fixture
        "TARGET", model_rank=1, exposed=True, exposure_rank=1, propensity=0.3,
        interaction=_interaction("TARGET", funnel_depth=3),
    )

    small_slate = _record("task_small", (
        target_row(),
        _row("X", model_rank=2, exposed=False, exposure_rank=None, propensity=None),
    ))
    large_slate = _record("task_large", (
        target_row(),
        _row("P", model_rank=2, exposed=True, exposure_rank=2, propensity=0.4,
             interaction=_interaction("P", funnel_depth=4, booking_outcome="completed", rating=1)),
        _row("Q", model_rank=3, exposed=True, exposure_rank=3, propensity=0.2, interaction=_interaction("Q", funnel_depth=0)),
        _row("R", model_rank=4, exposed=False, exposure_rank=None, propensity=None),
        _row("S", model_rank=5, exposed=False, exposure_rank=None, propensity=None),
    ))

    result_small = compute_task_ips(small_slate)
    result_large = compute_task_ips(large_slate)

    assert result_small.target_action.worker_id == result_large.target_action.worker_id == "TARGET"
    assert result_small.supported == result_large.supported is True
    assert result_small.reward == result_large.reward == pytest.approx(1.0)
    assert result_small.propensity == result_large.propensity == pytest.approx(0.3)
    assert result_small.weight == result_large.weight == pytest.approx(1.0 / 0.3)
    assert result_small.weighted_reward == result_large.weighted_reward == pytest.approx(1.0 / 0.3)


def test_no_slate_level_api_exists():
    """This module implements only the candidate-level (single worker,
    single rank) estimand -- there is no function, dataclass, or field
    anywhere in evaluation/ips.py claiming to represent a joint top-N slate
    probability."""
    source = IPS_SOURCE.read_text().lower()
    for forbidden_term in ("slate_propensity", "slate_probability", "compute_slate_ips", "joint_propensity"):
        assert forbidden_term not in source


# ===========================================================================
# ===========================================================================
# SNIPS (Self-Normalized IPS) -- grouped separately below.
#
# Core rule under test throughout this section: SNIPS reuses IDENTICAL
# target-policy/reward/support/propensity machinery (compute_task_ips) --
# the ONLY difference from IPS is dividing by total_weight (Sum I_q/pi_q
# over supported, reward-defined tasks) instead of the population count.
# ===========================================================================
# ===========================================================================


# ===========================================================================
# CRITICAL: IPS vs SNIPS produce different values on a deterministic example
# ===========================================================================

def test_ips_and_snips_differ_on_a_hand_computed_example():
    """task A: reward=1, propensity=1 -> weight 1, weighted_reward 1.
    task B: reward=0, propensity=0.5 -> weight 2, weighted_reward 0.
    IPS numerator = 1 + 0 = 1; IPS denominator = 2 -> IPS = 0.5.
    SNIPS numerator = 1 (identical); total_weight = 1 + 2 = 3 -> SNIPS = 1/3."""
    task_a = _task_record("task_a", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[1.0],
                           interactions=[_interaction("A", funnel_depth=3)])
    task_b = _task_record("task_b", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
                           interactions=[_interaction("B", funnel_depth=1)])
    evaluation_input = EvaluationInput(task_records=(task_a, task_b))

    ips_result = compute_ips(evaluation_input)
    snips_result = compute_snips(evaluation_input)

    assert ips_result.numerator == pytest.approx(1.0)
    assert ips_result.denominator == 2
    assert ips_result.estimate == pytest.approx(0.5)

    assert snips_result.numerator == pytest.approx(1.0)
    assert snips_result.total_weight == pytest.approx(3.0)
    assert snips_result.estimate == pytest.approx(1.0 / 3.0)

    assert ips_result.estimate != pytest.approx(snips_result.estimate)
    # the numerators are the exact same quantity, by construction
    assert ips_result.numerator == pytest.approx(snips_result.numerator)


# ===========================================================================
# CRITICAL: SNIPS does not use the IPS population denominator
# ===========================================================================

def test_snips_does_not_use_ips_population_denominator():
    """Three supported tasks with unequal propensities -> total_weight !=
    evaluated_count, and numerator != IPS_denominator * SNIPS_estimate in
    general. SNIPS must use total inverse-propensity weight, not the task
    count."""
    tasks = [
        _task_record(f"task_snips_denom_{i}", {"W": 1.0}, exposed_worker_ids=["W"], propensities=[p],
                      interactions=[_interaction("W", funnel_depth=3)])
        for i, p in enumerate([0.2, 0.4, 0.8])
    ]
    evaluation_input = EvaluationInput(task_records=tuple(tasks))

    ips_result = compute_ips(evaluation_input)
    snips_result = compute_snips(evaluation_input)

    numerator = 1.0 / 0.2 + 1.0 / 0.4 + 1.0 / 0.8
    total_weight = 1 / 0.2 + 1 / 0.4 + 1 / 0.8
    assert ips_result.denominator == 3
    assert numerator != pytest.approx(ips_result.denominator * snips_result.estimate)

    assert snips_result.total_weight == pytest.approx(total_weight)
    assert snips_result.estimate == pytest.approx(numerator / total_weight)
    # explicitly not numerator / evaluated_count (that would be IPS)
    assert snips_result.estimate != pytest.approx(numerator / snips_result.evaluated_count)
    assert snips_result.estimate == pytest.approx(ips_result.numerator / snips_result.total_weight)


# ===========================================================================
# CRITICAL: IPS regression -- IPS still uses the population denominator,
# never total_weight, after adding SNIPS
# ===========================================================================

def test_ips_still_uses_population_denominator_not_total_weight_after_snips_added():
    task_a = _task_record("task_reg_a", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                           interactions=[_interaction("A", funnel_depth=3)])
    task_b = _task_record("task_reg_b", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.1],
                           interactions=[_interaction("B", funnel_depth=3)])
    evaluation_input = EvaluationInput(task_records=(task_a, task_b))

    ips_result = compute_ips(evaluation_input)
    numerator = 1.0 / 0.5 + 1.0 / 0.1
    assert ips_result.numerator == pytest.approx(numerator)
    assert ips_result.denominator == 2
    assert ips_result.estimate == pytest.approx(numerator / 2)
    assert ips_result.estimate != pytest.approx(numerator / ips_result.total_weight)


# ===========================================================================
# 1-2: Empty input / no supported target actions -> both are NaN for SNIPS
# (unlike IPS, where "no supported" still gives a defined 0.0)
# ===========================================================================

def test_snips_empty_evaluation_input():
    result = compute_snips(EvaluationInput(task_records=()))
    assert result.evaluated_count == 0
    assert result.total_weight == 0.0
    assert math.isnan(result.estimate)


def test_snips_no_supported_target_actions_is_nan_unlike_ips_zero():
    """IPS's 'no supported target actions' case yields a DEFINED 0.0
    (denominator is the population count, still nonzero). SNIPS's
    denominator (total_weight) has no terms at all in that case -> NaN."""
    record = _task_record("task_ns", {"A": 2.0, "B": 1.0}, exposed_worker_ids=["B"], top_n=2)
    evaluation_input = EvaluationInput(task_records=(record,))

    ips_result = compute_ips(evaluation_input)
    snips_result = compute_snips(evaluation_input)

    assert ips_result.estimate == 0.0
    assert snips_result.total_weight == 0.0
    assert math.isnan(snips_result.estimate)


# ===========================================================================
# 3-4: One supported target action, reward 1 / reward 0
# ===========================================================================

def test_snips_one_supported_reward_one_self_normalizes_to_the_reward_itself():
    """With exactly one contributing observation, SNIPS reduces to the raw
    reward: (r/pi) / (1/pi) == r, regardless of pi -- a useful sanity
    property distinct from IPS, which would instead divide by the
    population count."""
    record = _task_record("task_s1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.13],
                           interactions=[_interaction("A", funnel_depth=3)])
    result = compute_snips(EvaluationInput(task_records=(record,)))
    assert result.estimate == pytest.approx(1.0)


def test_snips_one_supported_reward_zero():
    record = _task_record("task_s0", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.13],
                           interactions=[_interaction("A", funnel_depth=1)])
    result = compute_snips(EvaluationInput(task_records=(record,)))
    assert result.numerator == 0.0
    assert result.total_weight == pytest.approx(1.0 / 0.13)
    assert result.estimate == 0.0


# ===========================================================================
# 5-6: Multiple supported tasks / unsupported mixed with supported
# ===========================================================================

def test_snips_multiple_supported_tasks_is_a_weighted_average_of_rewards():
    """SNIPS with only-binary rewards is exactly the propensity-weighted
    average of the observed rewards among contributing tasks."""
    record_1 = _task_record("task_m1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                             interactions=[_interaction("A", funnel_depth=3)])  # reward 1, weight 2
    record_2 = _task_record("task_m2", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.25],
                             interactions=[_interaction("B", funnel_depth=0)])  # reward 0, weight 4
    result = compute_snips(EvaluationInput(task_records=(record_1, record_2)))
    expected = (1.0 * 2.0 + 0.0 * 4.0) / (2.0 + 4.0)
    assert result.estimate == pytest.approx(expected)


def test_snips_unsupported_tasks_contribute_nothing_to_total_weight_or_numerator():
    supported = _task_record("task_us_sup", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                              interactions=[_interaction("A", funnel_depth=3)])
    unsupported = _task_record("task_us_unsup", {"C": 2.0, "D": 1.0}, exposed_worker_ids=["D"], top_n=2)
    result = compute_snips(EvaluationInput(task_records=(supported, unsupported)))
    assert result.evaluated_count == 2
    assert result.unsupported_count == 1
    assert result.total_weight == pytest.approx(2.0)  # only the supported task's weight
    assert result.estimate == pytest.approx(1.0)  # same as the single-supported-task case


# ===========================================================================
# 7-8: Undefined-reward tasks / all rewards undefined
# ===========================================================================

def test_snips_reward_undefined_task_excluded_from_total_weight_and_numerator():
    supported_defined = _task_record("task_ud_def", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                                      interactions=[_interaction("A", funnel_depth=3)])
    supported_undefined = _task_record("task_ud_undef", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.9],
                                        interactions=[])  # exposed at target rank, no interaction row
    result = compute_snips(EvaluationInput(task_records=(supported_defined, supported_undefined)))
    assert result.reward_undefined_count == 1
    assert result.total_weight == pytest.approx(2.0)  # 1/0.5 only -- NOT 1/0.5 + 1/0.9
    assert result.estimate == pytest.approx(1.0)


def test_snips_all_rewards_undefined_is_nan():
    record = _task_record("task_all_undef", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5], interactions=[])
    result = compute_snips(EvaluationInput(task_records=(record,)))
    assert result.supported_count == 1
    assert result.reward_undefined_count == 1
    assert result.total_weight == 0.0
    assert math.isnan(result.estimate)


# ===========================================================================
# 9-13: Propensity validation (reused from compute_task_ips, exercised via
# compute_snips)
# ===========================================================================

def test_snips_missing_propensity_validation_fails():
    record = _record("task_x", (_row("A", propensity=None, interaction=_interaction("A", funnel_depth=3)),))
    with pytest.raises(ValueError, match="no propensity recorded"):
        compute_snips(EvaluationInput(task_records=(record,)))


def test_snips_zero_propensity_validation_fails():
    record = _record("task_x", (_row("A", propensity=0.0, interaction=_interaction("A", funnel_depth=3)),))
    with pytest.raises(ValueError, match="outside the valid range"):
        compute_snips(EvaluationInput(task_records=(record,)))


def test_snips_negative_propensity_validation_fails():
    record = _record("task_x", (_row("A", propensity=-0.2, interaction=_interaction("A", funnel_depth=3)),))
    with pytest.raises(ValueError, match="outside the valid range"):
        compute_snips(EvaluationInput(task_records=(record,)))


def test_snips_propensity_greater_than_one_validation_fails():
    record = _record("task_x", (_row("A", propensity=2.0, interaction=_interaction("A", funnel_depth=3)),))
    with pytest.raises(ValueError, match="outside the valid range"):
        compute_snips(EvaluationInput(task_records=(record,)))


def test_snips_nan_propensity_validation_fails():
    record = _record("task_x", (_row("A", propensity=float("nan"), interaction=_interaction("A", funnel_depth=3)),))
    with pytest.raises(ValueError, match="non-finite propensity"):
        compute_snips(EvaluationInput(task_records=(record,)))


# ===========================================================================
# 14: Very small propensity -- SNIPS stays bounded, unlike IPS
# ===========================================================================

def test_snips_very_small_propensity_stays_bounded_unlike_ips():
    record = _task_record("task_tiny", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[1e-6],
                           interactions=[_interaction("A", funnel_depth=3)])
    evaluation_input = EvaluationInput(task_records=(record,))
    ips_result = compute_ips(evaluation_input)
    snips_result = compute_snips(evaluation_input)

    assert ips_result.estimate == pytest.approx(1e6)  # blows up: numerator / 1 task
    assert snips_result.estimate == pytest.approx(1.0)  # self-normalizes back to the raw reward


# ===========================================================================
# 15-16: Unequal candidate counts / multiple candidates in one task
# ===========================================================================

def test_snips_multiple_tasks_unequal_candidate_counts():
    record_a = _task_record("task_uc_a", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                             interactions=[_interaction("A", funnel_depth=3)])
    record_b = _task_record("task_uc_b", {"X": 3.0, "Y": 2.0, "Z": 1.0}, exposed_worker_ids=["X", "Y", "Z"],
                             top_n=3, propensities=[0.5, 0.3, 0.2],
                             interactions=[_interaction("X", funnel_depth=4, booking_outcome="completed")])
    result = compute_snips(EvaluationInput(task_records=(record_a, record_b)))
    assert result.evaluated_count == 2
    assert result.total_weight == pytest.approx(2.0 + 2.0)


def test_snips_multiple_candidates_within_one_task_only_target_matters():
    record = _record("task_x", (
        _row("A", model_rank=1, exposed=True, exposure_rank=1, propensity=0.4,
             interaction=_interaction("A", funnel_depth=3)),
        _row("B", model_rank=2, exposed=True, exposure_rank=2, propensity=0.9,
             interaction=_interaction("B", funnel_depth=4, booking_outcome="completed", rating=5)),
        _row("C", model_rank=3, exposed=False, exposure_rank=None, propensity=None),
    ))
    result = compute_snips(EvaluationInput(task_records=(record,)))
    assert result.total_weight == pytest.approx(1.0 / 0.4)  # B's weight never enters
    assert result.estimate == pytest.approx(1.0)


# ===========================================================================
# 17-19: Target action vs actual exposure / model top-1 / general policy
# ===========================================================================

def test_snips_target_action_differs_from_actual_exposure():
    record = _task_record("task_diff", {"A": 2.0, "B": 1.0}, exposed_worker_ids=["B", "A"], top_n=2)
    task_result = compute_task_ips(record)  # shared machinery -- identical to what compute_snips uses
    assert task_result.target_action.worker_id == "A"
    assert task_result.supported is False

    result = compute_snips(EvaluationInput(task_records=(record,)))
    assert result.unsupported_count == 1
    assert result.total_weight == 0.0
    assert math.isnan(result.estimate)


def test_snips_default_target_policy_is_model_top1_at_rank1():
    record = _task_record("task_top1", {"A": 2.0, "B": 1.0}, exposed_worker_ids=["A"], top_n=2, propensities=[0.5],
                           interactions=[_interaction("A", funnel_depth=3)])
    result = compute_snips(EvaluationInput(task_records=(record,)))
    assert result.task_estimates[0].target_action == TargetAction(worker_id="A", target_rank=1)
    assert result.estimate == pytest.approx(1.0)


def test_snips_general_model_rank_at_target_rank_policy():
    """target policy: 'would the model's #2 pick have been shown at
    logging rank 1?'"""
    policy = model_rank_at_target_rank(2, 1)
    record = _task_record("task_gen", {"A": 3.0, "B": 2.0, "C": 1.0}, exposed_worker_ids=["B"], top_n=3,
                           propensities=[0.5], interactions=[_interaction("B", funnel_depth=3)])
    result = compute_snips(EvaluationInput(task_records=(record,)), target_policy=policy)
    assert result.task_estimates[0].target_action == TargetAction(worker_id="B", target_rank=1)
    assert result.estimate == pytest.approx(1.0)


# ===========================================================================
# 20-22: Rating / booking / completion reward with SNIPS
# ===========================================================================

def test_snips_rating_reward():
    completed_rated = _task_record("task_r1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                                    interactions=[_interaction("A", funnel_depth=4, booking_outcome="completed", rating=4)])
    completed_not_rated = _task_record("task_r2", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.5],
                                        interactions=[_interaction("B", funnel_depth=4, booking_outcome="completed", rating=np.nan)])
    result = compute_snips(EvaluationInput(task_records=(completed_rated, completed_not_rated)), reward_kind=RewardKind.RATING)
    assert result.reward_undefined_count == 1
    assert result.total_weight == pytest.approx(2.0)  # only the rated task's weight
    assert result.estimate == pytest.approx(4.0)


def test_snips_booking_reward():
    record = _task_record("task_book", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                           interactions=[_interaction("A", funnel_depth=3, booking_outcome="not_completed")])
    result = compute_snips(EvaluationInput(task_records=(record,)), reward_kind=RewardKind.BOOKING)
    assert result.estimate == pytest.approx(1.0)


def test_snips_completion_reward():
    booked_not_completed = _task_record("task_comp1", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                                         interactions=[_interaction("A", funnel_depth=3, booking_outcome="not_completed")])
    result = compute_snips(EvaluationInput(task_records=(booked_not_completed,)), reward_kind=RewardKind.COMPLETION)
    assert result.estimate == pytest.approx(0.0)


# ===========================================================================
# 23-24: Target policy independence from observed outcome / exposure
# (shared machinery -- proven once for both estimators via
# test_target_policy_does_not_depend_on_observed_outcome/actual_exposure
# above; re-affirmed here at the compute_snips level)
# ===========================================================================

def test_snips_target_policy_independent_of_outcome_and_exposure():
    record_a = _record("task_ia", (
        _row("A", model_rank=1, exposed=True, exposure_rank=1, propensity=0.5,
             interaction=_interaction("A", funnel_depth=4, booking_outcome="completed", rating=5)),
        _row("B", model_rank=2, exposed=False, exposure_rank=None, propensity=None),
    ))
    record_b = _record("task_ib", (
        _row("A", model_rank=1, exposed=False, exposure_rank=None, propensity=None),
        _row("B", model_rank=2, exposed=True, exposure_rank=1, propensity=0.5),
    ))
    assert model_top1_at_rank1(record_a) == model_top1_at_rank1(record_b) == TargetAction("A", 1)


# ===========================================================================
# 25: Candidate-level propensity is not slate propensity, for SNIPS too
# ===========================================================================

def test_snips_propensity_is_per_candidate_not_per_slate():
    target_row = lambda: _row(  # noqa: E731
        "TARGET", model_rank=1, exposed=True, exposure_rank=1, propensity=0.3,
        interaction=_interaction("TARGET", funnel_depth=3),
    )
    small_slate = _record("task_snips_small", (target_row(), _row("X", model_rank=2, exposed=False, exposure_rank=None, propensity=None)))
    large_slate = _record("task_snips_large", (
        target_row(),
        _row("P", model_rank=2, exposed=True, exposure_rank=2, propensity=0.4, interaction=_interaction("P", funnel_depth=4, booking_outcome="completed")),
        _row("Q", model_rank=3, exposed=True, exposure_rank=3, propensity=0.2, interaction=_interaction("Q", funnel_depth=0)),
    ))
    small_result = compute_snips(EvaluationInput(task_records=(small_slate,)))
    large_result = compute_snips(EvaluationInput(task_records=(large_slate,)))
    assert small_result.estimate == large_result.estimate == pytest.approx(1.0)
    assert small_result.total_weight == large_result.total_weight == pytest.approx(1.0 / 0.3)


# ===========================================================================
# 26: Zero denominator (total_weight) returns NaN -- already covered by
# several tests above; one more explicit, minimal case.
# ===========================================================================

def test_snips_zero_total_weight_returns_nan_never_zero():
    result = compute_snips(EvaluationInput(task_records=()))
    assert result.total_weight == 0.0
    assert math.isnan(result.estimate)
    assert result.estimate != 0.0  # NaN != 0.0 is True in Python; assert explicitly, not vacuously


# ===========================================================================
# 27: SNIPS normalization differs from IPS (dedicated field-level check)
# ===========================================================================

def test_snips_estimate_field_and_ips_estimate_field_come_from_different_formulas():
    record_a = _task_record("task_diffnorm_a", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                             interactions=[_interaction("A", funnel_depth=3)])
    record_b = _task_record("task_diffnorm_b", {"B": 1.0}, exposed_worker_ids=["B"], propensities=[0.9],
                             interactions=[_interaction("B", funnel_depth=3)])
    evaluation_input = EvaluationInput(task_records=(record_a, record_b))
    ips_result = compute_ips(evaluation_input)
    snips_result = compute_snips(evaluation_input)

    assert not hasattr(snips_result, "denominator")  # SNIPS never exposes an ambiguous "denominator" field
    assert ips_result.numerator == pytest.approx(snips_result.numerator)
    assert ips_result.estimate == pytest.approx(ips_result.numerator / ips_result.denominator)
    assert snips_result.estimate == pytest.approx(snips_result.numerator / snips_result.total_weight)
    assert ips_result.estimate != pytest.approx(snips_result.estimate)


# ===========================================================================
# 28: Existing IPS remains unchanged (broad regression sanity)
# ===========================================================================

def test_snips_addition_does_not_change_ips_hand_computed_arithmetic():
    """Re-run the exact IPS hand-computed example from earlier in this file
    to confirm the internal refactor (shared _pool_task_estimates) changed
    nothing about IPS's own output."""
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
# WEIGHT TESTS 1-9
# ===========================================================================

@pytest.mark.parametrize("propensity,expected_weight", [(1.0, 1.0), (0.5, 2.0), (0.25, 4.0)])
def test_weight_is_inverse_propensity(propensity, expected_weight):
    record = _task_record("task_w", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[propensity],
                           interactions=[_interaction("A", funnel_depth=3)])
    task_result = compute_task_ips(record)
    assert task_result.weight == pytest.approx(expected_weight)


def test_mixed_weights_sum_correctly_in_snips_total_weight():
    records = [
        _task_record(f"task_mixed_{i}", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[p],
                      interactions=[_interaction("A", funnel_depth=3)])
        for i, p in enumerate([1.0, 0.5, 0.25])
    ]
    result = compute_snips(EvaluationInput(task_records=tuple(records)))
    assert result.total_weight == pytest.approx(1.0 + 2.0 + 4.0)


def test_large_inverse_propensity_weight_in_snips():
    record = _task_record("task_large_w", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[1e-5],
                           interactions=[_interaction("A", funnel_depth=3)])
    result = compute_snips(EvaluationInput(task_records=(record,)))
    assert result.maximum_weight == pytest.approx(1e5)


def test_reward_zero_with_large_weight_remains_weighted_reward_zero():
    record = _task_record("task_zero_large_w", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[1e-5],
                           interactions=[_interaction("A", funnel_depth=0)])
    task_result = compute_task_ips(record)
    assert task_result.weight == pytest.approx(1e5)
    assert task_result.weighted_reward == pytest.approx(0.0)
    result = compute_snips(EvaluationInput(task_records=(record,)))
    assert result.numerator == pytest.approx(0.0)
    assert result.estimate == pytest.approx(0.0)


def test_total_weight_is_exactly_the_sum_of_inverse_propensities():
    propensities = [0.5, 0.2, 0.1]
    records = [
        _task_record(f"task_tw_{i}", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[p],
                      interactions=[_interaction("A", funnel_depth=3)])
        for i, p in enumerate(propensities)
    ]
    result = compute_snips(EvaluationInput(task_records=tuple(records)))
    assert result.total_weight == pytest.approx(sum(1.0 / p for p in propensities))


def test_maximum_weight_is_the_largest_inverse_propensity():
    propensities = [0.5, 0.2, 0.9]
    records = [
        _task_record(f"task_mw_{i}", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[p],
                      interactions=[_interaction("A", funnel_depth=3)])
        for i, p in enumerate(propensities)
    ]
    result = compute_snips(EvaluationInput(task_records=tuple(records)))
    assert result.maximum_weight == pytest.approx(max(1.0 / p for p in propensities))


def test_snips_ess_matches_ips_ess_known_case_weights_1_2_3():
    """weights = 1/propensity = [1, 2, 3] -> ESS = 36/14, identical
    diagnostic convention to IPS's own effective_sample_size."""
    records = [
        _task_record(f"task_snips_ess_{i}", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[p],
                      interactions=[_interaction("A", funnel_depth=3)])
        for i, p in enumerate([1.0, 0.5, 1.0 / 3.0])
    ]
    evaluation_input = EvaluationInput(task_records=tuple(records))
    ips_result = compute_ips(evaluation_input)
    snips_result = compute_snips(evaluation_input)
    assert snips_result.effective_sample_size == pytest.approx(36.0 / 14.0)
    assert snips_result.effective_sample_size == pytest.approx(ips_result.effective_sample_size)


# ===========================================================================
# Positive-propensity / zero-or-missing diagnostics parity with IPS
# ===========================================================================

def test_snips_positive_and_zero_or_missing_propensity_diagnostics():
    record = _task_record("task_diag", {"A": 1.0}, exposed_worker_ids=["A"], propensities=[0.5],
                           interactions=[_interaction("A", funnel_depth=3)])
    result = compute_snips(EvaluationInput(task_records=(record,)))
    assert result.positive_propensity_count == result.supported_count == 1
    assert result.zero_or_missing_propensity_count == 0
