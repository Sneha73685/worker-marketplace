"""
Tests for evaluation/funnel_metrics.py's OBSERVED FUNNEL METRICS layer
(Observed Funnel Metrics milestone): FunnelCounts, FunnelRates,
TaskFunnelMetrics, FunnelMetrics, compute_task_funnel_metrics,
compute_observed_funnel_metrics.

Core thesis under test: model ranking != actual exposure != observed
interaction. Every metric here is computed solely from
`CandidateEvaluationRow.exposed`/`interaction` -- never from `model_rank`/
`model_shown`/`model_score`, never from hidden state or ground truth. Rates
with a zero denominator are NaN, never a misleading 0.0. Aggregate rates
are pooled numerator/denominator across tasks, never a mean of per-task
rates.

Per the existing test-suite convention (tests/test_evaluation_input.py),
fixtures are small, local, and self-contained. Two fixture styles are used
deliberately: `_evaluation_input`/`_exposure`/`_interaction`, which build
`TaskEvaluationRecord` through the real `evaluation.harness.
build_task_evaluation_record` pipeline (realistic, and exercises the harness
regression-style); and direct `CandidateEvaluationRow`/`TaskEvaluationRecord`
construction, used only for the malformed-interaction cases this module's
own local validation exists to catch -- states the harness pipeline cannot
produce in the first place (e.g. an interaction on an unexposed candidate),
so they must be hand-built to bypass it.
"""

import math

import numpy as np
import pandas as pd
import pytest

from evaluation.funnel_metrics import (
    FunnelCounts,
    FunnelMetrics,
    FunnelRates,
    GroundTruth,
    TaskFunnelMetrics,
    compute_observed_funnel_metrics,
    compute_task_funnel_metrics,
    load_ground_truth,
)
from evaluation.harness import (
    ActualExposure,
    CandidateEvaluationRow,
    EvaluationInput,
    TaskEvaluationRecord,
    build_evaluation_input,
    build_task_evaluation_record,
    rank_candidates,
)

# ---------------------------------------------------------------------------
# Local, self-contained fixtures (mirrors tests/test_evaluation_input.py)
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
    interaction row shape (module docstring, "no task_id key")."""
    base = dict(
        worker_id=worker_id, rank_position=1, funnel_depth=funnel_depth,
        booking_outcome=None, rating=np.nan,
        viewed_at=pd.NaT, contacted_at=pd.NaT, booked_at=pd.NaT, completed_at=pd.NaT,
    )
    base.update(overrides)
    return base


def _task_record(task_id: str, scores: dict, exposed_worker_ids: list, interactions: list, *, top_n=None) -> TaskEvaluationRecord:
    top_n = top_n if top_n is not None else max(len(scores), 1)
    ranking = _ranking(task_id, scores, top_n)
    exposure = _exposure(task_id, exposed_worker_ids)
    return build_task_evaluation_record(ranking, exposure, interactions)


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
# Empty cases (#1, #2)
# ===========================================================================

def test_empty_evaluation_input_is_valid_and_all_zero_or_nan():
    metrics = compute_observed_funnel_metrics(EvaluationInput(task_records=()))
    assert metrics.task_count == 0
    assert metrics.task_metrics == ()
    assert metrics.counts == FunnelCounts(0, 0, 0, 0, 0, 0, 0, 0, 0.0)
    assert math.isnan(metrics.rates.exposure_rate)
    assert math.isnan(metrics.rates.view_rate_over_exposed)
    assert math.isnan(metrics.rates.mean_rating)


def test_one_task_no_candidates_is_valid():
    record = _record("task_empty", ())
    task_metrics = compute_task_funnel_metrics(record)
    assert task_metrics.task_id == "task_empty"
    assert task_metrics.counts.candidate_count == 0
    assert math.isnan(task_metrics.rates.exposure_rate)


# ===========================================================================
# Candidates with no exposure (#3)
# ===========================================================================

def test_candidates_with_no_exposure():
    record = _task_record("task_1", {"A": 2.0, "B": 1.0}, exposed_worker_ids=[], interactions=[])
    m = compute_task_funnel_metrics(record)
    assert m.counts.candidate_count == 2
    assert m.counts.exposed_count == 0
    assert m.counts.viewed_count == 0
    assert m.rates.exposure_rate == 0.0  # defined: 0/2, not NaN
    assert math.isnan(m.rates.view_rate_over_exposed)  # 0/0 exposed denominator


# ===========================================================================
# Exposure with no interaction (#4)
# ===========================================================================

def test_exposure_with_no_interaction():
    record = _task_record("task_2", {"A": 2.0, "B": 1.0}, exposed_worker_ids=["A"], interactions=[])
    m = compute_task_funnel_metrics(record)
    assert m.counts.exposed_count == 1
    assert m.counts.viewed_count == 0
    assert m.rates.exposure_rate == pytest.approx(0.5)
    assert m.rates.view_rate_over_exposed == 0.0  # 0/1, defined


# ===========================================================================
# Progressive funnel depth (#5-#9)
# ===========================================================================

def test_exposure_view_only():
    interactions = [_interaction("A", funnel_depth=1)]
    record = _task_record("task_3", {"A": 1.0}, exposed_worker_ids=["A"], interactions=interactions)
    m = compute_task_funnel_metrics(record)
    assert (m.counts.viewed_count, m.counts.contacted_count, m.counts.booked_count, m.counts.completed_count) == (1, 0, 0, 0)
    assert m.rates.view_rate_over_exposed == 1.0
    assert math.isnan(m.rates.contact_rate_among_viewed) is False
    assert m.rates.contact_rate_among_viewed == 0.0


def test_exposure_contact():
    interactions = [_interaction("A", funnel_depth=2)]
    record = _task_record("task_4", {"A": 1.0}, exposed_worker_ids=["A"], interactions=interactions)
    m = compute_task_funnel_metrics(record)
    assert (m.counts.viewed_count, m.counts.contacted_count, m.counts.booked_count) == (1, 1, 0)
    assert m.rates.contact_rate_among_viewed == 1.0
    assert m.rates.contact_rate_over_exposed == 1.0
    assert m.rates.booking_rate_among_contacted == 0.0


def test_exposure_booking_not_completed():
    interactions = [_interaction("A", funnel_depth=3, booking_outcome="not_completed")]
    record = _task_record("task_5", {"A": 1.0}, exposed_worker_ids=["A"], interactions=interactions)
    m = compute_task_funnel_metrics(record)
    assert (m.counts.contacted_count, m.counts.booked_count, m.counts.completed_count) == (1, 1, 0)
    assert m.rates.booking_rate_among_contacted == 1.0
    assert m.rates.completion_rate_among_booked == 0.0


def test_exposure_completion():
    interactions = [_interaction("A", funnel_depth=4, booking_outcome="completed", rating=5)]
    record = _task_record("task_6", {"A": 1.0}, exposed_worker_ids=["A"], interactions=interactions)
    m = compute_task_funnel_metrics(record)
    assert m.counts.completed_count == 1
    assert m.rates.completion_rate_among_booked == 1.0
    assert m.rates.completion_rate_over_exposed == 1.0


def test_completion_with_rating():
    interactions = [_interaction("A", funnel_depth=4, booking_outcome="completed", rating=4)]
    record = _task_record("task_7", {"A": 1.0}, exposed_worker_ids=["A"], interactions=interactions)
    m = compute_task_funnel_metrics(record)
    assert m.counts.completed_rating_count == 1
    assert m.rates.mean_rating == pytest.approx(4.0)


def test_completion_without_rating_is_allowed():
    """canonical-architecture.md Section 5: rating is null UNLESS
    booking_outcome == 'completed' -- the converse (completed always has a
    rating) is not locked, so a completed booking with no rating must be
    accepted, not rejected, and must not silently count as a rated 0."""
    interactions = [_interaction("A", funnel_depth=4, booking_outcome="completed", rating=np.nan)]
    record = _task_record("task_8", {"A": 1.0}, exposed_worker_ids=["A"], interactions=interactions)
    m = compute_task_funnel_metrics(record)
    assert m.counts.completed_count == 1
    assert m.counts.completed_rating_count == 0
    assert math.isnan(m.rates.mean_rating)


# ===========================================================================
# Multiple candidates / multiple tasks / unequal sizes (#11-#13)
# ===========================================================================

def test_multiple_candidates_within_one_task():
    interactions = [
        _interaction("B", funnel_depth=1),
        _interaction("C", funnel_depth=2),
        _interaction("D", funnel_depth=4, booking_outcome="completed", rating=3),
    ]
    record = _task_record(
        "task_9", {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0},
        exposed_worker_ids=["B", "C", "D"], interactions=interactions, top_n=4,
    )
    m = compute_task_funnel_metrics(record)
    assert m.counts.candidate_count == 4
    assert m.counts.exposed_count == 3
    assert m.counts.viewed_count == 3  # B, C, D all reached >= view
    assert m.counts.contacted_count == 2  # C, D
    assert m.counts.completed_count == 1  # D
    assert m.counts.completed_rating_count == 1


def test_multiple_tasks_and_unequal_task_sizes():
    record_1 = _task_record(
        "task_10", {"A": 2.0, "B": 1.0},
        exposed_worker_ids=["A", "B"],
        interactions=[_interaction("A", funnel_depth=2), _interaction("B", funnel_depth=0)],
    )
    record_2 = _task_record(
        "task_11", {"X": 3.0, "Y": 2.0, "Z": 1.0},
        exposed_worker_ids=["X"],
        interactions=[_interaction("X", funnel_depth=1)],
    )
    evaluation_input = EvaluationInput(task_records=(record_1, record_2))
    metrics = compute_observed_funnel_metrics(evaluation_input)

    assert metrics.task_count == 2
    assert len(metrics.task_metrics) == 2
    assert metrics.counts.candidate_count == 5  # 2 + 3
    assert metrics.counts.exposed_count == 3  # 2 + 1
    assert metrics.counts.viewed_count == 2  # A and X
    assert metrics.counts.contacted_count == 1  # A only


# ===========================================================================
# Zero-denominator + pooled-vs-mean aggregation (#14, #15)
# ===========================================================================

def test_zero_denominator_rates_are_nan_not_zero():
    record = _task_record("task_12", {"A": 1.0}, exposed_worker_ids=[], interactions=[])
    m = compute_task_funnel_metrics(record)
    for rate in (
        m.rates.view_rate_over_exposed, m.rates.contact_rate_among_viewed,
        m.rates.contact_rate_over_exposed, m.rates.booking_rate_among_contacted,
        m.rates.booking_rate_over_exposed, m.rates.completion_rate_among_booked,
        m.rates.completion_rate_over_exposed, m.rates.mean_rating,
    ):
        assert isinstance(rate, float) and math.isnan(rate)
    # counts stay explicit zeros, never hidden behind the NaN rate
    assert m.counts.exposed_count == 0
    assert m.counts.viewed_count == 0


def test_aggregate_rate_is_pooled_numerator_over_pooled_denominator_not_mean_of_task_rates():
    """task A: 1 contacted / 2 exposed = 0.5. task B: 1 contacted / 1
    exposed = 1.0. Unweighted mean would be 0.75; pooled is 2/3."""
    record_a = _task_record(
        "task_13", {"P": 2.0, "Q": 1.0}, exposed_worker_ids=["P", "Q"],
        interactions=[_interaction("P", funnel_depth=2), _interaction("Q", funnel_depth=0)],
    )
    record_b = _task_record(
        "task_14", {"R": 1.0}, exposed_worker_ids=["R"],
        interactions=[_interaction("R", funnel_depth=2)],
    )
    metrics = compute_observed_funnel_metrics(EvaluationInput(task_records=(record_a, record_b)))

    task_a_rate = [t for t in metrics.task_metrics if t.task_id == "task_13"][0].rates.contact_rate_over_exposed
    task_b_rate = [t for t in metrics.task_metrics if t.task_id == "task_14"][0].rates.contact_rate_over_exposed
    assert task_a_rate == pytest.approx(0.5)
    assert task_b_rate == pytest.approx(1.0)

    unweighted_mean = (task_a_rate + task_b_rate) / 2
    assert metrics.rates.contact_rate_over_exposed == pytest.approx(2.0 / 3.0)
    assert metrics.rates.contact_rate_over_exposed != pytest.approx(unweighted_mean)


# ===========================================================================
# model_shown vs exposed / population rules (#16, #17)
# ===========================================================================

def test_model_shown_count_does_not_redefine_exposure():
    """model top_n=1 shows only A; actual exposure shows only B -- shown
    and exposed must diverge and neither substitutes for the other."""
    record = _task_record(
        "task_15", {"A": 2.0, "B": 1.0}, exposed_worker_ids=["B"], interactions=[], top_n=1,
    )
    m = compute_task_funnel_metrics(record)
    assert m.counts.model_shown_count == 1  # A
    assert m.counts.exposed_count == 1  # B
    rows = {c.worker_id: c for c in record.candidates}
    assert rows["A"].model_shown is True and rows["A"].exposed is False
    assert rows["B"].model_shown is False and rows["B"].exposed is True


def test_unexposed_candidates_remain_in_candidate_population():
    record = _task_record(
        "task_16", {"A": 3.0, "B": 2.0, "C": 1.0}, exposed_worker_ids=["B"], interactions=[], top_n=3,
    )
    m = compute_task_funnel_metrics(record)
    assert m.counts.candidate_count == 3
    assert m.counts.exposed_count == 1


# ===========================================================================
# policy_id preservation (#18)
# ===========================================================================

def test_policy_id_is_preserved_per_task():
    record_1 = _task_record("task_17", {"A": 1.0}, exposed_worker_ids=[], interactions=[])
    ranking_2 = _ranking("task_18", {"X": 1.0}, top_n=1)
    exposure_2 = _exposure("task_18", [], policy_id="policy_v2")
    record_2 = build_task_evaluation_record(ranking_2, exposure_2, [])

    m1 = compute_task_funnel_metrics(record_1)
    m2 = compute_task_funnel_metrics(record_2)
    assert m1.policy_id == "baseline_v1"
    assert m2.policy_id == "policy_v2"


# ===========================================================================
# Malformed / invalid states (#19) -- hand-built to bypass harness-level
# validation, since these are exactly the states the harness pipeline
# cannot produce and this module's own local validation exists to catch.
# ===========================================================================

def test_duplicate_candidate_identity_fails():
    record = _record("task_x", (_row("A"), _row("A")))
    with pytest.raises(ValueError, match="duplicate"):
        compute_task_funnel_metrics(record)


def test_interaction_on_unexposed_candidate_fails():
    record = _record("task_x", (
        _row("A", exposed=False, exposure_rank=None, propensity=None, interaction=_interaction("A", funnel_depth=1)),
    ))
    with pytest.raises(ValueError, match="not exposed"):
        compute_task_funnel_metrics(record)


def test_interaction_worker_id_mismatch_fails():
    record = _record("task_x", (
        _row("A", interaction=_interaction("SOMEONE_ELSE", funnel_depth=1)),
    ))
    with pytest.raises(ValueError, match="does not match"):
        compute_task_funnel_metrics(record)


@pytest.mark.parametrize("bad_depth", [-1, 5, None, "viewed"])
def test_malformed_funnel_depth_fails(bad_depth):
    record = _record("task_x", (
        _row("A", interaction=_interaction("A", funnel_depth=bad_depth)),
    ))
    with pytest.raises(ValueError, match="malformed funnel_depth"):
        compute_task_funnel_metrics(record)


def test_malformed_booking_outcome_fails():
    record = _record("task_x", (
        _row("A", interaction=_interaction("A", funnel_depth=3, booking_outcome="cancelled")),
    ))
    with pytest.raises(ValueError, match="malformed booking_outcome"):
        compute_task_funnel_metrics(record)


def test_booking_outcome_populated_before_funnel_depth_3_fails():
    record = _record("task_x", (
        _row("A", interaction=_interaction("A", funnel_depth=1, booking_outcome="not_completed")),
    ))
    with pytest.raises(ValueError, match="populated only when funnel_depth >= 3"):
        compute_task_funnel_metrics(record)


def test_rating_without_completed_booking_outcome_fails():
    record = _record("task_x", (
        _row("A", interaction=_interaction("A", funnel_depth=3, booking_outcome="not_completed", rating=4)),
    ))
    with pytest.raises(ValueError, match="rating is populated only when"):
        compute_task_funnel_metrics(record)


@pytest.mark.parametrize("bad_rating", [0, 6, -1])
def test_rating_out_of_range_fails(bad_rating):
    record = _record("task_x", (
        _row("A", interaction=_interaction("A", funnel_depth=4, booking_outcome="completed", rating=bad_rating)),
    ))
    with pytest.raises(ValueError, match="malformed rating"):
        compute_task_funnel_metrics(record)


def test_build_evaluation_input_missing_exposure_still_fails_at_harness_level():
    """Regression: funnel_metrics does not weaken or bypass harness-level
    validation for inputs that do go through the real pipeline."""
    ranking_result = rank_candidates(
        pd.DataFrame({"task_id": ["task_x"], "worker_id": ["A"], "score": [1.0]}), top_n=1,
    )
    with pytest.raises(ValueError, match="no ActualExposure supplied"):
        build_evaluation_input(ranking_result, exposures={}, interactions_by_task={})


# ===========================================================================
# Regression against existing behavior (#20)
# ===========================================================================

def test_ground_truth_symbols_are_unchanged_by_this_milestone():
    """GroundTruth/load_ground_truth (the pre-existing part of this module)
    must remain importable and untouched by the new observed-funnel-metrics
    additions."""
    assert GroundTruth.__dataclass_fields__.keys() == {"hidden_workers", "hidden_customers", "suitability_by_pair"}
    assert callable(load_ground_truth)


def test_public_api_surface_present():
    for name in (FunnelCounts, FunnelRates, TaskFunnelMetrics, FunnelMetrics,
                 compute_task_funnel_metrics, compute_observed_funnel_metrics):
        assert name is not None
