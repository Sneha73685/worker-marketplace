"""
Tests for evaluation/harness.py's evaluation-input alignment seam:
CandidateEvaluationRow, TaskEvaluationRecord, EvaluationInput,
build_task_evaluation_record, build_evaluation_input.

Core thesis under test (the milestone's own "final research-semantics
check"): the evaluation harness can align model ranking, actual exposure,
propensity, and observed behavior by (task_id, worker_id), while
preserving unexposed candidates and without allowing hidden truth to enter
the recommender pipeline -- and the four stages (model full ranking, model
shown ranking, actual exposure, observed interaction) never collapse into
each other.

Per the existing test-suite convention, fixtures are small, local, and
self-contained.
"""

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.harness import (
    ActualExposure,
    CandidateEvaluationRow,
    EvaluationInput,
    RankedCandidate,
    RankingResult,
    TaskEvaluationRecord,
    TaskRanking,
    build_evaluation_input,
    build_task_evaluation_record,
    rank_candidates,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
HARNESS_SOURCE = REPO_ROOT / "evaluation" / "harness.py"

_FORBIDDEN_MODULES = {
    "simulator", "simulator.hidden_state", "simulator.suitability", "simulator.world_builder",
    "simulator.behavior_model", "simulator.replay", "simulator.candidate_filter",
    "simulator.exposure_policy", "simulator.worker_gen", "simulator.customer_gen",
    "simulator.task_gen", "simulator.persistence", "simulator.config_loader",
    "models", "experiments",
}

EXPOSURE_COLUMNS = ("task_id", "worker_id", "rank_position", "propensity", "policy_id")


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
# Local, self-contained fixtures
# ---------------------------------------------------------------------------

def _ranking(task_id: str, scores: dict, top_n: int) -> TaskRanking:
    """scores: {worker_id: score}. Uses the REAL rank_candidates for
    realistic score/rank pairing rather than hand-building RankedCandidate
    tuples."""
    frame = pd.DataFrame({
        "task_id": [task_id] * len(scores),
        "worker_id": list(scores.keys()),
        "score": list(scores.values()),
    })
    return rank_candidates(frame, top_n=top_n).task_rankings[0]


def _exposure(task_id: str, exposed_worker_ids: list, *, policy_id="baseline_v1", propensities=None) -> ActualExposure:
    n = len(exposed_worker_ids)
    if propensities is None:
        propensities = [round(1.0 / (i + 2), 4) for i in range(n)]  # distinct, plausible values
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


def _row_by_worker(record: TaskEvaluationRecord) -> dict:
    return {row.worker_id: row for row in record.candidates}


# ===========================================================================
# PART 37 (mandatory): the complete alignment scenario
# ===========================================================================

def test_complete_alignment_distinguishes_ranked_exposed_and_interacted():
    """W(q)=[A,B,C,D]; model full=A,B,C,D (scores 4,3,2,1); model shown
    (top_n=2)=A,B; actual exposure=B,D; B contacted, D no deeper action."""
    ranking = _ranking("task_000001", {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0}, top_n=2)
    exposure = _exposure("task_000001", ["B", "D"])
    interactions = [
        _interaction("B", funnel_depth=2, contacted_at=pd.Timestamp("2024-01-01")),
        _interaction("D", funnel_depth=0),
    ]

    record = build_task_evaluation_record(ranking, exposure, interactions)
    rows = _row_by_worker(record)

    assert rows["A"].model_rank == 1
    assert rows["A"].model_shown is True
    assert rows["A"].exposed is False
    assert rows["A"].exposure_rank is None
    assert rows["A"].propensity is None
    assert rows["A"].interaction is None

    assert rows["B"].model_rank == 2
    assert rows["B"].model_shown is True
    assert rows["B"].exposed is True
    assert rows["B"].exposure_rank == 1
    assert rows["B"].propensity == pytest.approx(exposure.exposure_records.set_index("worker_id").loc["B", "propensity"])
    assert rows["B"].interaction["funnel_depth"] == 2

    assert rows["C"].model_rank == 3
    assert rows["C"].model_shown is False
    assert rows["C"].exposed is False
    assert rows["C"].propensity is None
    assert rows["C"].interaction is None

    assert rows["D"].model_rank == 4
    assert rows["D"].model_shown is False
    assert rows["D"].exposed is True
    assert rows["D"].exposure_rank == 2
    assert rows["D"].propensity == pytest.approx(exposure.exposure_records.set_index("worker_id").loc["D", "propensity"])
    assert rows["D"].interaction["funnel_depth"] == 0

    # every model-ranked candidate survives -- no data loss
    assert {c.worker_id for c in record.candidates} == {"A", "B", "C", "D"}


# ===========================================================================
# PART 38: model top-N / exposure divergence
# ===========================================================================

def test_model_topn_and_actual_exposure_can_diverge_completely():
    ranking = _ranking("task_000002", {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0}, top_n=2)
    exposure = _exposure("task_000002", ["C", "D"])  # deliberately NOT the model's top-2
    interactions = []

    record = build_task_evaluation_record(ranking, exposure, interactions)
    rows = _row_by_worker(record)

    assert rows["A"].model_shown is True and rows["A"].exposed is False
    assert rows["B"].model_shown is True and rows["B"].exposed is False
    assert rows["C"].model_shown is False and rows["C"].exposed is True
    assert rows["D"].model_shown is False and rows["D"].exposed is True

    worker_ids = [c.worker_id for c in record.candidates]
    assert len(worker_ids) == len(set(worker_ids))  # no duplication
    assert set(worker_ids) == {"A", "B", "C", "D"}


# ===========================================================================
# PART 39: unexposed vs exposed-no-interaction
# ===========================================================================

def test_unexposed_is_distinguishable_from_exposed_but_no_interaction():
    ranking = _ranking("task_000003", {"A": 2.0, "B": 1.0}, top_n=2)
    exposure = _exposure("task_000003", ["B"])  # only B exposed
    interactions = [_interaction("B", funnel_depth=0)]  # exposed, examined/whatever, nothing deeper

    record = build_task_evaluation_record(ranking, exposure, interactions)
    rows = _row_by_worker(record)

    assert rows["A"].exposed is False
    assert rows["A"].interaction is None
    assert rows["B"].exposed is True
    assert rows["B"].interaction is not None
    assert rows["B"].interaction["funnel_depth"] == 0
    # both have "no deeper interaction" in a loose sense, but the STATES differ
    assert rows["A"].exposed != rows["B"].exposed


# ===========================================================================
# PART 40: propensity preservation
# ===========================================================================

def test_propensity_is_copied_verbatim_never_recomputed_or_approximated():
    ranking = _ranking("task_000004", {"A": 3.0, "B": 2.0, "C": 1.0}, top_n=3)
    exposure = _exposure("task_000004", ["A", "C"], propensities=[0.123456, 0.987654])
    record = build_task_evaluation_record(ranking, exposure, [])
    rows = _row_by_worker(record)

    assert rows["A"].propensity == 0.123456
    assert rows["C"].propensity == 0.987654
    # not 1/rank, not 1/top_n, not rounded
    assert rows["A"].propensity != pytest.approx(1.0 / 1)
    assert rows["C"].propensity != pytest.approx(1.0 / 3)


def test_source_never_recomputes_propensity_formula():
    for func in (build_task_evaluation_record, build_evaluation_input):
        source = inspect.getsource(func)
        assert "1 - epsilon" not in source
        assert "1-epsilon" not in source
        assert "compute_rank_propensity" not in source


# ===========================================================================
# PART 41: score/rank alignment, no cross-worker contamination
# ===========================================================================

def test_score_and_rank_never_cross_workers():
    ranking = _ranking("task_000005", {"A": 10.0, "B": 5.0, "C": 1.0}, top_n=3)
    exposure = _exposure("task_000005", ["C", "A"])  # C exposed first, then A
    record = build_task_evaluation_record(ranking, exposure, [])
    rows = _row_by_worker(record)

    assert rows["A"].model_score == 10.0 and rows["A"].model_rank == 1 and rows["A"].exposure_rank == 2
    assert rows["B"].model_score == 5.0 and rows["B"].model_rank == 2 and rows["B"].exposed is False
    assert rows["C"].model_score == 1.0 and rows["C"].model_rank == 3 and rows["C"].exposure_rank == 1


# ===========================================================================
# PART 42: malformed inputs -- every case must fail loudly
# ===========================================================================

def test_duplicate_model_candidate_fails():
    good_ranking = _ranking("task_x", {"A": 1.0, "B": 2.0}, top_n=2)
    bad_full = good_ranking.full_ranking + (RankedCandidate(worker_id="A", score=1.0, rank=3),)
    bad_ranking = TaskRanking(task_id="task_x", full_ranking=bad_full, shown_ranking=bad_full[:2])
    exposure = _exposure("task_x", [])
    with pytest.raises(ValueError, match="duplicate"):
        build_task_evaluation_record(bad_ranking, exposure, [])


def test_duplicate_exposure_worker_fails():
    ranking = _ranking("task_x", {"A": 1.0, "B": 2.0}, top_n=2)
    bad_records = pd.DataFrame({
        "task_id": ["task_x", "task_x"], "worker_id": ["A", "A"],
        "rank_position": [1, 2], "propensity": [0.5, 0.5], "policy_id": ["baseline_v1"] * 2,
    })
    bad_exposure = ActualExposure(task_id="task_x", policy_id="baseline_v1", exposed_ranking=("A", "A"), exposure_records=bad_records)
    with pytest.raises(ValueError, match="duplicate"):
        build_task_evaluation_record(ranking, bad_exposure, [])


def test_exposure_worker_outside_model_universe_fails():
    ranking = _ranking("task_x", {"A": 1.0, "B": 2.0}, top_n=2)
    exposure = _exposure("task_x", ["Z"])  # Z was never ranked
    with pytest.raises(ValueError, match="outside the model's ranking universe"):
        build_task_evaluation_record(ranking, exposure, [])


def test_exposure_rank_mismatch_fails():
    ranking = _ranking("task_x", {"A": 1.0, "B": 2.0}, top_n=2)
    bad_records = pd.DataFrame({
        "task_id": ["task_x"], "worker_id": ["A"],
        "rank_position": [5], "propensity": [0.5], "policy_id": ["baseline_v1"],  # rank 5, not 1
    })
    bad_exposure = ActualExposure(task_id="task_x", policy_id="baseline_v1", exposed_ranking=("A",), exposure_records=bad_records)
    with pytest.raises(ValueError, match="1\\.\\."):
        build_task_evaluation_record(ranking, bad_exposure, [])


def test_exposed_ranking_order_mismatch_with_exposure_records_fails():
    ranking = _ranking("task_x", {"A": 1.0, "B": 2.0}, top_n=2)
    records = pd.DataFrame({
        "task_id": ["task_x", "task_x"], "worker_id": ["A", "B"],  # records say A first...
        "rank_position": [1, 2], "propensity": [0.5, 0.4], "policy_id": ["baseline_v1"] * 2,
    })
    bad_exposure = ActualExposure(
        task_id="task_x", policy_id="baseline_v1",
        exposed_ranking=("B", "A"),  # ...but exposed_ranking says B first
        exposure_records=records,
    )
    with pytest.raises(ValueError, match="does not match"):
        build_task_evaluation_record(ranking, bad_exposure, [])


def test_interaction_worker_outside_exposure_fails():
    ranking = _ranking("task_x", {"A": 1.0, "B": 2.0}, top_n=2)
    exposure = _exposure("task_x", ["A"])
    interactions = [_interaction("B", funnel_depth=1)]  # B was never exposed
    with pytest.raises(ValueError, match="not present in"):
        build_task_evaluation_record(ranking, exposure, interactions)


def test_interaction_task_mismatch_is_a_build_evaluation_input_level_concern():
    """build_task_evaluation_record's `interactions` has no task_id field to
    check (matches replay_funnel's own documented shape) -- task
    consistency is enforced at the build_evaluation_input level instead,
    via interactions_by_task's own keys. Proven here: passing interactions
    for the WRONG task's workers still fails, but via the
    worker-outside-exposure check, which is the correct, available signal."""
    ranking = _ranking("task_x", {"A": 1.0}, top_n=1)
    exposure = _exposure("task_x", ["A"])
    other_task_interaction = [_interaction("worker_from_other_task", funnel_depth=1)]
    with pytest.raises(ValueError, match="not present in"):
        build_task_evaluation_record(ranking, exposure, other_task_interaction)


def test_missing_propensity_for_exposed_worker_fails():
    ranking = _ranking("task_x", {"A": 1.0, "B": 2.0}, top_n=2)
    records = pd.DataFrame({
        "task_id": ["task_x"], "worker_id": ["A"],
        "rank_position": [1], "propensity": [np.nan], "policy_id": ["baseline_v1"],
    })
    bad_exposure = ActualExposure(task_id="task_x", policy_id="baseline_v1", exposed_ranking=("A",), exposure_records=records)
    with pytest.raises(ValueError, match="propensity"):
        build_task_evaluation_record(ranking, bad_exposure, [])


def test_duplicate_interaction_identity_fails():
    ranking = _ranking("task_x", {"A": 1.0}, top_n=1)
    exposure = _exposure("task_x", ["A"])
    interactions = [_interaction("A", funnel_depth=1), _interaction("A", funnel_depth=2)]
    with pytest.raises(ValueError, match="duplicate"):
        build_task_evaluation_record(ranking, exposure, interactions)


def test_score_mismatch_cannot_occur_by_construction_but_task_id_mismatch_is_checked():
    ranking = _ranking("task_A", {"X": 1.0}, top_n=1)
    exposure = _exposure("task_B", ["X"])  # different task_id
    with pytest.raises(ValueError, match="task_id mismatch"):
        build_task_evaluation_record(ranking, exposure, [])


def test_inconsistent_task_ids_between_ranking_and_exposure_fails():
    ranking = _ranking("task_000010", {"A": 1.0}, top_n=1)
    exposure = _exposure("task_000099", [])
    with pytest.raises(ValueError, match="task_id mismatch"):
        build_task_evaluation_record(ranking, exposure, [])


def test_build_evaluation_input_missing_exposure_entry_fails():
    ranking_result = RankingResult(top_n=2, task_rankings=(_ranking("task_only", {"A": 1.0}, top_n=2),))
    with pytest.raises(ValueError, match="no ActualExposure supplied"):
        build_evaluation_input(ranking_result, exposures={}, interactions_by_task={})


# ===========================================================================
# PART 43: empty cases
# ===========================================================================

def test_empty_wq_produces_valid_empty_record():
    empty_frame = pd.DataFrame(columns=["task_id", "worker_id", "score"])
    ranking_result = rank_candidates(empty_frame, top_n=5)
    assert ranking_result.task_rankings == ()
    evaluation_input = build_evaluation_input(ranking_result, exposures={}, interactions_by_task={})
    assert evaluation_input.task_records == ()


def test_model_candidates_but_zero_exposure_is_valid():
    ranking = _ranking("task_000006", {"A": 3.0, "B": 2.0, "C": 1.0, "D": 0.5}, top_n=2)
    exposure = _exposure("task_000006", [])  # nobody exposed
    record = build_task_evaluation_record(ranking, exposure, [])
    assert len(record.candidates) == 4
    assert all(not c.exposed for c in record.candidates)
    assert all(c.propensity is None for c in record.candidates)
    assert all(c.exposure_rank is None for c in record.candidates)


def test_exposure_but_zero_interactions_is_valid():
    ranking = _ranking("task_000007", {"A": 1.0, "B": 2.0}, top_n=2)
    exposure = _exposure("task_000007", ["A", "B"])
    record = build_task_evaluation_record(ranking, exposure, [])
    rows = _row_by_worker(record)
    assert rows["A"].exposed is True and rows["A"].interaction is None
    assert rows["B"].exposed is True and rows["B"].interaction is None


def test_model_full_ranking_larger_than_exposure_is_valid():
    ranking = _ranking("task_000008", {"A": 5.0, "B": 4.0, "C": 3.0, "D": 2.0, "E": 1.0}, top_n=5)
    exposure = _exposure("task_000008", ["C"])
    record = build_task_evaluation_record(ranking, exposure, [])
    assert len(record.candidates) == 5
    assert sum(1 for c in record.candidates if c.exposed) == 1


def test_model_full_ranking_equal_to_exposure_is_valid():
    ranking = _ranking("task_000009", {"A": 2.0, "B": 1.0}, top_n=2)
    exposure = _exposure("task_000009", ["A", "B"])
    record = build_task_evaluation_record(ranking, exposure, [])
    assert all(c.exposed for c in record.candidates)


# ===========================================================================
# PART 44: no leakage
# ===========================================================================

def test_evaluation_input_functions_import_nothing_forbidden():
    imported = _imported_modules(HARNESS_SOURCE)
    assert not (imported & _FORBIDDEN_MODULES)


def test_evaluation_input_functions_reference_no_hidden_state_fields():
    for func in (build_task_evaluation_record, build_evaluation_input):
        source = inspect.getsource(func)
        for forbidden in ("true_competence", "true_reliability", "true_specialization_vector", "hidden_worker", "hidden_customer", "suitability"):
            assert forbidden not in source


def test_no_hidden_state_field_appears_on_candidate_evaluation_row():
    assert set(CandidateEvaluationRow.__dataclass_fields__) == {
        "worker_id", "model_score", "model_rank", "model_shown",
        "exposed", "exposure_rank", "propensity", "interaction",
    }


def test_build_task_evaluation_record_does_not_mutate_its_inputs():
    ranking = _ranking("task_mut", {"A": 1.0, "B": 2.0}, top_n=2)
    exposure = _exposure("task_mut", ["A"])
    interactions = [_interaction("A", funnel_depth=1)]
    ranking_before = ranking
    exposure_records_before = exposure.exposure_records.copy()

    build_task_evaluation_record(ranking, exposure, interactions)

    assert ranking is ranking_before  # frozen dataclass, can't have changed
    pd.testing.assert_frame_equal(exposure.exposure_records, exposure_records_before)


def test_ranking_result_and_actual_exposure_types_are_not_redefined_here():
    """RankingResult/TaskRanking/ActualExposure keep their existing field
    sets -- this milestone must not have widened them to carry evaluation-
    input data."""
    assert set(TaskRanking.__dataclass_fields__) == {"task_id", "full_ranking", "shown_ranking"}
    assert set(ActualExposure.__dataclass_fields__) == {"task_id", "policy_id", "exposed_ranking", "exposure_records"}


# ===========================================================================
# PART 45: no randomness / filesystem
# ===========================================================================

def test_no_randomness_in_alignment_functions():
    for func in (build_task_evaluation_record, build_evaluation_input):
        source = inspect.getsource(func)
        assert "np.random" not in source
        assert "random." not in source
        assert "SeedSequence" not in source

    state_before = np.random.get_state()
    ranking = _ranking("task_rng", {"A": 1.0}, top_n=1)
    exposure = _exposure("task_rng", ["A"])
    build_task_evaluation_record(ranking, exposure, [])
    state_after = np.random.get_state()
    assert state_before[0] == state_after[0]
    assert np.array_equal(state_before[1], state_after[1])


def test_no_filesystem_access_in_alignment_functions():
    for func in (build_task_evaluation_record, build_evaluation_input):
        source = inspect.getsource(func)
        assert "open(" not in source
        assert "read_parquet" not in source
        assert "Path(" not in source
        assert "ground_truth_root" not in source
        assert "observable_root" not in source
        assert "cache_root" not in source


def test_repeated_calls_produce_identical_results():
    ranking = _ranking("task_det", {"A": 1.0, "B": 2.0}, top_n=2)
    exposure = _exposure("task_det", ["B"])
    interactions = [_interaction("B", funnel_depth=1)]
    record_a = build_task_evaluation_record(ranking, exposure, interactions)
    record_b = build_task_evaluation_record(ranking, exposure, interactions)
    assert record_a == record_b


# ===========================================================================
# PART 46: multi-task isolation
# ===========================================================================

def test_multi_task_evaluation_input_does_not_cross_contaminate():
    frame = pd.DataFrame({
        "task_id": ["T1", "T1", "T1", "T2", "T2"],
        "worker_id": ["A", "B", "C", "D", "E"],
        "score": [3.0, 2.0, 1.0, 2.0, 1.0],
    })
    ranking_result = rank_candidates(frame, top_n=2)
    exposures = {
        "T1": _exposure("T1", ["B"]),
        "T2": _exposure("T2", ["E"]),
    }
    interactions_by_task = {
        "T1": [_interaction("B", funnel_depth=2)],
        "T2": [],
    }

    evaluation_input = build_evaluation_input(ranking_result, exposures, interactions_by_task)
    assert [r.task_id for r in evaluation_input.task_records] == ["T1", "T2"]

    t1 = next(r for r in evaluation_input.task_records if r.task_id == "T1")
    t2 = next(r for r in evaluation_input.task_records if r.task_id == "T2")
    assert {c.worker_id for c in t1.candidates} == {"A", "B", "C"}
    assert {c.worker_id for c in t2.candidates} == {"D", "E"}

    t1_rows = _row_by_worker(t1)
    t2_rows = _row_by_worker(t2)
    assert t1_rows["B"].exposed is True and t1_rows["B"].interaction["funnel_depth"] == 2
    assert t2_rows["E"].exposed is True and t2_rows["E"].interaction is None
    # worker IDs are not globally unique across tasks by assumption -- reuse D/E-shaped names is fine
    assert "D" not in t1_rows and "E" not in t1_rows


# ===========================================================================
# PART 47/48: model / policy agnosticism
# ===========================================================================

def test_no_model_type_branching_in_alignment_functions():
    for func in (build_task_evaluation_record, build_evaluation_input):
        source = inspect.getsource(func)
        assert "model_type" not in source
        assert "if model" not in source


def test_no_policy_id_hardcoding_in_alignment_functions():
    for func in (build_task_evaluation_record, build_evaluation_input):
        source = inspect.getsource(func)
        assert "baseline_v1" not in source


def test_arbitrary_policy_id_flows_through_unchanged():
    ranking = _ranking("task_policy", {"A": 1.0}, top_n=1)
    exposure = _exposure("task_policy", ["A"], policy_id="some_future_policy_v7")
    record = build_task_evaluation_record(ranking, exposure, [])
    assert record.policy_id == "some_future_policy_v7"


def test_works_identically_with_b0_and_b1_shaped_score_frames():
    """No model-specific code path -- proven by feeding score frames shaped
    like real B0/B1 output (via evaluation.harness.rank_candidates, the
    real entry point) into the same alignment function."""
    from models.b0_nearest import B0Nearest
    from models.b1_weighted import B1Weighted

    features_b0 = pd.DataFrame({"task_id": ["t"] * 2, "worker_id": ["A", "B"], "distance_ratio": [0.1, 2.0]})
    scores_b0 = B0Nearest().score(features_b0)
    frame_b0 = features_b0[["task_id", "worker_id"]].assign(score=scores_b0)

    features_b1 = pd.DataFrame({
        "task_id": ["t"] * 2, "worker_id": ["A", "B"],
        "distance_ratio": [0.1, 2.0], "category_match": [1.0, 0.0], "lexical_overlap": [0.0, 0.0],
        "years_experience": [0.0, 0.0], "price_fit": [0.0, 0.0], "verification_flag": [False, False],
        "smoothed_reputation": [0.0, 0.0],
    })
    weights = {"distance_ratio": 1.0, "category_match": 2.0, "lexical_overlap": 1.0, "years_experience": 0.25,
               "price_fit": 1.0, "verification_flag": 0.25, "smoothed_reputation": 0.5}
    scores_b1 = B1Weighted(weights=weights).score(features_b1)
    frame_b1 = features_b1[["task_id", "worker_id"]].assign(score=scores_b1)

    exposure = _exposure("t", ["A"])
    for frame in (frame_b0, frame_b1):
        ranking = rank_candidates(frame, top_n=1).task_rankings[0]
        record = build_task_evaluation_record(ranking, exposure, [])
        assert len(record.candidates) == 2  # works regardless of which model produced the scores
