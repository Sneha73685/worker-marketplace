"""
Tests for evaluation/harness.py's ranking seam: rank_candidates,
RankedCandidate, TaskRanking, RankingResult, ranking_worker_ids.

Per the Evaluation/Experiment Harness Audit's "Ranking Contract" and this
milestone's brief: the ranking layer owns score -> deterministic ordering;
the model layer never sorts. These tests prove that contract, its
determinism/tie-break rules, its validation, and its independence from
simulator/model/experiments internals -- not pandas implementation details.
"""

import ast
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.harness import (
    REQUIRED_SCORE_COLUMNS,
    RankedCandidate,
    RankingResult,
    TaskRanking,
    rank_candidates,
    ranking_worker_ids,
)
from models.b0_nearest import B0Nearest
from models.b1_weighted import B1Weighted

REPO_ROOT = Path(__file__).resolve().parent.parent
HARNESS_SOURCE = REPO_ROOT / "evaluation" / "harness.py"

_FORBIDDEN_MODULES = {
    "simulator.hidden_state", "simulator.suitability", "simulator.world_builder",
    "simulator.behavior_model", "simulator.replay", "simulator.candidate_filter",
    "simulator.exposure_policy", "simulator.worker_gen", "simulator.customer_gen",
    "simulator.task_gen", "simulator.persistence", "simulator.config_loader",
    "models", "experiments",
}

VALID_B1_WEIGHTS = {
    "distance_ratio": 1.0, "category_match": 2.0, "lexical_overlap": 1.0,
    "years_experience": 0.25, "price_fit": 1.0, "verification_flag": 0.25,
    "smoothed_reputation": 0.5,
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


def _score_frame(rows: list[tuple]) -> pd.DataFrame:
    """rows: list of (task_id, worker_id, score)."""
    return pd.DataFrame(rows, columns=["task_id", "worker_id", "score"])


# ---------------------------------------------------------------------------
# 1-3: basic ordering, tie-break, input-order independence
# ---------------------------------------------------------------------------

def test_single_task_descending_score_ranking():
    frame = _score_frame([("t1", "a", 0.1), ("t1", "b", 0.9), ("t1", "c", 0.5)])
    result = rank_candidates(frame, top_n=10)
    assert ranking_worker_ids(result.task_rankings[0].full_ranking) == ["b", "c", "a"]


def test_equal_scores_use_worker_id_ascending_tiebreak():
    """The exact worked example from the milestone brief."""
    frame = _score_frame([("t1", "worker_b", 1.0), ("t1", "worker_a", 1.0), ("t1", "worker_c", 2.0)])
    result = rank_candidates(frame, top_n=10)
    assert ranking_worker_ids(result.task_rankings[0].full_ranking) == ["worker_c", "worker_a", "worker_b"]


def test_ranking_independent_of_input_row_order():
    rows = [("t1", "A", 1.5), ("t1", "B", 1.5), ("t1", "C", 3.0)]
    order_a = _score_frame(rows)
    order_b = _score_frame(list(reversed(rows)))
    order_c = _score_frame(random.Random(42).sample(rows, k=len(rows)))

    ranking_a = ranking_worker_ids(rank_candidates(order_a, top_n=10).task_rankings[0].full_ranking)
    ranking_b = ranking_worker_ids(rank_candidates(order_b, top_n=10).task_rankings[0].full_ranking)
    ranking_c = ranking_worker_ids(rank_candidates(order_c, top_n=10).task_rankings[0].full_ranking)

    assert ranking_a == ranking_b == ranking_c == ["C", "A", "B"]


# ---------------------------------------------------------------------------
# 4-5: multi-task independence + deterministic task order
# ---------------------------------------------------------------------------

def test_multi_task_rankings_are_independent_per_task():
    frame = _score_frame([
        ("t2", "x", 100.0), ("t2", "y", 1.0),
        ("t1", "a", 0.1), ("t1", "b", 0.2),
    ])
    result = rank_candidates(frame, top_n=10)
    by_task = {tr.task_id: ranking_worker_ids(tr.full_ranking) for tr in result.task_rankings}
    assert by_task["t1"] == ["b", "a"]
    assert by_task["t2"] == ["x", "y"]


def test_task_output_order_is_deterministic_task_id_ascending():
    frame = _score_frame([("t3", "a", 1.0), ("t1", "b", 1.0), ("t2", "c", 1.0)])
    result = rank_candidates(frame, top_n=10)
    assert [tr.task_id for tr in result.task_rankings] == ["t1", "t2", "t3"]


# ---------------------------------------------------------------------------
# 6-10: full ranking / top-N semantics
# ---------------------------------------------------------------------------

def test_full_ranking_contains_every_candidate_even_with_small_top_n():
    frame = _score_frame([("t1", "a", 1.0), ("t1", "b", 2.0), ("t1", "c", 3.0)])
    result = rank_candidates(frame, top_n=1)
    assert len(result.task_rankings[0].full_ranking) == 3
    assert ranking_worker_ids(result.task_rankings[0].full_ranking) == ["c", "b", "a"]


def test_shown_ranking_contains_exactly_top_n_candidates():
    frame = _score_frame([(f"t1", chr(97 + i), float(i)) for i in range(5)])
    result = rank_candidates(frame, top_n=2)
    assert len(result.task_rankings[0].shown_ranking) == 2


def test_top_n_greater_than_or_equal_to_candidate_count_gives_full_equals_shown():
    frame = _score_frame([("t1", "a", 1.0), ("t1", "b", 2.0)])
    result = rank_candidates(frame, top_n=100)
    tr = result.task_rankings[0]
    assert tr.full_ranking == tr.shown_ranking


def test_top_n_one_gives_exactly_one_candidate_for_nonempty_task():
    frame = _score_frame([("t1", "a", 1.0), ("t1", "b", 2.0), ("t1", "c", 3.0)])
    result = rank_candidates(frame, top_n=1)
    assert len(result.task_rankings[0].shown_ranking) == 1
    assert result.task_rankings[0].shown_ranking[0].worker_id == "c"


def test_empty_score_frame_gives_no_task_rankings():
    frame = pd.DataFrame(columns=["task_id", "worker_id", "score"])
    result = rank_candidates(frame, top_n=5)
    assert result.task_rankings == ()
    assert result.top_n == 5


# ---------------------------------------------------------------------------
# 11-18: fail-loudly validation
# ---------------------------------------------------------------------------

def test_missing_required_column_fails():
    frame = pd.DataFrame({"task_id": ["t1"], "worker_id": ["a"]})  # no score
    with pytest.raises(ValueError, match="missing required column"):
        rank_candidates(frame, top_n=5)


def test_null_task_id_fails():
    frame = _score_frame([(None, "a", 1.0), ("t1", "b", 2.0)])
    with pytest.raises(ValueError, match="null task_id"):
        rank_candidates(frame, top_n=5)


def test_null_worker_id_fails():
    frame = _score_frame([("t1", None, 1.0), ("t1", "b", 2.0)])
    with pytest.raises(ValueError, match="null worker_id"):
        rank_candidates(frame, top_n=5)


def test_nan_score_fails():
    frame = _score_frame([("t1", "a", float("nan")), ("t1", "b", 2.0)])
    with pytest.raises(ValueError, match="non-finite"):
        rank_candidates(frame, top_n=5)


@pytest.mark.parametrize("bad_value", [float("inf"), float("-inf")])
def test_infinite_score_fails(bad_value):
    frame = _score_frame([("t1", "a", bad_value), ("t1", "b", 2.0)])
    with pytest.raises(ValueError, match="non-finite"):
        rank_candidates(frame, top_n=5)


def test_non_numeric_score_fails():
    frame = pd.DataFrame({"task_id": ["t1", "t1"], "worker_id": ["a", "b"], "score": ["high", "low"]})
    with pytest.raises(ValueError, match="non-numeric"):
        rank_candidates(frame, top_n=5)


def test_duplicate_task_worker_pair_fails():
    frame = _score_frame([("t1", "a", 1.0), ("t1", "a", 2.0)])
    with pytest.raises(ValueError, match="duplicate"):
        rank_candidates(frame, top_n=5)


@pytest.mark.parametrize("bad_top_n", [0, -1, 1.5, "3", None, True, False])
def test_invalid_top_n_fails(bad_top_n):
    frame = _score_frame([("t1", "a", 1.0)])
    with pytest.raises(ValueError):
        rank_candidates(frame, top_n=bad_top_n)


# ---------------------------------------------------------------------------
# 19-20: score preservation + rank derivability
# ---------------------------------------------------------------------------

def test_scores_remain_attached_to_the_correct_worker():
    frame = _score_frame([("t1", "a", 3.3), ("t1", "b", 7.1), ("t1", "c", 5.0)])
    result = rank_candidates(frame, top_n=10)
    by_worker = {c.worker_id: c.score for c in result.task_rankings[0].full_ranking}
    assert by_worker == {"a": 3.3, "b": 7.1, "c": 5.0}


def test_rank_positions_are_derivable_solely_from_list_order():
    frame = _score_frame([("t1", "a", 1.0), ("t1", "b", 3.0), ("t1", "c", 2.0)])
    result = rank_candidates(frame, top_n=10)
    full = result.task_rankings[0].full_ranking
    for index, candidate in enumerate(full):
        assert candidate.rank == index + 1
    # and identically from the plain worker_id list
    ids = ranking_worker_ids(full)
    for index, worker_id in enumerate(ids):
        assert full[index].worker_id == worker_id
        assert full[index].rank == index + 1


def test_rank_candidates_signature_never_accepts_a_rank_argument():
    import inspect
    params = set(inspect.signature(rank_candidates).parameters)
    assert "rank" not in params
    assert "ranks" not in params
    assert "rank_position" not in params


# ---------------------------------------------------------------------------
# 21-23: determinism / import hygiene / no hidden-field dependency
# ---------------------------------------------------------------------------

def test_no_randomness_is_used():
    source = HARNESS_SOURCE.read_text()
    assert "np.random" not in source
    assert "random.random" not in source
    assert "random.choice" not in source
    assert "random.shuffle" not in source
    assert "SeedSequence" not in source
    state_before = np.random.get_state()
    frame = _score_frame([("t1", "a", 1.0), ("t1", "b", 2.0)])
    rank_candidates(frame, top_n=1)
    state_after = np.random.get_state()
    assert state_before[0] == state_after[0]
    assert np.array_equal(state_before[1], state_after[1])


def test_repeated_calls_produce_identical_results():
    frame = _score_frame([("t1", "a", 1.0), ("t1", "b", 2.0), ("t2", "c", 5.0)])
    result_a = rank_candidates(frame, top_n=1)
    result_b = rank_candidates(frame, top_n=1)
    assert result_a == result_b


def test_no_simulator_model_or_experiments_imports_introduced():
    imported = _imported_modules(HARNESS_SOURCE)
    assert not (imported & _FORBIDDEN_MODULES)
    assert not any(
        m == "simulator" or m.startswith("simulator.") or m == "models" or m.startswith("models.")
        or m == "experiments" or m.startswith("experiments.")
        for m in imported
    )


def test_harness_source_has_no_filesystem_apis():
    source = HARNESS_SOURCE.read_text()
    assert "open(" not in source
    assert "read_parquet" not in source
    assert "Path(" not in source


def test_ranking_does_not_require_hidden_or_oracle_columns():
    """Functional proof, not just a source grep: a score frame with ONLY
    the three required columns ranks correctly -- no hidden/oracle column
    is ever looked up."""
    frame = _score_frame([("t1", "a", 1.0), ("t1", "b", 2.0)])
    assert list(frame.columns) == list(REQUIRED_SCORE_COLUMNS)
    result = rank_candidates(frame, top_n=10)
    assert ranking_worker_ids(result.task_rankings[0].full_ranking) == ["b", "a"]


# ---------------------------------------------------------------------------
# 24-26: model agnosticism
# ---------------------------------------------------------------------------

def test_ranking_works_with_b0_output():
    features = pd.DataFrame({
        "task_id": ["t1", "t1", "t1"],
        "worker_id": ["near", "mid", "far"],
        "distance_ratio": [0.1, 1.0, 5.0],
    })
    scores = B0Nearest().score(features)
    score_frame = features[["task_id", "worker_id"]].assign(score=scores)
    result = rank_candidates(score_frame, top_n=10)
    assert ranking_worker_ids(result.task_rankings[0].full_ranking) == ["near", "mid", "far"]


def test_ranking_works_with_b1_output():
    features = pd.DataFrame({
        "task_id": ["t1", "t1"],
        "worker_id": ["w1", "w2"],
        "distance_ratio": [0.1, 5.0], "category_match": [1.0, 0.0],
        "lexical_overlap": [0.0, 0.0], "years_experience": [0.0, 0.0],
        "price_fit": [0.0, 0.0], "verification_flag": [False, False],
        "smoothed_reputation": [0.0, 0.0],
    })
    scores = B1Weighted(weights=VALID_B1_WEIGHTS).score(features)
    score_frame = features[["task_id", "worker_id"]].assign(score=scores)
    result = rank_candidates(score_frame, top_n=10)
    assert ranking_worker_ids(result.task_rankings[0].full_ranking) == ["w1", "w2"]


def test_ranking_is_model_agnostic_with_an_arbitrary_model_identity():
    """A score frame carrying an arbitrary/fake model_type column (as
    ExperimentRunResult.scores does) ranks identically regardless of its
    value -- rank_candidates never reads that column at all."""
    base_rows = [("t1", "a", 1.0), ("t1", "b", 2.0)]
    frame_m2 = _score_frame(base_rows).assign(model_type="totally_made_up_future_model")
    frame_b0 = _score_frame(base_rows).assign(model_type="b0")
    result_m2 = rank_candidates(frame_m2, top_n=10)
    result_b0 = rank_candidates(frame_b0, top_n=10)
    assert ranking_worker_ids(result_m2.task_rankings[0].full_ranking) == ranking_worker_ids(
        result_b0.task_rankings[0].full_ranking
    )


def test_harness_source_has_no_model_type_branching():
    """rank_candidates/_build_task_ranking must contain no per-model branch
    -- 'model_type' appears only in RankingResult's own docstring, noting
    it deliberately does NOT carry that field; it must never appear as a
    conditional (`if model_type`, `== "b0"`, `== "b1"`) anywhere."""
    source = HARNESS_SOURCE.read_text()
    assert "if model_type" not in source
    assert '== "b0"' not in source
    assert '== "b1"' not in source
    assert "model_type ==" not in source


# ---------------------------------------------------------------------------
# 27: real run_single integration, without changing score alignment
# ---------------------------------------------------------------------------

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


def test_real_run_single_score_output_can_be_ranked_without_changing_alignment(tmp_path):
    from experiments.run_single import run_single

    world_config = {
        "world_seed": 800, "n_workers": 15, "n_customers": 10, "n_tasks": 30,
        "window_days": 60, "detour_factor": 1.3, "exposure_top_n": 5, "baseline_policy_epsilon": 0.15,
    }
    model_config = {"model_type": "b1", "model_seed": 0, "weights": VALID_B1_WEIGHTS}

    run_result = run_single(
        world_seed=world_config["world_seed"], world_config=world_config,
        taxonomy=_small_taxonomy(), zones=_small_zones(), model_config=model_config,
        ground_truth_root=tmp_path / "gt", observable_root=tmp_path / "obs", cache_root=tmp_path / "cache",
    )

    test_scores = run_result.scores["test"]
    original_by_pair = test_scores.set_index(["task_id", "worker_id"])["score"]

    ranking = rank_candidates(test_scores, top_n=3)

    assert len(ranking.task_rankings) == test_scores["task_id"].nunique()
    for task_ranking in ranking.task_rankings:
        for candidate in task_ranking.full_ranking:
            assert candidate.score == pytest.approx(
                original_by_pair.loc[(task_ranking.task_id, candidate.worker_id)]
            )
        assert len(task_ranking.shown_ranking) == min(3, len(task_ranking.full_ranking))
