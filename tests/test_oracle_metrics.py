"""
Tests for evaluation/oracle_metrics.py (M10: Oracle / Ground-Truth Ranking
Evaluation). Pure unit tests -- no simulator, no real world, no filesystem:
every `TaskRanking`/`RankingResult` here is hand-built, and every
`value_by_pair` is a small literal dict, since this module is deliberately
generic (module docstring) and must behave identically regardless of
whether the caller's values happen to be suitability or expected booking.
"""

import ast
import inspect
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import kendalltau

from evaluation.harness import RankedCandidate, RankingResult, TaskRanking
from evaluation.oracle_metrics import (
    OracleEvaluation,
    TaskOracleResult,
    describe_across_worlds,
    evaluate_oracle_ranking,
    oracle_results_to_frame,
    paired_differences,
    task_oracle_result,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_SOURCE = REPO_ROOT / "evaluation" / "oracle_metrics.py"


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


def _ranking(task_id: str, worker_ids_in_rank_order, *, shown_n=None) -> TaskRanking:
    """Build a TaskRanking whose full_ranking is exactly worker_ids_in_rank_order,
    ranks 1..n, scores strictly descending (so score order matches rank order)."""
    n = len(worker_ids_in_rank_order)
    full = tuple(
        RankedCandidate(worker_id=w, score=float(n - i), rank=i + 1)
        for i, w in enumerate(worker_ids_in_rank_order)
    )
    shown = full[:shown_n] if shown_n is not None else full
    return TaskRanking(task_id=task_id, full_ranking=full, shown_ranking=shown)


# ---------------------------------------------------------------------------
# Kendall tau
# ---------------------------------------------------------------------------

def test_kendall_tau_perfect_agreement():
    ranking = _ranking("t1", ["a", "b", "c", "d"])
    values = {("t1", "a"): 4.0, ("t1", "b"): 3.0, ("t1", "c"): 2.0, ("t1", "d"): 1.0}
    result = task_oracle_result(ranking, values)
    assert result.kendall_tau == pytest.approx(1.0)


def test_kendall_tau_perfect_disagreement():
    ranking = _ranking("t1", ["a", "b", "c", "d"])
    values = {("t1", "a"): 1.0, ("t1", "b"): 2.0, ("t1", "c"): 3.0, ("t1", "d"): 4.0}
    result = task_oracle_result(ranking, values)
    assert result.kendall_tau == pytest.approx(-1.0)


def test_kendall_tau_matches_scipy_directly_with_ties():
    ranking = _ranking("t1", ["a", "b", "c", "d", "e"])
    values = {("t1", "a"): 5.0, ("t1", "b"): 3.0, ("t1", "c"): 3.0, ("t1", "d"): 3.0, ("t1", "e"): 1.0}
    result = task_oracle_result(ranking, values)

    model_ranks = [1, 2, 3, 4, 5]
    negated_values = [-5.0, -3.0, -3.0, -3.0, -1.0]
    expected_tau, _ = kendalltau(model_ranks, negated_values)
    assert result.kendall_tau == pytest.approx(float(expected_tau))


def test_kendall_tau_undefined_when_oracle_values_constant():
    ranking = _ranking("t1", ["a", "b", "c"])
    values = {("t1", "a"): 5.0, ("t1", "b"): 5.0, ("t1", "c"): 5.0}
    result = task_oracle_result(ranking, values)
    assert result.kendall_tau is None


def test_kendall_tau_undefined_for_single_candidate():
    ranking = _ranking("t1", ["a"])
    values = {("t1", "a"): 5.0}
    result = task_oracle_result(ranking, values)
    assert result.kendall_tau is None
    assert result.candidate_count == 1


# ---------------------------------------------------------------------------
# Top-1 agreement, regret
# ---------------------------------------------------------------------------

def test_top1_agreement_true_when_model_top1_is_oracle_best():
    ranking = _ranking("t1", ["a", "b", "c"])
    values = {("t1", "a"): 9.0, ("t1", "b"): 1.0, ("t1", "c"): 0.5}
    result = task_oracle_result(ranking, values)
    assert result.top1_agrees is True
    assert result.regret == pytest.approx(0.0)
    assert result.model_top1_value == pytest.approx(9.0)
    assert result.oracle_best_value == pytest.approx(9.0)


def test_top1_agreement_false_when_model_top1_is_not_oracle_best():
    ranking = _ranking("t1", ["a", "b", "c"])
    values = {("t1", "a"): 1.0, ("t1", "b"): 9.0, ("t1", "c"): 0.5}
    result = task_oracle_result(ranking, values)
    assert result.top1_agrees is False
    assert result.regret == pytest.approx(8.0)


def test_top1_agreement_tie_tolerant():
    """model's top-1 pick is 'a', which TIES for the best oracle value with 'b' --
    counts as agreement (module docstring: "any candidate tied for best counts")."""
    ranking = _ranking("t1", ["a", "b", "c"])
    values = {("t1", "a"): 9.0, ("t1", "b"): 9.0, ("t1", "c"): 0.5}
    result = task_oracle_result(ranking, values)
    assert result.top1_agrees is True


def test_normalized_regret_hand_computation():
    ranking = _ranking("t1", ["a", "b", "c"])
    values = {("t1", "a"): 6.0, ("t1", "b"): 10.0, ("t1", "c"): 2.0}
    result = task_oracle_result(ranking, values)
    # regret = 10 - 6 = 4; range = 10 - 2 = 8; normalized = 0.5
    assert result.regret == pytest.approx(4.0)
    assert result.normalized_regret == pytest.approx(0.5)


def test_normalized_regret_none_when_oracle_range_is_zero():
    ranking = _ranking("t1", ["a", "b", "c"])
    values = {("t1", "a"): 5.0, ("t1", "b"): 5.0, ("t1", "c"): 5.0}
    result = task_oracle_result(ranking, values)
    assert result.regret == pytest.approx(0.0)
    assert result.normalized_regret is None


# ---------------------------------------------------------------------------
# NDCG
# ---------------------------------------------------------------------------

def test_ndcg_at_k_hand_computation():
    # model order values: [3, 1, 2] ; ideal top-2 order: [3, 2]
    ranking = _ranking("t1", ["a", "b", "c"])
    values = {("t1", "a"): 3.0, ("t1", "b"): 1.0, ("t1", "c"): 2.0}
    result = task_oracle_result(ranking, values, ndcg_k_values=(2,))

    dcg = 3.0 / math.log2(2) + 1.0 / math.log2(3)
    idcg = 3.0 / math.log2(2) + 2.0 / math.log2(3)
    assert result.ndcg_at_k[2] == pytest.approx(dcg / idcg)


def test_ndcg_perfect_ranking_is_one():
    ranking = _ranking("t1", ["a", "b", "c"])
    values = {("t1", "a"): 3.0, ("t1", "b"): 2.0, ("t1", "c"): 1.0}
    result = task_oracle_result(ranking, values, ndcg_k_values=(3,))
    assert result.ndcg_at_k[3] == pytest.approx(1.0)


def test_ndcg_none_when_all_gains_clip_to_zero():
    ranking = _ranking("t1", ["a", "b", "c"])
    values = {("t1", "a"): -1.0, ("t1", "b"): -2.0, ("t1", "c"): -0.5}
    result = task_oracle_result(ranking, values, ndcg_k_values=(3,))
    assert result.ndcg_at_k[3] is None


def test_ndcg_negative_gain_clipped_not_negative():
    # one candidate has a negative value (clipped to 0 as a gain) but the
    # ranking is otherwise perfect -- NDCG should still be defined and <= 1.
    ranking = _ranking("t1", ["a", "b", "c"])
    values = {("t1", "a"): 3.0, ("t1", "b"): 2.0, ("t1", "c"): -0.5}
    result = task_oracle_result(ranking, values, ndcg_k_values=(3,))
    assert result.ndcg_at_k[3] is not None
    assert 0.0 <= result.ndcg_at_k[3] <= 1.0 + 1e-9


# ---------------------------------------------------------------------------
# Top-k
# ---------------------------------------------------------------------------

def test_topk_hit_and_means_hand_computation():
    # model order: a(rank1)=5, b(rank2)=1, c(rank3)=9, d(rank4)=3, e(rank5)=7
    # oracle best = 9 (worker c), which is NOT in model's top-1 or top-2, but IS in top-3.
    ranking = _ranking("t1", ["a", "b", "c", "d", "e"])
    values = {("t1", "a"): 5.0, ("t1", "b"): 1.0, ("t1", "c"): 9.0, ("t1", "d"): 3.0, ("t1", "e"): 7.0}
    result = task_oracle_result(ranking, values, top_k_values=(1, 3))

    assert result.topk_hit[1] is False
    assert result.topk_hit[3] is True
    assert result.topk_mean_model_value[1] == pytest.approx(5.0)
    assert result.topk_mean_model_value[3] == pytest.approx((5.0 + 1.0 + 9.0) / 3)
    # oracle top-3 values (best 3 overall): 9, 7, 5 -> mean
    assert result.topk_mean_oracle_value[3] == pytest.approx((9.0 + 7.0 + 5.0) / 3)


def test_topk_k_larger_than_pool_uses_full_pool():
    ranking = _ranking("t1", ["a", "b"])
    values = {("t1", "a"): 2.0, ("t1", "b"): 1.0}
    result = task_oracle_result(ranking, values, top_k_values=(5,))
    assert result.topk_hit[5] is True
    assert result.topk_mean_model_value[5] == pytest.approx(1.5)
    assert result.topk_mean_oracle_value[5] == pytest.approx(1.5)


# ---------------------------------------------------------------------------
# Population handling: full_ranking (not shown_ranking), missing values, empty
# ---------------------------------------------------------------------------

def test_uses_full_ranking_never_shown_ranking():
    ranking = _ranking("t1", ["a", "b", "c", "d"], shown_n=2)
    assert len(ranking.shown_ranking) == 2
    values = {("t1", "a"): 4.0, ("t1", "b"): 3.0, ("t1", "c"): 2.0, ("t1", "d"): 1.0}
    result = task_oracle_result(ranking, values)
    assert result.candidate_count == 4


def test_missing_oracle_value_is_dropped_not_fabricated():
    ranking = _ranking("t1", ["a", "b", "c"])
    # 'c' has no entry in value_by_pair at all
    values = {("t1", "a"): 2.0, ("t1", "b"): 1.0}
    result = task_oracle_result(ranking, values)
    assert result.candidate_count == 2
    assert result.oracle_best_value == pytest.approx(2.0)


def test_empty_task_all_fields_none():
    ranking = TaskRanking(task_id="t1", full_ranking=(), shown_ranking=())
    result = task_oracle_result(ranking, {})
    assert result.candidate_count == 0
    assert result.kendall_tau is None
    assert result.top1_agrees is None
    assert result.regret is None
    assert result.normalized_regret is None
    assert all(v is None for v in result.ndcg_at_k.values())
    assert all(v is None for v in result.topk_hit.values())


def test_all_candidates_missing_values_behaves_like_empty():
    ranking = _ranking("t1", ["a", "b"])
    result = task_oracle_result(ranking, {})
    assert result.candidate_count == 0
    assert result.top1_agrees is None


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------

def test_deterministic_results():
    ranking = _ranking("t1", ["a", "b", "c", "d", "e"])
    values = {("t1", "a"): 5.0, ("t1", "b"): 1.0, ("t1", "c"): 9.0, ("t1", "d"): 3.0, ("t1", "e"): 7.0}
    result_1 = task_oracle_result(ranking, values)
    result_2 = task_oracle_result(ranking, values)
    assert result_1 == result_2


# ---------------------------------------------------------------------------
# evaluate_oracle_ranking: macro/micro averaging across tasks
# ---------------------------------------------------------------------------

def test_evaluate_oracle_ranking_macro_and_micro_averages():
    task_1 = _ranking("t1", ["a", "b"])  # 2 candidates -> tau defined
    task_2 = _ranking("t2", ["c"])  # 1 candidate -> tau undefined, top1 defined
    task_3 = _ranking("t3", ["d", "e"])  # 2 candidates, perfect disagreement
    ranking_result = RankingResult(top_n=5, task_rankings=(task_1, task_2, task_3))

    values = {
        ("t1", "a"): 2.0, ("t1", "b"): 1.0,  # perfect agreement, tau=1, top1 agrees
        ("t2", "c"): 5.0,  # single candidate, top1 agrees trivially
        ("t3", "d"): 1.0, ("t3", "e"): 2.0,  # perfect disagreement, tau=-1, top1 disagrees
    }
    evaluation = evaluate_oracle_ranking(ranking_result, values)

    assert evaluation.task_count == 3
    assert evaluation.kendall_tau_evaluated_task_count == 2
    assert evaluation.top1_evaluated_task_count == 3
    assert evaluation.mean_kendall_tau == pytest.approx((1.0 + -1.0) / 2)
    assert evaluation.top1_agreement_rate == pytest.approx(2 / 3)


def test_evaluate_oracle_ranking_nan_when_nothing_evaluated():
    task = TaskRanking(task_id="t1", full_ranking=(), shown_ranking=())
    ranking_result = RankingResult(top_n=5, task_rankings=(task,))
    evaluation = evaluate_oracle_ranking(ranking_result, {})
    assert math.isnan(evaluation.mean_kendall_tau)
    assert math.isnan(evaluation.top1_agreement_rate)
    assert evaluation.kendall_tau_evaluated_task_count == 0
    assert evaluation.top1_evaluated_task_count == 0


def test_oracle_results_to_frame_columns_and_values():
    task_1 = _ranking("t1", ["a", "b"])
    ranking_result = RankingResult(top_n=5, task_rankings=(task_1,))
    values = {("t1", "a"): 2.0, ("t1", "b"): 1.0}
    evaluation = evaluate_oracle_ranking(ranking_result, values, top_k_values=(1,), ndcg_k_values=(2,))
    frame = oracle_results_to_frame(evaluation)

    assert list(frame["task_id"]) == ["t1"]
    assert frame.loc[0, "kendall_tau"] == pytest.approx(1.0)
    assert frame.loc[0, "top1_agrees"] == True  # noqa: E712
    assert "ndcg_at_2" in frame.columns
    assert "topk_hit_1" in frame.columns
    assert "topk_mean_model_value_1" in frame.columns
    assert "topk_mean_oracle_value_1" in frame.columns


# ---------------------------------------------------------------------------
# describe_across_worlds / paired_differences
# ---------------------------------------------------------------------------

def test_describe_across_worlds_hand_computation():
    values = [1.0, 2.0, 3.0, 4.0]
    summary = describe_across_worlds(values)
    assert summary["mean"] == pytest.approx(2.5)
    assert summary["std"] == pytest.approx(float(np.std(values, ddof=1)))
    assert summary["min"] == pytest.approx(1.0)
    assert summary["max"] == pytest.approx(4.0)
    assert summary["n"] == 4


def test_describe_across_worlds_skips_none_and_nan():
    values = [1.0, None, 3.0, float("nan")]
    summary = describe_across_worlds(values)
    assert summary["n"] == 2
    assert summary["mean"] == pytest.approx(2.0)


def test_describe_across_worlds_empty_is_nan_not_zero():
    summary = describe_across_worlds([])
    assert math.isnan(summary["mean"])
    assert math.isnan(summary["std"])
    assert summary["n"] == 0


def test_describe_across_worlds_single_value_std_is_nan():
    summary = describe_across_worlds([5.0])
    assert summary["n"] == 1
    assert math.isnan(summary["std"])


def test_paired_differences_hand_computation():
    a = {301: 0.5, 302: 0.3, 303: 0.9}
    b = {301: 0.4, 302: 0.3, 303: 0.2}
    summary = paired_differences(a, b)
    # diffs: +0.1, 0.0, +0.7
    assert summary["n"] == 3
    assert summary["n_positive"] == 2
    assert summary["n_zero"] == 1
    assert summary["n_negative"] == 0
    assert summary["mean"] == pytest.approx((0.1 + 0.0 + 0.7) / 3)


def test_paired_differences_ignores_missing_and_none_worlds():
    a = {301: 0.5, 302: None, 303: 0.9}
    b = {301: 0.4, 303: 0.2}  # 302 missing entirely from b, 301/303 present
    summary = paired_differences(a, b)
    # only 301 and 303 are usable (302 missing from b AND None in a)
    assert summary["n"] == 2


# ---------------------------------------------------------------------------
# Structural: no simulator import, no exposure/interaction parameters
# ---------------------------------------------------------------------------

def test_oracle_metrics_imports_no_simulator_module():
    modules = _imported_modules(MODULE_SOURCE)
    simulator_imports = {m for m in modules if m == "simulator" or m.startswith("simulator.")}
    assert simulator_imports == set(), f"evaluation/oracle_metrics.py must never import simulator/: found {simulator_imports}"


def test_oracle_metrics_functions_have_no_exposure_or_interaction_parameters():
    forbidden_substrings = ("exposure", "interaction", "propensity", "hidden_state", "hidden_worker")
    for fn in (task_oracle_result, evaluate_oracle_ranking):
        params = list(inspect.signature(fn).parameters)
        for param in params:
            lowered = param.lower()
            for forbidden in forbidden_substrings:
                assert forbidden not in lowered, (
                    f"{fn.__name__} has a parameter {param!r} suggesting exposure/interaction/hidden-state "
                    "dependence, which primary oracle ranking evaluation (full W(q)) must not have"
                )
