"""
Tests for experiments/two_stage_reranking.py (T0/T1 Two-Stage Reranking
milestone) -- the P2/P3 policy helper (`rerank_top_k`) plus its diagnostic
functions (`kendall_tau_between_rankings`, `positions_changed`,
`top1_preserved`).

Hand-built TaskRanking/RankingResult fixtures throughout (mirrors tests/
test_oracle_metrics.py's own convention) -- this module never touches a
real world, model, or feature frame.
"""

import ast
from pathlib import Path

import pytest

from evaluation.harness import RankedCandidate, RankingResult, TaskRanking, ranking_worker_ids
from experiments.two_stage_reranking import (
    kendall_tau_between_rankings,
    positions_changed,
    rerank_top_k,
    top1_preserved,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_SOURCE = REPO_ROOT / "experiments" / "two_stage_reranking.py"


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


def _t0_ranking(task_id: str, worker_ids_in_t0_order) -> TaskRanking:
    """T0's own ranking for one task -- scores strictly descending so score
    order matches the given worker order, mirroring rank_candidates's own
    'higher score first' convention."""
    n = len(worker_ids_in_t0_order)
    full = tuple(
        RankedCandidate(worker_id=w, score=float(n - i), rank=i + 1)
        for i, w in enumerate(worker_ids_in_t0_order)
    )
    return TaskRanking(task_id=task_id, full_ranking=full, shown_ranking=full[: min(8, n)])


def _result(*task_rankings: TaskRanking) -> RankingResult:
    return RankingResult(top_n=8, task_rankings=task_rankings)


# ===========================================================================
# 1. Import / leakage
# ===========================================================================

def test_imports_no_forbidden_modules():
    imported = _imported_modules(MODULE_SOURCE)
    forbidden_prefixes = ("simulator", "models", "experiments.run_single", "experiments.reward_training_data")
    hit = {m for m in imported if m.split(".")[0] in ("simulator", "models")}
    assert not hit, f"experiments/two_stage_reranking.py imports forbidden module(s): {hit}"


# ===========================================================================
# 2. P0 reproduction: k >= pool size with no T1 disagreement changes nothing
#    structurally beyond the shortlist reorder itself
# ===========================================================================

def test_k_equal_to_pool_size_fully_reorders_by_t1():
    """k == pool size means the ENTIRE pool is the shortlist -- final order
    must exactly equal T1's own ranking (P1-equivalent) when there is no
    protect_top1."""
    t0 = _t0_ranking("t1", ["a", "b", "c", "d"])
    t1_scores = {"t1": {"a": 1.0, "b": 4.0, "c": 3.0, "d": 2.0}}  # T1 fully disagrees with T0

    result = rerank_top_k(_result(t0), t1_scores, k=4)
    final = result.task_rankings[0]
    assert ranking_worker_ids(final.full_ranking) == ["b", "c", "d", "a"]


def test_k_one_matches_t0_exactly():
    """K=1 must behave exactly like T0 -- a single-candidate shortlist has
    nothing to reorder (Phase 15 test 10)."""
    t0 = _t0_ranking("t1", ["a", "b", "c", "d"])
    t1_scores = {"t1": {"a": 0.1, "b": 0.9}}  # only needs to cover the k=1 shortlist ("a")

    result = rerank_top_k(_result(t0), t1_scores, k=1)
    final = result.task_rankings[0]
    assert ranking_worker_ids(final.full_ranking) == ranking_worker_ids(t0.full_ranking)


# ===========================================================================
# 3. P2 changes ONLY the first K positions; outside-K order preserved
# ===========================================================================

def test_p2_changes_only_first_k_positions():
    t0 = _t0_ranking("t1", ["a", "b", "c", "d", "e"])
    t1_scores = {"t1": {"a": 1.0, "b": 5.0, "c": 3.0}}  # k=3 shortlist: a, b, c -- T1 reverses a/b

    result = rerank_top_k(_result(t0), t1_scores, k=3)
    final = ranking_worker_ids(result.task_rankings[0].full_ranking)
    assert final == ["b", "c", "a", "d", "e"]
    assert final[3:] == ["d", "e"]  # untouched suffix, exact T0 order


def test_candidates_outside_shortlist_preserve_t0_relative_order():
    t0 = _t0_ranking("t1", ["a", "b", "c", "d", "e", "f"])
    t1_scores = {"t1": {"a": 2.0, "b": 1.0}}
    result = rerank_top_k(_result(t0), t1_scores, k=2)
    final = ranking_worker_ids(result.task_rankings[0].full_ranking)
    assert final[2:] == ["c", "d", "e", "f"]  # exact T0 suffix order, untouched


def test_t1_cannot_move_an_outside_shortlist_candidate_upward():
    """A candidate outside the shortlist, even with a huge T1 score never
    consulted, can never enter the shortlist's positions."""
    t0 = _t0_ranking("t1", ["a", "b", "c", "d"])
    t1_scores = {"t1": {"a": 0.1, "b": 0.2}}  # k=2 shortlist is {a, b}; c/d never scored/consulted
    result = rerank_top_k(_result(t0), t1_scores, k=2)
    final = ranking_worker_ids(result.task_rankings[0].full_ranking)
    assert final.index("c") == 2 and final.index("d") == 3  # exactly their original T0 positions


# ===========================================================================
# 4. Candidate identity: no duplication, no drop
# ===========================================================================

def test_no_candidates_duplicated_or_dropped():
    t0 = _t0_ranking("t1", ["a", "b", "c", "d", "e"])
    t1_scores = {"t1": {"a": 1.0, "b": 2.0, "c": 3.0}}
    result = rerank_top_k(_result(t0), t1_scores, k=3)
    final = ranking_worker_ids(result.task_rankings[0].full_ranking)
    assert sorted(final) == ["a", "b", "c", "d", "e"]
    assert len(final) == len(set(final)) == 5


# ===========================================================================
# 5. Deterministic tie-breaking (worker_id ascending, matching rank_candidates)
# ===========================================================================

def test_tied_t1_scores_break_ties_by_worker_id_ascending():
    t0 = _t0_ranking("t1", ["c", "b", "a"])
    t1_scores = {"t1": {"c": 5.0, "b": 5.0, "a": 5.0}}  # fully tied
    result = rerank_top_k(_result(t0), t1_scores, k=3)
    final = ranking_worker_ids(result.task_rankings[0].full_ranking)
    assert final == ["a", "b", "c"]  # tie-break: worker_id ascending, identical to rank_candidates


def test_reranking_is_deterministic_for_identical_inputs():
    t0 = _t0_ranking("t1", ["a", "b", "c", "d"])
    t1_scores = {"t1": {"a": 0.3, "b": 0.9, "c": 0.1}}
    result_a = rerank_top_k(_result(t0), t1_scores, k=3)
    result_b = rerank_top_k(_result(t0), t1_scores, k=3)
    assert ranking_worker_ids(result_a.task_rankings[0].full_ranking) == ranking_worker_ids(result_b.task_rankings[0].full_ranking)


# ===========================================================================
# 6. K larger than pool size handled safely
# ===========================================================================

def test_k_larger_than_pool_size_reranks_entire_pool_without_error():
    t0 = _t0_ranking("t1", ["a", "b", "c"])
    t1_scores = {"t1": {"a": 1.0, "b": 3.0, "c": 2.0}}
    result = rerank_top_k(_result(t0), t1_scores, k=100)  # far larger than the 3-candidate pool
    final = ranking_worker_ids(result.task_rankings[0].full_ranking)
    assert final == ["b", "c", "a"]


def test_k_larger_than_pool_size_shown_ranking_still_correct_length():
    t0 = _t0_ranking("t1", ["a", "b", "c"])
    t1_scores = {"t1": {"a": 1.0, "b": 2.0, "c": 3.0}}
    result = rerank_top_k(_result(t0), t1_scores, k=100)
    assert len(result.task_rankings[0].shown_ranking) == len(t0.shown_ranking)


# ===========================================================================
# 7. Invalid k
# ===========================================================================

@pytest.mark.parametrize("bad_k", [0, -1, 1.5, True, "3"])
def test_invalid_k_raises_value_error(bad_k):
    t0 = _t0_ranking("t1", ["a", "b"])
    with pytest.raises(ValueError, match="k must be a positive integer"):
        rerank_top_k(_result(t0), {"t1": {"a": 1.0, "b": 2.0}}, k=bad_k)


# ===========================================================================
# 8. P3 (protect_top1): T0 top-1 always remains position 1
# ===========================================================================

def test_protect_top1_keeps_t0_top1_fixed_at_position_one():
    t0 = _t0_ranking("t1", ["a", "b", "c", "d"])
    t1_scores = {"t1": {"b": 1.0, "c": 9.0}}  # k=3 with protect_top1: shortlist is {b, c} (positions 2-3)
    result = rerank_top_k(_result(t0), t1_scores, k=3, protect_top1=True)
    final = ranking_worker_ids(result.task_rankings[0].full_ranking)
    assert final[0] == "a"  # T0's own top-1, untouched
    assert final == ["a", "c", "b", "d"]


def test_protect_top1_only_allowed_positions_change():
    t0 = _t0_ranking("t1", ["a", "b", "c", "d", "e"])
    t1_scores = {"t1": {"b": 1.0, "c": 2.0, "d": 3.0}}  # k=4, protect_top1 -> shortlist {b,c,d}
    result = rerank_top_k(_result(t0), t1_scores, k=4, protect_top1=True)
    final = ranking_worker_ids(result.task_rankings[0].full_ranking)
    assert final[0] == "a"
    assert final[4] == "e"  # untouched suffix beyond k
    assert set(final[1:4]) == {"b", "c", "d"}


def test_protect_top1_with_k_one_changes_nothing():
    t0 = _t0_ranking("t1", ["a", "b", "c"])
    result = rerank_top_k(_result(t0), {"t1": {}}, k=1, protect_top1=True)  # empty t1_scores never even consulted
    final = ranking_worker_ids(result.task_rankings[0].full_ranking)
    assert final == ["a", "b", "c"]


# ===========================================================================
# 9. Policy does not alter feature values or training data -- structural:
#    this module never imports anything that could touch either.
# ===========================================================================

def test_module_never_imports_feature_or_training_data_construction():
    imported = _imported_modules(MODULE_SOURCE)
    assert not any("feature_sets" in m or "reward_training_data" in m for m in imported)


# ===========================================================================
# Diagnostics: kendall_tau_between_rankings / positions_changed / top1_preserved
# ===========================================================================

def test_kendall_tau_between_rankings_perfect_agreement():
    a = _t0_ranking("t1", ["a", "b", "c", "d"])
    b = _t0_ranking("t1", ["a", "b", "c", "d"])
    assert kendall_tau_between_rankings(a, b) == pytest.approx(1.0)


def test_kendall_tau_between_rankings_perfect_disagreement():
    a = _t0_ranking("t1", ["a", "b", "c", "d"])
    b = _t0_ranking("t1", ["d", "c", "b", "a"])
    assert kendall_tau_between_rankings(a, b) == pytest.approx(-1.0)


def test_kendall_tau_between_rankings_rejects_mismatched_candidate_sets():
    a = _t0_ranking("t1", ["a", "b", "c"])
    b = _t0_ranking("t1", ["a", "b", "x"])
    with pytest.raises(ValueError):
        kendall_tau_between_rankings(a, b)


def test_positions_changed_counts_correctly():
    a = _t0_ranking("t1", ["a", "b", "c", "d"])
    b = _t0_ranking("t1", ["b", "a", "c", "d"])
    assert positions_changed(a, b) == 2  # positions 1 and 2 differ; 3 and 4 match


def test_positions_changed_zero_for_identical_rankings():
    a = _t0_ranking("t1", ["a", "b", "c"])
    b = _t0_ranking("t1", ["a", "b", "c"])
    assert positions_changed(a, b) == 0


def test_top1_preserved_true_and_false():
    a = _t0_ranking("t1", ["a", "b", "c"])
    same = _t0_ranking("t1", ["a", "c", "b"])
    different = _t0_ranking("t1", ["b", "a", "c"])
    assert top1_preserved(a, same) is True
    assert top1_preserved(a, different) is False
