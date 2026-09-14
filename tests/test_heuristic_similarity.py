"""
Tests for experiments/heuristic_similarity.py -- the M9 scientific-
validation follow-up's direct model-vs-deterministic-heuristic diagnostic.

Core thesis under test: this module measures similarity between a model's
ranking (quantity C) and the DETERMINISTIC heuristic ranking (quantity A)
-- never quantity B (actual, epsilon-randomized historical exposure,
which evaluation.exposure_metrics already measures against). It never
reads world.interactions, exposure, propensity, or hidden state; it is
independent of epsilon by construction (deterministic_heuristic_ranking
takes no RNG parameter at all); and it produces the identical two numbers
for any Ranker's output (B0/B1/naive_booking alike).

Fixtures are small, local, and self-contained (mirrors tests/
test_exposure_replay_integration.py's own convention): one zone (so every
candidate is equidistant from the task, distance never breaks a tie) and
one shared declared_category (so category_match is tied for every
candidate too) -- this makes the deterministic heuristic's ranking
collapse to pure worker_id-ascending, which is trivial to construct a
model ranking that exactly matches or exactly reverses.
"""

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.harness import rank_candidates
from experiments.heuristic_similarity import (
    HeuristicSimilarity,
    TaskHeuristicSimilarity,
    compute_heuristic_similarity,
)
from experiments.run_single import ObservableWorld
from simulator.exposure_policy import deterministic_heuristic_ranking
from simulator import candidate_filter

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULE_SOURCE = REPO_ROOT / "experiments" / "heuristic_similarity.py"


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
# Fixtures: one zone, one shared category -- heuristic ranking collapses to
# pure worker_id-ascending (category_match and distance are tied for every
# candidate), so a model ranking can be built to exactly match or exactly
# reverse it, deterministically.
# ---------------------------------------------------------------------------

def _taxonomy() -> dict:
    return {
        "categories": [{"category_id": "plumbing"}],
        "sub_skills": [], "crosscutting_skills": [], "bridge_skills": [],
        "task_types": [{"task_type_id": "t", "category_weights": {"plumbing": 1.0}}],
    }


def _zones() -> dict:
    return {"zones": [{"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"}]}


def _task(task_id="task_1", posted_at=pd.Timestamp("2024-03-01")) -> pd.Series:
    return pd.Series(dict(
        task_id=task_id, posted_at=posted_at, customer_id="cust_1", zone_id="z1",
        declared_category="plumbing", free_text="fix pipe", urgency=2, budget=100.0,
    ))


def _workers(worker_ids: list) -> pd.DataFrame:
    n = len(worker_ids)
    return pd.DataFrame({
        "worker_id": worker_ids,
        "zone_id": ["z1"] * n,
        "service_radius_km": [50.0] * n,
        "declared_category": ["plumbing"] * n,
        "declared_subskill_tags": [[] for _ in range(n)],
        "years_experience": [1] * n,
        "declared_price": [100.0] * n,
        "verification_flag": [True] * n,
        "joined_at": [pd.Timestamp("2023-01-01")] * n,
    })


def _world(task: pd.Series, workers: pd.DataFrame) -> ObservableWorld:
    return ObservableWorld(
        world_id="test_world",
        workers=workers,
        customers=pd.DataFrame({"customer_id": ["cust_1"]}),
        tasks=pd.DataFrame([task]),
        interactions=pd.DataFrame(columns=[
            "interaction_id", "task_id", "worker_id", "rank_position", "funnel_depth",
            "booking_outcome", "rating", "viewed_at", "contacted_at", "booked_at",
            "completed_at", "policy_id",
        ]),
        split_assignment=pd.DataFrame({"task_id": [task["task_id"]], "split_name": ["test"], "day_index": [0]}),
    )


def _ranking_from_scores(task_id: str, scores: dict, top_n: int):
    frame = pd.DataFrame({
        "task_id": [task_id] * len(scores),
        "worker_id": list(scores.keys()),
        "score": list(scores.values()),
    })
    return rank_candidates(frame, top_n=top_n)


# ---------------------------------------------------------------------------
# 1. Deterministic heuristic ranking is reconstructed via the real,
#    unmodified function -- not re-derived independently.
# ---------------------------------------------------------------------------

def test_reconstructed_heuristic_matches_deterministic_heuristic_ranking_directly():
    worker_ids = ["worker_3", "worker_1", "worker_2"]
    task = _task()
    workers = _workers(worker_ids)
    world = _world(task, workers)

    zone_centroid_map = candidate_filter.zone_centroids(_zones())
    candidate_workers = candidate_filter.compute_candidate_pool(task, world.workers, _taxonomy(), zone_centroid_map, 1.3)
    expected_heuristic = deterministic_heuristic_ranking(task, candidate_workers, _taxonomy(), zone_centroid_map, 1.3)

    # Tied category+distance -> pure worker_id ascending.
    assert list(expected_heuristic["worker_id"]) == ["worker_1", "worker_2", "worker_3"]

    # A model ranking that exactly matches this order should score tau=1.0
    # (proven in test 2 below) -- this test only pins down what the
    # reconstructed heuristic itself looks like, independently.
    ranking = _ranking_from_scores(task["task_id"], {"worker_1": 3.0, "worker_2": 2.0, "worker_3": 1.0}, top_n=3)
    result = compute_heuristic_similarity(ranking, world, _taxonomy(), _zones(), detour_factor=1.3)
    assert result.mean_kendall_tau == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 2. Identical model/heuristic ranking -> maximum similarity.
# ---------------------------------------------------------------------------

def test_identical_ranking_gives_maximum_similarity():
    worker_ids = ["worker_1", "worker_2", "worker_3", "worker_4"]
    task = _task()
    world = _world(task, _workers(worker_ids))

    # Heuristic order (tied category+distance) is worker_id ascending;
    # give the model the SAME order via descending scores.
    ranking = _ranking_from_scores(task["task_id"], {"worker_1": 4.0, "worker_2": 3.0, "worker_3": 2.0, "worker_4": 1.0}, top_n=4)
    result = compute_heuristic_similarity(ranking, world, _taxonomy(), _zones(), detour_factor=1.3)

    assert result.mean_kendall_tau == pytest.approx(1.0)
    assert result.top1_agreement_rate == pytest.approx(1.0)
    assert result.task_count == 1
    assert result.kendall_tau_evaluated_task_count == 1
    assert result.top1_evaluated_task_count == 1
    assert result.task_results[0].top1_agrees is True


# ---------------------------------------------------------------------------
# 3. Deliberately reversed ranking -> minimum similarity.
# ---------------------------------------------------------------------------

def test_reversed_ranking_gives_minimum_similarity():
    worker_ids = ["worker_1", "worker_2", "worker_3", "worker_4"]
    task = _task()
    world = _world(task, _workers(worker_ids))

    # Model ranks in the OPPOSITE order to the heuristic (worker_id
    # descending, since the heuristic is worker_id ascending here).
    ranking = _ranking_from_scores(task["task_id"], {"worker_1": 1.0, "worker_2": 2.0, "worker_3": 3.0, "worker_4": 4.0}, top_n=4)
    result = compute_heuristic_similarity(ranking, world, _taxonomy(), _zones(), detour_factor=1.3)

    assert result.mean_kendall_tau == pytest.approx(-1.0)
    assert result.top1_agreement_rate == pytest.approx(0.0)
    assert result.task_results[0].top1_agrees is False


def test_single_candidate_task_is_excluded_from_tau_but_counted_for_top1():
    task = _task()
    world = _world(task, _workers(["worker_1"]))
    ranking = _ranking_from_scores(task["task_id"], {"worker_1": 1.0}, top_n=1)
    result = compute_heuristic_similarity(ranking, world, _taxonomy(), _zones(), detour_factor=1.3)

    assert result.task_results[0].kendall_tau is None
    assert result.task_results[0].top1_agrees is True
    assert result.kendall_tau_evaluated_task_count == 0
    assert np.isnan(result.mean_kendall_tau)
    assert result.top1_evaluated_task_count == 1
    assert result.top1_agreement_rate == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 4. No hidden-state information is used.
# ---------------------------------------------------------------------------

def test_heuristic_similarity_imports_no_hidden_state_modules():
    imported = _imported_modules(MODULE_SOURCE)
    forbidden = {
        "simulator.hidden_state", "simulator.suitability", "simulator.behavior_model",
        "simulator.worker_gen", "simulator.customer_gen", "simulator.task_gen", "simulator.replay",
    }
    hit = imported & forbidden
    assert not hit, f"experiments/heuristic_similarity.py imports forbidden module(s): {hit}"


def _source_without_docstring(func) -> str:
    """`inspect.getsource(func)` includes the function's OWN docstring
    inline -- this strips it via the AST (rather than string-matching a
    known docstring, which would silently stop working the moment the
    docstring's wording changes) so a leakage-term scan only ever sees
    real code, never prose that legitimately DISCUSSES the terms being
    checked for (mirrors tests/test_reward_model.py's own module-
    docstring-vs-code distinction, applied here at the function level)."""
    tree = ast.parse(inspect.getsource(func))
    function_node = tree.body[0]
    docstring = ast.get_docstring(function_node)
    body_nodes = function_node.body[1:] if docstring is not None else function_node.body
    return "\n".join(ast.unparse(node) for node in body_nodes)


def test_heuristic_similarity_never_reads_interactions_exposure_or_propensity():
    body = _source_without_docstring(compute_heuristic_similarity)
    for forbidden_term in ("interactions", "propensity", "exposure_rank", "ActualExposure", "apply_exposure_policy"):
        assert forbidden_term not in body, f"compute_heuristic_similarity code references forbidden term {forbidden_term!r}"


# ---------------------------------------------------------------------------
# 5. Independent of epsilon-random exposure entirely.
# ---------------------------------------------------------------------------

def test_function_signature_has_no_rng_or_epsilon_parameter():
    params = list(inspect.signature(compute_heuristic_similarity).parameters)
    assert "rng" not in params
    assert "epsilon" not in params
    assert "world_seed" not in params  # no RNG stream to seed -- this function is pure


def test_result_is_unaffected_by_world_interactions_content():
    """Mutating/emptying world.interactions must not change the result --
    this diagnostic never reads it (quantity A, never quantity B)."""
    worker_ids = ["worker_1", "worker_2", "worker_3"]
    task = _task()
    world = _world(task, _workers(worker_ids))
    ranking = _ranking_from_scores(task["task_id"], {"worker_1": 1.0, "worker_2": 3.0, "worker_3": 2.0}, top_n=3)

    result_empty = compute_heuristic_similarity(ranking, world, _taxonomy(), _zones(), detour_factor=1.3)

    world_with_fake_interactions = ObservableWorld(
        world_id=world.world_id, workers=world.workers, customers=world.customers,
        tasks=world.tasks,
        interactions=pd.DataFrame([{
            "interaction_id": "i1", "task_id": task["task_id"], "worker_id": "worker_1",
            "rank_position": 1, "funnel_depth": 4, "booking_outcome": "completed", "rating": 5.0,
            "viewed_at": pd.NaT, "contacted_at": pd.NaT, "booked_at": pd.NaT, "completed_at": pd.NaT,
            "policy_id": "baseline_v1",
        }]),
        split_assignment=world.split_assignment,
    )
    result_with_interactions = compute_heuristic_similarity(
        ranking, world_with_fake_interactions, _taxonomy(), _zones(), detour_factor=1.3,
    )

    assert result_empty.mean_kendall_tau == pytest.approx(result_with_interactions.mean_kendall_tau)
    assert result_empty.top1_agreement_rate == pytest.approx(result_with_interactions.top1_agreement_rate)


# ---------------------------------------------------------------------------
# 6. B0/B1/naive_booking are all comparable through the same diagnostic.
# ---------------------------------------------------------------------------

def test_b0_b1_naive_booking_all_produce_a_valid_result_on_a_real_world(tmp_path):
    import sys

    sys.path.insert(0, str(REPO_ROOT / "tests"))
    from test_run_multi import make_small_taxonomy, make_small_zones, make_world_config, VALID_B1_WEIGHTS, _roots

    from experiments.run_single import acquire_world, run_single

    taxonomy, zones, world_config = make_small_taxonomy(), make_small_zones(), make_world_config()
    roots = _roots(tmp_path)
    world = acquire_world(world_config["world_seed"], world_config, taxonomy, zones, **roots)

    for model_config in (
        {"model_type": "b0", "model_seed": 0},
        {"model_type": "b1", "model_seed": 0, "weights": VALID_B1_WEIGHTS},
        {"model_type": "naive_booking", "model_seed": 0},
    ):
        result = run_single(
            world_seed=world_config["world_seed"], world_config=world_config,
            taxonomy=taxonomy, zones=zones, model_config=model_config, **roots,
        )
        ranking = rank_candidates(result.scores["test"], top_n=world_config["exposure_top_n"])
        similarity = compute_heuristic_similarity(ranking, world, taxonomy, zones, world_config["detour_factor"])

        assert isinstance(similarity, HeuristicSimilarity)
        assert -1.0 <= similarity.mean_kendall_tau <= 1.0 or np.isnan(similarity.mean_kendall_tau)
        assert 0.0 <= similarity.top1_agreement_rate <= 1.0 or np.isnan(similarity.top1_agreement_rate)
        assert similarity.task_count == len(ranking.task_rankings)


# ---------------------------------------------------------------------------
# Population-mismatch guard
# ---------------------------------------------------------------------------

def test_mismatched_worker_population_raises():
    task = _task()
    world = _world(task, _workers(["worker_1", "worker_2"]))
    # A ranking naming a worker NOT in this world's candidate pool at all.
    ranking = _ranking_from_scores(task["task_id"], {"worker_1": 1.0, "ghost_worker": 2.0}, top_n=2)
    with pytest.raises(ValueError):
        compute_heuristic_similarity(ranking, world, _taxonomy(), _zones(), detour_factor=1.3)
