"""
Tests for the exposure + replay integration seam added to
experiments/run_single.py: ActualExposure, build_exposure_rng,
compute_actual_exposure, replay_actual_exposure.

Core thesis under test: model ranking (evaluation.harness.TaskRanking) and
actual exposure (ActualExposure) are two INDEPENDENT computations over the
same candidate pool W(q) -- never one derived from the other -- and only
actual exposure ever reaches simulator.replay.replay_funnel. These tests
prove that causal separation directly, plus the supporting invariants
(complete-pool access, propensity reuse, RNG provenance, empty-pool
handling, hidden-state isolation, no simulator contamination of the pure
ranking layer, model-agnosticism).

Per the existing test-suite convention (tests/test_replay.py,
tests/test_exposure_policy.py), fixtures are small, local, and
self-contained rather than imported from another test file.
"""

import ast
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from evaluation.harness import rank_candidates, ranking_worker_ids
from experiments.run_single import (
    ActualExposure,
    build_exposure_rng,
    compute_actual_exposure,
    replay_actual_exposure,
)
from simulator import exposure_policy
from simulator.candidate_filter import compute_candidate_pool, zone_centroids
from simulator.replay import KeyedReplayDrawSource, replay_funnel

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN_SINGLE_SOURCE = REPO_ROOT / "experiments" / "run_single.py"
HARNESS_SOURCE = REPO_ROOT / "evaluation" / "harness.py"
REPLAY_SOURCE = REPO_ROOT / "simulator" / "replay.py"


# ---------------------------------------------------------------------------
# Local, self-contained fixtures
# ---------------------------------------------------------------------------

def _make_workers(worker_ids) -> pd.DataFrame:
    n = len(worker_ids)
    return pd.DataFrame({
        "worker_id": list(worker_ids),
        "zone_id": ["z1"] * n,
        "service_radius_km": [50.0] * n,
        "declared_category": ["plumbing"] * n,
        "declared_subskill_tags": [[] for _ in range(n)],
        "years_experience": [1] * n,
        "declared_price": [100.0] * n,
        "verification_flag": [True] * n,
        "joined_at": [pd.Timestamp("2024-01-01")] * n,
    })


def _make_task(**overrides) -> pd.Series:
    base = dict(
        task_id="task_000001", customer_id="cust_000001", zone_id="z1",
        declared_category="plumbing", free_text="x", urgency=1,
        budget=100.0, posted_at=pd.Timestamp("2024-06-01"),
    )
    base.update(overrides)
    return pd.Series(base)


def _taxonomy() -> dict:
    return {"categories": [{"category_id": "plumbing"}], "bridge_skills": []}


def _zones() -> dict:
    return {"zones": [{"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"}]}


def _make_worker_hidden_state(**overrides) -> dict:
    base = dict(
        S=0.5, true_reliability=0.5, true_competence=0.5,
        category_match_score=1.0, price_fit=1.0, verification_flag=True,
    )
    base.update(overrides)
    return base


def _make_hidden_state_bundle(worker_ids, **overrides) -> dict:
    customer = dict(
        customer_type="satisficer", price_sensitivity=0.5,
        trust_sensitivity=0.5, comparison_thoroughness=0.5,
    )
    bundle = dict(customer=customer, urgency=1, posted_at=pd.Timestamp("2024-06-01"))
    bundle.update(overrides)
    bundle["workers"] = {w: _make_worker_hidden_state() for w in worker_ids}
    return bundle


def _wq_and_centroids(worker_ids, task=None):
    task = task if task is not None else _make_task()
    workers = _make_workers(worker_ids)
    centroids = zone_centroids(_zones())
    pool = compute_candidate_pool(task, workers, _taxonomy(), centroids, detour_factor=1.3)
    return task, workers, pool, centroids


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


def _called_names(func) -> set:
    """Names of every function/attribute called inside `func`'s body -- used
    to prove a thin wrapper calls only what it claims to."""
    source = inspect.getsource(func)
    tree = ast.parse(source)
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.add(node.func.attr)
    return names


# ===========================================================================
# PART 14 (mandatory): the causal boundary itself
# ===========================================================================

def test_replay_receives_actual_exposure_not_model_full_or_shown_ranking():
    """W(q) = [A,B,C,D]; model full ranking = A,B,C,D; model shown (top_n=2)
    = A,B; actual exposure (hand-constructed, decoupled from any particular
    stochastic draw) = B,D. Replay must receive exactly B,D -- never A,B and
    never A,B,C,D."""
    worker_ids = ["worker_000001", "worker_000002", "worker_000003", "worker_000004"]  # A,B,C,D
    task, workers, pool, centroids = _wq_and_centroids(worker_ids)
    assert list(pool["worker_id"]) == worker_ids

    score_frame = pd.DataFrame({
        "task_id": [task["task_id"]] * 4, "worker_id": worker_ids, "score": [4.0, 3.0, 2.0, 1.0],
    })
    ranking = rank_candidates(score_frame, top_n=2).task_rankings[0]
    model_full = ranking_worker_ids(ranking.full_ranking)
    model_shown = ranking_worker_ids(ranking.shown_ranking)
    assert model_full == ["worker_000001", "worker_000002", "worker_000003", "worker_000004"]
    assert model_shown == ["worker_000001", "worker_000002"]

    actual_exposure = ActualExposure(
        task_id=task["task_id"], policy_id="baseline_v1",
        exposed_ranking=("worker_000002", "worker_000004"),  # B, D
        exposure_records=pd.DataFrame({
            "task_id": [task["task_id"]] * 2, "worker_id": ["worker_000002", "worker_000004"],
            "rank_position": [1, 2], "propensity": [0.4, 0.4], "policy_id": ["baseline_v1"] * 2,
        }),
    )

    bundle = _make_hidden_state_bundle(worker_ids)
    rng = KeyedReplayDrawSource(world_seed=1, task_id=task["task_id"])
    result = replay_actual_exposure(actual_exposure, bundle, rng)

    observed = [row["worker_id"] for row in result["interactions"]]
    assert observed == ["worker_000002", "worker_000004"]
    assert observed != model_shown
    assert observed != model_full


def test_epsilon_exposure_can_select_a_worker_outside_model_topn_using_the_real_policy():
    """Non-hand-constructed version of the same claim: the REAL
    exposure_policy.apply_exposure_policy, with epsilon=1 (always-random
    branch) over the full W(q), can and does select a worker the model's
    top_n=2 never showed -- proving exposure genuinely has access to the
    full pool, not just the model's shown_ranking."""
    worker_ids = ["worker_000001", "worker_000002", "worker_000003", "worker_000004"]
    task, workers, pool, centroids = _wq_and_centroids(worker_ids)
    model_shown = {"worker_000001", "worker_000002"}  # model's own top_n=2, arbitrary scores

    found_outside_model_topn = False
    for world_seed in range(30):
        rng = build_exposure_rng(world_seed)
        exposure = compute_actual_exposure(
            task, pool, _taxonomy(), centroids, detour_factor=1.3,
            epsilon=1.0, top_n=2, rng=rng,
        )
        if set(exposure.exposed_ranking) - model_shown:
            found_outside_model_topn = True
            break
    assert found_outside_model_topn, "epsilon=1.0 exposure never once selected a worker outside the model's top_n across 30 seeds"


# ===========================================================================
# EXPOSURE (1-12)
# ===========================================================================

def test_model_full_ranking_is_unchanged_by_computing_exposure():
    worker_ids = ["worker_000001", "worker_000002", "worker_000003"]
    task, workers, pool, centroids = _wq_and_centroids(worker_ids)
    score_frame = pd.DataFrame({"task_id": [task["task_id"]] * 3, "worker_id": worker_ids, "score": [1.0, 2.0, 3.0]})
    ranking = rank_candidates(score_frame, top_n=2).task_rankings[0]
    full_before = ranking_worker_ids(ranking.full_ranking)

    rng = build_exposure_rng(42)
    compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon=0.5, top_n=2, rng=rng)

    assert ranking_worker_ids(ranking.full_ranking) == full_before


def test_model_shown_ranking_is_unchanged_by_computing_exposure():
    worker_ids = ["worker_000001", "worker_000002", "worker_000003"]
    task, workers, pool, centroids = _wq_and_centroids(worker_ids)
    score_frame = pd.DataFrame({"task_id": [task["task_id"]] * 3, "worker_id": worker_ids, "score": [1.0, 2.0, 3.0]})
    ranking = rank_candidates(score_frame, top_n=2).task_rankings[0]
    shown_before = ranking_worker_ids(ranking.shown_ranking)

    rng = build_exposure_rng(42)
    compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon=0.5, top_n=2, rng=rng)

    assert ranking_worker_ids(ranking.shown_ranking) == shown_before


def test_actual_exposure_is_a_distinct_type_from_task_ranking():
    from evaluation.harness import TaskRanking
    assert ActualExposure is not TaskRanking
    assert set(ActualExposure.__dataclass_fields__) == {"task_id", "policy_id", "exposed_ranking", "exposure_records"}


def test_exposure_operates_over_the_complete_pool_not_a_model_restricted_subset():
    """apply_exposure_policy's epsilon branch permutes candidate_workers as
    supplied -- passing all 5 of W(q) (never a 2-row model-shown subset)
    means every one of the 5 is a possible permutation member."""
    worker_ids = ["worker_000001", "worker_000002", "worker_000003", "worker_000004", "worker_000005"]
    task, workers, pool, centroids = _wq_and_centroids(worker_ids)
    assert len(pool) == 5

    seen_workers = set()
    for world_seed in range(40):
        rng = build_exposure_rng(world_seed)
        exposure = compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon=1.0, top_n=5, rng=rng)
        seen_workers.update(exposure.exposed_ranking)
    assert seen_workers == set(worker_ids)


def test_exposure_output_contains_no_worker_outside_wq():
    worker_ids = ["worker_000001", "worker_000002", "worker_000003"]
    task, workers, pool, centroids = _wq_and_centroids(worker_ids)
    rng = build_exposure_rng(7)
    exposure = compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon=0.5, top_n=3, rng=rng)
    assert set(exposure.exposed_ranking) <= set(worker_ids)


def test_exposure_output_contains_no_duplicates():
    worker_ids = ["worker_000001", "worker_000002", "worker_000003", "worker_000004"]
    task, workers, pool, centroids = _wq_and_centroids(worker_ids)
    for world_seed in range(15):
        rng = build_exposure_rng(world_seed)
        exposure = compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon=1.0, top_n=4, rng=rng)
        assert len(exposure.exposed_ranking) == len(set(exposure.exposed_ranking))


def test_exposure_output_contains_at_most_topn_workers():
    worker_ids = [f"worker_{i:06d}" for i in range(1, 8)]
    task, workers, pool, centroids = _wq_and_centroids(worker_ids)
    rng = build_exposure_rng(3)
    exposure = compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon=0.3, top_n=3, rng=rng)
    assert len(exposure.exposed_ranking) <= 3


def test_observed_ranks_are_contiguous_from_one():
    worker_ids = ["worker_000001", "worker_000002", "worker_000003"]
    task, workers, pool, centroids = _wq_and_centroids(worker_ids)
    rng = build_exposure_rng(9)
    exposure = compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon=0.5, top_n=3, rng=rng)
    assert sorted(exposure.exposure_records["rank_position"]) == list(range(1, len(exposure.exposed_ranking) + 1))


def test_deterministic_branch_exposure_is_reproducible():
    """epsilon effectively zero (always deterministic branch) -- two
    independent rng instances from the same world_seed must agree."""
    worker_ids = ["worker_000001", "worker_000002", "worker_000003"]
    task, workers, pool, centroids = _wq_and_centroids(worker_ids)
    epsilon = 1e-9

    exposure_a = compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon, top_n=3, rng=build_exposure_rng(11))
    exposure_b = compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon, top_n=3, rng=build_exposure_rng(11))
    assert exposure_a.exposed_ranking == exposure_b.exposed_ranking


def test_epsilon_randomized_exposure_is_reproducible_with_the_same_rng_seed():
    worker_ids = ["worker_000001", "worker_000002", "worker_000003", "worker_000004"]
    task, workers, pool, centroids = _wq_and_centroids(worker_ids)

    exposure_a = compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon=1.0, top_n=4, rng=build_exposure_rng(21))
    exposure_b = compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon=1.0, top_n=4, rng=build_exposure_rng(21))
    assert exposure_a.exposed_ranking == exposure_b.exposed_ranking
    pd.testing.assert_frame_equal(exposure_a.exposure_records, exposure_b.exposure_records)


def test_different_rng_seeds_can_produce_different_valid_exposures():
    worker_ids = ["worker_000001", "worker_000002", "worker_000003", "worker_000004"]
    task, workers, pool, centroids = _wq_and_centroids(worker_ids)

    results = {
        compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon=1.0, top_n=4, rng=build_exposure_rng(s)).exposed_ranking
        for s in range(10)
    }
    assert len(results) > 1, "10 different world seeds under epsilon=1.0 produced only one distinct exposure ordering"


# ===========================================================================
# PROPENSITY (14-17)
# ===========================================================================

def test_propensity_matches_the_canonical_compute_rank_propensity_function():
    worker_ids = ["worker_000001", "worker_000002", "worker_000003"]
    task, workers, pool, centroids = _wq_and_centroids(worker_ids)
    epsilon = 0.2
    rng = build_exposure_rng(5)
    exposure = compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon, top_n=3, rng=rng)

    heuristic = exposure_policy.deterministic_heuristic_ranking(task, pool, _taxonomy(), centroids, 1.3)
    heuristic_rank_by_worker = dict(zip(heuristic["worker_id"], heuristic["heuristic_rank"]))

    for _, row in exposure.exposure_records.iterrows():
        expected = exposure_policy.compute_rank_propensity(
            row["rank_position"], heuristic_rank_by_worker[row["worker_id"]], epsilon, len(pool),
        )
        assert row["propensity"] == pytest.approx(expected)


def test_run_single_does_not_duplicate_the_propensity_formula():
    source = RUN_SINGLE_SOURCE.read_text()
    assert "def compute_rank_propensity" not in source
    assert "1 - epsilon" not in source
    assert "1-epsilon" not in source
    assert "(1.0 - epsilon)" not in source


def test_no_propensity_column_added_to_interaction_rows():
    worker_ids = ["worker_000001", "worker_000002"]
    task, workers, pool, centroids = _wq_and_centroids(worker_ids)
    rng = build_exposure_rng(1)
    exposure = compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon=0.5, top_n=2, rng=rng)

    bundle = _make_hidden_state_bundle(worker_ids)
    replay_rng = KeyedReplayDrawSource(world_seed=1, task_id=task["task_id"])
    result = replay_actual_exposure(exposure, bundle, replay_rng)

    for row in result["interactions"]:
        assert "propensity" not in row


def test_every_exposed_worker_rank_pair_can_be_passed_to_the_canonical_propensity_api():
    worker_ids = ["worker_000001", "worker_000002", "worker_000003", "worker_000004"]
    task, workers, pool, centroids = _wq_and_centroids(worker_ids)
    epsilon = 0.4
    rng = build_exposure_rng(6)
    exposure = compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon, top_n=4, rng=rng)

    heuristic = exposure_policy.deterministic_heuristic_ranking(task, pool, _taxonomy(), centroids, 1.3)
    heuristic_rank_by_worker = dict(zip(heuristic["worker_id"], heuristic["heuristic_rank"]))

    for _, row in exposure.exposure_records.iterrows():
        # must not raise
        exposure_policy.compute_rank_propensity(
            row["rank_position"], heuristic_rank_by_worker[row["worker_id"]], epsilon, len(pool),
        )


# ===========================================================================
# REPLAY (18-26)
# ===========================================================================

def test_replay_actual_exposure_contract_is_a_pure_passthrough_to_replay_funnel():
    """AST proof (not just behavioral): the only call inside
    replay_actual_exposure's body is replay_funnel itself -- no candidate
    filtering, no suitability lookup, no persistence, no metric call is
    smuggled in."""
    called = _called_names(replay_actual_exposure)
    assert called == {"replay_funnel", "list"}


def test_replay_funnel_three_argument_contract_is_unchanged():
    params = list(inspect.signature(replay_funnel).parameters)
    assert params == ["ranking", "hidden_state_bundle", "rng"]


def test_replay_output_contains_only_actually_exposed_workers():
    worker_ids = ["worker_000001", "worker_000002", "worker_000003", "worker_000004"]
    task, workers, pool, centroids = _wq_and_centroids(worker_ids)
    rng = build_exposure_rng(2)
    exposure = compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon=0.6, top_n=2, rng=rng)

    bundle = _make_hidden_state_bundle(worker_ids)
    replay_rng = KeyedReplayDrawSource(world_seed=2, task_id=task["task_id"])
    result = replay_actual_exposure(exposure, bundle, replay_rng)

    observed_workers = {row["worker_id"] for row in result["interactions"]}
    assert observed_workers == set(exposure.exposed_ranking)
    assert observed_workers <= set(worker_ids)


def test_simulator_hidden_state_module_is_unmodified_this_milestone():
    """simulator/hidden_state.py is off-limits this (Exposure + Replay
    Integration) milestone -- confirmed via the actual repository's git
    status rather than assumed.

    simulator/replay.py and simulator/behavior_model.py are deliberately
    NOT checked here: the later Ground-Truth Reconstruction milestone has
    its own explicit, narrow mandate to touch them (promoting
    _build_task_hidden_state_bundle to a public, re-exported
    build_task_hidden_state_bundle) -- a pure rename plus re-export with
    zero behavioral change, proven by every pre-existing behavior_model/
    replay test still passing unchanged. See
    tests/test_ground_truth_reconstruction.py for that milestone's own,
    much more specific "no duplicate implementation" and "semantics
    unchanged" checks.

    simulator/exposure_policy.py is ALSO deliberately NOT checked here, for
    the identical reason, one milestone later: M14-B (Softmax Logging
    Policy) has its own explicit, narrow mandate to extend it -- purely
    ADDITIVELY (a second, independent logging-policy family,
    `softmax_top1_heuristic_fill`; `apply_exposure_policy`/`generate_
    exposure`/`compute_rank_propensity`/`EXPOSURE_SPAWN_KEY`/`DEFAULT_
    POLICY_ID` are all byte-for-byte unchanged, proven by every one of
    THIS file's own pre-existing tests still passing unchanged, plus every
    pre-existing test in tests/test_exposure_policy.py). That file's own
    `test_baseline_v1_identity_constants_unchanged` and `test_baseline_
    generate_exposure_unaffected_by_softmax_module_additions` are the
    up-to-date, milestone-appropriate "baseline_v1 semantics unchanged"
    guard for exposure_policy.py now, mirroring exactly how test_ground_
    truth_reconstruction.py already took over that role for replay.py/
    behavior_model.py."""
    import subprocess
    diff = subprocess.run(
        ["git", "diff", "--stat", "--", "simulator/hidden_state.py"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout
    assert diff.strip() == "", f"simulator/hidden_state.py unexpectedly modified:\n{diff}"


# ===========================================================================
# RNG (27-31)
# ===========================================================================

def test_ranking_layer_introduces_no_randomness_still_holds():
    """Inherited guarantee from the ranking milestone (tests/test_ranking.py)
    -- re-affirmed here since this milestone touches the same call path."""
    source = HARNESS_SOURCE.read_text()
    assert "np.random" not in source
    assert "SeedSequence" not in source


def test_build_exposure_rng_uses_the_existing_exposure_spawn_key():
    seed_seq_a = np.random.SeedSequence(entropy=123, spawn_key=exposure_policy.EXPOSURE_SPAWN_KEY)
    rng_a = np.random.default_rng(seed_seq_a)
    rng_b = build_exposure_rng(123)
    # Same construction -> identical draw stream.
    assert rng_a.random() == rng_b.random()


def test_replay_actual_exposure_uses_keyed_replay_draw_source_type():
    from simulator.behavior_model import KeyedReplayDrawSource as OriginalKeyedReplayDrawSource
    assert KeyedReplayDrawSource is OriginalKeyedReplayDrawSource  # re-export, not a copy


def test_same_world_task_worker_stage_reproduces_the_same_replay_draws():
    worker_ids = ["worker_000001", "worker_000002"]
    exposure = ActualExposure(
        task_id="task_000005", policy_id="baseline_v1",
        exposed_ranking=("worker_000001", "worker_000002"),
        exposure_records=pd.DataFrame(),
    )
    bundle = _make_hidden_state_bundle(worker_ids)

    result_a = replay_actual_exposure(exposure, bundle, KeyedReplayDrawSource(world_seed=77, task_id="task_000005"))
    result_b = replay_actual_exposure(exposure, bundle, KeyedReplayDrawSource(world_seed=77, task_id="task_000005"))
    assert result_a == result_b


def test_replay_draw_identity_is_independent_of_which_actual_exposure_metadata_is_attached():
    """Two ActualExposure objects with the SAME exposed_ranking but
    different (irrelevant) exposure_records/policy_id metadata must replay
    identically -- replay_actual_exposure only ever reads exposed_ranking."""
    worker_ids = ["worker_000001", "worker_000002"]
    bundle = _make_hidden_state_bundle(worker_ids)

    exposure_a = ActualExposure(
        task_id="task_000009", policy_id="baseline_v1",
        exposed_ranking=("worker_000001", "worker_000002"),
        exposure_records=pd.DataFrame({"propensity": [0.1, 0.2]}),
    )
    exposure_b = ActualExposure(
        task_id="task_000009", policy_id="a_totally_different_policy_id",
        exposed_ranking=("worker_000001", "worker_000002"),
        exposure_records=pd.DataFrame({"propensity": [0.9, 0.95]}),
    )

    result_a = replay_actual_exposure(exposure_a, bundle, KeyedReplayDrawSource(world_seed=5, task_id="task_000009"))
    result_b = replay_actual_exposure(exposure_b, bundle, KeyedReplayDrawSource(world_seed=5, task_id="task_000009"))
    assert result_a == result_b


# ===========================================================================
# EMPTY CASES (32-33)
# ===========================================================================

def test_empty_candidate_pool_produces_empty_exposure():
    task = _make_task(declared_category="cleaning")  # no worker holds this category
    workers = _make_workers(["worker_000001"])
    taxonomy = {"categories": [{"category_id": "plumbing"}, {"category_id": "cleaning"}], "bridge_skills": []}
    centroids = zone_centroids(_zones())
    pool = compute_candidate_pool(task, workers, taxonomy, centroids, detour_factor=1.3)
    assert len(pool) == 0

    rng = build_exposure_rng(1)
    exposure = compute_actual_exposure(task, pool, taxonomy, centroids, 1.3, epsilon=0.5, top_n=5, rng=rng)
    assert exposure.exposed_ranking == ()
    assert len(exposure.exposure_records) == 0


def test_empty_exposure_produces_no_replay_interactions():
    exposure = ActualExposure(
        task_id="task_000001", policy_id="baseline_v1", exposed_ranking=(), exposure_records=pd.DataFrame(),
    )
    bundle = _make_hidden_state_bundle([])
    rng = KeyedReplayDrawSource(world_seed=1, task_id="task_000001")
    result = replay_actual_exposure(exposure, bundle, rng)
    assert result["interactions"] == []
    assert result["behavior_draws"] == []


# ===========================================================================
# HIDDEN STATE (34-35)
# ===========================================================================

def test_exposure_records_carry_no_hidden_state_fields():
    worker_ids = ["worker_000001", "worker_000002"]
    task, workers, pool, centroids = _wq_and_centroids(worker_ids)
    rng = build_exposure_rng(1)
    exposure = compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon=0.5, top_n=2, rng=rng)
    assert list(exposure.exposure_records.columns) == list(exposure_policy.EXPOSURE_COLUMNS)
    for forbidden in ("S", "true_reliability", "true_competence", "true_specialization_vector"):
        assert forbidden not in exposure.exposure_records.columns


def test_compute_actual_exposure_signature_has_no_hidden_state_parameter():
    """Hidden state is consumed ONLY by replay_actual_exposure (via
    hidden_state_bundle) -- compute_actual_exposure never touches it."""
    params = set(inspect.signature(compute_actual_exposure).parameters)
    assert "hidden_state_bundle" not in params
    assert "suitability" not in params
    assert "hidden_workers" not in params


# ===========================================================================
# ARCHITECTURE (36-42) + MODEL AGNOSTICISM (Part 16)
# ===========================================================================

def test_harness_still_imports_no_simulator_module_at_all():
    imported = _imported_modules(HARNESS_SOURCE)
    assert not any(m == "simulator" or m.startswith("simulator.") for m in imported)


def test_exposure_algorithm_is_not_reimplemented_in_run_single():
    source = RUN_SINGLE_SOURCE.read_text()
    assert "def deterministic_heuristic_ranking" not in source
    assert "def compute_rank_propensity" not in source
    assert "def apply_exposure_policy" not in source


def test_behavior_cascade_is_not_reimplemented_in_run_single():
    source = RUN_SINGLE_SOURCE.read_text()
    assert "def run_cascade" not in source
    assert "def examination_probability" not in source
    assert "def booking_probability" not in source


def test_replay_is_not_reimplemented_in_run_single():
    source = RUN_SINGLE_SOURCE.read_text()
    assert "def replay_funnel" not in source


def test_no_new_evaluation_to_simulator_backedge_beyond_replay():
    """evaluation/ as a whole must still only reach simulator.replay --
    unchanged from the ranking milestone, re-confirmed here since this is
    exactly the boundary this milestone could most easily have violated."""
    import ast as ast_module
    tree = ast_module.parse(HARNESS_SOURCE.read_text())
    for node in ast_module.walk(tree):
        if isinstance(node, (ast_module.Import, ast_module.ImportFrom)):
            module = getattr(node, "module", None) or ""
            names = [getattr(node, "module", None)] + [a.name for a in node.names]
            assert not any(n and n.startswith("simulator") for n in names)


def test_exposure_replay_functions_contain_no_model_type_branching():
    for func in (compute_actual_exposure, replay_actual_exposure, build_exposure_rng):
        source = inspect.getsource(func)
        assert "model_type" not in source
        assert "if model_type" not in source


def test_seam_is_indifferent_to_which_model_produced_the_ranking():
    """compute_actual_exposure/replay_actual_exposure take no model
    identity at all -- constructing a ranking from a B0-shaped vs a
    B1-shaped score frame cannot affect exposure, since exposure never
    sees the ranking in the first place."""
    worker_ids = ["worker_000001", "worker_000002", "worker_000003"]
    task, workers, pool, centroids = _wq_and_centroids(worker_ids)

    # two "models" that would rank very differently
    frame_modelA = pd.DataFrame({"task_id": [task["task_id"]] * 3, "worker_id": worker_ids, "score": [3.0, 2.0, 1.0]})
    frame_modelB = pd.DataFrame({"task_id": [task["task_id"]] * 3, "worker_id": worker_ids, "score": [1.0, 2.0, 3.0]})
    rank_candidates(frame_modelA, top_n=2)
    rank_candidates(frame_modelB, top_n=2)

    exposure_a = compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon=0.3, top_n=2, rng=build_exposure_rng(50))
    exposure_b = compute_actual_exposure(task, pool, _taxonomy(), centroids, 1.3, epsilon=0.3, top_n=2, rng=build_exposure_rng(50))
    assert exposure_a.exposed_ranking == exposure_b.exposed_ranking  # depends only on (task, pool, rng), never on either "model"


def test_no_filesystem_access_introduced_by_the_new_exposure_replay_functions():
    for func in (compute_actual_exposure, replay_actual_exposure, build_exposure_rng):
        source = inspect.getsource(func)
        assert "open(" not in source
        assert "read_parquet" not in source


def test_import_boundary_suite_still_passes_for_evaluation_and_features_and_models():
    """Delegates to the repository's own mechanical checker rather than
    re-deriving its rules -- confirms this milestone didn't weaken it."""
    import importlib
    module = importlib.import_module("tests.test_no_leakage_imports")
    module.test_features_package_has_no_forbidden_imports()
    module.test_models_package_has_no_forbidden_imports()
    module.test_demo_package_only_allows_candidate_filter()
    module.test_evaluation_boundary_only_allows_replay()
