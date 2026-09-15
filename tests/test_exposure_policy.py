"""
Tests for simulator/exposure_policy.py: the epsilon-mixture baseline
exposure policy (canonical-architecture.md Sections 11-12). Observable-only
-- must never reference hidden state, suitability, or data/ground_truth/.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulator.candidate_filter import compute_candidate_pool, haversine_km, zone_centroids
from simulator.exposure_policy import (
    DEFAULT_POLICY_ID,
    EXPOSURE_COLUMNS,
    EXPOSURE_SPAWN_KEY,
    apply_exposure_policy,
    compute_rank_propensity,
    deterministic_heuristic_ranking,
    generate_exposure,
)
from simulator.hidden_state import generate_hidden_tasks, generate_hidden_workers

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPOSURE_POLICY_SOURCE = REPO_ROOT / "simulator" / "exposure_policy.py"


# ---------------------------------------------------------------------------
# Shared small fixtures (mirrors tests/test_candidate_filter.py's convention)
# ---------------------------------------------------------------------------

def make_small_taxonomy() -> dict:
    return {
        "categories": [{"category_id": "plumbing"}, {"category_id": "electrical"}, {"category_id": "carpentry"}],
        "sub_skills": [
            {"skill_id": "plumbing_a", "category_id": "plumbing"},
            {"skill_id": "electrical_a", "category_id": "electrical"},
            {"skill_id": "carpentry_a", "category_id": "carpentry"},
        ],
        "crosscutting_skills": [],
        "bridge_skills": [
            {"skill_id": "bridge_x", "grants_categories": ["plumbing", "electrical"]},
        ],
        "task_types": [{"task_type_id": "t1", "category_weights": {"plumbing": 1.0}}],
    }


def make_zones() -> dict:
    return {
        "zones": [
            {"zone_id": "z1", "name": "Z1", "lat": 12.90, "long": 77.60, "density_tier": "high"},
            {"zone_id": "z2", "name": "Z2", "lat": 12.95, "long": 77.62, "density_tier": "medium"},
            {"zone_id": "z3", "name": "Z3", "lat": 13.20, "long": 77.90, "density_tier": "low"},
        ]
    }


def make_worker(**overrides) -> dict:
    base = dict(
        worker_id="worker_000001",
        zone_id="z1",
        service_radius_km=1000.0,
        declared_category="plumbing",
        declared_subskill_tags=["plumbing_a"],
        years_experience=5,
        declared_price=500.0,
        verification_flag=True,
        bio_text="x",
        joined_at=pd.Timestamp("2024-01-01"),
    )
    base.update(overrides)
    return base


def make_task(**overrides) -> pd.Series:
    base = dict(
        task_id="task_000001",
        customer_id="customer_000001",
        zone_id="z1",
        declared_category="plumbing",
        free_text="x",
        urgency=1,
        budget=np.nan,
        posted_at=pd.Timestamp("2024-01-10"),
    )
    base.update(overrides)
    return pd.Series(base)


def workers_df(*worker_dicts) -> pd.DataFrame:
    return pd.DataFrame(list(worker_dicts))


TAXONOMY = make_small_taxonomy()
ZONES = make_zones()
CENTROIDS = zone_centroids(ZONES)
DETOUR_FACTOR = 1.3


# ---------------------------------------------------------------------------
# Stub RNGs -- force a specific branch deterministically and prove exactly
# what does/doesn't get consumed.
# ---------------------------------------------------------------------------

class _StubDeterministicRNG:
    """Forces the deterministic branch; raises if permutation() is ever
    called, proving the random branch's extra draw never happens."""

    def __init__(self, draw=0.999999):
        self._draw = draw

    def random(self):
        return self._draw

    def permutation(self, arr):
        raise AssertionError("permutation() must not be called on the deterministic branch")


class _StubRandomRNG:
    """Forces the random branch and returns a caller-supplied permutation,
    while recording exactly what array it was asked to permute."""

    def __init__(self, permuted_order):
        self._permuted_order = list(permuted_order)
        self.permutation_input = None

    def random(self):
        return 0.0

    def permutation(self, arr):
        self.permutation_input = list(arr)
        return np.array(self._permuted_order)


# ---------------------------------------------------------------------------
# A. Deterministic heuristic
# ---------------------------------------------------------------------------

def test_category_match_is_preferred_over_distance():
    """An exact-category-match worker far away must outrank a
    bridge-eligible (0.5) worker who is closer."""
    task = make_task(declared_category="plumbing", zone_id="z1")
    workers = workers_df(
        make_worker(worker_id="w_far_exact", declared_category="plumbing", declared_subskill_tags=["plumbing_a"], zone_id="z3"),
        make_worker(worker_id="w_near_bridge", declared_category="electrical", declared_subskill_tags=["electrical_a", "bridge_x"], zone_id="z1"),
    )
    ranking = deterministic_heuristic_ranking(task, workers, TAXONOMY, CENTROIDS, DETOUR_FACTOR)
    ranked_ids = ranking.sort_values("heuristic_rank")["worker_id"].tolist()
    assert ranked_ids == ["w_far_exact", "w_near_bridge"]


def test_nearer_distance_preferred_within_same_category_score():
    task = make_task(declared_category="plumbing", zone_id="z1")
    workers = workers_df(
        make_worker(worker_id="w_near", zone_id="z1"),
        make_worker(worker_id="w_far", zone_id="z3"),
    )
    ranking = deterministic_heuristic_ranking(task, workers, TAXONOMY, CENTROIDS, DETOUR_FACTOR)
    ranked_ids = ranking.sort_values("heuristic_rank")["worker_id"].tolist()
    assert ranked_ids == ["w_near", "w_far"]


def test_worker_id_breaks_exact_ties():
    """Same category score, same zone (zero distance apart) -> worker_id ascending."""
    task = make_task(declared_category="plumbing", zone_id="z1")
    workers = workers_df(
        make_worker(worker_id="w_bbb", zone_id="z1"),
        make_worker(worker_id="w_aaa", zone_id="z1"),
    )
    ranking = deterministic_heuristic_ranking(task, workers, TAXONOMY, CENTROIDS, DETOUR_FACTOR)
    ranked_ids = ranking.sort_values("heuristic_rank")["worker_id"].tolist()
    assert ranked_ids == ["w_aaa", "w_bbb"]


def test_full_candidate_pool_is_ranked_not_truncated():
    task = make_task(declared_category="plumbing", zone_id="z1")
    workers = workers_df(*[
        make_worker(worker_id=f"w{i:03d}", zone_id="z1") for i in range(7)
    ])
    ranking = deterministic_heuristic_ranking(task, workers, TAXONOMY, CENTROIDS, DETOUR_FACTOR)
    assert len(ranking) == 7
    assert set(ranking["heuristic_rank"]) == set(range(1, 8))


def test_null_task_category_is_a_tie_ranking_falls_through_to_distance():
    task = make_task(declared_category=None, zone_id="z1")
    workers = workers_df(
        make_worker(worker_id="w_near", declared_category="carpentry", declared_subskill_tags=["carpentry_a"], zone_id="z1"),
        make_worker(worker_id="w_far", declared_category="plumbing", declared_subskill_tags=["plumbing_a"], zone_id="z3"),
    )
    ranking = deterministic_heuristic_ranking(task, workers, TAXONOMY, CENTROIDS, DETOUR_FACTOR)
    ranked_ids = ranking.sort_values("heuristic_rank")["worker_id"].tolist()
    assert ranked_ids == ["w_near", "w_far"]


def test_deterministic_heuristic_ranking_has_no_rng_parameter():
    """Structural guard, mirrors test_candidate_filter.py's analogous
    check: the deterministic branch is mechanically incapable of consuming
    randomness because its function signature has no RNG argument at all."""
    import inspect

    params = set(inspect.signature(deterministic_heuristic_ranking).parameters)
    for p in params:
        assert "rng" not in p.lower() and "random" not in p.lower()


# ---------------------------------------------------------------------------
# A2. Distance uses detour_factor (single canonical distance definition,
# canonical-architecture.md Section 9 -- must match candidate_filter's own
# haversine_km * detour_factor numerator, never a bare/unscaled distance).
# ---------------------------------------------------------------------------

def test_heuristic_distance_equals_haversine_times_detour_factor():
    task = make_task(declared_category="plumbing", zone_id="z1")
    workers = workers_df(make_worker(worker_id="w1", zone_id="z2"))
    z1_lat, z1_lon = CENTROIDS["z1"]
    z2_lat, z2_lon = CENTROIDS["z2"]
    raw_distance = haversine_km(z1_lat, z1_lon, z2_lat, z2_lon)

    for detour_factor in (1.0, 1.3, 2.5):
        ranking = deterministic_heuristic_ranking(task, workers, TAXONOMY, CENTROIDS, detour_factor)
        assert ranking.iloc[0]["distance_km"] == pytest.approx(raw_distance * detour_factor)


def test_detour_factor_does_not_change_relative_ordering_within_a_task():
    """detour_factor is constant within a task, so scaling it must never
    flip the relative ordering between two candidates -- only the reported
    distance_km magnitude changes (semantic consistency, not an ordering
    change)."""
    task = make_task(declared_category="plumbing", zone_id="z1")
    workers = workers_df(
        make_worker(worker_id="w_near", zone_id="z1"),
        make_worker(worker_id="w_far", zone_id="z3"),
    )
    for detour_factor in (0.5, 1.0, 1.3, 5.0):
        ranking = deterministic_heuristic_ranking(task, workers, TAXONOMY, CENTROIDS, detour_factor)
        ranked_ids = ranking.sort_values("heuristic_rank")["worker_id"].tolist()
        assert ranked_ids == ["w_near", "w_far"]


# ---------------------------------------------------------------------------
# B. Top-N truncation
# ---------------------------------------------------------------------------

def test_only_top_n_workers_are_shown():
    task = make_task(zone_id="z1")
    workers = workers_df(*[make_worker(worker_id=f"w{i:03d}", zone_id="z1") for i in range(5)])
    result = apply_exposure_policy(
        task, workers, TAXONOMY, CENTROIDS, detour_factor=DETOUR_FACTOR, epsilon=0.5, top_n=2,
        policy_id=DEFAULT_POLICY_ID, rng=_StubDeterministicRNG(),
    )
    assert len(result) == 2
    assert result["rank_position"].tolist() == [1, 2]


def test_top_n_greater_than_pool_size_shows_all_candidates():
    task = make_task(zone_id="z1")
    workers = workers_df(*[make_worker(worker_id=f"w{i:03d}", zone_id="z1") for i in range(3)])
    result = apply_exposure_policy(
        task, workers, TAXONOMY, CENTROIDS, detour_factor=DETOUR_FACTOR, epsilon=0.5, top_n=100,
        policy_id=DEFAULT_POLICY_ID, rng=_StubDeterministicRNG(),
    )
    assert len(result) == 3
    assert result["rank_position"].tolist() == [1, 2, 3]


# ---------------------------------------------------------------------------
# C. Deterministic branch
# ---------------------------------------------------------------------------

def test_deterministic_branch_shows_workers_in_heuristic_order_and_never_permutes():
    task = make_task(zone_id="z1")
    workers = workers_df(
        make_worker(worker_id="w_near", zone_id="z1"),
        make_worker(worker_id="w_far", zone_id="z3"),
    )
    stub = _StubDeterministicRNG(draw=0.9)  # draw >= epsilon -> deterministic branch
    result = apply_exposure_policy(
        task, workers, TAXONOMY, CENTROIDS, detour_factor=DETOUR_FACTOR, epsilon=0.2, top_n=2,
        policy_id=DEFAULT_POLICY_ID, rng=stub,
    )
    # Would raise inside the stub if the random branch's permutation() were
    # invoked -- reaching this assertion already proves it wasn't.
    assert result["worker_id"].tolist() == ["w_near", "w_far"]


def test_empty_pool_consumes_no_rng_at_all():
    class _RaisesOnAnyUse:
        def random(self):
            raise AssertionError("random() must not be called for an empty candidate pool")

        def permutation(self, arr):
            raise AssertionError("permutation() must not be called for an empty candidate pool")

    task = make_task(zone_id="z1")
    empty_workers = workers_df()
    result = apply_exposure_policy(
        task, empty_workers, TAXONOMY, CENTROIDS, detour_factor=DETOUR_FACTOR, epsilon=0.5, top_n=3,
        policy_id=DEFAULT_POLICY_ID, rng=_RaisesOnAnyUse(),
    )
    assert len(result) == 0
    assert list(result.columns) == list(EXPOSURE_COLUMNS)


# ---------------------------------------------------------------------------
# D. Random branch
# ---------------------------------------------------------------------------

def test_random_branch_permutes_the_full_pool_before_truncation():
    task = make_task(zone_id="z1")
    workers = workers_df(*[make_worker(worker_id=f"w{i:03d}", zone_id="z1") for i in range(5)])
    stub = _StubRandomRNG(permuted_order=["w004", "w000", "w003", "w001", "w002"])

    result = apply_exposure_policy(
        task, workers, TAXONOMY, CENTROIDS, detour_factor=DETOUR_FACTOR, epsilon=1.0, top_n=2,
        policy_id=DEFAULT_POLICY_ID, rng=stub,
    )
    # permutation() must have been handed the ENTIRE pool (5), not top_n (2).
    assert sorted(stub.permutation_input) == sorted(w["worker_id"] for w in workers.to_dict("records"))
    assert len(stub.permutation_input) == 5
    # Shown workers are the permutation's first top_n entries.
    assert result["worker_id"].tolist() == ["w004", "w000"]


def test_epsilon_one_with_a_real_rng_can_produce_a_different_order_than_heuristic():
    task = make_task(zone_id="z1")
    workers = workers_df(*[make_worker(worker_id=f"w{i:03d}", zone_id="z1") for i in range(6)])
    deterministic_order = deterministic_heuristic_ranking(task, workers, TAXONOMY, CENTROIDS, DETOUR_FACTOR).sort_values("heuristic_rank")["worker_id"].tolist()

    found_a_different_order = False
    for seed in range(20):
        rng = np.random.default_rng(seed)
        result = apply_exposure_policy(
            task, workers, TAXONOMY, CENTROIDS, detour_factor=DETOUR_FACTOR, epsilon=1.0, top_n=6,
            policy_id=DEFAULT_POLICY_ID, rng=rng,
        )
        if result["worker_id"].tolist() != deterministic_order:
            found_a_different_order = True
            break
    assert found_a_different_order


# ---------------------------------------------------------------------------
# E. Propensity
# ---------------------------------------------------------------------------

def test_propensity_exact_formula_matches_the_canonical_worked_example():
    # canonical-architecture.md Section 12's own worked example.
    assert compute_rank_propensity(observed_rank=1, worker_heuristic_rank=1, epsilon=0.2, pool_size=10) == pytest.approx(0.82)
    assert compute_rank_propensity(observed_rank=2, worker_heuristic_rank=1, epsilon=0.2, pool_size=10) == pytest.approx(0.02)


def test_propensity_uses_full_pool_size_not_top_n():
    task = make_task(zone_id="z1")
    workers = workers_df(*[make_worker(worker_id=f"w{i:03d}", zone_id="z1") for i in range(10)])
    result = apply_exposure_policy(
        task, workers, TAXONOMY, CENTROIDS, detour_factor=DETOUR_FACTOR, epsilon=0.2, top_n=3,
        policy_id=DEFAULT_POLICY_ID, rng=_StubDeterministicRNG(),
    )
    rank_1_propensity = result.loc[result["rank_position"] == 1, "propensity"].iloc[0]
    assert rank_1_propensity == pytest.approx(0.8 + 0.2 / 10)  # not 0.8 + 0.2/3


def test_end_to_end_propensity_matches_manual_formula_for_every_shown_row():
    task = make_task(zone_id="z1")
    workers = workers_df(*[make_worker(worker_id=f"w{i:03d}", zone_id="z1") for i in range(8)])
    epsilon = 0.3
    heuristic = deterministic_heuristic_ranking(task, workers, TAXONOMY, CENTROIDS, DETOUR_FACTOR)
    heuristic_rank_by_worker = dict(zip(heuristic["worker_id"], heuristic["heuristic_rank"]))

    result = apply_exposure_policy(
        task, workers, TAXONOMY, CENTROIDS, detour_factor=DETOUR_FACTOR, epsilon=epsilon, top_n=8,
        policy_id=DEFAULT_POLICY_ID, rng=_StubDeterministicRNG(),
    )
    for _, row in result.iterrows():
        expected = compute_rank_propensity(row["rank_position"], heuristic_rank_by_worker[row["worker_id"]], epsilon, 8)
        assert row["propensity"] == pytest.approx(expected)


# ---------------------------------------------------------------------------
# F. Edge cases / validation
# ---------------------------------------------------------------------------

def test_empty_candidate_pool_returns_empty_result_not_a_failure():
    task = make_task(zone_id="z1")
    result = apply_exposure_policy(
        task, workers_df(), TAXONOMY, CENTROIDS, detour_factor=DETOUR_FACTOR, epsilon=0.5, top_n=3,
        policy_id=DEFAULT_POLICY_ID, rng=np.random.default_rng(1),
    )
    assert len(result) == 0
    assert list(result.columns) == list(EXPOSURE_COLUMNS)


@pytest.mark.parametrize("epsilon", [0.1, 0.5, 1.0])
def test_singleton_pool_propensity_is_always_one(epsilon):
    task = make_task(zone_id="z1")
    workers = workers_df(make_worker(worker_id="w_only", zone_id="z1"))
    result = apply_exposure_policy(
        task, workers, TAXONOMY, CENTROIDS, detour_factor=DETOUR_FACTOR, epsilon=epsilon, top_n=5,
        policy_id=DEFAULT_POLICY_ID, rng=np.random.default_rng(7),
    )
    assert len(result) == 1
    assert result.iloc[0]["propensity"] == pytest.approx(1.0)


def test_epsilon_zero_is_rejected():
    task = make_task(zone_id="z1")
    workers = workers_df(make_worker())
    with pytest.raises(ValueError):
        apply_exposure_policy(task, workers, TAXONOMY, CENTROIDS, detour_factor=DETOUR_FACTOR, epsilon=0, top_n=1, policy_id=DEFAULT_POLICY_ID, rng=np.random.default_rng(1))


def test_epsilon_greater_than_one_is_rejected():
    task = make_task(zone_id="z1")
    workers = workers_df(make_worker())
    with pytest.raises(ValueError):
        apply_exposure_policy(task, workers, TAXONOMY, CENTROIDS, detour_factor=DETOUR_FACTOR, epsilon=1.5, top_n=1, policy_id=DEFAULT_POLICY_ID, rng=np.random.default_rng(1))


def test_epsilon_one_is_valid():
    task = make_task(zone_id="z1")
    workers = workers_df(make_worker())
    result = apply_exposure_policy(task, workers, TAXONOMY, CENTROIDS, detour_factor=DETOUR_FACTOR, epsilon=1.0, top_n=1, policy_id=DEFAULT_POLICY_ID, rng=np.random.default_rng(1))
    assert len(result) == 1


@pytest.mark.parametrize("bad_top_n", [0, -1, -5])
def test_top_n_less_than_one_is_rejected(bad_top_n):
    task = make_task(zone_id="z1")
    workers = workers_df(make_worker())
    with pytest.raises(ValueError):
        apply_exposure_policy(task, workers, TAXONOMY, CENTROIDS, detour_factor=DETOUR_FACTOR, epsilon=0.5, top_n=bad_top_n, policy_id=DEFAULT_POLICY_ID, rng=np.random.default_rng(1))


def test_generate_exposure_also_validates_epsilon_and_top_n():
    tasks = pd.DataFrame([make_task()])
    workers = workers_df(make_worker())
    with pytest.raises(ValueError):
        generate_exposure(1, tasks, workers, TAXONOMY, ZONES, detour_factor=1.3, epsilon=0.0, top_n=1)
    with pytest.raises(ValueError):
        generate_exposure(1, tasks, workers, TAXONOMY, ZONES, detour_factor=1.3, epsilon=0.5, top_n=0)


# ---------------------------------------------------------------------------
# G. Reproducibility / RNG namespace
# ---------------------------------------------------------------------------

def test_generate_exposure_is_reproducible_for_the_same_world_seed():
    # M16: generate_exposure now keys its per-task RNG off task_id via
    # _extract_id_int (exposure_policy.task_keyed_rng), which requires the
    # canonical "<prefix>_<digits>" id format every real generated task_id
    # already uses -- "t1"/"t2" (this test's original shortcut, never
    # touched by exposure's OWN RNG before M16 since it only threaded a
    # single shared stream) no longer parses; canonical-format ids do.
    tasks = pd.DataFrame([make_task(task_id="task_000001", zone_id="z1"), make_task(task_id="task_000002", zone_id="z1", posted_at=pd.Timestamp("2024-01-11"))])
    workers = workers_df(*[make_worker(worker_id=f"w{i:03d}", zone_id="z1") for i in range(6)])

    result_a = generate_exposure(999, tasks, workers, TAXONOMY, ZONES, detour_factor=1.3, epsilon=0.2, top_n=3)
    result_b = generate_exposure(999, tasks, workers, TAXONOMY, ZONES, detour_factor=1.3, epsilon=0.2, top_n=3)
    pd.testing.assert_frame_equal(result_a.reset_index(drop=True), result_b.reset_index(drop=True))


def test_exposure_spawn_key_is_the_canonical_namespace_7():
    assert EXPOSURE_SPAWN_KEY == (7,)


def test_exposure_noise_stream_is_independent_of_other_generation_namespaces():
    """Mirrors tests/test_rng_independence.py's core invariant and
    tests/test_suitability.py's analogous check: heavily perturbing
    namespaces (1) and (5) elsewhere in the same process must not change a
    single draw of the exposure-randomization stream (namespace (7,))."""
    tasks = pd.DataFrame([make_task(zone_id="z1")])
    workers = workers_df(*[make_worker(worker_id=f"w{i:03d}", zone_id="z1") for i in range(5)])
    world_seed = 4242

    _ = generate_hidden_workers(world_seed, 3, TAXONOMY)
    _ = generate_hidden_tasks(world_seed, 3, TAXONOMY)
    result_a = generate_exposure(world_seed, tasks, workers, TAXONOMY, ZONES, detour_factor=1.3, epsilon=1.0, top_n=5)

    _ = generate_hidden_workers(world_seed, 400, TAXONOMY)
    _ = generate_hidden_tasks(world_seed, 400, TAXONOMY)
    result_b = generate_exposure(world_seed, tasks, workers, TAXONOMY, ZONES, detour_factor=1.3, epsilon=1.0, top_n=5)

    pd.testing.assert_frame_equal(result_a.reset_index(drop=True), result_b.reset_index(drop=True))


# ---------------------------------------------------------------------------
# H. Observable-only boundary
# ---------------------------------------------------------------------------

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


def test_exposure_policy_does_not_import_hidden_state_modules():
    imported = _imported_modules(EXPOSURE_POLICY_SOURCE)
    forbidden = {"simulator.hidden_state", "simulator.suitability", "simulator.behavior_model", "simulator.replay"}
    assert not (imported & forbidden)


def test_exposure_policy_never_references_ground_truth_path_outside_prose():
    source = EXPOSURE_POLICY_SOURCE.read_text()
    tree = ast.parse(source)
    module_docstring = ast.get_docstring(tree, clean=False)
    if module_docstring:
        source = source.replace(module_docstring, "", 1)
    assert "ground_truth" not in source


def test_exposure_policy_is_covered_by_the_existing_leakage_test():
    text = (REPO_ROOT / "tests" / "test_no_leakage_imports.py").read_text()
    assert '"simulator.exposure_policy"' in text


def test_apply_exposure_policy_has_no_hidden_state_parameter():
    import inspect

    for fn in (apply_exposure_policy, generate_exposure, deterministic_heuristic_ranking):
        params = set(inspect.signature(fn).parameters)
        for p in params:
            for forbidden in ("hidden", "true_", "suitability"):
                assert forbidden not in p.lower(), f"{fn.__name__} has forbidden param {p!r}"


# ---------------------------------------------------------------------------
# M14-B: softmax_top1_heuristic_fill -- ADDITIVE tests only. Every test in
# this section either exercises the NEW functions below or re-confirms
# baseline_v1's own behavior/identity is untouched by their presence.
# ---------------------------------------------------------------------------

from simulator.exposure_policy import (  # noqa: E402
    SOFTMAX_TOP1_POLICY_ID,
    SOFTMAX_TOP1_SPAWN_KEY,
    _softmax_marginal_propensity,
    apply_softmax_top1_heuristic_fill_policy,
    generate_softmax_top1_exposure,
    softmax_top1_probabilities,
)


def _many_workers(n: int) -> pd.DataFrame:
    return workers_df(*[
        make_worker(worker_id=f"worker_{i:06d}", declared_price=100.0 + i)
        for i in range(1, n + 1)
    ])


# --- 1-6: softmax_top1_probabilities properties ---

def test_softmax_probabilities_sum_to_one():
    for m in (1, 2, 5, 10, 30):
        p = softmax_top1_probabilities(m, 0.3)
        assert p.sum() == pytest.approx(1.0)


def test_softmax_probabilities_strictly_positive_for_positive_temperature():
    # T chosen small enough to concentrate mass heavily on rank 1 without
    # triggering float64 underflow at this pool size (an extremely small T,
    # e.g. 0.001 at pool_size=10, underflows exp(-k/T) to representable
    # zero for k>1 -- a floating-point limitation, not a formula defect;
    # see test_small_temperature_concentrates_on_rank_one for that regime).
    p = softmax_top1_probabilities(10, 0.05)
    assert (p > 0).all()


def test_softmax_probabilities_monotonically_decreasing_in_rank():
    p = softmax_top1_probabilities(8, 0.7)
    assert all(p[i] > p[i + 1] for i in range(len(p) - 1))


def test_small_temperature_concentrates_on_rank_one():
    p = softmax_top1_probabilities(6, 0.01)
    assert p[0] > 0.99
    assert p[0] == max(p)


def test_larger_temperature_gives_flatter_distribution():
    p_low = softmax_top1_probabilities(6, 0.1)
    p_high = softmax_top1_probabilities(6, 50.0)
    # flatness proxy: spread between max and min probability shrinks
    assert (p_low.max() - p_low.min()) > (p_high.max() - p_high.min())


def test_pool_size_one_gives_probability_one():
    p = softmax_top1_probabilities(1, 5.0)
    assert list(p) == [1.0]


def test_softmax_probabilities_rejects_non_positive_temperature():
    with pytest.raises(ValueError):
        softmax_top1_probabilities(5, 0.0)
    with pytest.raises(ValueError):
        softmax_top1_probabilities(5, -1.0)


def test_softmax_probabilities_rejects_non_positive_pool_size():
    with pytest.raises(ValueError):
        softmax_top1_probabilities(0, 1.0)


# --- 7-8: apply_softmax_top1_heuristic_fill_policy structure ---

def test_selected_candidate_is_always_rank_one():
    task = make_task()
    workers = _many_workers(6)
    rng = np.random.default_rng(0)
    for _ in range(20):
        records = apply_softmax_top1_heuristic_fill_policy(
            task, workers, TAXONOMY, CENTROIDS, DETOUR_FACTOR, 0.5, top_n=6, rng=rng,
        )
        assert records.iloc[0]["rank_position"] == 1


def test_remaining_candidates_preserve_deterministic_heuristic_order():
    task = make_task()
    workers = _many_workers(7)
    heuristic = deterministic_heuristic_ranking(task, workers, TAXONOMY, CENTROIDS, DETOUR_FACTOR)
    heuristic_order = heuristic["worker_id"].tolist()

    rng = np.random.default_rng(1)
    records = apply_softmax_top1_heuristic_fill_policy(
        task, workers, TAXONOMY, CENTROIDS, DETOUR_FACTOR, 0.8, top_n=7, rng=rng,
    )
    selected = records.iloc[0]["worker_id"]
    remainder_observed = records.iloc[1:]["worker_id"].tolist()
    remainder_expected = [w for w in heuristic_order if w != selected]
    assert remainder_observed == remainder_expected


def test_apply_softmax_policy_returns_exposure_columns_shape():
    task = make_task()
    workers = _many_workers(4)
    rng = np.random.default_rng(2)
    records = apply_softmax_top1_heuristic_fill_policy(
        task, workers, TAXONOMY, CENTROIDS, DETOUR_FACTOR, 0.5, top_n=4, rng=rng,
    )
    assert list(records.columns) == list(EXPOSURE_COLUMNS)
    assert (records["policy_id"] == SOFTMAX_TOP1_POLICY_ID).all()


def test_apply_softmax_policy_respects_top_n_truncation():
    task = make_task()
    workers = _many_workers(8)
    rng = np.random.default_rng(3)
    records = apply_softmax_top1_heuristic_fill_policy(
        task, workers, TAXONOMY, CENTROIDS, DETOUR_FACTOR, 0.5, top_n=3, rng=rng,
    )
    assert len(records) == 3
    assert list(records["rank_position"]) == [1, 2, 3]


# --- 9: determinism ---

def test_generate_softmax_top1_exposure_deterministic():
    tasks = pd.DataFrame([make_task(task_id="task_000001"), make_task(task_id="task_000002")])
    workers = _many_workers(6)
    a = generate_softmax_top1_exposure(42, tasks, workers, TAXONOMY, ZONES, DETOUR_FACTOR, 0.5, top_n=6)
    b = generate_softmax_top1_exposure(42, tasks, workers, TAXONOMY, ZONES, DETOUR_FACTOR, 0.5, top_n=6)
    pd.testing.assert_frame_equal(a, b)


# --- 10: baseline_v1 unchanged ---

def test_baseline_v1_identity_constants_unchanged():
    assert EXPOSURE_SPAWN_KEY == (7,)
    assert DEFAULT_POLICY_ID == "baseline_v1"


def test_softmax_namespace_does_not_collide_with_baseline_or_any_known_namespace():
    known_namespaces = {(1,), (2,), (3,), (4,), (5,), (6,), (7,), (8,)}
    assert SOFTMAX_TOP1_SPAWN_KEY == (9,)
    assert SOFTMAX_TOP1_SPAWN_KEY not in known_namespaces


def test_baseline_generate_exposure_unaffected_by_softmax_module_additions():
    tasks = pd.DataFrame([make_task(task_id="task_000001")])
    workers = _many_workers(5)
    result = generate_exposure(7, tasks, workers, TAXONOMY, ZONES, DETOUR_FACTOR, epsilon=0.15, top_n=5)
    assert list(result.columns) == list(EXPOSURE_COLUMNS)
    assert (result["policy_id"] == DEFAULT_POLICY_ID).all()


# --- 11-13: exact propensity, never approximate ---

def test_top1_propensity_equals_softmax_probability_exactly():
    task = make_task()
    workers = _many_workers(5)
    heuristic = deterministic_heuristic_ranking(task, workers, TAXONOMY, CENTROIDS, DETOUR_FACTOR)
    heuristic_rank_by_worker = dict(zip(heuristic["worker_id"], heuristic["heuristic_rank"]))
    probs = softmax_top1_probabilities(5, 0.6)

    rng = np.random.default_rng(9)
    records = apply_softmax_top1_heuristic_fill_policy(
        task, workers, TAXONOMY, CENTROIDS, DETOUR_FACTOR, 0.6, top_n=5, rng=rng,
    )
    top1_row = records.iloc[0]
    expected = probs[heuristic_rank_by_worker[top1_row["worker_id"]] - 1]
    assert top1_row["propensity"] == pytest.approx(expected)


def test_non_top1_propensity_matches_hand_derived_marginal():
    # Hand-construct a 4-candidate pool where worker at heuristic rank 3 is
    # NOT selected, and verify its exact propensity by direct summation.
    task = make_task()
    workers = _many_workers(4)
    probs = softmax_top1_probabilities(4, 0.4)

    heuristic = deterministic_heuristic_ranking(task, workers, TAXONOMY, CENTROIDS, DETOUR_FACTOR)
    worker_at_rank_3 = heuristic.iloc[2]["worker_id"]

    # if a candidate with heuristic rank < 3 is selected, rank-3 worker stays at rank 3
    expected_if_earlier_selected = probs[0] + probs[1]  # p(1) + p(2)
    computed = _softmax_marginal_propensity(heuristic_rank=3, observed_rank=3, top1_probabilities=probs)
    assert computed == pytest.approx(expected_if_earlier_selected)

    # if a candidate with heuristic rank > 3 is selected, rank-3 worker moves to rank 4
    expected_if_later_selected = probs[3]  # p(4)
    computed_shifted = _softmax_marginal_propensity(heuristic_rank=3, observed_rank=4, top1_probabilities=probs)
    assert computed_shifted == pytest.approx(expected_if_later_selected)


def test_marginal_propensity_edge_case_heuristic_rank_one():
    probs = softmax_top1_probabilities(5, 0.5)
    # rank-1 candidate not selected can only ever be observed at rank 2
    assert _softmax_marginal_propensity(1, 2, probs) == pytest.approx(1.0 - probs[0])
    with pytest.raises(ValueError):
        _softmax_marginal_propensity(1, 1000, probs)


def test_marginal_propensity_edge_case_heuristic_rank_last():
    m = 5
    probs = softmax_top1_probabilities(m, 0.5)
    # last-ranked candidate not selected can only ever stay at its own rank
    assert _softmax_marginal_propensity(m, m, probs) == pytest.approx(1.0 - probs[m - 1])
    with pytest.raises(ValueError):
        _softmax_marginal_propensity(m, m + 1, probs)


def test_all_exposed_propensities_sum_reachable_mass_to_one_across_realizations():
    """No approximate/Monte-Carlo propensity: for every candidate, the
    propensities of its reachable observed ranks (computed once, in closed
    form) sum to exactly 1 -- proven analytically, not sampled."""
    m = 6
    probs = softmax_top1_probabilities(m, 0.35)
    for h in range(1, m + 1):
        total = probs[h - 1]
        if h > 1:
            total += _softmax_marginal_propensity(h, h, probs)
        if h < m:
            total += _softmax_marginal_propensity(h, h + 1, probs)
        assert total == pytest.approx(1.0)


def test_full_slate_propensities_are_internally_consistent_for_a_real_task():
    task = make_task()
    workers = _many_workers(6)
    rng = np.random.default_rng(11)
    records = apply_softmax_top1_heuristic_fill_policy(
        task, workers, TAXONOMY, CENTROIDS, DETOUR_FACTOR, 0.5, top_n=6, rng=rng,
    )
    heuristic = deterministic_heuristic_ranking(task, workers, TAXONOMY, CENTROIDS, DETOUR_FACTOR)
    heuristic_rank_by_worker = dict(zip(heuristic["worker_id"], heuristic["heuristic_rank"]))
    probs = softmax_top1_probabilities(6, 0.5)

    for _, row in records.iterrows():
        h = heuristic_rank_by_worker[row["worker_id"]]
        expected = _softmax_marginal_propensity(h, int(row["rank_position"]), probs)
        assert row["propensity"] == pytest.approx(expected)


# ---------------------------------------------------------------------------
# M15: realization-aware exposure siblings -- ADDITIVE tests only.
# ---------------------------------------------------------------------------

from simulator.exposure_policy import (  # noqa: E402
    BASELINE_EXPOSURE_REPLICATION_SPAWN_KEY,
    SOFTMAX_EXPOSURE_REPLICATION_SPAWN_KEY,
    generate_exposure_realization,
    generate_softmax_top1_exposure_realization,
)


def test_realization_namespaces_disjoint_from_every_existing_namespace():
    known = {(1,), (2,), (3,), (4,), (5,), (6,), (7,), (8,), (9,)}
    assert BASELINE_EXPOSURE_REPLICATION_SPAWN_KEY == (10,)
    assert SOFTMAX_EXPOSURE_REPLICATION_SPAWN_KEY == (11,)
    assert BASELINE_EXPOSURE_REPLICATION_SPAWN_KEY not in known
    assert SOFTMAX_EXPOSURE_REPLICATION_SPAWN_KEY not in known
    assert BASELINE_EXPOSURE_REPLICATION_SPAWN_KEY != SOFTMAX_EXPOSURE_REPLICATION_SPAWN_KEY


def test_generate_exposure_realization_rejects_realization_id_below_2():
    tasks = pd.DataFrame([make_task()])
    workers = _many_workers(5)
    with pytest.raises(ValueError):
        generate_exposure_realization(7, 1, tasks, workers, TAXONOMY, ZONES, DETOUR_FACTOR, 0.15, top_n=5)
    with pytest.raises(ValueError):
        generate_exposure_realization(7, 0, tasks, workers, TAXONOMY, ZONES, DETOUR_FACTOR, 0.15, top_n=5)


def test_generate_softmax_exposure_realization_rejects_realization_id_below_2():
    tasks = pd.DataFrame([make_task()])
    workers = _many_workers(5)
    with pytest.raises(ValueError):
        generate_softmax_top1_exposure_realization(7, 1, tasks, workers, TAXONOMY, ZONES, DETOUR_FACTOR, 0.5, top_n=5)


def test_generate_exposure_realization_deterministic():
    tasks = pd.DataFrame([make_task(task_id="task_000001"), make_task(task_id="task_000002")])
    workers = _many_workers(6)
    a = generate_exposure_realization(7, 3, tasks, workers, TAXONOMY, ZONES, DETOUR_FACTOR, 0.15, top_n=6)
    b = generate_exposure_realization(7, 3, tasks, workers, TAXONOMY, ZONES, DETOUR_FACTOR, 0.15, top_n=6)
    pd.testing.assert_frame_equal(a, b)


def test_generate_softmax_exposure_realization_deterministic():
    tasks = pd.DataFrame([make_task(task_id="task_000001"), make_task(task_id="task_000002")])
    workers = _many_workers(6)
    a = generate_softmax_top1_exposure_realization(7, 3, tasks, workers, TAXONOMY, ZONES, DETOUR_FACTOR, 0.5, top_n=6)
    b = generate_softmax_top1_exposure_realization(7, 3, tasks, workers, TAXONOMY, ZONES, DETOUR_FACTOR, 0.5, top_n=6)
    pd.testing.assert_frame_equal(a, b)


def test_different_realization_ids_generally_give_independent_draws():
    tasks = pd.DataFrame([make_task(task_id=f"task_{i:06d}") for i in range(1, 6)])
    workers = _many_workers(8)
    a = generate_exposure_realization(7, 2, tasks, workers, TAXONOMY, ZONES, DETOUR_FACTOR, 0.15, top_n=8)
    b = generate_exposure_realization(7, 3, tasks, workers, TAXONOMY, ZONES, DETOUR_FACTOR, 0.15, top_n=8)
    differing = (a["worker_id"].to_numpy() != b["worker_id"].to_numpy()).any() or (
        a["rank_position"].to_numpy() != b["rank_position"].to_numpy()
    ).any()
    assert differing


def test_realization_exposure_matches_existing_exposure_columns_and_reuses_apply_functions():
    """No probability logic is duplicated -- verified by matching every
    row's propensity against the SAME apply_exposure_policy/apply_softmax_
    top1_heuristic_fill_policy-computed value for an equivalent single-task
    call using an independently constructed generator from the identical
    namespace."""
    from simulator.exposure_policy import _stage_rng, apply_exposure_policy

    task = make_task()
    workers = _many_workers(5)
    tasks_df = pd.DataFrame([task])

    realization = generate_exposure_realization(7, 4, tasks_df, workers, TAXONOMY, ZONES, DETOUR_FACTOR, 0.15, top_n=5)

    direct_rng = _stage_rng(7, BASELINE_EXPOSURE_REPLICATION_SPAWN_KEY + (4,))
    direct = apply_exposure_policy(task, workers, TAXONOMY, CENTROIDS, DETOUR_FACTOR, 0.15, top_n=5, policy_id="baseline_v1", rng=direct_rng)

    pd.testing.assert_frame_equal(realization.reset_index(drop=True), direct.reset_index(drop=True))


def test_baseline_and_softmax_exposure_replication_use_distinct_rng_streams():
    """Constructing both generators' underlying streams from their own
    namespaces and comparing raw draws directly -- not inferring stream
    distinctness from downstream rank-1 picks, which could coincidentally
    agree even with different streams."""
    from simulator.exposure_policy import _stage_rng

    baseline_rng = _stage_rng(7, BASELINE_EXPOSURE_REPLICATION_SPAWN_KEY + (2,))
    softmax_rng = _stage_rng(7, SOFTMAX_EXPOSURE_REPLICATION_SPAWN_KEY + (2,))
    assert baseline_rng.random() != softmax_rng.random()
