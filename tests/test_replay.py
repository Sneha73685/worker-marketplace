"""
Tests for simulator/replay.py: the pure counterfactual adapter around
simulator.behavior_model.run_cascade (canonical-architecture.md Sections 4,
13, 22, 26).

Per the approved design, these tests exercise the ADAPTER and its contract
(ranking -> shown_list conversion, validation, RNG pass-through, return
shape, import/purity boundary) -- they deliberately do NOT re-derive the
detailed cascade mechanics (exact probability formulas, every branch of
examination/view/contact/booking/completion/rating) already exhaustively
covered by tests/test_behavior_model.py, nor the KeyedReplayDrawSource
determinism/pairing/namespace-independence properties already exhaustively
covered there too. A small number of representative integration tests
confirm the adapter wires those properties through correctly end-to-end.
"""

import ast
import builtins
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulator.behavior_model import KeyedReplayDrawSource, run_cascade
from simulator.replay import replay_funnel

REPO_ROOT = Path(__file__).resolve().parent.parent
REPLAY_SOURCE = REPO_ROOT / "simulator" / "replay.py"


# ---------------------------------------------------------------------------
# Local, self-contained fixtures (deliberately not imported from
# test_behavior_model.py, to keep this file independent) -- same shape as
# hidden_state_bundle's canonical schema.
# ---------------------------------------------------------------------------

def _make_worker(**overrides) -> dict:
    base = dict(
        S=0.5, true_reliability=0.5, true_competence=0.5,
        category_match_score=1.0, price_fit=1.0, verification_flag=True,
    )
    base.update(overrides)
    return base


def _make_bundle(workers: dict, **overrides) -> dict:
    customer = dict(
        customer_type="satisficer", price_sensitivity=0.5,
        trust_sensitivity=0.5, comparison_thoroughness=0.5,
    )
    customer.update({k: overrides.pop(k) for k in list(overrides) if k in customer})
    bundle = dict(customer=customer, urgency=1, posted_at=pd.Timestamp("2024-01-10"))
    bundle.update(overrides)
    bundle["workers"] = workers
    return bundle


def _rows_equal(rows_a, rows_b) -> bool:
    """Row-list equality that treats NaN/NaT as equal to itself (unlike bare
    `==`), used instead of dict `==` so tests don't rely on any incidental
    singleton-identity behavior of np.nan/pd.NaT."""
    if len(rows_a) != len(rows_b):
        return False
    for a, b in zip(rows_a, rows_b):
        if set(a.keys()) != set(b.keys()):
            return False
        for key in a:
            va, vb = a[key], b[key]
            if pd.isna(va) and pd.isna(vb):
                continue
            if va != vb:
                return False
    return True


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
# Deterministic, dependency-free draw sources -- test-only, never touch
# production behavior_model.py.
# ---------------------------------------------------------------------------

class _AlwaysSucceedGenerator:
    """.random() = 0.0 always succeeds (0.0 < any positive probability);
    .normal() returns the mean deterministically."""

    def random(self):
        return 0.0

    def normal(self, mean, std):
        return mean


class _AlwaysSucceedDrawSource:
    def for_stage(self, worker_id, stage):
        return _AlwaysSucceedGenerator()


class _ExplodingDrawSource:
    """Raises if for_stage is ever called -- proves a code path consumes no
    randomness at all (used for the empty-ranking case)."""

    def for_stage(self, worker_id, stage):
        raise AssertionError(f"for_stage must not be called here (worker_id={worker_id!r}, stage={stage!r})")


class _SpyDrawSource:
    """Records every (worker_id, stage) for_stage() call, proving the exact
    object passed to replay_funnel is the one run_cascade actually consumes
    -- not a different rng replay constructs internally."""

    def __init__(self):
        self.for_stage_calls = []

    def for_stage(self, worker_id, stage):
        self.for_stage_calls.append((worker_id, stage))
        return _AlwaysSucceedGenerator()


class _RecordingGenerator:
    """Wraps a real sub-generator returned by KeyedReplayDrawSource.for_stage,
    recording the raw draw value under (worker_id, stage) before returning
    it -- lets tests directly compare underlying stochastic realizations
    across two replay_funnel calls without touching production code."""

    def __init__(self, real_generator, sink, key):
        self._real = real_generator
        self._sink = sink
        self._key = key

    def random(self):
        value = self._real.random()
        self._sink[self._key] = value
        return value

    def normal(self, mean, std):
        value = self._real.normal(mean, std)
        self._sink[self._key] = value
        return value


class _RecordingDrawSource:
    """Wraps a real KeyedReplayDrawSource, recording every raw draw value it
    produces, keyed by (worker_id, stage)."""

    def __init__(self, real_source):
        self._real = real_source
        self.draws = {}

    def for_stage(self, worker_id, stage):
        real_generator = self._real.for_stage(worker_id, stage)
        return _RecordingGenerator(real_generator, self.draws, (worker_id, stage))


# ---------------------------------------------------------------------------
# A. Basic contract
# ---------------------------------------------------------------------------

def test_valid_ranking_produces_interactions_and_behavior_draws():
    bundle = _make_bundle({"worker_000001": _make_worker(), "worker_000002": _make_worker()})
    result = replay_funnel(["worker_000001", "worker_000002"], bundle, _AlwaysSucceedDrawSource())
    assert "interactions" in result and "behavior_draws" in result
    assert len(result["interactions"]) == 2
    assert len(result["behavior_draws"]) > 0


def test_ranking_order_becomes_rank_position_one_through_n():
    ranking = ["worker_000003", "worker_000001", "worker_000002"]
    bundle = _make_bundle({w: _make_worker() for w in ranking})
    result = replay_funnel(ranking, bundle, _AlwaysSucceedDrawSource())
    rank_by_worker = {row["worker_id"]: row["rank_position"] for row in result["interactions"]}
    assert rank_by_worker == {"worker_000003": 1, "worker_000001": 2, "worker_000002": 3}


def test_replay_funnel_output_matches_direct_run_cascade_call():
    """replay_funnel must add and change nothing beyond adapting `ranking`
    into shown_list -- its output for equivalent inputs must be identical to
    calling run_cascade directly."""
    world_seed = 100
    task_id = "task_000001"
    ranking = ["worker_000001", "worker_000002"]
    bundle = _make_bundle({w: _make_worker() for w in ranking})

    shown_list = pd.DataFrame({"worker_id": ranking, "rank_position": [1, 2]})
    direct_result = run_cascade(shown_list, bundle, KeyedReplayDrawSource(world_seed, task_id))
    replay_result = replay_funnel(ranking, bundle, KeyedReplayDrawSource(world_seed, task_id))

    assert _rows_equal(replay_result["interactions"], direct_result["interactions"])
    assert _rows_equal(replay_result["behavior_draws"], direct_result["behavior_draws"])


def test_empty_ranking_returns_zero_interactions_and_draws():
    bundle = _make_bundle({})
    result = replay_funnel([], bundle, _AlwaysSucceedDrawSource())
    assert result == {"interactions": [], "behavior_draws": []}


def test_empty_ranking_does_not_touch_rng():
    bundle = _make_bundle({})
    result = replay_funnel([], bundle, _ExplodingDrawSource())
    assert result == {"interactions": [], "behavior_draws": []}


# ---------------------------------------------------------------------------
# B. Determinism
# ---------------------------------------------------------------------------

def test_same_ranking_and_bundle_two_independent_keyed_sources_produce_equal_results():
    workers = {f"worker_{i:06d}": _make_worker(S=0.1 * i) for i in range(1, 4)}
    bundle = _make_bundle(workers)
    ranking = list(workers.keys())

    result_a = replay_funnel(ranking, bundle, KeyedReplayDrawSource(9001, "task_000005"))
    result_b = replay_funnel(ranking, bundle, KeyedReplayDrawSource(9001, "task_000005"))

    assert _rows_equal(result_a["interactions"], result_b["interactions"])
    assert _rows_equal(result_a["behavior_draws"], result_b["behavior_draws"])


def test_replay_result_is_independent_of_prior_unrelated_replay_calls():
    workers = {f"worker_{i:06d}": _make_worker(S=0.1 * i) for i in range(1, 4)}
    bundle = _make_bundle(workers)
    ranking = list(workers.keys())

    baseline = replay_funnel(ranking, bundle, KeyedReplayDrawSource(555, "task_000009"))

    other_workers = {f"worker_{i:06d}": _make_worker(S=0.9) for i in range(100, 108)}
    other_bundle = _make_bundle(other_workers)
    _ = replay_funnel(list(other_workers.keys()), other_bundle, KeyedReplayDrawSource(555, "task_000099"))
    _ = replay_funnel(list(reversed(ranking)), bundle, KeyedReplayDrawSource(1, "task_000001"))

    again = replay_funnel(ranking, bundle, KeyedReplayDrawSource(555, "task_000009"))

    assert _rows_equal(baseline["interactions"], again["interactions"])
    assert _rows_equal(baseline["behavior_draws"], again["behavior_draws"])


# ---------------------------------------------------------------------------
# C. Paired counterfactual property
# ---------------------------------------------------------------------------

def test_paired_replay_underlying_draws_are_identical_across_ranking_permutations():
    """The property the whole design exists for, confirmed at the actual
    replay_funnel entry point (not just at the KeyedReplayDrawSource level,
    already proven in tests/test_behavior_model.py): every (worker, stage)
    draw shared between two ranking permutations of the same task must be
    identical. Final outcomes are NOT required to match -- rank-dependent
    probabilities and booking order are free to diverge."""
    world_seed = 4242
    task_id = "task_000021"
    workers = {
        "worker_000001": _make_worker(S=0.6),
        "worker_000002": _make_worker(S=0.5),
        "worker_000003": _make_worker(S=0.4),
    }
    bundle = _make_bundle(workers, comparison_thoroughness=0.9, urgency=1)

    ranking_a = ["worker_000001", "worker_000002", "worker_000003"]
    ranking_b = ["worker_000003", "worker_000001", "worker_000002"]

    spy_a = _RecordingDrawSource(KeyedReplayDrawSource(world_seed, task_id))
    spy_b = _RecordingDrawSource(KeyedReplayDrawSource(world_seed, task_id))

    replay_funnel(ranking_a, bundle, spy_a)
    replay_funnel(ranking_b, bundle, spy_b)

    shared_keys = set(spy_a.draws) & set(spy_b.draws)
    assert len(shared_keys) > 0, "sanity: the two rankings should overlap in at least one (worker, stage) draw"
    for key in shared_keys:
        assert spy_a.draws[key] == spy_b.draws[key], f"draw diverged for (worker_id, stage)={key}"


def test_replay_funnel_passes_the_exact_rng_object_through_to_run_cascade():
    """Behavioral proof of pass-through: if replay_funnel constructed its
    OWN rng internally instead of using the caller's, this spy's
    for_stage() would never be called."""
    spy = _SpyDrawSource()
    ranking = ["worker_000001", "worker_000002"]
    bundle = _make_bundle({w: _make_worker() for w in ranking})

    replay_funnel(ranking, bundle, spy)

    assert ("worker_000001", "examination") in spy.for_stage_calls
    assert ("worker_000002", "examination") in spy.for_stage_calls


# ---------------------------------------------------------------------------
# D. Rank handling
# ---------------------------------------------------------------------------

def test_permuting_the_ranking_changes_rank_positions_accordingly():
    workers = {f"worker_{i:06d}": _make_worker() for i in range(1, 4)}
    bundle = _make_bundle(workers)

    ranking_forward = ["worker_000001", "worker_000002", "worker_000003"]
    ranking_reversed = list(reversed(ranking_forward))

    result_forward = replay_funnel(ranking_forward, bundle, _AlwaysSucceedDrawSource())
    result_reversed = replay_funnel(ranking_reversed, bundle, _AlwaysSucceedDrawSource())

    ranks_forward = {r["worker_id"]: r["rank_position"] for r in result_forward["interactions"]}
    ranks_reversed = {r["worker_id"]: r["rank_position"] for r in result_reversed["interactions"]}

    assert ranks_forward["worker_000001"] == 1
    assert ranks_reversed["worker_000001"] == 3


def test_replay_funnel_signature_has_exactly_three_parameters_no_rank_array():
    import inspect
    params = list(inspect.signature(replay_funnel).parameters)
    assert params == ["ranking", "hidden_state_bundle", "rng"]


# ---------------------------------------------------------------------------
# E. Validation
# ---------------------------------------------------------------------------

def test_none_ranking_rejected():
    bundle = _make_bundle({})
    with pytest.raises(ValueError):
        replay_funnel(None, bundle, _AlwaysSucceedDrawSource())


def test_duplicate_worker_ids_rejected():
    bundle = _make_bundle({"worker_000001": _make_worker()})
    with pytest.raises(ValueError):
        replay_funnel(["worker_000001", "worker_000001"], bundle, _AlwaysSucceedDrawSource())


def test_non_string_worker_id_rejected():
    bundle = _make_bundle({"worker_000001": _make_worker()})
    with pytest.raises(ValueError):
        replay_funnel(["worker_000001", 123], bundle, _AlwaysSucceedDrawSource())


def test_missing_worker_state_rejected():
    bundle = _make_bundle({"worker_000001": _make_worker()})
    with pytest.raises(ValueError):
        replay_funnel(["worker_000001", "worker_000002"], bundle, _AlwaysSucceedDrawSource())


@pytest.mark.parametrize("missing_key", ["customer", "urgency", "posted_at", "workers"])
def test_missing_top_level_bundle_key_rejected(missing_key):
    bundle = _make_bundle({"worker_000001": _make_worker()})
    del bundle[missing_key]
    with pytest.raises(ValueError):
        replay_funnel(["worker_000001"], bundle, _AlwaysSucceedDrawSource())


@pytest.mark.parametrize("missing_field", [
    "customer_type", "price_sensitivity", "trust_sensitivity", "comparison_thoroughness",
])
def test_missing_customer_field_rejected(missing_field):
    bundle = _make_bundle({"worker_000001": _make_worker()})
    del bundle["customer"][missing_field]
    with pytest.raises(ValueError):
        replay_funnel(["worker_000001"], bundle, _AlwaysSucceedDrawSource())


@pytest.mark.parametrize("missing_field", [
    "S", "true_reliability", "true_competence", "category_match_score", "price_fit", "verification_flag",
])
def test_missing_worker_field_rejected(missing_field):
    worker = _make_worker()
    del worker[missing_field]
    bundle = _make_bundle({"worker_000001": worker})
    with pytest.raises(ValueError):
        replay_funnel(["worker_000001"], bundle, _AlwaysSucceedDrawSource())


def test_empty_ranking_is_accepted_not_an_error():
    bundle = _make_bundle({})
    result = replay_funnel([], bundle, _AlwaysSucceedDrawSource())
    assert result == {"interactions": [], "behavior_draws": []}


def test_malformed_worker_id_fails_loudly_via_keyed_rng_not_a_duplicated_parser():
    """replay.py must not re-implement ID-format validation -- a malformed
    worker_id (present consistently in both ranking and the bundle, so it
    passes replay's own membership check) must still fail loudly once
    KeyedReplayDrawSource.for_stage tries to parse it, proving the existing
    _extract_id_int validation is relied upon rather than duplicated."""
    malformed_id = "worker-not-a-valid-id"
    bundle = _make_bundle({malformed_id: _make_worker()})
    rng = KeyedReplayDrawSource(world_seed=1, task_id="task_000001")
    with pytest.raises(ValueError):
        replay_funnel([malformed_id], bundle, rng)


# ---------------------------------------------------------------------------
# F. Candidate / top-N semantics
# ---------------------------------------------------------------------------

def test_partial_ranking_of_a_larger_worker_set_is_accepted():
    workers = {f"worker_{i:06d}": _make_worker() for i in range(1, 6)}
    bundle = _make_bundle(workers)
    result = replay_funnel(["worker_000001", "worker_000003"], bundle, _AlwaysSucceedDrawSource())
    assert len(result["interactions"]) == 2


def test_full_ranking_of_all_bundle_workers_is_accepted():
    workers = {f"worker_{i:06d}": _make_worker() for i in range(1, 6)}
    bundle = _make_bundle(workers)
    result = replay_funnel(list(workers.keys()), bundle, _AlwaysSucceedDrawSource())
    assert len(result["interactions"]) == 5


def test_ranking_length_is_not_capped_by_any_top_n():
    workers = {f"worker_{i:06d}": _make_worker() for i in range(1, 21)}
    bundle = _make_bundle(workers)
    result = replay_funnel(list(workers.keys()), bundle, _AlwaysSucceedDrawSource())
    assert len(result["interactions"]) == 20


def test_replay_module_never_references_generation_stages():
    """Was "...or_persistence_stages" -- `simulator.persistence` was
    removed from the forbidden set by the Funnel Evaluation Harness
    milestone, which added a deliberate, narrow re-export of three read
    functions (read_hidden_worker_state/read_hidden_customer_state/
    read_suitability) through this module, extending the same mechanism
    already used for KeyedReplayDrawSource/build_task_hidden_state_bundle
    so evaluation/funnel_metrics.py can reach them without importing
    simulator.persistence directly (which the import-boundary test still
    forbids for all of evaluation/). This import does NOT mean
    replay_funnel performs file I/O -- it still doesn't, proven
    behaviorally, not just by import absence, in
    test_replay_funnel_never_touches_the_filesystem below. The real
    invariant this test protects -- replay never reaches into GENERATION
    logic (candidate filtering, suitability computation, world building,
    hidden-state/worker/customer/task generation) -- is unaffected and
    still fully checked here."""
    imported = _imported_modules(REPLAY_SOURCE)
    forbidden_modules = {
        "simulator.candidate_filter", "simulator.suitability", "simulator.worker_gen",
        "simulator.customer_gen", "simulator.task_gen", "simulator.exposure_policy",
        "simulator.world_builder", "simulator.hidden_state",
    }
    assert not (imported & forbidden_modules)


def test_replay_module_persistence_import_is_exactly_the_three_sanctioned_read_functions():
    """The one narrowing this test's sibling above allows: confirm the
    persistence import is exactly the three read functions this milestone
    added for re-export, never write functions, never a wildcard import,
    never the module-level `persistence` name itself (which would allow
    arbitrary attribute access)."""
    tree = ast.parse(REPLAY_SOURCE.read_text())
    persistence_imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "simulator.persistence":
            persistence_imports.update(alias.name for alias in node.names)
        if isinstance(node, ast.Import):
            assert not any(alias.name == "simulator.persistence" for alias in node.names), (
                "replay.py must not `import simulator.persistence` as a whole module"
            )
    assert persistence_imports == {"read_hidden_worker_state", "read_hidden_customer_state", "read_suitability"}


# ---------------------------------------------------------------------------
# G. Pure function / architecture boundary
# ---------------------------------------------------------------------------

def test_replay_module_does_not_import_forbidden_packages():
    imported = _imported_modules(REPLAY_SOURCE)
    for forbidden_prefix in ("evaluation", "models", "features", "experiments"):
        assert not any(m == forbidden_prefix or m.startswith(forbidden_prefix + ".") for m in imported)


def test_replay_module_never_imports_models_package():
    imported = _imported_modules(REPLAY_SOURCE)
    assert not any(m == "models" or m.startswith("models.") for m in imported)


def test_replay_funnel_never_touches_the_filesystem(monkeypatch):
    def _guard_open(*args, **kwargs):
        raise AssertionError("replay_funnel must never call open()")

    def _guard_read_parquet(*args, **kwargs):
        raise AssertionError("replay_funnel must never call pandas.read_parquet")

    monkeypatch.setattr(builtins, "open", _guard_open)
    monkeypatch.setattr(pd, "read_parquet", _guard_read_parquet)

    bundle = _make_bundle({"worker_000001": _make_worker()})
    replay_funnel(["worker_000001"], bundle, _AlwaysSucceedDrawSource())


def test_replay_funnel_does_not_touch_legacy_global_random_state():
    state_before = np.random.get_state()
    bundle = _make_bundle({"worker_000001": _make_worker()})
    replay_funnel(["worker_000001"], bundle, KeyedReplayDrawSource(1, "task_000001"))
    state_after = np.random.get_state()

    assert state_before[0] == state_after[0]
    assert np.array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]


def test_replay_source_never_calls_legacy_global_random_functions():
    source = REPLAY_SOURCE.read_text()
    assert "np.random.seed(" not in source
    assert "np.random.random(" not in source


# ---------------------------------------------------------------------------
# H. Return shape
# ---------------------------------------------------------------------------

def test_return_value_has_exactly_the_run_cascade_top_level_keys():
    bundle = _make_bundle({"worker_000001": _make_worker()})
    result = replay_funnel(["worker_000001"], bundle, _AlwaysSucceedDrawSource())
    assert set(result.keys()) == {"interactions", "behavior_draws"}


def test_return_value_never_adds_task_id_model_id_policy_id_or_interaction_id():
    bundle = _make_bundle({"worker_000001": _make_worker()})
    result = replay_funnel(["worker_000001"], bundle, _AlwaysSucceedDrawSource())
    forbidden_fields = {"task_id", "model_id", "policy_id", "interaction_id"}
    for row in result["interactions"]:
        assert not (set(row.keys()) & forbidden_fields)
    for row in result["behavior_draws"]:
        assert not (set(row.keys()) & forbidden_fields)


def test_return_value_is_not_converted_to_dataframes():
    bundle = _make_bundle({"worker_000001": _make_worker()})
    result = replay_funnel(["worker_000001"], bundle, _AlwaysSucceedDrawSource())
    assert isinstance(result["interactions"], list)
    assert isinstance(result["behavior_draws"], list)


# ---------------------------------------------------------------------------
# Representative full-funnel integration (booking first-success / one
# booking / completion-after-booking / rating-after-completion) -- detailed
# cascade mechanics are exhaustively covered by tests/test_behavior_model.py;
# this confirms only that the adapter wires them correctly end-to-end.
# ---------------------------------------------------------------------------

def test_replay_funnel_representative_full_funnel_integration():
    ranking = ["worker_000001", "worker_000002", "worker_000003"]
    bundle = _make_bundle({w: _make_worker() for w in ranking})

    result = replay_funnel(ranking, bundle, _AlwaysSucceedDrawSource())

    booked = [r for r in result["interactions"] if r["funnel_depth"] >= 3]
    assert len(booked) == 1
    assert booked[0]["worker_id"] == "worker_000001"  # first-success -> rank 1 books

    completed = [r for r in result["interactions"] if r["booking_outcome"] == "completed"]
    assert len(completed) == 1
    assert not pd.isna(completed[0]["rating"])

    booking_draws = [d for d in result["behavior_draws"] if d["stage"] == "booking_decision"]
    assert len(booking_draws) == 1  # workers 2 and 3 never got a booking_decision draw
