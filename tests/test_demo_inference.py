"""
tests/test_demo_inference.py

GET /api/inference (demo/app.py): the live, read-only paired comparison
M10 - B0 of the rank-1 test-split evaluation, via
evaluation.significance.compare_ips / compare_snips, unchanged. These tests
check that it (a) reproduces an independent compare_* run on independently
built inputs, (b) pairs tasks exactly as significance.py does, (c) evaluates
only the test split, (d) exposes no hidden fields, replicates, or DR, and
(e) leaves /api/evaluation and the rest of the demo untouched.

Shares the real cached seed-301 world with tests/test_demo_app.py and
tests/test_demo_evaluation.py (the same `get_context()` singleton).
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

import demo.app as appmod
from evaluation.harness import build_evaluation_input, rank_candidates
from evaluation.ips import RewardKind, ips_task_contribution, model_top1_at_rank1, snips_task_terms
from evaluation.policy_evaluation import evaluate_policy
from evaluation.significance import (
    DEFAULT_CONFIDENCE_LEVEL,
    DEFAULT_N_BOOTSTRAP,
    DEFAULT_SEED,
    compare_ips,
    compare_snips,
)
from experiments.run_multi import _interactions_by_task
from experiments.run_single import build_split_feature_frame, tasks_for_split
from features.boundary import FORBIDDEN_FIELD_NAMES

REPO_ROOT = Path(__file__).resolve().parent.parent
REWARDS = ("booking", "completion", "rating")
SIGNIFICANCE_FIELDS = (
    "metric_name", "estimate", "standard_error", "confidence_level", "confidence_interval_low",
    "confidence_interval_high", "n_tasks", "method", "n_bootstrap", "seed", "excluded_task_count",
    "nan_replicate_count",
)
IPS_ROW_KEYS = {
    "task_id", "a_contribution", "b_contribution", "difference", "included",
    "a_supported", "b_supported", "a_reward_undefined", "b_reward_undefined",
}
SNIPS_ROW_KEYS = {"task_id", "a_numerator", "a_weight", "b_numerator", "b_weight", "included", "a_supported", "b_supported"}
HIDDEN_MARKERS = FORBIDDEN_FIELD_NAMES - {"worker_id", "task_id", "customer_id"}


@pytest.fixture(scope="module")
def context():
    return appmod.get_context()


@pytest.fixture(scope="module")
def client(context):
    return appmod.app.test_client()


@pytest.fixture(scope="module")
def bodies(client):
    out = {}
    for reward in REWARDS:
        response = client.get(f"/api/inference?reward={reward}")
        assert response.status_code == 200, response.get_json()
        out[reward] = response.get_json()
    return out


@pytest.fixture(scope="module")
def independent(context):
    """Independent reconstruction: the test split's whole feature frame
    scored once per model and ranked by ONE rank_candidates call (not the
    endpoint's task-by-task _rank_task path), then evaluate_policy and the
    compare_* functions called directly, M10 as policy A."""
    world = context.world
    split_tasks = tasks_for_split(world, "test")
    task_ids = set(split_tasks["task_id"])
    frame = build_split_feature_frame(
        context.feature_set, split_tasks, world, context.taxonomy, context.zones,
        context.detour_factor, context.fitted_price_state,
    )
    top_n = context.world_config["exposure_top_n"]
    exposures = {tid: context.actual_exposure[tid] for tid in task_ids}
    interactions = _interactions_by_task(world.interactions, task_ids)
    inputs = {}
    for name, model in (("m10", context.ranker), ("b0", context.baseline_ranker)):
        scores = frame[["task_id", "worker_id"]].copy()
        scores["score"] = np.asarray(model.score(frame), dtype=float)
        inputs[name] = build_evaluation_input(rank_candidates(scores, top_n), exposures, interactions)

    out = {"split_tasks": split_tasks}
    for reward in REWARDS:
        results = {
            name: evaluate_policy(ei, target_policy=model_top1_at_rank1, target_policy_name=name, reward_kind=RewardKind(reward))
            for name, ei in inputs.items()
        }
        out[reward] = {
            "results": results,
            "ips": compare_ips(results["m10"].ips, results["b0"].ips, policy_a_name="m10", policy_b_name="b0"),
            "snips": compare_snips(results["m10"].snips, results["b0"].snips, policy_a_name="m10", policy_b_name="b0"),
        }
    return out


def _same(served, expected):
    """A served JSON value vs the Python value: NaN is served as null."""
    if expected is None or (isinstance(expected, float) and math.isnan(expected)):
        return served is None
    if isinstance(expected, (str, bool, int)) and not isinstance(expected, float):
        return served == expected
    return served == pytest.approx(expected, rel=0, abs=1e-12)


def _flatten_keys(obj, keys=None):
    keys = set() if keys is None else keys
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(k)
            _flatten_keys(v, keys)
    elif isinstance(obj, list):
        for item in obj:
            _flatten_keys(item, keys)
    return keys


# ---------------------------------------------------------------------------
# Matches an independent compare_ips / compare_snips run
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reward", REWARDS)
@pytest.mark.parametrize("metric", ["ips", "snips"])
def test_significance_matches_independent_compare(bodies, independent, reward, metric):
    served = bodies[reward]["metrics"][metric]["significance"]
    expected = independent[reward][metric].significance
    assert set(served) == set(SIGNIFICANCE_FIELDS)
    for field in SIGNIFICANCE_FIELDS:
        assert _same(served[field], getattr(expected, field)), (reward, metric, field)


@pytest.mark.parametrize("reward", REWARDS)
def test_bootstrap_settings_are_significance_defaults(bodies, reward):
    for metric in ("ips", "snips"):
        sig = bodies[reward]["metrics"][metric]["significance"]
        assert sig["n_bootstrap"] == DEFAULT_N_BOOTSTRAP
        assert sig["seed"] == DEFAULT_SEED
        assert sig["confidence_level"] == DEFAULT_CONFIDENCE_LEVEL
    assert bodies[reward]["metrics"]["ips"]["significance"]["method"] == "paired_percentile_bootstrap"
    assert bodies[reward]["metrics"]["snips"]["significance"]["method"] == "paired_ratio_percentile_bootstrap"


def test_orientation_is_m10_minus_b0(bodies, independent):
    body = bodies["booking"]
    assert body["comparison"] == {"policy_a": "m10", "policy_b": "b0"}
    results = independent["booking"]["results"]
    # No exclusions for booking, so the paired IPS estimate is exactly the
    # scalar difference of the two policies' own IPS estimates, A - B.
    assert body["metrics"]["ips"]["significance"]["excluded_task_count"] == 0
    assert body["metrics"]["ips"]["significance"]["estimate"] == pytest.approx(
        results["m10"].ips.estimate - results["b0"].ips.estimate, rel=0, abs=1e-12,
    )


# ---------------------------------------------------------------------------
# Task-level pairing follows the existing helpers and significance.py's rule
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reward", REWARDS)
def test_ips_task_rows_match_helpers(bodies, independent, reward):
    results = independent[reward]["results"]
    rows = bodies[reward]["metrics"]["ips"]["tasks"]
    a_by_id = {t.task_id: t for t in results["m10"].ips.task_estimates}
    b_by_id = {t.task_id: t for t in results["b0"].ips.task_estimates}
    assert [r["task_id"] for r in rows] == sorted(a_by_id)
    for row in rows:
        assert set(row) == IPS_ROW_KEYS
        ta, tb = a_by_id[row["task_id"]], b_by_id[row["task_id"]]
        ca, cb = ips_task_contribution(ta), ips_task_contribution(tb)
        assert _same(row["a_contribution"], ca) and _same(row["b_contribution"], cb)
        assert row["included"] is (ca is not None and cb is not None)
        assert _same(row["difference"], ca - cb if row["included"] else None)
        assert row["a_supported"] is ta.supported and row["b_supported"] is tb.supported
        assert row["a_reward_undefined"] is (ta.supported and ta.reward is None)
        assert row["b_reward_undefined"] is (tb.supported and tb.reward is None)
    sig = bodies[reward]["metrics"]["ips"]["significance"]
    assert sum(r["included"] for r in rows) == sig["n_tasks"]
    assert sum(not r["included"] for r in rows) == sig["excluded_task_count"]


@pytest.mark.parametrize("reward", REWARDS)
def test_snips_task_rows_match_helpers(bodies, independent, reward):
    results = independent[reward]["results"]
    rows = bodies[reward]["metrics"]["snips"]["tasks"]
    a_by_id = {t.task_id: t for t in results["m10"].snips.task_estimates}
    b_by_id = {t.task_id: t for t in results["b0"].snips.task_estimates}
    assert [r["task_id"] for r in rows] == sorted(a_by_id)
    for row in rows:
        assert set(row) == SNIPS_ROW_KEYS
        ta, tb = snips_task_terms(a_by_id[row["task_id"]]), snips_task_terms(b_by_id[row["task_id"]])
        assert row["included"] is (ta is not None and tb is not None)
        assert _same(row["a_numerator"], ta[0]) and _same(row["a_weight"], ta[1])
        assert _same(row["b_numerator"], tb[0]) and _same(row["b_weight"], tb[1])
    sig = bodies[reward]["metrics"]["snips"]["significance"]
    assert sum(r["included"] for r in rows) == sig["n_tasks"]


def test_unsupported_tasks_contribute_zero_and_zero_zero(bodies):
    ips_rows = bodies["booking"]["metrics"]["ips"]["tasks"]
    snips_rows = bodies["booking"]["metrics"]["snips"]["tasks"]
    unsupported_a = [r for r in ips_rows if not r["a_supported"]]
    assert unsupported_a
    for row in unsupported_a:
        assert row["a_contribution"] == 0.0
    snips_by_id = {r["task_id"]: r for r in snips_rows}
    for row in unsupported_a:
        assert (snips_by_id[row["task_id"]]["a_numerator"], snips_by_id[row["task_id"]]["a_weight"]) == (0.0, 0.0)


def test_m10_and_b0_task_ids_align(bodies):
    for reward in REWARDS:
        for metric in ("ips", "snips"):
            ids = [r["task_id"] for r in bodies[reward]["metrics"][metric]["tasks"]]
            assert len(ids) == len(set(ids)) == bodies[reward]["population"]["evaluated_task_count"]


# ---------------------------------------------------------------------------
# Population: test split minus empty pools, and the same support as Evaluation
# ---------------------------------------------------------------------------

def test_task_set_is_test_split_minus_empty_pools(bodies, context, independent):
    body = bodies["booking"]
    split_ids = list(independent["split_tasks"]["task_id"])
    empty = body["population"]["empty_pool_task_ids"]
    assert body["split"] == "test"
    assert body["population"]["split_task_count"] == len(split_ids)
    expected = set(split_ids) - set(empty)
    for metric in ("ips", "snips"):
        ids = {r["task_id"] for r in body["metrics"][metric]["tasks"]}
        assert ids == expected
        assert {context.split_by_task[tid] for tid in ids} == {"test"}


@pytest.mark.parametrize("reward", REWARDS)
def test_support_and_scope_agree_with_evaluation_endpoint(client, bodies, reward):
    evaluation = client.get(f"/api/evaluation?reward={reward}").get_json()
    inference = bodies[reward]
    for key in ("world_id", "world_seed", "split", "population", "logging_policy", "target_policy", "reward_kind", "dr"):
        assert inference[key] == evaluation[key], key
    for name in ("m10", "b0"):
        for field, value in inference["support"][name].items():
            assert value == evaluation["policies"][name]["ips"][field], (name, field)


# ---------------------------------------------------------------------------
# Seed-301 facts the UI copy depends on
# ---------------------------------------------------------------------------

def test_every_m10_ips_contribution_is_zero_for_booking(bodies):
    rows = bodies["booking"]["metrics"]["ips"]["tasks"]
    assert len(rows) == 29
    assert all(r["a_contribution"] == 0.0 for r in rows)
    # Hence each paired difference is exactly minus B0's own contribution.
    assert all(r["difference"] == -r["b_contribution"] for r in rows if r["included"])


def test_rating_snips_is_undefined_and_ips_excludes_21_tasks(bodies):
    snips = bodies["rating"]["metrics"]["snips"]["significance"]
    for field in ("estimate", "standard_error", "confidence_interval_low", "confidence_interval_high"):
        assert snips[field] is None
    assert snips["nan_replicate_count"] == snips["n_bootstrap"]
    assert bodies["rating"]["metrics"]["ips"]["significance"]["excluded_task_count"] == 21


# ---------------------------------------------------------------------------
# Request validation, determinism, isolation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reward", ["", "BOOKING", "ndcg", "dr"])
def test_invalid_reward_returns_400(client, reward):
    response = client.get(f"/api/inference?reward={reward}")
    assert response.status_code == 400
    assert response.get_json()["error"] == "malformed_request"


def test_default_reward_is_booking(client, bodies):
    assert client.get("/api/inference").get_json() == bodies["booking"]


def test_inference_is_deterministic_across_reset_context(client, bodies):
    appmod.reset_context()
    assert appmod._INFERENCE == {} and appmod._EVALUATION == {}
    assert client.get("/api/inference?reward=booking").get_json() == bodies["booking"]


def test_inference_failure_is_isolated_and_not_cached(client, monkeypatch, bodies):
    task_id = bodies["booking"]["metrics"]["ips"]["tasks"][0]["task_id"]
    appmod._INFERENCE.clear()

    def _boom(*args, **kwargs):
        raise ValueError("simulated comparison failure")

    monkeypatch.setattr(appmod, "compare_ips", _boom)
    failed = client.get("/api/inference?reward=booking")
    assert failed.status_code == 500
    assert "booking" not in appmod._INFERENCE

    assert client.get("/api/evaluation?reward=booking").status_code == 200
    assert client.get(f"/api/exposure/{task_id}").status_code == 200
    assert client.get(f"/api/ranking/{task_id}").status_code == 200

    monkeypatch.undo()
    assert client.get("/api/inference?reward=booking").get_json() == bodies["booking"]


def test_context_build_does_not_compute_inference(client):
    appmod.reset_context()
    appmod.get_context()
    assert appmod._INFERENCE == {}
    client.get("/api/evaluation?reward=booking")
    assert appmod._INFERENCE == {}


# ---------------------------------------------------------------------------
# DR, reward model, replicates, hidden fields
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reward", REWARDS)
def test_dr_is_unavailable(bodies, reward):
    body = bodies[reward]
    assert body["dr"]["available"] is False
    assert "rank-blind" in body["dr"]["reason"] and "unclipped" in body["dr"]["reason"]
    assert "dr" not in body["metrics"]


def test_endpoint_never_builds_a_reward_model(client, monkeypatch):
    """Guards BookingRewardModel's construction and fitting points; the
    context is built first, outside the guard."""
    from models.reward_booking import BookingRewardModel

    appmod.get_context()
    calls = []

    def _must_not_be_called(*args, **kwargs):
        calls.append(args)
        raise AssertionError("the live inference endpoint must not construct or fit a reward model")

    monkeypatch.setattr(BookingRewardModel, "__init__", _must_not_be_called)
    monkeypatch.setattr(BookingRewardModel, "fit", _must_not_be_called)
    appmod._INFERENCE.clear()
    for reward in REWARDS:
        assert client.get(f"/api/inference?reward={reward}").status_code == 200
    assert calls == []
    with pytest.raises(AssertionError):
        BookingRewardModel()


@pytest.mark.parametrize("reward", REWARDS)
def test_no_replicates_anywhere(bodies, reward):
    body = bodies[reward]
    assert body["replicates_available"] is False
    assert not any("replicate" in k and k != "nan_replicate_count" and k != "replicates_available" for k in _flatten_keys(body))
    # No list of bootstrap-sized length is served.
    assert len(json.dumps(body)) < 50_000


@pytest.mark.parametrize("reward", REWARDS)
def test_no_hidden_or_forbidden_keys(bodies, reward):
    keys = _flatten_keys(bodies[reward])
    assert not (keys & HIDDEN_MARKERS), keys & HIDDEN_MARKERS
    for forbidden in ("rank_position", "policy_id", "funnel_depth", "rating"):
        assert forbidden not in keys
    assert not any(k.startswith("true_") for k in keys)


# ---------------------------------------------------------------------------
# World files untouched (context already warm for this commit)
# ---------------------------------------------------------------------------

def test_inference_requests_do_not_modify_world_files(client, context):
    appmod.get_context()
    world_id = context.world.world_id
    dirs = [REPO_ROOT / "data" / sub / world_id for sub in ("cache/worlds", "observable", "ground_truth")]

    def _snapshot():
        return [{p.name: p.stat().st_mtime for p in d.iterdir()} if d.exists() else {} for d in dirs]

    before = _snapshot()
    appmod._INFERENCE.clear()
    for reward in REWARDS:
        assert client.get(f"/api/inference?reward={reward}").status_code == 200
    assert _snapshot() == before
