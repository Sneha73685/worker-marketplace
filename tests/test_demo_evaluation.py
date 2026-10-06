"""
tests/test_demo_evaluation.py

GET /api/evaluation (demo/app.py): live, read-only rank-1 policy evaluation
of M10 and B0 over the demo world's TEST split. The endpoint is
orchestration only, so these tests check that it (a) reproduces an
independent build_evaluation_input + evaluate_policy run on the same source
inputs, (b) evaluates only the test split, (c) agrees with /api/exposure on
every logged fact it repeats, (d) exposes no hidden/ground-truth fields, and
(e) is isolated from, and does not perturb, the rest of the demo.

Shares the real cached seed-301 world with tests/test_demo_app.py (the same
`get_context()` singleton), so no new world is generated.
"""

import math
from pathlib import Path

import numpy as np
import pytest

import demo.app as appmod
from evaluation.harness import build_evaluation_input, rank_candidates
from evaluation.ips import RewardKind, model_top1_at_rank1
from evaluation.policy_evaluation import evaluate_policy
from experiments.run_multi import _interactions_by_task
from experiments.run_single import build_split_feature_frame, tasks_for_split
from features.boundary import FORBIDDEN_FIELD_NAMES

REPO_ROOT = Path(__file__).resolve().parent.parent
REWARDS = ("booking", "completion", "rating")
IPS_FIELDS = (
    "estimate", "numerator", "denominator", "evaluated_count", "supported_count", "unsupported_count",
    "reward_undefined_count", "total_weight", "maximum_weight", "effective_sample_size",
)
SNIPS_FIELDS = (
    "estimate", "numerator", "total_weight", "evaluated_count", "supported_count", "unsupported_count",
    "reward_undefined_count", "maximum_weight", "effective_sample_size",
)
TASK_KEYS = {
    "task_id", "target_worker_id", "target_rank", "target_exposure_rank", "supported", "propensity",
    "weight", "reward", "weighted_reward", "included_in_denominator",
}
# Same exemption tests/test_demo_app.py makes: identifiers are legitimate
# response metadata. Nothing else in FORBIDDEN_FIELD_NAMES may appear --
# including policy_id, rank_position, funnel_depth and rating.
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
        response = client.get(f"/api/evaluation?reward={reward}")
        assert response.status_code == 200, response.get_json()
        out[reward] = response.get_json()
    return out


@pytest.fixture(scope="module")
def independent(context):
    """Independent reconstruction from the same source inputs: the test
    split's whole feature frame scored once per model and ranked by ONE
    rank_candidates call (not the endpoint's task-by-task _rank_task path),
    the context's verified logged exposure, and the persisted interactions."""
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

    results = {}
    for name, model in (("m10", context.ranker), ("b0", context.baseline_ranker)):
        scores = frame[["task_id", "worker_id"]].copy()
        scores["score"] = np.asarray(model.score(frame), dtype=float)
        evaluation_input = build_evaluation_input(rank_candidates(scores, top_n), exposures, interactions)
        results[name] = {
            reward: evaluate_policy(
                evaluation_input, target_policy=model_top1_at_rank1, target_policy_name=name,
                reward_kind=RewardKind(reward),
            )
            for reward in REWARDS
        }
        results[name]["input"] = evaluation_input
    return {"split_tasks": split_tasks, "results": results}


def _same(served, expected):
    """A served JSON number vs the evaluator's float: NaN is served as null."""
    if expected is None or (isinstance(expected, float) and math.isnan(expected)):
        return served is None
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
# 1. Matches an independent build_evaluation_input + evaluate_policy run
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reward", REWARDS)
def test_response_matches_independent_evaluate_policy(bodies, independent, reward):
    for name in ("m10", "b0"):
        served = bodies[reward]["policies"][name]
        expected = independent["results"][name][reward]
        for field in IPS_FIELDS:
            assert _same(served["ips"][field], getattr(expected.ips, field)), (name, reward, "ips", field)
        for field in SNIPS_FIELDS:
            assert _same(served["snips"][field], getattr(expected.snips, field)), (name, reward, "snips", field)
        assert served["task_count"] == expected.task_count
        assert served["target_policy_name"] == name

        assert [t["task_id"] for t in served["tasks"]] == [t.task_id for t in expected.ips.task_estimates]
        for record, estimate in zip(served["tasks"], expected.ips.task_estimates):
            assert set(record) == TASK_KEYS
            assert record["target_worker_id"] == estimate.target_action.worker_id
            assert record["target_rank"] == estimate.target_action.target_rank == 1
            assert record["supported"] is estimate.supported
            assert record["included_in_denominator"] is estimate.included_in_denominator
            for field in ("propensity", "weight", "reward", "weighted_reward"):
                assert _same(record[field], getattr(estimate, field)), (name, reward, record["task_id"], field)


def test_observed_funnel_matches_evaluator(bodies, independent):
    funnel = independent["results"]["m10"]["booking"].observed_funnel
    served = bodies["booking"]["observed_funnel"]
    assert served["task_count"] == funnel.task_count
    assert "model_shown_count" not in served["counts"]
    for field, value in vars(funnel.counts).items():
        if field != "model_shown_count":
            assert _same(served["counts"][field], value), field
    for field, value in vars(funnel.rates).items():
        assert _same(served["rates"][field], value), field


def test_response_describes_the_estimand_and_source_of_truth(bodies, context):
    body = bodies["booking"]
    assert body["world_id"] == context.world.world_id
    assert body["world_seed"] == appmod.DEMO_WORLD_SEED
    assert body["split"] == "test"
    assert body["reward_kind"] == "booking"
    assert body["target_policy"] == {"definition": "model_top1_at_rank1", "model_rank": 1, "target_rank": 1}
    assert body["logging_policy"] == {
        "logging_policy_id": "baseline_v1",
        "epsilon": context.world_config["baseline_policy_epsilon"],
        "top_n": context.world_config["exposure_top_n"],
    }
    assert body["policies"]["m10"]["model_type"] == appmod.DEMO_MODEL_TYPE
    assert body["policies"]["b0"]["model_type"] == "b0"


# ---------------------------------------------------------------------------
# 2. Population: test split minus empty pools, never train/val
# ---------------------------------------------------------------------------

def test_task_set_is_test_split_minus_empty_pools(bodies, context, independent):
    body = bodies["booking"]
    split_ids = list(independent["split_tasks"]["task_id"])
    empty = body["population"]["empty_pool_task_ids"]
    assert body["population"]["split_task_count"] == len(split_ids)
    assert body["population"]["evaluated_task_count"] == len(split_ids) - len(empty)
    assert set(empty) <= set(split_ids)

    expected = set(split_ids) - set(empty)
    for name in ("m10", "b0"):
        served_ids = [t["task_id"] for t in body["policies"][name]["tasks"]]
        assert set(served_ids) == expected
        assert len(served_ids) == len(expected)
        assert {context.split_by_task[tid] for tid in served_ids} == {"test"}
    for task_id in empty:
        assert context.actual_exposure[task_id].exposed_ranking == ()


# ---------------------------------------------------------------------------
# 3/4. Per-task logged facts agree with /api/exposure
# ---------------------------------------------------------------------------

def test_per_task_propensity_and_exposure_rank_match_exposure_endpoint(client, bodies):
    body = bodies["booking"]
    for name in ("m10", "b0"):
        for record in body["policies"][name]["tasks"]:
            exposure = client.get(f"/api/exposure/{record['task_id']}").get_json()
            row = next(c for c in exposure["candidates"] if c["worker_id"] == record["target_worker_id"])
            # The target is the model's own rank-1 pick on the same ranking path.
            assert row[f"{name}_rank"] == 1
            assert record["target_exposure_rank"] == row["exposure_rank"]
            assert record["supported"] == (row["exposure_rank"] == 1)
            if record["supported"]:
                assert record["propensity"] == pytest.approx(row["propensity"], rel=0, abs=1e-12)
            else:
                assert record["propensity"] is None


# ---------------------------------------------------------------------------
# 5/6. Numerators: IPS and SNIPS share one, by the evaluator's construction
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reward", REWARDS)
def test_ips_and_snips_numerators_are_equal(bodies, independent, reward):
    for name in ("m10", "b0"):
        served = bodies[reward]["policies"][name]
        expected = independent["results"][name][reward]
        assert served["ips"]["numerator"] == pytest.approx(expected.ips.numerator, rel=0, abs=1e-12)
        assert served["snips"]["numerator"] == pytest.approx(expected.snips.numerator, rel=0, abs=1e-12)
        assert served["ips"]["numerator"] == served["snips"]["numerator"]


# ---------------------------------------------------------------------------
# 7. Determinism across a full context rebuild
# ---------------------------------------------------------------------------

def test_evaluation_is_deterministic_across_reset_context(client, bodies):
    appmod.reset_context()
    assert appmod._EVALUATION == {}
    rebuilt = client.get("/api/evaluation?reward=booking").get_json()
    assert rebuilt == bodies["booking"]


# ---------------------------------------------------------------------------
# 8. Request validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reward", ["", "BOOKING", "ndcg", "dr"])
def test_invalid_reward_returns_400(client, reward):
    response = client.get(f"/api/evaluation?reward={reward}")
    assert response.status_code == 400
    assert response.get_json()["error"] == "malformed_request"


def test_default_reward_is_booking(client, bodies):
    assert client.get("/api/evaluation").get_json() == bodies["booking"]


# ---------------------------------------------------------------------------
# 9. DR is unavailable
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reward", REWARDS)
def test_dr_is_unavailable_with_a_factual_reason(bodies, reward):
    dr = bodies[reward]["dr"]
    assert dr["available"] is False
    assert "rank-blind" in dr["reason"] and "unclipped" in dr["reason"]
    assert "propensity model" not in dr["reason"]
    for name in ("m10", "b0"):
        assert "dr" not in bodies[reward]["policies"][name]


def test_endpoint_never_builds_a_reward_model(client, monkeypatch):
    """Guards the reward model's own construction and fitting points
    (models.reward_booking.BookingRewardModel -- the DR outcome model), so
    ANY path that builds one during evaluation fails, however it is reached.
    The context is built first, outside the guard, so only the evaluation
    computation itself is covered."""
    from models.reward_booking import BookingRewardModel

    appmod.get_context()
    calls = []

    def _must_not_be_called(*args, **kwargs):
        calls.append(args)
        raise AssertionError("the live evaluation endpoint must not construct or fit a reward model")

    monkeypatch.setattr(BookingRewardModel, "__init__", _must_not_be_called)
    monkeypatch.setattr(BookingRewardModel, "fit", _must_not_be_called)
    appmod._EVALUATION.clear()
    for reward in REWARDS:
        assert client.get(f"/api/evaluation?reward={reward}").status_code == 200
    assert calls == []

    # The guard is live: constructing the model under it does fail.
    with pytest.raises(AssertionError):
        BookingRewardModel()


# ---------------------------------------------------------------------------
# 10/11. No hidden fields, no rank_position
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reward", REWARDS)
def test_no_hidden_marker_keys_in_response(bodies, reward):
    leaked = _flatten_keys(bodies[reward]) & HIDDEN_MARKERS
    assert not leaked, f"evaluation response exposed forbidden/hidden field name(s): {leaked}"


@pytest.mark.parametrize("reward", REWARDS)
def test_no_rank_position_anywhere_in_response(bodies, reward):
    keys = _flatten_keys(bodies[reward])
    assert "rank_position" not in keys
    assert "policy_id" not in keys
    assert not any(k.startswith("true_") for k in keys)


# ---------------------------------------------------------------------------
# 12. World files are untouched
# ---------------------------------------------------------------------------

def test_evaluation_requests_do_not_modify_world_files(client, context):
    world_id = context.world.world_id
    dirs = [REPO_ROOT / "data" / sub / world_id for sub in ("cache/worlds", "observable", "ground_truth")]

    def _snapshot():
        return [{p.name: p.stat().st_mtime for p in d.iterdir()} if d.exists() else {} for d in dirs]

    before = _snapshot()
    appmod._EVALUATION.clear()
    for reward in REWARDS:
        assert client.get(f"/api/evaluation?reward={reward}").status_code == 200
    assert _snapshot() == before


# ---------------------------------------------------------------------------
# 13. An evaluation failure is isolated from the rest of the demo
# ---------------------------------------------------------------------------

def test_evaluation_failure_does_not_break_exposure_or_ranking(client, monkeypatch, bodies):
    def _boom(*args, **kwargs):
        raise ValueError("simulated estimator failure")

    task_id = bodies["booking"]["policies"]["m10"]["tasks"][0]["task_id"]
    appmod._EVALUATION.clear()
    monkeypatch.setattr(appmod, "evaluate_policy", _boom)

    failed = client.get("/api/evaluation?reward=booking")
    assert failed.status_code == 500
    assert "booking" not in appmod._EVALUATION  # failures are never cached

    assert client.get(f"/api/exposure/{task_id}").status_code == 200
    assert client.get(f"/api/ranking/{task_id}").status_code == 200

    monkeypatch.undo()
    assert client.get("/api/evaluation?reward=booking").get_json() == bodies["booking"]


def test_context_build_does_not_compute_evaluation(client):
    appmod.reset_context()
    appmod.get_context()
    assert appmod._EVALUATION == {}
    client.get("/api/exposure/" + appmod.get_context().world.tasks["task_id"].iloc[0])
    assert appmod._EVALUATION == {}


# ---------------------------------------------------------------------------
# 14. Support asymmetry on the current seed-301 world
# ---------------------------------------------------------------------------

def test_b0_is_supported_on_more_tasks_than_m10(bodies):
    policies = bodies["booking"]["policies"]
    assert policies["b0"]["ips"]["supported_count"] > policies["m10"]["ips"]["supported_count"]
    for name in ("m10", "b0"):
        tasks = policies[name]["tasks"]
        assert policies[name]["ips"]["supported_count"] == sum(t["supported"] for t in tasks)


# ---------------------------------------------------------------------------
# Ranking reuse: the evaluation target is exactly /api/ranking's rank 1
# ---------------------------------------------------------------------------

def test_target_worker_is_ranking_endpoints_rank_one(client, bodies):
    for record in bodies["booking"]["policies"]["m10"]["tasks"][:8]:
        ranking = client.get(f"/api/ranking/{record['task_id']}").get_json()
        by_rank = {c["rank"]: c["worker_id"] for c in ranking["candidates"]}
        by_b0_rank = {c["baseline_b0_rank"]: c["worker_id"] for c in ranking["candidates"]}
        b0_record = next(t for t in bodies["booking"]["policies"]["b0"]["tasks"] if t["task_id"] == record["task_id"])
        assert record["target_worker_id"] == by_rank[1]
        assert b0_record["target_worker_id"] == by_b0_rank[1]
