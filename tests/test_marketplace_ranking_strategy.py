"""
Marketplace ranking strategy selection (demo/app.py MARKETPLACE_RANKING_STRATEGY):
"lightgbm" (default) serves the research context's trained M10 unchanged,
"b1" serves the existing B1 weighted heuristic built from
config/model/b1_weights.yaml by the research harness's own loader and
build_ranker. Same candidates, same response schema, same persistence and
lifecycle; a bad strategy or B1 config never falls back to another ranker.
"""

import re
import runpy
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

import demo.app as demo
from experiments.run_single import build_ranker
from features.feature_sets import FEATURE_SETS
from marketplace import db
from marketplace.recommender import RecommenderContext, recommend
from marketplace.routes import RECOMMENDER_CONFIG_KEY, install_recommender
from models.b1_weighted import B1Weighted
from simulator.config_loader import load_and_validate_model_config

REPO_ROOT = Path(__file__).resolve().parent.parent
TAXONOMY = yaml.safe_load((REPO_ROOT / "config" / "taxonomy.yaml").read_text())
ZONES = yaml.safe_load((REPO_ROOT / "config" / "zones.yaml").read_text())
PRICE_STATE = {"category_medians": {"electrical": 500.0, "plumbing": 600.0}, "global_median": 550.0}
DETOUR = 1.3
AS_OF = datetime(2026, 10, 8, 12, 0, tzinfo=timezone.utc)
YESTERDAY = (AS_OF - timedelta(days=1)).isoformat()
B1_CONFIG = REPO_ROOT / demo.B1_CONFIG_PATH

CUSTOMERS = "/api/marketplace/customers"
REQUESTS = "/api/marketplace/service-requests"


class Recording:
    """Wraps a ranker and keeps every feature frame it scores."""

    def __init__(self, ranker):
        self.ranker = ranker
        self.frames = []

    def score(self, frame):
        self.frames.append(frame.copy())
        return self.ranker.score(frame)


class YearsRanker:
    """Stand-in for the M10_HISTORY ranker: score = years_experience."""

    def score(self, frame):
        return frame["years_experience"].to_numpy(dtype=float)


class NoLightGBMContext:
    """A research context whose trained M10 must not be touched."""

    world = SimpleNamespace(world_id="0123456789abcdef")
    generation_code_commit = "c" * 40
    feature_set = "M10_HISTORY"
    fitted_price_state = PRICE_STATE
    detour_factor = DETOUR
    taxonomy = TAXONOMY
    zones = ZONES

    @property
    def ranker(self):
        raise AssertionError("the b1 strategy must not read the LightGBM ranker")


def lightgbm_context(ranker):
    return SimpleNamespace(
        world=NoLightGBMContext.world, generation_code_commit=NoLightGBMContext.generation_code_commit,
        feature_set="M10_HISTORY", fitted_price_state=PRICE_STATE, detour_factor=DETOUR, taxonomy=TAXONOMY,
        zones=ZONES, ranker=ranker,
    )


def b1_ranker():
    return B1Weighted(weights=load_and_validate_model_config(B1_CONFIG)["weights"])


def worker(category="electrical", zone="koramangala", *, radius=8.0, price=400, skills=(), verified=False, years=5,
           availability="available", created_at=YESTERDAY):
    return {
        "id": str(uuid.uuid4()), "name": "W", "phone": "9800000000", "zone_id": zone, "service_radius_km": radius,
        "category_id": category, "years_experience": years, "price": price, "bio": None,
        "verification_status": "verified" if verified else "unverified", "availability": availability,
        "skills": list(skills), "created_at": created_at,
    }


def service_request(category="electrical", zone="koramangala", *, budget=500):
    return {
        "id": str(uuid.uuid4()), "customer_id": str(uuid.uuid4()), "description": "Fan wiring sparks",
        "category_id": category, "zone_id": zone, "budget": budget, "urgency": None, "status": "OPEN",
        "requested_worker_id": None, "created_at": (AS_OF - timedelta(hours=2)).isoformat(),
    }


def mixed_workers():
    return [
        worker(years=12, verified=True, price=650),
        worker(zone="hsr_layout", years=3, price=300),
        worker(category="appliance_repair", skills=["bridge_basic_electrical_fault_finding"], years=8),
        worker(zone="btm_layout", years=1, price=900, verified=True),
        worker(category="plumbing"),                                     # wrong category
        worker(availability="unavailable", years=20),                    # unavailable
        worker(created_at=(AS_OF + timedelta(hours=1)).isoformat()),     # joins after as_of
        worker(zone="whitefield", radius=2.0),                           # out of radius
    ]


def run(ranker, workers, request=None, feature_set=None):
    kwargs = {"feature_set": feature_set} if feature_set else {}
    return recommend(
        request or service_request(), workers, ranker=ranker, fitted_price_state=PRICE_STATE, detour_factor=DETOUR,
        taxonomy=TAXONOMY, zones=ZONES, as_of=AS_OF, **kwargs,
    )


@pytest.fixture
def no_strategy_env(monkeypatch):
    monkeypatch.delenv(demo.MARKETPLACE_STRATEGY_ENV, raising=False)


@pytest.fixture
def app():
    saved = demo.app.config.get(RECOMMENDER_CONFIG_KEY)
    yield demo.app
    if saved is None:
        demo.app.config.pop(RECOMMENDER_CONFIG_KEY, None)
    else:
        demo.app.config[RECOMMENDER_CONFIG_KEY] = saved


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------

def test_default_strategy_is_lightgbm(no_strategy_env):
    assert demo.DEFAULT_MARKETPLACE_STRATEGY == "lightgbm"
    assert demo.marketplace_strategy() == "lightgbm"


@pytest.mark.parametrize("value", ["lightgbm", "b1"])
def test_explicit_strategy_is_selected(monkeypatch, value):
    monkeypatch.setenv(demo.MARKETPLACE_STRATEGY_ENV, value)
    assert demo.marketplace_strategy() == value


@pytest.mark.parametrize("value", ["", "B1", "LightGBM", " b1", "m9", "b0", "m10_history_lgbm"])
def test_invalid_strategy_fails_clearly(monkeypatch, value):
    monkeypatch.setenv(demo.MARKETPLACE_STRATEGY_ENV, value)
    with pytest.raises(demo.MarketplaceStrategyError, match=re.escape(f"MARKETPLACE_RANKING_STRATEGY must be one of ['lightgbm', 'b1'], got {value!r}")):
        demo.marketplace_strategy()


def test_startup_check_accepts_default_and_b1(monkeypatch, no_strategy_env):
    assert demo.check_marketplace_strategy_at_startup() == "lightgbm"
    monkeypatch.setenv(demo.MARKETPLACE_STRATEGY_ENV, "b1")
    assert demo.check_marketplace_strategy_at_startup() == "b1"


def test_server_startup_aborts_on_an_invalid_strategy_before_any_world_load(monkeypatch):
    import experiments.run_single
    import flask

    def must_not_run(*args, **kwargs):
        raise AssertionError("startup went past the strategy check")

    monkeypatch.setenv(demo.MARKETPLACE_STRATEGY_ENV, "lgbm")
    monkeypatch.setattr(experiments.run_single, "acquire_world", must_not_run)
    monkeypatch.setattr(flask.Flask, "run", must_not_run)
    with pytest.raises(SystemExit, match=re.escape(
        "startup aborted: MARKETPLACE_RANKING_STRATEGY must be one of ['lightgbm', 'b1'], got 'lgbm'"
    )):
        runpy.run_path(str(REPO_ROOT / "demo" / "app.py"), run_name="__main__")


def test_unknown_strategy_name_cannot_be_built():
    with pytest.raises(demo.MarketplaceStrategyError, match="unknown marketplace ranking strategy 'm9'"):
        demo.build_marketplace_ranking(NoLightGBMContext(), "m9")


# ---------------------------------------------------------------------------
# Building each strategy
# ---------------------------------------------------------------------------

def test_lightgbm_strategy_hands_over_the_context_ranker_unchanged():
    m10 = YearsRanker()
    context = lightgbm_context(m10)
    ranking = demo.build_marketplace_ranking(context, "lightgbm")
    assert ranking.strategy == "lightgbm"
    assert ranking.ranker is m10
    assert ranking.feature_set == "M10_HISTORY"
    assert ranking.model_version == demo.marketplace_model_version(context)


def test_b1_strategy_uses_the_existing_config_loader_and_b1_implementation():
    ranking = demo.build_marketplace_ranking(NoLightGBMContext(), "b1")  # never touches context.ranker
    assert ranking.strategy == "b1"
    assert type(ranking.ranker) is B1Weighted
    assert ranking.feature_set == "B1"
    digest = demo.b1_weights_digest(load_and_validate_model_config(B1_CONFIG)["weights"])
    assert re.fullmatch(r"[0-9a-f]{12}", digest)
    assert ranking.model_version == (
        f"b1/world=0123456789abcdef/config={demo.B1_CONFIG_PATH}/weights={digest}/commit={'c' * 40}"
    )
    # Same weights as the research harness's own construction of B1.
    frame = pd.DataFrame({
        "distance_ratio": [0.1, 0.7, 0.4], "category_match": [1.0, np.nan, 0.0], "lexical_overlap": [0.0, 0.5, 0.0],
        "years_experience": [2.0, 1.0, 0.5], "price_fit": [1.0, 0.3, 0.8], "verification_flag": [True, False, True],
        "smoothed_reputation": [3.0, 4.5, 2.0],
    })
    expected = build_ranker(load_and_validate_model_config(B1_CONFIG)).score(frame)
    np.testing.assert_array_equal(ranking.ranker.score(frame), expected)


def test_b1_weights_digest_is_canonical_and_stable():
    weights = load_and_validate_model_config(B1_CONFIG)["weights"]
    digest = demo.b1_weights_digest(weights)
    assert demo.b1_weights_digest(dict(weights)) == digest
    assert demo.b1_weights_digest(dict(reversed(list(weights.items())))) == digest
    # Effective values, not spelling: 1 and 1.0 are the same weight.
    assert demo.b1_weights_digest({**weights, "category_match": 2}) == digest
    # Pinned: the committed weights hash the same in every run and process.
    assert digest == demo.b1_weights_digest({
        "distance_ratio": 1.0, "category_match": 2.0, "lexical_overlap": 1.0, "years_experience": 0.25,
        "price_fit": 1.0, "verification_flag": 0.25, "smoothed_reputation": 0.5,
    }) == "0b527c0d5b16"


@pytest.mark.parametrize("name", sorted(FEATURE_SETS["B1"]))
def test_changing_any_b1_weight_changes_the_digest_and_model_version(tmp_path, name):
    weights = load_and_validate_model_config(B1_CONFIG)["weights"]
    assert demo.b1_weights_digest({**weights, name: weights[name] + 0.01}) != demo.b1_weights_digest(weights)

    changed = _config(tmp_path, _b1_config(**{name: weights[name] + 0.01}))
    original = _config(tmp_path, yaml.safe_load(B1_CONFIG.read_text()), name="original.yaml")
    changed_version = demo.build_marketplace_ranking(NoLightGBMContext(), "b1", b1_config_path=changed).model_version
    original_version = demo.build_marketplace_ranking(NoLightGBMContext(), "b1", b1_config_path=original).model_version
    weights_part = re.compile(r"/weights=([0-9a-f]{12})/")
    assert weights_part.search(changed_version).group(1) != weights_part.search(original_version).group(1)


def _config(tmp_path, data, name="b1.yaml"):
    path = tmp_path / name
    path.write_text(data if isinstance(data, str) else yaml.safe_dump(data))
    return path


def _b1_config(**weights):
    """The real B1 config with weights changed (None removes one)."""
    config = yaml.safe_load(B1_CONFIG.read_text())
    for name, value in weights.items():
        if value is None:
            config["weights"].pop(name)
        else:
            config["weights"][name] = value
    return config


@pytest.mark.parametrize("make_path, reason", [
    (lambda tmp: tmp / "missing.yaml", "No such file"),
    (lambda tmp: _config(tmp, "weights: [unclosed\n"), "while parsing"),
    (lambda tmp: _config(tmp, _b1_config(price_fit=-1.0)), "price_fit"),
    (lambda tmp: _config(tmp, _b1_config(price_fit=None)), "missing: \\['price_fit'\\]"),
    (lambda tmp: _config(tmp, _b1_config(completion_rate=1.0)), "extra: \\['completion_rate'\\]"),
    (lambda tmp: _config(tmp, {"model_type": "m10_history_lgbm", "model_seed": 0}), "not 'b1'"),
    (lambda tmp: _config(tmp, {"model_type": "b1", "model_seed": 0}), "weights mapping is required"),
])
def test_invalid_or_missing_b1_config_fails_clearly(tmp_path, make_path, reason):
    path = make_path(tmp_path)
    with pytest.raises(demo.MarketplaceStrategyError, match=f"cannot build the b1 strategy from {re.escape(str(path))}: .*{reason}"):
        demo.build_marketplace_ranking(NoLightGBMContext(), "b1", b1_config_path=path)


# ---------------------------------------------------------------------------
# Installation into the marketplace
# ---------------------------------------------------------------------------

def test_default_installs_lightgbm(app, no_strategy_env):
    m10 = YearsRanker()
    context = lightgbm_context(m10)
    demo._install_marketplace_recommender(context)
    installed = app.config[RECOMMENDER_CONFIG_KEY]
    assert installed == RecommenderContext(
        ranker=m10, fitted_price_state=PRICE_STATE, detour_factor=DETOUR, taxonomy=TAXONOMY, zones=ZONES,
        model_version=demo.marketplace_model_version(context), feature_set="M10_HISTORY",
    )


def test_b1_installs_without_the_lightgbm_ranker(app, monkeypatch):
    monkeypatch.setenv(demo.MARKETPLACE_STRATEGY_ENV, "b1")
    demo._install_marketplace_recommender(NoLightGBMContext())
    installed = app.config[RECOMMENDER_CONFIG_KEY]
    assert type(installed.ranker) is B1Weighted
    assert installed.feature_set == "B1"
    assert installed.model_version.startswith("b1/world=0123456789abcdef/")
    assert installed.fitted_price_state is PRICE_STATE and installed.detour_factor == DETOUR


@pytest.mark.parametrize("failure", ["bad_strategy", "bad_b1_config"])
def test_strategy_failure_uninstalls_and_never_falls_back(app, monkeypatch, tmp_path, caplog, failure):
    install_recommender(app, ranker=YearsRanker(), fitted_price_state=PRICE_STATE, detour_factor=DETOUR,
                        taxonomy=TAXONOMY, zones=ZONES, model_version="previous")
    if failure == "bad_strategy":
        monkeypatch.setenv(demo.MARKETPLACE_STRATEGY_ENV, "lgbm")
    else:
        monkeypatch.setenv(demo.MARKETPLACE_STRATEGY_ENV, "b1")
        monkeypatch.setattr(demo, "B1_CONFIG_PATH", str(tmp_path / "missing.yaml"))

    demo._install_marketplace_recommender(lightgbm_context(YearsRanker()))

    assert app.config.get(RECOMMENDER_CONFIG_KEY) is None
    assert "marketplace recommender unavailable" in caplog.text


# ---------------------------------------------------------------------------
# Adapter behaviour under B1
# ---------------------------------------------------------------------------

def test_both_strategies_rank_the_identical_candidate_set():
    workers = mixed_workers()
    request = service_request()
    m10 = Recording(YearsRanker())
    b1 = Recording(b1_ranker())
    m10_result = run(m10, workers, request)
    b1_result = run(b1, workers, request, feature_set="B1")

    assert m10_result["candidate_count"] == b1_result["candidate_count"] == 4
    assert list(m10.frames[0]["worker_id"]) == list(b1.frames[0]["worker_id"])
    assert set(m10.frames[0]["worker_id"]) == {w["id"] for w in workers[:4]}
    assert {r["worker_id"] for r in m10_result["ranked"]} == {r["worker_id"] for r in b1_result["ranked"]}
    # B1 sees exactly its seven features, valued exactly as inside M10_HISTORY.
    b1_columns = list(FEATURE_SETS["B1"])
    assert list(b1.frames[0].columns) == ["task_id", "worker_id", *b1_columns]
    pd.testing.assert_frame_equal(b1.frames[0][b1_columns], m10.frames[0][b1_columns])


def test_b1_ranking_agrees_with_the_existing_b1_implementation():
    b1 = Recording(b1_ranker())
    result = run(b1, mixed_workers(), feature_set="B1")
    frame = b1.frames[0]
    scores = build_ranker(load_and_validate_model_config(B1_CONFIG)).score(frame)
    expected = sorted(zip(frame["worker_id"], scores), key=lambda pair: (-pair[1], pair[0]))
    assert [(r["worker_id"], r["score"]) for r in result["ranked"]] == [(w, float(s)) for w, s in expected]
    assert [r["rank"] for r in result["ranked"]] == [1, 2, 3, 4]


def test_b1_empty_candidate_set_is_valid():
    b1 = Recording(b1_ranker())
    assert run(b1, [worker(category="plumbing"), worker(availability="unavailable")], feature_set="B1") == {
        "candidate_count": 0, "ranked": [],
    }
    assert run(b1, [], feature_set="B1") == {"candidate_count": 0, "ranked": []}
    assert b1.frames == []


def test_b1_eligibility_matches_lightgbm_eligibility():
    workers = mixed_workers()
    request = service_request()
    shared = dict(fitted_price_state=PRICE_STATE, detour_factor=DETOUR, taxonomy=TAXONOMY, zones=ZONES, model_version="v")
    m10 = RecommenderContext(ranker=YearsRanker(), **shared)
    b1 = RecommenderContext(ranker=b1_ranker(), feature_set="B1", **shared)
    for w in workers:
        assert b1.is_eligible(request, w, as_of=AS_OF) == m10.is_eligible(request, w, as_of=AS_OF)
    assert [b1.is_eligible(request, w, as_of=AS_OF) for w in workers] == [True] * 4 + [False] * 4


# ---------------------------------------------------------------------------
# API, persistence and lifecycle with B1 installed
# ---------------------------------------------------------------------------

@pytest.fixture
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "marketplace.db"
    monkeypatch.setenv("MARKETPLACE_DB_PATH", str(path))
    return path


@pytest.fixture
def b1_client(app, db_path, monkeypatch):
    monkeypatch.setenv(demo.MARKETPLACE_STRATEGY_ENV, "b1")
    demo._install_marketplace_recommender(NoLightGBMContext())
    return app.test_client()


def _post(client, path, body=None):
    response = client.post(path, json=body)
    assert response.status_code in (200, 201), response.get_json()
    return response.get_json()


def _pool_worker(**body):
    """An account-less pool worker, written straight to the test database
    (POST /workers is development-only)."""
    with db.transaction() as conn:
        return db.create_worker(conn, **body)


def test_b1_recommendations_persist_and_get_preserves_stored_order(b1_client, db_path, customer_accounts, worker_accounts):
    client = b1_client
    customer = customer_accounts.sign_up(client)
    request = _post(client, REQUESTS, {
        "customer_id": customer["id"], "description": "Ceiling fan sparks", "zone_id": "koramangala",
        "category_id": "electrical", "budget": 500,
    })
    base = {"name": "Ravi", "phone": "9800000001", "zone_id": "koramangala", "service_radius_km": 8,
            "category_id": "electrical", "years_experience": 5, "price": 400}
    senior = _pool_worker(**base | {"years_experience": 15, "price": 450})
    # `far` is hired below, so it is a real account and acts from its own client.
    far_client = client.application.test_client()
    far = worker_accounts.sign_up(far_client, **{k: v for k, v in base.items() if k != "phone"} | {
        "zone_id": "hsr_layout", "years_experience": 1,
    })
    bridge = _pool_worker(**base | {"category_id": "appliance_repair", "skills": ["bridge_basic_electrical_fault_finding"]})
    plumber = _pool_worker(**base | {"category_id": "plumbing"})

    recs = f"{REQUESTS}/{request['id']}/recommendations"
    response = client.post(recs)
    assert response.status_code == 201
    body = response.get_json()
    assert set(body) == {"request", "recommendation_set", "workers"}
    assert set(body["recommendation_set"]) == {"id", "model_version", "generated_at", "candidate_count"}
    assert body["recommendation_set"]["model_version"].startswith("b1/")
    assert body["recommendation_set"]["candidate_count"] == 3
    order = [w["worker"]["id"] for w in body["workers"]]
    assert set(order) == {senior["id"], far["id"], bridge["id"]} and plumber["id"] not in order
    assert order[0] == senior["id"]  # same category, nearest, most experienced

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT worker_id, rank, score FROM recommendation WHERE set_id = ? ORDER BY rank",
            (body["recommendation_set"]["id"],),
        ).fetchall()
    assert [r[0] for r in rows] == order and [r[1] for r in rows] == [1, 2, 3]
    assert [r[2] for r in rows] == sorted((r[2] for r in rows), reverse=True)

    # Profiles change; GET keeps the stored order and never re-ranks.
    with db.transaction() as conn:
        db.update_worker(conn, senior["id"], years_experience=0)
    again = client.get(recs).get_json()
    assert [w["worker"]["id"] for w in again["workers"]] == order
    assert again["recommendation_set"] == body["recommendation_set"]

    # Hiring and lifecycle are unchanged.
    requested = _post(client, f"{REQUESTS}/{request['id']}/request-worker", {"worker_id": far["id"]})
    assert requested["status"] == "REQUESTED" and requested["requested_worker_id"] == far["id"]
    assert _post(far_client, f"{REQUESTS}/{request['id']}/accept", {"worker_id": far["id"], "share_contact": True, "contact_phone": far["phone"]})["status"] == "ACCEPTED"
    assert _post(far_client, f"{REQUESTS}/{request['id']}/complete", {"worker_id": far["id"]})["status"] == "COMPLETED"


def test_b1_request_worker_rejects_an_ineligible_worker(b1_client, customer_accounts):
    client = b1_client
    customer = customer_accounts.sign_up(client)
    request = _post(client, REQUESTS, {
        "customer_id": customer["id"], "description": "Leak", "zone_id": "koramangala", "category_id": "electrical",
    })
    plumber = _pool_worker(name="P", phone="9800000002", zone_id="koramangala", service_radius_km=8,
                           category_id="plumbing", years_experience=3, price=400)
    response = client.post(f"{REQUESTS}/{request['id']}/request-worker", json={"worker_id": plumber["id"]})
    assert response.status_code == 409, response.get_json()
    assert client.get(f"{REQUESTS}/{request['id']}").get_json()["status"] == "OPEN"


# ---------------------------------------------------------------------------
# Real research context
# ---------------------------------------------------------------------------

def test_real_context_lightgbm_selection_is_unchanged_and_b1_ranks_real_candidates(app, monkeypatch):
    monkeypatch.setenv(demo.MARKETPLACE_STRATEGY_ENV, "lightgbm")
    context = demo.get_context()
    demo._install_marketplace_recommender(context)
    installed = app.config[RECOMMENDER_CONFIG_KEY]
    assert installed.ranker is context.ranker
    assert installed.feature_set == "M10_HISTORY" == context.feature_set
    assert installed.model_version == demo.marketplace_model_version(context)
    assert re.fullmatch(r"m10_history_lgbm/world=[0-9a-f]{16}/seed=0/commit=[0-9a-f]{40}", installed.model_version)

    workers = mixed_workers()
    request = service_request()
    m10_result = installed.recommend(request, workers, as_of=AS_OF)

    monkeypatch.setenv(demo.MARKETPLACE_STRATEGY_ENV, "b1")
    demo._install_marketplace_recommender(context)
    b1_installed = app.config[RECOMMENDER_CONFIG_KEY]
    assert type(b1_installed.ranker) is B1Weighted and b1_installed.feature_set == "B1"
    assert b1_installed.fitted_price_state is context.fitted_price_state
    assert b1_installed.model_version == (
        f"b1/world={context.world.world_id}/config={demo.B1_CONFIG_PATH}"
        f"/weights={demo.b1_weights_digest(load_and_validate_model_config(B1_CONFIG)['weights'])}"
        f"/commit={context.generation_code_commit}"
    )
    b1_result = b1_installed.recommend(request, workers, as_of=AS_OF)
    assert b1_result["candidate_count"] == m10_result["candidate_count"] == 4
    assert {r["worker_id"] for r in b1_result["ranked"]} == {r["worker_id"] for r in m10_result["ranked"]}
    # The research context itself still serves M10.
    assert context.ranker is installed.ranker
