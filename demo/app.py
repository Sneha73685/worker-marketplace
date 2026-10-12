"""
demo/app.py

Thin, READ-ONLY M11 demo backend (canonical-architecture.md Sections 4, 30:
"calls simulator.candidate_filter (observable-only, so permitted) to get
W(q), calls features/ to build the feature frame, calls a frozen models/
ranker's score(). The model itself never calls candidate_filter -- the demo
does, as orchestration, and hands the model only the resulting feature
frame."). This file is an ADAPTER over the already-finished simulator/
features/models/evaluation/experiments pipeline -- it computes nothing that
isn't already implemented and tested elsewhere in this repository.

PRIMARY RECOMMENDER: `models.m10_history_lgbm_ranker.M10HistoryLGBMRanker`
(LightGBM over the 9-feature M10_HISTORY set) -- the completion audit's
Phase 4 decision: the model the project's own most recent, most rigorous
evaluation chain (M17-M24) is built around. `models.b0_nearest.B0Nearest`
(zero-parameter, nearest-first) is additionally scored on every candidate,
purely as a real, honest, already-existing baseline for comparison --
never a second "primary" model, never fabricated.

DEMO WORLD (Phase 3): one fixed, already-generated, already-cached world --
world_seed=301, the FIRST of this project's own established canonical
"seeds 301-320" regime (`experiments.m15_capacity_evaluation.
CANONICAL_SEEDS`), under `control_world_config` (capacity explicitly
ABSENT/disabled -- the exact pre-M14 config shape every other real-world
experiment in this repository also used as its control). No new seed, no
new world config, no new RNG path is introduced anywhere in this file --
`control_world_config`/`CANONICAL_SEEDS` are imported and reused verbatim
from `experiments.m15_capacity_evaluation`, not redefined here. World
identity (`compute_world_id`) already resolves this exact `(world_seed,
world_config, taxonomy, zones)` tuple to the cached world at
`data/cache/worlds/78d8e77306137b32/` (generated under this repository's
current commit -- `acquire_world` therefore takes the cache-hit path on
every request; it never regenerates and never writes to
`data/ground_truth/`).

MODEL FITTING, PRECISELY: `M10HistoryLGBMRanker.fit()` is called ONCE, at
first request (`get_context()`'s lazy singleton), on the exposure-selected,
reward-labeled TRAIN-split frame -- via `experiments.reward_training_data.
build_reward_training_frame`, reused verbatim, the SAME construction every
other consumer of this model class in this repository already uses. This is
not new training logic and not a new model: it is the existing, frozen
`Ranker.fit`/`score` contract, invoked deterministically (fixed
`DEMO_MODEL_SEED`) exactly as `experiments.run_single.run_single` already
does for `model_type="m10_history_lgbm"`. No hyperparameter, feature, or
scoring-convention decision is made here that `models/
m10_history_lgbm_ranker.py` does not already make.

LOGGED EXPOSURE: `GET /api/exposure/<task_id>` serves the world's own
historical baseline_v1 exposure and the persisted observed outcomes. The
exposure is reconstructed ONCE per context by `experiments.run_multi.
compute_world_actual_exposure` (reused verbatim -- the same function every
M8+ evaluation uses, observable inputs plus the world's own exposure RNG
namespace) and verified equal to `interactions.parquet` before any request
is served. It is never derived from M10's or B0's ranking.

LIVE EVALUATION: `GET /api/evaluation?reward=booking|completion|rating`
evaluates M10 and B0 as deterministic rank-1 target policies
(`evaluation.ips.model_top1_at_rank1`) over the TEST split only, by calling
`evaluation.policy_evaluation.evaluate_policy` (IPS + SNIPS, no reward model)
on an `EvaluationInput` built from the same `_rank_task` rankings, the same
reconstructed exposure, and the persisted interactions. It is computed lazily
per reward kind and cached in `_EVALUATION` -- never inside `_build_context`.
DR is deliberately not computed (see `DR_UNAVAILABLE_REASON`).

LIVE INFERENCE: `GET /api/inference?reward=…` pairs the same two results by
task and calls `evaluation.significance.compare_ips` / `compare_snips`
unchanged (their defaults: 2000 paired task resamples, seed 0, 95%), oriented
M10 - B0. Bootstrap replicates are not exposed (SignificanceEstimate does not
carry them), and DR is not compared. Cached separately in `_INFERENCE`.

READ-ONLY, OBSERVABLE-ONLY: every response below is built from
`ObservableWorld`'s five observable tables (via `experiments.run_single.
acquire_world`) plus each candidate's already-computed `FEATURE_SETS
["M10_HISTORY"]` feature vector -- never `data/ground_truth/`, never
`simulator.hidden_state`/`suitability`/`world_builder`/`behavior_model`
(tests/test_no_leakage_imports.py's `FORBIDDEN_FOR_DEMO` mechanically
enforces this: `demo/` may import exactly one simulator symbol,
`simulator.candidate_filter`; every other simulator import in this file
would fail that test). No route ever writes to `data/`, `runs/`, or any
simulator-owned path -- `acquire_world` only writes on a cache MISS, and
this world's cache is always a hit under the current commit.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

from evaluation.harness import RankingResult, TaskRanking, build_evaluation_input, rank_candidates
from evaluation.ips import RewardKind, ips_task_contribution, model_top1_at_rank1, snips_task_terms
from evaluation.policy_evaluation import evaluate_policy
from evaluation.significance import _align_task_estimates, compare_ips, compare_snips
from experiments.m15_capacity_evaluation import CANONICAL_SEEDS, control_world_config
from experiments.reward_training_data import build_reward_training_frame
from experiments.run_multi import _interactions_by_task, compute_world_actual_exposure
from experiments.run_single import (
    ObservableWorld,
    acquire_world,
    build_ranker,
    build_task_feature_frame,
    build_task_id_groups,
    current_git_commit,
    feature_set_for_model_type,
    tasks_for_split,
    validate_groups_alignment,
)
from features.feature_sets import FEATURE_SETS, fit_price_fallback_state
import marketplace.security as marketplace_security
from marketplace.routes import install_recommender, marketplace_bp
from models.b0_nearest import B0Nearest
from models.m10_history_lgbm_ranker import M10HistoryLGBMRanker
from simulator import candidate_filter
from simulator.config_loader import load_and_validate_model_config, load_and_validate_taxonomy, load_and_validate_zones

# ---------------------------------------------------------------------------
# Fixed demo identity -- see module docstring. Every value below is either a
# literal already established elsewhere in this repository (imported, never
# retyped) or a small, explicit demo-only constant.
# ---------------------------------------------------------------------------

DEMO_WORLD_SEED: int = 301
assert DEMO_WORLD_SEED in CANONICAL_SEEDS, "demo world seed must be one of this project's own canonical seeds"

DEMO_MODEL_TYPE: str = "m10_history_lgbm"
DEMO_MODEL_SEED: int = 0

TAXONOMY_PATH = "config/taxonomy.yaml"
ZONES_PATH = "config/zones.yaml"

# Which ranker the MARKETPLACE serves (research routes always use M10 and B0
# as above). "lightgbm" is the context's own trained M10 -- the default.
# "b1" is the fixed B1 weighted heuristic, built by the research harness's
# own `build_ranker` from B1_CONFIG_PATH as loaded and validated by
# `load_and_validate_model_config`; its weights live only in that file.
MARKETPLACE_STRATEGY_ENV = "MARKETPLACE_RANKING_STRATEGY"
MARKETPLACE_STRATEGIES = ("lightgbm", "b1")
DEFAULT_MARKETPLACE_STRATEGY = "lightgbm"
B1_CONFIG_PATH = "config/model/b1_weights.yaml"


class DemoUnavailable(RuntimeError):
    """The demo world/model failed to load or fit -- surfaced as a 503."""


class UnknownTask(ValueError):
    """A requested task_id does not exist in the demo world -- surfaced as a 404."""


class MalformedRequest(ValueError):
    """A request could not be interpreted -- surfaced as a 400."""


class MarketplaceStrategyError(RuntimeError):
    """The configured marketplace ranking strategy is unknown or could not be
    built. The marketplace recommender is then left uninstalled (503) -- never
    replaced by another strategy."""


@dataclass(frozen=True)
class DemoContext:
    """Everything a request needs, built once and reused across requests --
    never rebuilt per-request, never mutated after construction."""

    world: ObservableWorld
    world_config: dict
    taxonomy: dict
    zones: dict
    zone_centroid_map: dict
    detour_factor: float
    fitted_price_state: dict
    feature_set: str
    feature_names: tuple
    ranker: M10HistoryLGBMRanker
    baseline_ranker: B0Nearest
    # task_id -> ActualExposure: the world's historical baseline_v1 exposure,
    # reconstructed once by `experiments.run_multi.compute_world_actual_exposure`
    # (never per request, never from a model's ranking) and checked against
    # the persisted interactions in `_build_context`.
    actual_exposure: dict
    # (task_id, worker_id) -> that pair's persisted interactions.parquet row.
    interaction_by_pair: dict
    # task_id -> split_name, from the world's own split_assignment.
    split_by_task: dict
    # The world's world_meta.json generation_code_commit: acquire_world only
    # reuses a cached world whose recorded commit equals current_git_commit()
    # and otherwise builds one recording that same value, so reading it
    # right after acquire_world IS the world's recorded commit.
    generation_code_commit: str | None


_CONTEXT: DemoContext | None = None

# reward_kind value -> serialized /api/evaluation body. Filled lazily, one
# reward kind at a time, on that kind's first request -- never inside
# `_build_context`, so an evaluation failure cannot take down /api/ranking or
# /api/exposure. Cleared by `reset_context`.
_EVALUATION: dict = {}

# reward_kind value -> serialized /api/inference body. Same lazy, per-reward,
# never-cache-a-failure discipline as _EVALUATION; cleared by `reset_context`.
_INFERENCE: dict = {}


def _verify_exposure_matches_interactions(actual_exposure: dict, interactions: pd.DataFrame) -> None:
    """The reconstruction is only usable if it IS the logged event: every
    (task_id, worker_id, rank_position) it produces must be exactly one
    persisted interaction row, and vice versa (the same invariant
    tests/test_run_multi.py checks on its own small world). Any mismatch
    makes the demo unavailable rather than serving propensities paired with
    the wrong outcomes."""
    reconstructed = {
        (task_id, worker_id, int(rank))
        for task_id, exposure in actual_exposure.items()
        for worker_id, rank in zip(exposure.exposure_records["worker_id"], exposure.exposure_records["rank_position"])
    }
    persisted = {
        (task_id, worker_id, int(rank))
        for task_id, worker_id, rank in zip(interactions["task_id"], interactions["worker_id"], interactions["rank_position"])
    }
    if reconstructed != persisted:
        raise RuntimeError(
            f"reconstructed exposure does not match persisted interactions "
            f"({len(reconstructed - persisted)} reconstructed-only, {len(persisted - reconstructed)} persisted-only)"
        )


def _build_context() -> DemoContext:
    world_config = control_world_config(DEMO_WORLD_SEED)
    taxonomy = load_and_validate_taxonomy(TAXONOMY_PATH)
    zones = load_and_validate_zones(ZONES_PATH)

    world = acquire_world(DEMO_WORLD_SEED, world_config, taxonomy, zones)
    generation_code_commit = current_git_commit()
    fitted_price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
    feature_set = feature_set_for_model_type(DEMO_MODEL_TYPE)
    detour_factor = world_config["detour_factor"]

    train_frame = build_reward_training_frame(
        world, taxonomy, zones, detour_factor, fitted_price_state,
        tasks_for_split(world, "train"), feature_set=feature_set,
    )
    groups = build_task_id_groups(train_frame)
    validate_groups_alignment(groups, train_frame)

    ranker = M10HistoryLGBMRanker()
    ranker.fit(train_frame, groups, DEMO_MODEL_SEED)

    actual_exposure = compute_world_actual_exposure(world, DEMO_WORLD_SEED, taxonomy, zones, world_config)
    _verify_exposure_matches_interactions(actual_exposure, world.interactions)

    return DemoContext(
        world=world,
        world_config=world_config,
        taxonomy=taxonomy,
        zones=zones,
        zone_centroid_map=candidate_filter.zone_centroids(zones),
        detour_factor=detour_factor,
        fitted_price_state=fitted_price_state,
        feature_set=feature_set,
        feature_names=tuple(FEATURE_SETS[feature_set]),
        ranker=ranker,
        baseline_ranker=B0Nearest(),
        actual_exposure=actual_exposure,
        interaction_by_pair={
            (row["task_id"], row["worker_id"]): row for row in world.interactions.to_dict("records")
        },
        split_by_task=dict(zip(world.split_assignment["task_id"], world.split_assignment["split_name"])),
        generation_code_commit=generation_code_commit,
    )


def marketplace_model_version(context: DemoContext) -> str:
    """Which trained model ranked a marketplace request: the M10 ranker is
    refit deterministically (DEMO_MODEL_SEED) on this world at this commit."""
    return (
        f"{DEMO_MODEL_TYPE}/world={context.world.world_id}/seed={DEMO_MODEL_SEED}"
        f"/commit={context.generation_code_commit}"
    )


@dataclass(frozen=True)
class MarketplaceRanking:
    """The ranker the marketplace serves, the feature set it scores and the
    model_version stored with every recommendation set it produces."""

    strategy: str
    ranker: Any
    feature_set: str
    model_version: str


def marketplace_strategy() -> str:
    """MARKETPLACE_RANKING_STRATEGY, exactly one of MARKETPLACE_STRATEGIES;
    unset means DEFAULT_MARKETPLACE_STRATEGY."""
    value = os.environ.get(MARKETPLACE_STRATEGY_ENV)
    if value is None:
        return DEFAULT_MARKETPLACE_STRATEGY
    if value not in MARKETPLACE_STRATEGIES:
        raise MarketplaceStrategyError(
            f"{MARKETPLACE_STRATEGY_ENV} must be one of {list(MARKETPLACE_STRATEGIES)}, got {value!r}"
        )
    return value


def b1_weights_digest(weights: dict) -> str:
    """12 hex characters of SHA-256 over the validated B1 weights as
    canonical JSON (sorted keys, no whitespace, every weight as a float), so
    YAML formatting, key order and 1 vs 1.0 never change it and any weight
    change does."""
    canonical = json.dumps({name: float(w) for name, w in weights.items()}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()[:12]


def build_marketplace_ranking(context: DemoContext, strategy: str, *, b1_config_path=None) -> MarketplaceRanking:
    """The marketplace ranker for `strategy`. "lightgbm" hands over the
    context's trained M10 unchanged; "b1" never reads `context.ranker` --
    it uses the context only for the world's price fallback, geometry and
    identity, which every strategy shares."""
    if strategy == "lightgbm":
        return MarketplaceRanking(strategy, context.ranker, context.feature_set, marketplace_model_version(context))
    if strategy == "b1":
        b1_config_path = b1_config_path or B1_CONFIG_PATH
        try:
            model_config = load_and_validate_model_config(b1_config_path)
            if model_config["model_type"] != "b1":
                raise ValueError(f"model_type is {model_config['model_type']!r}, not 'b1'")
            ranker = build_ranker(model_config)
        except Exception as exc:  # noqa: BLE001 -- any failure here is "B1 strategy unavailable"
            raise MarketplaceStrategyError(f"cannot build the b1 strategy from {b1_config_path}: {exc}") from exc
        return MarketplaceRanking(
            strategy, ranker, feature_set_for_model_type("b1"),
            f"b1/world={context.world.world_id}/config={b1_config_path}"
            f"/weights={b1_weights_digest(model_config['weights'])}/commit={context.generation_code_commit}",
        )
    raise MarketplaceStrategyError(f"unknown marketplace ranking strategy {strategy!r}")


def _install_marketplace_recommender(context: DemoContext) -> None:
    """Hand the selected ranker to the marketplace -- it never builds or
    trains one itself, and never calls get_context(). A strategy error
    leaves recommendations unavailable rather than serving another
    strategy; research routes are unaffected."""
    try:
        ranking = build_marketplace_ranking(context, marketplace_strategy())
    except MarketplaceStrategyError as exc:
        install_recommender(app)
        app.logger.error("marketplace recommender unavailable: %s", exc)
        return
    install_recommender(
        app,
        ranker=ranking.ranker,
        fitted_price_state=context.fitted_price_state,
        detour_factor=context.detour_factor,
        taxonomy=context.taxonomy,
        zones=context.zones,
        model_version=ranking.model_version,
        feature_set=ranking.feature_set,
    )


def check_marketplace_strategy_at_startup() -> str:
    """The server's startup check, before any world load or training: an
    unsupported MARKETPLACE_RANKING_STRATEGY aborts startup. (The lazy path
    in get_context runs the same marketplace_strategy check and fails closed
    instead.) B1 config errors are still reported when the context is built."""
    try:
        return marketplace_strategy()
    except MarketplaceStrategyError as exc:
        raise SystemExit(f"startup aborted: {exc}") from exc


def get_context() -> DemoContext:
    """Lazy, module-level singleton -- built on first data request, not at
    import time (so `import demo.app` alone, and `/health`, never touch the
    world/model at all)."""
    global _CONTEXT
    if _CONTEXT is None:
        try:
            _CONTEXT = _build_context()
        except Exception as exc:  # noqa: BLE001 -- deliberately broad: any failure here is "world unavailable"
            raise DemoUnavailable(f"failed to build demo world/model: {exc}") from exc
        _install_marketplace_recommender(_CONTEXT)
    return _CONTEXT


def reset_context() -> None:
    """Test-only hook: force the next `get_context()` call to rebuild. Never
    called by any route."""
    global _CONTEXT
    _CONTEXT = None
    _EVALUATION.clear()
    _INFERENCE.clear()
    install_recommender(app)


# ---------------------------------------------------------------------------
# JSON-safety helpers -- pandas/numpy values never cross into `jsonify`
# unconverted (Timestamps, numpy scalars, NaN, and object-dtype arrays all
# fail or misbehave under the stdlib json encoder otherwise).
# ---------------------------------------------------------------------------

def _json_safe_value(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (np.ndarray,)):
        return [_json_safe_value(v) for v in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_json_safe_value(v) for v in value]
    return value


def _row_to_json(row: pd.Series) -> dict:
    return {key: _json_safe_value(value) for key, value in row.items()}


# ---------------------------------------------------------------------------
# Read-only data accessors -- each is a thin filter/join over ObservableWorld
# tables; none of them computes a feature, a candidate pool, or a score.
# ---------------------------------------------------------------------------

TASK_FIELDS = ("task_id", "customer_id", "zone_id", "declared_category", "free_text", "urgency", "budget", "posted_at")
WORKER_FIELDS = (
    "worker_id", "zone_id", "service_radius_km", "declared_category", "declared_subskill_tags",
    "years_experience", "declared_price", "verification_flag", "bio_text", "joined_at",
)


def _task_row(context: DemoContext, task_id: str) -> pd.Series:
    matches = context.world.tasks.loc[context.world.tasks["task_id"] == task_id]
    if matches.empty:
        raise UnknownTask(f"no task with task_id={task_id!r} in demo world {context.world.world_id!r}")
    return matches.iloc[0]


def _candidate_pool_size(context: DemoContext, task: pd.Series) -> int:
    pool = candidate_filter.compute_candidate_pool(
        task, context.world.workers, context.taxonomy, context.zone_centroid_map, context.detour_factor,
    )
    return len(pool)


def _rank_lookup(ranking_result: RankingResult, task_id: str) -> dict:
    """worker_id -> RankedCandidate, for the one task's full_ranking. Empty
    dict for a task with zero candidates (rank_candidates produces no
    TaskRanking for an empty pool -- see its own docstring)."""
    for task_ranking in ranking_result.task_rankings:
        if task_ranking.task_id == task_id:
            return {c.worker_id: c for c in task_ranking.full_ranking}
    return {}


def _shown_worker_ids(ranking_result: RankingResult, task_id: str) -> set:
    for task_ranking in ranking_result.task_rankings:
        if task_ranking.task_id == task_id:
            return {c.worker_id for c in task_ranking.shown_ranking}
    return set()


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------

app = Flask(__name__)


@app.before_request
def _loopback_only():
    """App-wide, before any route, body or database (docs/marketplace.md,
    "Loopback, Host and logging"): the client must connect from a loopback
    address (403 loopback_only), and the Host header must name the loopback
    interface -- localhost, 127.0.0.1 or [::1], any port (400
    invalid_host), which defeats DNS-rebinding pages. Forwarded headers are
    never consulted: there is no proxy and no deployment mode."""
    if not marketplace_security.is_loopback_address(request.remote_addr):
        marketplace_security.log_security_event("non_loopback_client_refused", status=403)
        return jsonify({"error": "loopback_only", "message": "this server only accepts local connections"}), 403
    if not marketplace_security.is_allowed_host(request.environ.get("HTTP_HOST")):
        marketplace_security.log_security_event("invalid_host_refused", status=400)
        return jsonify({"error": "invalid_host", "message": "unrecognized Host header"}), 400
    return None


# The marketplace product layer (docs/marketplace.md) -- its own namespace,
# /api/marketplace; every research route below stays GET-only.
app.register_blueprint(marketplace_bp)


@app.after_request
def _security_headers(response):
    """Every response (errors and refusals included): JSON never sniffed as
    anything else, never framed, never sending a Referer onward, and a CSP
    that lets an API response load or run nothing. The frontend is served by
    Vite, not here, so none of this constrains the UI. No HSTS: there is no
    HTTPS yet. CORS headers are left to _allow_local_frontend."""
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
    response.headers[marketplace_security.REQUEST_ID_HEADER] = marketplace_security.request_id()
    return response


@app.after_request
def _allow_local_frontend(response):
    """Minimal CORS for local development only (Phase 5): the frontend dev
    server runs on a different origin (Vite, typically :5173) than this
    backend. GET-only, no credentials, no auth -- reflecting '*' is safe for
    a read-only local demo and introduces no new abstraction.

    Research routes only. The marketplace namespace gets no CORS headers:
    its responses carry customer and worker records, and its browser client
    is same-origin (the Vite proxy), so other origins cannot read them."""
    prefix = marketplace_bp.url_prefix
    if request.path == prefix or request.path.startswith(prefix + "/"):
        return response
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


@app.errorhandler(UnknownTask)
def _handle_unknown_task(exc):
    return jsonify({"error": "task_not_found", "message": str(exc)}), 404


@app.errorhandler(MalformedRequest)
def _handle_malformed(exc):
    return jsonify({"error": "malformed_request", "message": str(exc)}), 400


@app.errorhandler(DemoUnavailable)
def _handle_unavailable(exc):
    return jsonify({"error": "demo_unavailable", "message": str(exc)}), 503


@app.errorhandler(404)
def _handle_404(_exc):
    return jsonify({"error": "not_found", "message": "no such route"}), 404


@app.errorhandler(Exception)
def _handle_unexpected(exc):
    if isinstance(exc, (UnknownTask, MalformedRequest, DemoUnavailable)):
        raise exc  # handled by the specific handlers above
    # Logged once, here (Flask does not log an exception a handler answers):
    # class and stack frames only, never its message.
    marketplace_security.log_unexpected_exception(exc, category="unexpected_exception")
    return jsonify({"error": "internal_error", "message": "an unexpected server error occurred"}), 500


@app.get("/health")
def health():
    """Liveness only -- never touches the world/model, so this always
    responds even if the demo world has failed to build."""
    return jsonify({"status": "ok", "service": "worker-marketplace-demo"})


@app.get("/api/world")
def get_world():
    context = get_context()
    world = context.world
    capacity_cfg = context.world_config.get("worker_capacity")
    return jsonify({
        "world_id": world.world_id,
        "world_seed": DEMO_WORLD_SEED,
        "n_workers": int(len(world.workers)),
        "n_customers": int(len(world.customers)),
        "n_tasks": int(len(world.tasks)),
        "window_days": context.world_config["window_days"],
        "detour_factor": context.detour_factor,
        "exposure_top_n": context.world_config["exposure_top_n"],
        "baseline_policy_epsilon": context.world_config["baseline_policy_epsilon"],
        "capacity_enabled": bool(capacity_cfg and capacity_cfg.get("enabled", False)),
        "model_type": DEMO_MODEL_TYPE,
        "feature_set": context.feature_set,
        "feature_names": list(context.feature_names),
    })


@app.get("/api/tasks")
def get_tasks():
    context = get_context()
    split = request.args.get("split")
    if split is not None and split not in ("train", "val", "test"):
        raise MalformedRequest(f"split, if given, must be one of train/val/test, got {split!r}")

    tasks = tasks_for_split(context.world, split) if split else context.world.tasks.sort_values(
        ["posted_at", "task_id"], kind="mergesort",
    ).reset_index(drop=True)

    records = []
    for _, task in tasks.iterrows():
        record = _row_to_json(task[list(TASK_FIELDS)])
        record["candidate_pool_size"] = _candidate_pool_size(context, task)
        record["split_name"] = context.split_by_task.get(task["task_id"])
        records.append(record)
    return jsonify({"world_id": context.world.world_id, "count": len(records), "tasks": records})


@app.get("/api/workers")
def get_workers():
    context = get_context()
    workers = context.world.workers.sort_values("worker_id", kind="mergesort").reset_index(drop=True)
    records = [_row_to_json(worker[list(WORKER_FIELDS)]) for _, worker in workers.iterrows()]
    return jsonify({"world_id": context.world.world_id, "count": len(records), "workers": records})


@dataclass(frozen=True)
class TaskRankings:
    """One task's W(q) feature frame scored and ranked by M10 and by B0 --
    the single ranking path /api/ranking, /api/exposure and /api/evaluation
    all read from. `*_shown` is each model's own top-N `shown_ranking` (what
    the model WOULD show), never the logged exposure. `*_task_ranking` is
    `rank_candidates`' own `TaskRanking` for the task (None for an empty
    W(q)), the object `build_evaluation_input` consumes."""

    feature_frame: pd.DataFrame
    top_n: int
    primary_ranks: dict
    primary_shown: set
    baseline_ranks: dict
    baseline_shown: set
    primary_task_ranking: TaskRanking | None = None
    baseline_task_ranking: TaskRanking | None = None


def _single_task_ranking(ranking_result: RankingResult, task_id: str) -> TaskRanking:
    for task_ranking in ranking_result.task_rankings:
        if task_ranking.task_id == task_id:
            return task_ranking
    raise RuntimeError(f"rank_candidates produced no TaskRanking for non-empty task {task_id!r}")


def _rank_task(context: DemoContext, task: pd.Series) -> TaskRankings:
    feature_frame = build_task_feature_frame(
        task, context.feature_set, context.world, context.taxonomy, context.zones,
        context.zone_centroid_map, context.detour_factor, context.fitted_price_state,
    )
    top_n = context.world_config["exposure_top_n"]
    if feature_frame.empty:
        return TaskRankings(feature_frame, top_n, {}, set(), {}, set())

    task_id = task["task_id"]

    primary_frame = feature_frame[["task_id", "worker_id"]].copy()
    primary_frame["score"] = np.asarray(context.ranker.score(feature_frame), dtype=float)
    primary_ranking = rank_candidates(primary_frame, top_n)

    baseline_frame = feature_frame[["task_id", "worker_id"]].copy()
    baseline_frame["score"] = np.asarray(context.baseline_ranker.score(feature_frame), dtype=float)
    baseline_ranking = rank_candidates(baseline_frame, top_n)

    return TaskRankings(
        feature_frame=feature_frame,
        top_n=top_n,
        primary_ranks=_rank_lookup(primary_ranking, task_id),
        primary_shown=_shown_worker_ids(primary_ranking, task_id),
        baseline_ranks=_rank_lookup(baseline_ranking, task_id),
        baseline_shown=_shown_worker_ids(baseline_ranking, task_id),
        primary_task_ranking=_single_task_ranking(primary_ranking, task_id),
        baseline_task_ranking=_single_task_ranking(baseline_ranking, task_id),
    )


@app.get("/api/ranking/<task_id>")
def get_ranking(task_id: str):
    if not task_id or not task_id.strip():
        raise MalformedRequest("task_id must be a non-empty string")

    context = get_context()
    task = _task_row(context, task_id)
    rankings = _rank_task(context, task)
    feature_frame = rankings.feature_frame
    top_n = rankings.top_n
    task_json = _row_to_json(task[list(TASK_FIELDS)])
    split_name = context.split_by_task.get(task_id)

    if feature_frame.empty:
        return jsonify({
            "task_id": task_id,
            "world_id": context.world.world_id,
            "split_name": split_name,
            "model_type": DEMO_MODEL_TYPE,
            "feature_set": context.feature_set,
            "top_n": top_n,
            "candidate_pool_size": 0,
            "task": task_json,
            "candidates": [],
        })

    workers_by_id = context.world.workers.set_index("worker_id")

    candidates = []
    for _, row in feature_frame.iterrows():
        worker_id = row["worker_id"]
        primary = rankings.primary_ranks[worker_id]
        baseline = rankings.baseline_ranks[worker_id]
        worker_row = workers_by_id.loc[worker_id]

        candidates.append({
            "worker_id": worker_id,
            "rank": primary.rank,
            "score": float(primary.score),
            "shown": worker_id in rankings.primary_shown,
            "baseline_b0_rank": baseline.rank,
            "baseline_b0_score": float(baseline.score),
            "features": {name: _json_safe_value(row[name]) for name in context.feature_names},
            "worker": _row_to_json(worker_row[[f for f in WORKER_FIELDS if f != "worker_id"]]),
        })

    candidates.sort(key=lambda c: c["rank"])

    return jsonify({
        "task_id": task_id,
        "world_id": context.world.world_id,
        "split_name": split_name,
        "model_type": DEMO_MODEL_TYPE,
        "baseline_model_type": "b0",
        "feature_set": context.feature_set,
        "top_n": top_n,
        "candidate_pool_size": len(feature_frame),
        "task": task_json,
        "candidates": candidates,
    })


def _observed_interaction(record: dict | None) -> dict:
    """A persisted interactions.parquet row's three observed outcome fields,
    JSON-safe; all three null when no row exists for the pair."""
    if record is None:
        return {"funnel_depth": None, "booking_outcome": None, "rating": None}
    return {
        "funnel_depth": _json_safe_value(record["funnel_depth"]),
        "booking_outcome": _json_safe_value(record["booking_outcome"]),
        "rating": _json_safe_value(record["rating"]),
    }


@app.get("/api/exposure/<task_id>")
def get_exposure(task_id: str):
    """One task's ACTUAL logged baseline_v1 exposure and observed outcomes,
    beside the M10 and B0 rankings of the same W(q). `exposed`/
    `exposure_rank`/`propensity` come only from the reconstructed
    ActualExposure (verified equal to interactions.parquet at context build)
    -- never from either model's ranking; `m10_shown`/`b0_shown` are what
    each model WOULD show (its top-N), a counterfactual label."""
    if not task_id or not task_id.strip():
        raise MalformedRequest("task_id must be a non-empty string")

    context = get_context()
    task = _task_row(context, task_id)
    rankings = _rank_task(context, task)
    exposure = context.actual_exposure[task_id]
    records = exposure.exposure_records

    pool_worker_ids = [] if rankings.feature_frame.empty else list(rankings.feature_frame["worker_id"])
    if not set(records["worker_id"]) <= set(pool_worker_ids):
        raise RuntimeError(f"exposure for {task_id!r} names workers outside its candidate pool")

    exposure_rank_by_worker = dict(zip(records["worker_id"], records["rank_position"]))
    propensity_by_worker = dict(zip(records["worker_id"], records["propensity"]))

    candidates = []
    for worker_id in pool_worker_ids:
        primary = rankings.primary_ranks[worker_id]
        baseline = rankings.baseline_ranks[worker_id]
        exposed = worker_id in exposure_rank_by_worker
        candidates.append({
            "worker_id": worker_id,
            "m10_rank": primary.rank,
            "m10_score": float(primary.score),
            "m10_shown": worker_id in rankings.primary_shown,
            "b0_rank": baseline.rank,
            "b0_score": float(baseline.score),
            "b0_shown": worker_id in rankings.baseline_shown,
            "exposed": exposed,
            "exposure_rank": int(exposure_rank_by_worker[worker_id]) if exposed else None,
            "propensity": float(propensity_by_worker[worker_id]) if exposed else None,
            **_observed_interaction(context.interaction_by_pair.get((task_id, worker_id)) if exposed else None),
        })
    candidates.sort(key=lambda c: c["m10_rank"])

    top_n = rankings.top_n
    return jsonify({
        "task_id": task_id,
        "world_id": context.world.world_id,
        "split_name": context.split_by_task.get(task_id),
        "model_type": DEMO_MODEL_TYPE,
        "baseline_model_type": "b0",
        "policy": {
            "policy_id": exposure.policy_id,
            "epsilon": context.world_config["baseline_policy_epsilon"],
            "top_n": top_n,
        },
        "candidate_pool_size": len(candidates),
        "top_n_binds": len(candidates) > top_n,
        "task": _row_to_json(task[list(TASK_FIELDS)]),
        "candidates": candidates,
    })


# ---------------------------------------------------------------------------
# Live Evaluation -- GET /api/evaluation. Orchestration only: every number in
# the response is copied from `evaluation.policy_evaluation.evaluate_policy`'s
# own result objects; nothing here computes an estimate, a weight, a support
# decision or a reward.
# ---------------------------------------------------------------------------

EVALUATION_SPLIT = "test"
EVALUATION_TARGET_POLICY = "model_top1_at_rank1"
REWARD_KINDS = {kind.value: kind for kind in RewardKind}

DR_UNAVAILABLE_REASON = (
    "Not computed for live evaluation. The existing DR outcome model (models/reward_booking.py, "
    "a booking classifier over B1 features fit on exposure-selected train-split outcomes) is rank-blind: "
    "it predicts booking for a worker exposed at whatever rank baseline_v1 chose, not booking at logged "
    "rank 1, which is this estimand. DR's propensity-weighted residual correction is also unclipped. "
    "So it is not used for this rank-1 estimand."
)


def _dataclass_json(value: Any, *, exclude: tuple = ()) -> Any:
    """A frozen evaluator result (dataclass, possibly nested) as JSON-safe
    plain values -- every field copied verbatim except the named `exclude`
    fields at the top level. NaN/inf become null (`_json_safe_value`)."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            f.name: _dataclass_json(getattr(value, f.name))
            for f in dataclasses.fields(value) if f.name not in exclude
        }
    return _json_safe_value(value)


def _ips_json(ips) -> dict:
    return _dataclass_json(ips, exclude=("task_estimates", "reward_kind"))


def _task_records_json(evaluation_input, ips) -> list:
    """One record per evaluated task: the `TaskIPSEstimate` fields plus the
    target worker's own `CandidateEvaluationRow.exposure_rank` (where
    baseline_v1 actually logged the model's pick; null if not exposed)."""
    records = []
    for task_record, task_estimate in zip(evaluation_input.task_records, ips.task_estimates):
        if task_record.task_id != task_estimate.task_id:
            raise RuntimeError("evaluation task_estimates are not aligned with evaluation_input.task_records")
        action = task_estimate.target_action
        target_row = (
            next(c for c in task_record.candidates if c.worker_id == action.worker_id) if action is not None else None
        )
        records.append({
            "task_id": task_estimate.task_id,
            "target_worker_id": action.worker_id if action is not None else None,
            "target_rank": action.target_rank if action is not None else None,
            "target_exposure_rank": target_row.exposure_rank if target_row is not None else None,
            "supported": task_estimate.supported,
            "propensity": _json_safe_value(task_estimate.propensity),
            "weight": _json_safe_value(task_estimate.weight),
            "reward": _json_safe_value(task_estimate.reward),
            "weighted_reward": _json_safe_value(task_estimate.weighted_reward),
            "included_in_denominator": task_estimate.included_in_denominator,
        })
    return records


def _exposure_overlap_json(exposure_metrics) -> dict:
    # task_metrics is omitted: per-task entries carry the internal policy_id,
    # and the pooled counts/rates/propensity diagnostics are the overlap view.
    return _dataclass_json(exposure_metrics, exclude=("task_metrics",))


def _observed_funnel_json(results: dict) -> dict:
    """The observed funnel is model-independent (same W(q), same logged
    exposure, same outcomes) except `model_shown_count`, which belongs to
    each policy's `exposure_overlap`. Checked rather than assumed."""
    bodies = []
    for result in results.values():
        funnel = result.observed_funnel
        counts = _dataclass_json(funnel.counts, exclude=("model_shown_count",))
        bodies.append({"task_count": funnel.task_count, "counts": counts, "rates": _dataclass_json(funnel.rates)})
    if any(body != bodies[0] for body in bodies[1:]):
        raise RuntimeError("observed funnel differs between target policies over the same logged data")
    return bodies[0]


@dataclass(frozen=True)
class LivePolicyResults:
    """The test split's M10 and B0 `evaluate_policy` results for one reward
    kind -- the single construction /api/evaluation and /api/inference both
    read from. `inputs`/`results` are keyed "m10"/"b0"."""

    split_task_ids: list
    empty_pool_task_ids: list
    inputs: dict
    results: dict
    logging_policy_id: str


def _live_policy_results(context: DemoContext, reward_kind: RewardKind) -> LivePolicyResults:
    split_tasks = tasks_for_split(context.world, EVALUATION_SPLIT)
    split_task_ids = list(split_tasks["task_id"])

    # The exact ranking path /api/ranking and /api/exposure use, task by task.
    task_rankings = {"m10": [], "b0": []}
    empty_pool_task_ids = []
    for _, task in split_tasks.iterrows():
        rankings = _rank_task(context, task)
        if rankings.primary_task_ranking is None:
            empty_pool_task_ids.append(task["task_id"])
            continue
        task_rankings["m10"].append(rankings.primary_task_ranking)
        task_rankings["b0"].append(rankings.baseline_task_ranking)

    exposures = {task_id: context.actual_exposure[task_id] for task_id in split_task_ids}
    # Reused (though underscore-private) rather than rebuilt from
    # interaction_by_pair: it normalizes pandas' NaN booking_outcome back to
    # None and groups rows into the {task_id: [interaction dict]} shape
    # build_evaluation_input / the funnel validation expect.
    interactions_by_task = _interactions_by_task(context.world.interactions, set(split_task_ids))

    top_n = context.world_config["exposure_top_n"]
    inputs, results = {}, {}
    for name, rankings in task_rankings.items():
        ranking_result = RankingResult(
            top_n=top_n, task_rankings=tuple(sorted(rankings, key=lambda r: r.task_id)),
        )
        inputs[name] = build_evaluation_input(ranking_result, exposures, interactions_by_task)
        results[name] = evaluate_policy(
            inputs[name],
            target_policy=model_top1_at_rank1,
            target_policy_name=name,
            reward_kind=reward_kind,
            reward_model=None,
        )

    logging_policy_ids = sorted(set().union(*(r.logging_policy_ids for r in results.values())))
    if len(logging_policy_ids) != 1:
        raise RuntimeError(f"expected one logging policy over the evaluation split, found {logging_policy_ids}")

    return LivePolicyResults(
        split_task_ids=split_task_ids,
        empty_pool_task_ids=empty_pool_task_ids,
        inputs=inputs,
        results=results,
        logging_policy_id=logging_policy_ids[0],
    )


def _live_scope_json(context: DemoContext, live: LivePolicyResults) -> dict:
    """The identity/scope fields /api/evaluation and /api/inference share."""
    return {
        "world_id": context.world.world_id,
        "world_seed": DEMO_WORLD_SEED,
        "split": EVALUATION_SPLIT,
        "population": {
            "split_task_count": len(live.split_task_ids),
            "evaluated_task_count": len(live.split_task_ids) - len(live.empty_pool_task_ids),
            "empty_pool_task_ids": live.empty_pool_task_ids,
        },
        "logging_policy": {
            "logging_policy_id": live.logging_policy_id,
            "epsilon": context.world_config["baseline_policy_epsilon"],
            "top_n": context.world_config["exposure_top_n"],
        },
        "target_policy": {"definition": EVALUATION_TARGET_POLICY, "model_rank": 1, "target_rank": 1},
    }


def _build_live_evaluation(context: DemoContext, reward_kind: RewardKind) -> dict:
    live = _live_policy_results(context, reward_kind)
    model_types = {"m10": DEMO_MODEL_TYPE, "b0": "b0"}
    policies = {
        name: {
            "model_type": model_types[name],
            "target_policy_name": result.target_policy_name,
            "task_count": result.task_count,
            "ips": _ips_json(result.ips),
            "snips": _ips_json(result.snips),
            "exposure_overlap": _exposure_overlap_json(result.exposure_metrics),
            "tasks": _task_records_json(live.inputs[name], result.ips),
        }
        for name, result in live.results.items()
    }
    return {
        **_live_scope_json(context, live),
        "reward_kind": reward_kind.value,
        "policies": policies,
        "observed_funnel": _observed_funnel_json(live.results),
        "dr": {"available": False, "reason": DR_UNAVAILABLE_REASON},
    }


INFERENCE_POLICY_A, INFERENCE_POLICY_B = "m10", "b0"


def _ips_pair_rows(aligned: list) -> list:
    """Per-task IPS pairing rows from `significance._align_task_estimates`'
    own alignment and `ips_task_contribution` -- a task is included exactly
    when both sides' contribution is defined (compare_ips' rule)."""
    rows = []
    for task_id, task_a, task_b in aligned:
        a, b = ips_task_contribution(task_a), ips_task_contribution(task_b)
        included = a is not None and b is not None
        rows.append({
            "task_id": task_id,
            "a_contribution": _json_safe_value(a),
            "b_contribution": _json_safe_value(b),
            "difference": _json_safe_value(a - b) if included else None,
            "included": included,
            "a_supported": task_a.supported,
            "b_supported": task_b.supported,
            "a_reward_undefined": task_a.supported and task_a.reward is None,
            "b_reward_undefined": task_b.supported and task_b.reward is None,
        })
    return rows


def _snips_pair_rows(aligned: list) -> list:
    """Per-task SNIPS (numerator, weight) pairs from `snips_task_terms` --
    included exactly when both sides' terms are defined (compare_snips'
    rule). No per-task SNIPS ratio exists, so none is emitted."""
    rows = []
    for task_id, task_a, task_b in aligned:
        a, b = snips_task_terms(task_a), snips_task_terms(task_b)
        included = a is not None and b is not None
        rows.append({
            "task_id": task_id,
            "a_numerator": _json_safe_value(a[0]) if a is not None else None,
            "a_weight": _json_safe_value(a[1]) if a is not None else None,
            "b_numerator": _json_safe_value(b[0]) if b is not None else None,
            "b_weight": _json_safe_value(b[1]) if b is not None else None,
            "included": included,
            "a_supported": task_a.supported,
            "b_supported": task_b.supported,
        })
    return rows


def _support_json(ips) -> dict:
    return {
        field: _json_safe_value(getattr(ips, field))
        for field in (
            "evaluated_count", "supported_count", "unsupported_count", "reward_undefined_count",
            "effective_sample_size", "maximum_weight",
        )
    }


def _build_live_inference(context: DemoContext, reward_kind: RewardKind) -> dict:
    live = _live_policy_results(context, reward_kind)
    result_a, result_b = live.results[INFERENCE_POLICY_A], live.results[INFERENCE_POLICY_B]
    names = {"policy_a_name": INFERENCE_POLICY_A, "policy_b_name": INFERENCE_POLICY_B}
    ips = compare_ips(result_a.ips, result_b.ips, **names)
    snips = compare_snips(result_a.snips, result_b.snips, **names)
    return {
        **_live_scope_json(context, live),
        "reward_kind": reward_kind.value,
        "comparison": {"policy_a": INFERENCE_POLICY_A, "policy_b": INFERENCE_POLICY_B},
        "support": {name: _support_json(result.ips) for name, result in live.results.items()},
        "metrics": {
            "ips": {
                "significance": _dataclass_json(ips.significance),
                "tasks": _ips_pair_rows(_align_task_estimates(result_a.ips.task_estimates, result_b.ips.task_estimates)),
            },
            "snips": {
                "significance": _dataclass_json(snips.significance),
                "tasks": _snips_pair_rows(_align_task_estimates(result_a.snips.task_estimates, result_b.snips.task_estimates)),
            },
        },
        "dr": {"available": False, "reason": DR_UNAVAILABLE_REASON},
        "replicates_available": False,
    }


@app.get("/api/inference")
def get_inference():
    """Paired, task-level bootstrap comparison M10 - B0 of the live rank-1
    evaluation (test split), via `compare_ips` / `compare_snips` unchanged.
    No histogram data: bootstrap replicates are not exposed. DR is not
    compared. Computed on first request per reward kind, then served from
    `_INFERENCE`."""
    reward = request.args.get("reward", RewardKind.BOOKING.value)
    if reward not in REWARD_KINDS:
        raise MalformedRequest(f"reward, if given, must be one of {sorted(REWARD_KINDS)}, got {reward!r}")

    context = get_context()
    if reward not in _INFERENCE:
        _INFERENCE[reward] = _build_live_inference(context, REWARD_KINDS[reward])
    return jsonify(_INFERENCE[reward])


@app.get("/api/evaluation")
def get_evaluation():
    """Live policy evaluation of M10 and B0 as deterministic rank-1 target
    policies (`model_top1_at_rank1`) over the TEST split's logged baseline_v1
    data: IPS and SNIPS via `evaluate_policy`, unchanged. DR is not computed
    (see DR_UNAVAILABLE_REASON). Computed on first request per reward kind,
    then served from `_EVALUATION`."""
    reward = request.args.get("reward", RewardKind.BOOKING.value)
    if reward not in REWARD_KINDS:
        raise MalformedRequest(f"reward, if given, must be one of {sorted(REWARD_KINDS)}, got {reward!r}")

    context = get_context()
    if reward not in _EVALUATION:
        _EVALUATION[reward] = _build_live_evaluation(context, REWARD_KINDS[reward])
    return jsonify(_EVALUATION[reward])


if __name__ == "__main__":
    # Port 8000, not Flask's traditional 5000 default -- macOS's own AirPlay
    # Receiver (AirTunes) listens on 5000 by default and silently intercepts
    # it ahead of any local server (observed directly during this
    # milestone's own smoke test). 8000 is free by default on every
    # platform this project targets.
    #
    # Build the research context (world + trained M10) once at startup, so
    # the marketplace's recommender is ready and no request ever waits on --
    # or triggers -- a world build. A failure leaves the server up: research
    # routes answer 503 as before, recommendations answer 503. An unsupported
    # MARKETPLACE_RANKING_STRATEGY stops startup before any of that.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    check_marketplace_strategy_at_startup()
    try:
        get_context()
    except DemoUnavailable as exc:
        print(f"research context unavailable at startup: {exc}")
    app.run(debug=False, port=8000)
