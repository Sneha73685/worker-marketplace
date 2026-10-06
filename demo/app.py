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

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

from evaluation.harness import RankingResult, rank_candidates
from experiments.m15_capacity_evaluation import CANONICAL_SEEDS, control_world_config
from experiments.reward_training_data import build_reward_training_frame
from experiments.run_multi import compute_world_actual_exposure
from experiments.run_single import (
    ObservableWorld,
    acquire_world,
    build_task_feature_frame,
    build_task_id_groups,
    feature_set_for_model_type,
    tasks_for_split,
    validate_groups_alignment,
)
from features.feature_sets import FEATURE_SETS, fit_price_fallback_state
from models.b0_nearest import B0Nearest
from models.m10_history_lgbm_ranker import M10HistoryLGBMRanker
from simulator import candidate_filter
from simulator.config_loader import load_and_validate_taxonomy, load_and_validate_zones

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


class DemoUnavailable(RuntimeError):
    """The demo world/model failed to load or fit -- surfaced as a 503."""


class UnknownTask(ValueError):
    """A requested task_id does not exist in the demo world -- surfaced as a 404."""


class MalformedRequest(ValueError):
    """A request could not be interpreted -- surfaced as a 400."""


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


_CONTEXT: DemoContext | None = None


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
    )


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
    return _CONTEXT


def reset_context() -> None:
    """Test-only hook: force the next `get_context()` call to rebuild. Never
    called by any route."""
    global _CONTEXT
    _CONTEXT = None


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


@app.after_request
def _allow_local_frontend(response):
    """Minimal CORS for local development only (Phase 5): the frontend dev
    server runs on a different origin (Vite, typically :5173) than this
    backend. GET-only, no credentials, no auth -- reflecting '*' is safe for
    a read-only local demo and introduces no new abstraction."""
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
    the single ranking path both /api/ranking and /api/exposure read from.
    `*_shown` is each model's own top-N `shown_ranking` (what the model
    WOULD show), never the logged exposure."""

    feature_frame: pd.DataFrame
    top_n: int
    primary_ranks: dict
    primary_shown: set
    baseline_ranks: dict
    baseline_shown: set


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


if __name__ == "__main__":
    # Port 8000, not Flask's traditional 5000 default -- macOS's own AirPlay
    # Receiver (AirTunes) listens on 5000 by default and silently intercepts
    # it ahead of any local server (observed directly during this
    # milestone's own smoke test). 8000 is free by default on every
    # platform this project targets.
    app.run(debug=False, port=8000)
