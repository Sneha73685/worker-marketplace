"""
marketplace/recommender.py

The one bridge from real marketplace records to the FROZEN research
recommender (docs/marketplace.md). No Flask, no database, no file access:

    marketplace request + worker dicts
      -> temporary observable-shaped pandas tables (in memory only)
      -> simulator.candidate_filter.compute_candidate_pool   (W(q))
      -> features.feature_sets.build_candidate_feature_frame (the injected ranker's feature set)
      -> injected ranker.score()                             (the research context's selected ranker)
      -> evaluation.harness.rank_candidates                  (score DESC, worker_id ASC)

These three are the only research imports the marketplace may make
(tests/test_no_leakage_imports.py). The ranker is never loaded, fitted or
constructed here -- it is passed in, already trained, together with the
feature set it scores (M10_HISTORY for the default LightGBM ranker, B1 for
the B1 weighted heuristic; demo/app.py chooses). Nothing here writes
anywhere, generates history or touches simulator data.

Cold start: real workers have no interaction history yet, so the feature
pipeline receives EMPTY_HISTORY and produces its own frozen priors
(smoothed_reputation 3.0, completion_rate 0.5, contact_booking_conversion
0.5) -- nothing is injected into the model input by hand.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from evaluation.harness import rank_candidates
from features.feature_sets import FeatureBuildContext, build_candidate_feature_frame
from simulator import candidate_filter

# The feature set of the default injected ranker (M10 LightGBM).
FEATURE_SET = "M10_HISTORY"
DEFAULT_LIMIT = 8

# Marketplace urgency -> the observable schema's ordinal int urgency
# (simulator/task_gen.py URGENCY_LEVELS: 1 "No rush.", 2 "soon", 3
# "urgently"). M10_HISTORY does not read urgency; it is mapped so the
# observable row keeps the frozen schema's type.
URGENCY_LEVEL = {"flexible": 1, "soon": 2, "urgent": 3}

TASK_COLUMNS = ("task_id", "customer_id", "zone_id", "declared_category", "free_text", "urgency", "budget", "posted_at")


def empty_history() -> pd.DataFrame:
    """No marketplace interaction history yet: the observable interactions
    columns the history features read, correctly typed, zero rows. (A bare
    pd.DataFrame() fails inside the frozen history join.)"""
    return pd.DataFrame({
        "task_id": pd.Series(dtype=str),
        "worker_id": pd.Series(dtype=str),
        "funnel_depth": pd.Series(dtype="int64"),
        "booking_outcome": pd.Series(dtype=str),
        "rating": pd.Series(dtype=float),
    })


@dataclass(frozen=True)
class RecommenderContext:
    """Everything `recommend` needs from the research side, taken from the
    already-built research context -- never built by the marketplace."""

    ranker: Any
    fitted_price_state: dict
    detour_factor: float
    taxonomy: dict
    zones: dict
    model_version: str
    # The FEATURE_SETS key `ranker` scores; never changes the candidate set.
    feature_set: str = FEATURE_SET

    def recommend(self, request: dict, workers: list, *, as_of, limit: int = DEFAULT_LIMIT) -> dict:
        return recommend(
            request, workers, ranker=self.ranker, fitted_price_state=self.fitted_price_state,
            detour_factor=self.detour_factor, taxonomy=self.taxonomy, zones=self.zones, as_of=as_of, limit=limit,
            feature_set=self.feature_set,
        )

    def is_eligible(self, request: dict, worker: dict, *, as_of) -> bool:
        return worker["id"] in eligible_worker_ids(
            request, [worker], detour_factor=self.detour_factor, taxonomy=self.taxonomy, zones=self.zones, as_of=as_of,
        )


def _utc(value, field: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        raise ValueError(f"{field} must be timezone-aware, got {value!r}")
    return timestamp.tz_convert("UTC")


def observable_workers(workers: list) -> pd.DataFrame:
    """Marketplace worker dicts (with `skills`) -> the observable worker
    table's columns. Prices must be >= 1: the frozen price_fit divides by
    declared_price."""
    rows = []
    for worker in workers:
        if worker["price"] < 1:
            raise ValueError(f"worker {worker['id']!r} has price {worker['price']!r}; prices must be >= 1")
        rows.append({
            "worker_id": worker["id"],
            "zone_id": worker["zone_id"],
            "service_radius_km": float(worker["service_radius_km"]),
            "declared_category": worker["category_id"],
            "declared_subskill_tags": list(worker["skills"]),
            "years_experience": int(worker["years_experience"]),
            "declared_price": float(worker["price"]),
            "verification_flag": worker["verification_status"] == "verified",
            "bio_text": worker["bio"] or "",
            "joined_at": _utc(worker["created_at"], "worker created_at"),
        })
    return pd.DataFrame(rows, columns=[
        "worker_id", "zone_id", "service_radius_km", "declared_category", "declared_subskill_tags",
        "years_experience", "declared_price", "verification_flag", "bio_text", "joined_at",
    ])


def observable_task(request: dict, as_of) -> pd.Series:
    """A marketplace service request -> one observable task row. posted_at
    is the recommendation time, not the request's created_at: a worker who
    joined after the request was made is still eligible now."""
    return pd.Series({
        "task_id": request["id"],
        "customer_id": request["customer_id"],
        "zone_id": request["zone_id"],
        "declared_category": request["category_id"],
        "free_text": request["description"],
        "urgency": URGENCY_LEVEL.get(request["urgency"]) if request["urgency"] is not None else None,
        "budget": float(request["budget"]) if request["budget"] is not None else None,
        "posted_at": _utc(as_of, "as_of"),
    })


def request_snapshot(request: dict, as_of) -> str:
    """Deterministic JSON of exactly the task row `recommend` feeds the
    recommender for this request at `as_of`."""
    task = observable_task(request, as_of)
    snapshot = {column: task[column] for column in TASK_COLUMNS}
    snapshot["posted_at"] = task["posted_at"].isoformat()
    return json.dumps(snapshot, sort_keys=True, separators=(",", ":"))


def _candidate_pool(task: pd.Series, workers: list, *, detour_factor: float, taxonomy: dict, zones: dict):
    """(observable worker table, eligible worker ids): the available workers
    that pass the frozen candidate filter for `task`. Unavailable workers
    never reach the filter."""
    available = [worker for worker in workers if worker["availability"] == "available"]
    if not available:
        return None, []
    worker_table = observable_workers(available)
    pool = candidate_filter.compute_candidate_pool(
        task, worker_table, taxonomy, candidate_filter.zone_centroids(zones), detour_factor,
    )
    return worker_table, pool["worker_id"].tolist()


def eligible_worker_ids(request: dict, workers: list, *, detour_factor: float, taxonomy: dict, zones: dict, as_of) -> list:
    """Which of `workers` could serve `request` at `as_of` -- exactly the
    candidate set `recommend` ranks (availability, category or bridge skill,
    service radius, joined before as_of), without running the ranker."""
    task = observable_task(request, as_of)
    return _candidate_pool(task, workers, detour_factor=detour_factor, taxonomy=taxonomy, zones=zones)[1]


def recommend(
    request: dict,
    workers: list,
    *,
    ranker,
    fitted_price_state: dict,
    detour_factor: float,
    taxonomy: dict,
    zones: dict,
    as_of,
    limit: int = DEFAULT_LIMIT,
    feature_set: str = FEATURE_SET,
) -> dict:
    """Rank real marketplace workers for one request.

    Returns {"candidate_count": <workers passing availability + W(q)>,
    "ranked": [{"worker_id", "rank", "score"}, ...]} -- the top `limit`
    only, rank 1 first. Unavailable workers never reach the candidate
    filter. With no candidates the ranker is not called. `feature_set`
    picks only which features the ranker is given, never the candidates.
    """
    task = observable_task(request, as_of)
    worker_table, worker_ids = _candidate_pool(task, workers, detour_factor=detour_factor, taxonomy=taxonomy, zones=zones)
    if not worker_ids:
        return {"candidate_count": 0, "ranked": []}

    features = build_candidate_feature_frame(feature_set, FeatureBuildContext(
        task=task,
        worker_ids=worker_ids,
        workers=worker_table,
        tasks=pd.DataFrame([task]),
        interactions=empty_history(),
        taxonomy=taxonomy,
        zones=zones,
        detour_factor=detour_factor,
        fitted_price_state=fitted_price_state,
    ))
    scores = np.asarray(ranker.score(features), dtype=float)
    if scores.shape != (len(features),):
        raise ValueError(f"ranker returned {scores.shape} scores for {len(features)} candidates")

    score_frame = features[["task_id", "worker_id"]].copy()
    score_frame["score"] = scores
    shown = rank_candidates(score_frame, limit).task_rankings[0].shown_ranking
    return {
        "candidate_count": len(worker_ids),
        "ranked": [{"worker_id": c.worker_id, "rank": c.rank, "score": float(c.score)} for c in shown],
    }
