"""
simulator/candidate_filter.py

Computes W(q), the observable-only eligibility filter
(canonical-architecture.md Section 9): joined_at point-in-time eligibility,
category eligibility (exact match / bridge-skill grant via taxonomy.yaml's
grants_categories / null-category admits all), and
haversine x detour_factor <= service_radius_km distance eligibility.

This module uses ONLY observable data + taxonomy/zones config -- never S,
never hidden task type, never any hidden worker trait, never a file under
data/ground_truth/. It is the one simulator module the demo/ package is
permitted to call directly, since it contains no hidden-state access
(canonical-architecture.md Section 4).

W(q) is not persisted as its own table (Section 9) -- it's cheap to
recompute and persisting it would create a second source of truth. Its
result set is instead realized once, as the row set of suitability.parquet,
by simulator/suitability.py.
"""

import numpy as np
import pandas as pd


def haversine_km(lat1, lon1, lat2, lon2):
    """
    Great-circle distance in km between two lat/long points (degrees).
    The one notion of distance in the system (Section 9) -- suitability.py's
    feasibility_term reuses this same function, never a second formula.
    """
    r_earth_km = 6371.0
    lat1_r, lon1_r, lat2_r, lon2_r = np.radians(lat1), np.radians(lon1), np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r_earth_km * np.arcsin(np.sqrt(a))


def zone_centroids(zones: dict) -> dict:
    return {z["zone_id"]: (z["lat"], z["long"]) for z in (zones.get("zones") or [])}


def _bridge_grants(taxonomy: dict) -> dict:
    """skill_id -> set(grants_categories), bridge skills only."""
    return {b["skill_id"]: set(b.get("grants_categories") or []) for b in (taxonomy.get("bridge_skills") or [])}


def _category_eligible(task_category, worker_declared_category, worker_tags, bridge_grants) -> bool:
    """
    Section 9 condition 2: null task category admits every worker (the
    deliberate ambiguity mechanism); otherwise a worker passes on an exact
    declared_category match, or by declaring (via the same
    declared_subskill_tags list -- never a second column) a bridge skill
    whose taxonomy.yaml grants_categories includes the task's category.
    """
    if task_category is None or (isinstance(task_category, float) and pd.isna(task_category)):
        return True
    if worker_declared_category == task_category:
        return True
    return any(task_category in bridge_grants.get(tag, ()) for tag in worker_tags)


def compute_candidate_pool(
    task: pd.Series,
    workers: pd.DataFrame,
    taxonomy: dict,
    zone_centroids: dict,
    detour_factor: float,
) -> pd.DataFrame:
    """
    W(q) for a single task (canonical-architecture.md Section 9): the subset
    of `workers` eligible for this task, using observable data only.
    """
    workers = workers.reset_index(drop=True)

    eligible = workers["joined_at"].to_numpy() <= task["posted_at"]

    task_category = task["declared_category"]
    category_present = not (task_category is None or (isinstance(task_category, float) and pd.isna(task_category)))
    if category_present:
        bridge_grants = _bridge_grants(taxonomy)
        eligible &= np.array([
            _category_eligible(task_category, declared_category, tags, bridge_grants)
            for declared_category, tags in zip(workers["declared_category"], workers["declared_subskill_tags"])
        ])

    task_lat, task_lon = zone_centroids[task["zone_id"]]
    worker_lat = np.array([zone_centroids[z][0] for z in workers["zone_id"]])
    worker_lon = np.array([zone_centroids[z][1] for z in workers["zone_id"]])
    distance_km = haversine_km(worker_lat, worker_lon, task_lat, task_lon)
    eligible &= (distance_km * detour_factor) <= workers["service_radius_km"].to_numpy()

    return workers.loc[eligible]


def compute_all_candidate_pools(
    tasks: pd.DataFrame,
    workers: pd.DataFrame,
    taxonomy: dict,
    zones: dict,
    detour_factor: float,
) -> pd.DataFrame:
    """
    W(q) for every task, as a long (task_id, worker_id) pair frame -- this
    row set IS the suitability row set at generation time (Section 9:
    "Oracle evaluation determines the candidate universe for a task by
    reading suitability.parquet's row set... that row set *is* W(q) at
    generation time by construction").
    """
    centroids = zone_centroids(zones)
    pair_task_ids = []
    pair_worker_ids = []
    for _, task in tasks.iterrows():
        pool = compute_candidate_pool(task, workers, taxonomy, centroids, detour_factor)
        pair_task_ids.extend([task["task_id"]] * len(pool))
        pair_worker_ids.extend(pool["worker_id"].tolist())
    return pd.DataFrame({"task_id": pair_task_ids, "worker_id": pair_worker_ids})
