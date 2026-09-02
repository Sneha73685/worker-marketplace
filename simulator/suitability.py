"""
simulator/suitability.py

Computes hidden ground-truth suitability S(w,q) (canonical-architecture.md
Section 10) for every (task_id, worker_id) pair in a task's full candidate
pool W(q) (Section 9) -- never for ineligible workers, never for the whole
worker population. Reads hidden worker/task state (only hidden_state.py and
this module may) and observable worker/task/config data; calls
candidate_filter.compute_all_candidate_pools to determine W(q). Computed
only from world_builder.py, stored only in suitability.parquet.

Nothing outside simulator/ may import this module (canonical-architecture.md
Section 4) -- enforced by tests/test_no_leakage_imports.py. S is never a
feature: unreachable from features/models by the import-boundary test.

Literal component formulas/weights are a CALIBRATION decision
(canonical-architecture.md Section 32), not fixed by the architecture --
every constant below is explicitly provisional; see the module-level report
in the M2-scope implementation summary for the full list.
"""

import numpy as np
import pandas as pd

from simulator.candidate_filter import compute_all_candidate_pools, haversine_km, zone_centroids

# Named RNG namespace for suitability noise (canonical-architecture.md
# Section 26): SeedSequence(world_seed, spawn_key=(6,)) -- independent of
# every generation-stage namespace (1)-(5).
SUITABILITY_NOISE_SPAWN_KEY = (6,)

SUITABILITY_COLUMNS = (
    "task_id",
    "worker_id",
    "world_id",
    "S",
    "specialization_match_term",
    "competence_term",
    "reliability_term",
    "feasibility_term",
    "price_fit_term",
    "noise_term",
)

# PROVISIONAL CALIBRATION CHOICES (canonical-architecture.md Section 32: the
# literal S(w,q) component formulas/weights are explicitly left open).
#
# specialization_match_term = cosine_similarity(true_spec_vec, true_req_vec)
#   ** (1 + DIFFICULTY_EXPONENT_SCALE * true_difficulty) -- cosine keeps the
#   raw match bounded [0,1] (both vectors are non-negative Dirichlet draws);
#   raising it to a difficulty-scaled exponent >= 1 is the "specialization
#   match is difficulty-scaled" requirement: at difficulty=0 the raw match
#   passes through unchanged, at difficulty=1 an imperfect match is punished
#   more severely, while a perfect match (=1) is unaffected at any exponent.
DIFFICULTY_EXPONENT_SCALE = 2.0

# competence_term = true_competence, reliability_term = true_reliability,
# used directly -- both are already bounded [0,1] hidden traits (M1-A); no
# further transformation is architecturally implied.

# feasibility_term = 1 - (distance_km * detour_factor / service_radius_km),
# clipped to [0,1] -- reuses the exact same distance/detour/radius
# computation as candidate_filter.py's W(q) boundary (item 6), turning its
# boolean threshold into a continuous margin: 1.0 at zero distance, ->0 as
# the candidate approaches the W(q) boundary it is, by construction, always
# inside.

# price_fit_term: when task.budget is present, clip(budget / declared_price,
# 0, 1) -- 1.0 whenever the worker's price is at or under budget (capped,
# not further rewarded for being far cheaper), decaying as declared_price
# exceeds budget. When budget is null (Section 9's deliberate ambiguity
# mechanism, mirrored here), NO_BUDGET_PRICE_FIT is used: absence of a
# stated budget is treated as "no price information to penalize against,"
# not as a proxy for hidden difficulty.
NO_BUDGET_PRICE_FIT = 1.0

# S = mean(five components) + noise_term -- equal weights (0.2 each) are the
# simplest defensible combination absent an architecturally-specified
# weighting; noise_term ~ Normal(0, NOISE_STD), drawn only from the (6,)
# namespace.
COMPONENT_WEIGHTS = {
    "specialization_match_term": 0.2,
    "competence_term": 0.2,
    "reliability_term": 0.2,
    "feasibility_term": 0.2,
    "price_fit_term": 0.2,
}
NOISE_STD = 0.05


def _stage_rng(world_seed: int, spawn_key: tuple) -> np.random.Generator:
    seed_seq = np.random.SeedSequence(entropy=world_seed, spawn_key=spawn_key)
    return np.random.default_rng(seed_seq)


def _specialization_match_term(spec_vec, req_vec, difficulty: float) -> float:
    spec = np.asarray(spec_vec, dtype=float)
    req = np.asarray(req_vec, dtype=float)
    denom = np.linalg.norm(spec) * np.linalg.norm(req)
    raw = float(np.dot(spec, req) / denom) if denom > 0 else 0.0
    raw = min(max(raw, 0.0), 1.0)
    exponent = 1.0 + DIFFICULTY_EXPONENT_SCALE * difficulty
    return raw ** exponent


def _feasibility_term(distance_km: float, detour_factor: float, service_radius_km: float) -> float:
    term = 1.0 - (distance_km * detour_factor / service_radius_km)
    return min(max(term, 0.0), 1.0)


def _price_fit_term(declared_price: float, budget) -> float:
    if budget is None or (isinstance(budget, float) and np.isnan(budget)):
        return NO_BUDGET_PRICE_FIT
    if declared_price <= 0:
        return NO_BUDGET_PRICE_FIT
    return min(max(budget / declared_price, 0.0), 1.0)


def compute_suitability(
    world_seed: int,
    world_id: str,
    hidden_workers: pd.DataFrame,
    observable_workers: pd.DataFrame,
    hidden_tasks: pd.DataFrame,
    observable_tasks: pd.DataFrame,
    taxonomy: dict,
    zones: dict,
    detour_factor: float,
) -> pd.DataFrame:
    """
    Compute S(w,q) for exactly the (task_id, worker_id) pairs in W(q) --
    obtained via candidate_filter.compute_all_candidate_pools, never a
    task x full-worker-population cross product. Returns a DataFrame with
    exactly SUITABILITY_COLUMNS.
    """
    pairs = compute_all_candidate_pools(observable_tasks, observable_workers, taxonomy, zones, detour_factor)
    if len(pairs) == 0:
        return pd.DataFrame(columns=SUITABILITY_COLUMNS)

    hidden_workers_idx = hidden_workers.set_index("worker_id")
    hidden_tasks_idx = hidden_tasks.set_index("task_id")
    observable_workers_idx = observable_workers.set_index("worker_id")
    observable_tasks_idx = observable_tasks.set_index("task_id")
    centroids = zone_centroids(zones)

    noise_rng = _stage_rng(world_seed, SUITABILITY_NOISE_SPAWN_KEY)
    noise_term = noise_rng.normal(0.0, NOISE_STD, size=len(pairs))

    n = len(pairs)
    specialization_match_term = np.empty(n)
    competence_term = np.empty(n)
    reliability_term = np.empty(n)
    feasibility_term = np.empty(n)
    price_fit_term = np.empty(n)

    for i, (task_id, worker_id) in enumerate(zip(pairs["task_id"], pairs["worker_id"])):
        hw = hidden_workers_idx.loc[worker_id]
        ht = hidden_tasks_idx.loc[task_id]
        ow = observable_workers_idx.loc[worker_id]
        ot = observable_tasks_idx.loc[task_id]

        specialization_match_term[i] = _specialization_match_term(
            hw["true_specialization_vector"], ht["true_requirement_vector"], ht["true_difficulty"]
        )
        competence_term[i] = hw["true_competence"]
        reliability_term[i] = hw["true_reliability"]

        worker_lat, worker_lon = centroids[ow["zone_id"]]
        task_lat, task_lon = centroids[ot["zone_id"]]
        distance_km = haversine_km(worker_lat, worker_lon, task_lat, task_lon)
        feasibility_term[i] = _feasibility_term(distance_km, detour_factor, ow["service_radius_km"])

        price_fit_term[i] = _price_fit_term(ow["declared_price"], ot["budget"])

    S = (
        COMPONENT_WEIGHTS["specialization_match_term"] * specialization_match_term
        + COMPONENT_WEIGHTS["competence_term"] * competence_term
        + COMPONENT_WEIGHTS["reliability_term"] * reliability_term
        + COMPONENT_WEIGHTS["feasibility_term"] * feasibility_term
        + COMPONENT_WEIGHTS["price_fit_term"] * price_fit_term
        + noise_term
    )

    return pd.DataFrame({
        "task_id": pairs["task_id"].to_numpy(),
        "worker_id": pairs["worker_id"].to_numpy(),
        "world_id": world_id,
        "S": S,
        "specialization_match_term": specialization_match_term,
        "competence_term": competence_term,
        "reliability_term": reliability_term,
        "feasibility_term": feasibility_term,
        "price_fit_term": price_fit_term,
        "noise_term": noise_term,
    })
