"""
simulator/exposure_policy.py

The baseline exposure policy (canonical-architecture.md Sections 11-12): an
epsilon-mixture policy over a task's full observable candidate pool W(q) --
NOT a ranking model. With probability (1 - epsilon), rank the ENTIRE pool by
a fixed, non-configurable, observable-only heuristic (category-match then
distance, tie-broken by worker_id ascending); with probability epsilon,
generate a uniformly random permutation of the ENTIRE pool. Either way, only
the top-N (`top_n`) is "shown," and each shown worker's EXACT rank-propensity
is logged -- never a top-N-normalized or marginal-inclusion probability
(Section 12):

    pi(w, r | q) = (1 - epsilon) * 1[r == heuristic_rank(w, q)] + epsilon / |W(q)|

This module consumes the observable candidate pool from
simulator.candidate_filter (never recomputes hidden suitability, never reads
hidden state) -- the only simulator-internal dependency it takes. Nothing
outside simulator/ may import this module (canonical-architecture.md
Section 4) -- enforced by tests/test_no_leakage_imports.py.

RNG: the exposure-randomization stage owns exactly one named namespace
(Section 26): SeedSequence(world_seed, spawn_key=(7,)). The deterministic
heuristic branch (deterministic_heuristic_ranking) takes no RNG parameter at
all -- structurally incapable of consuming randomness -- so only the
per-task branch-selection draw and, when the random branch is taken, the
full-pool permutation draw ever touch this stream.

`policy_id` is explicitly NOT a world-config YAML knob (canonical-
architecture.md Section 12: "the versioned policy_id (pinning the
heuristic-score formula, which is fixed by code/policy version, not a YAML
knob)") -- it is a code-level constant here (DEFAULT_POLICY_ID), passed
through as a plain string parameter, versioned only if this module's
heuristic formula or epsilon's role ever changes definition. epsilon
(baseline_policy_epsilon) and top_n (exposure_top_n) ARE existing world-
config fields, already validated in simulator/config_loader.py -- this
module re-validates them at the function-API level too, since these
functions are a general-purpose API usable outside the config-driven
world-build path.

PROVISIONAL CALIBRATION CHOICE (canonical-architecture.md Section 32 -- not
fixed by the architecture, which specifies only "category-match + distance"
as the heuristic's two inputs):
  - category_match_score in {1.0 (exact declared_category match or null
    task category -- a no-op tie), 0.5 (bridge-skill-granted eligibility)}.
    0.0 (mismatch) is structurally unreachable here since every candidate in
    the input pool has already passed candidate_filter's eligibility check;
    kept only so the scoring function is total, not partial.

Distance is NOT a calibration choice: it is haversine_km(worker_zone,
task_zone) * detour_factor -- the exact same numerator candidate_filter's
W(q) eligibility test and suitability.py's feasibility_term both use
(Section 9's "exactly one notion of distance in the system"), never the
service-radius-normalized distance_ratio B1's own feature will later use.

NOT part of this milestone's scope, deliberately: this module does not
persist an exposure/interaction table and is not called from
world_builder.py. canonical-architecture.md's only persisted table covering
this information (`interactions.parquet`) also carries funnel_depth,
booking_outcome, and timestamp fields that only exist once the behavior
cascade (Section 13, simulator/behavior_model.py -- still M2+, not this
milestone) has run; persisting a second, non-canonical "exposure-only" table
now would invent schema the frozen architecture doesn't define. This module
is a complete, independently testable API, ready to be called by
world_builder.py once the cascade exists to complete the Interaction row.
"""

import numpy as np
import pandas as pd

from simulator.candidate_filter import compute_candidate_pool, haversine_km, zone_centroids

# Named RNG namespace for exposure-policy randomization (canonical-
# architecture.md Section 26): SeedSequence(world_seed, spawn_key=(7,)) --
# independent of every other generation-stage namespace (1)-(6), (8).
EXPOSURE_SPAWN_KEY = (7,)

# canonical-architecture.md Section 11's own example policy_id. Bumped only
# if this module's heuristic formula or epsilon's role changes definition.
DEFAULT_POLICY_ID = "baseline_v1"

EXPOSURE_COLUMNS = ("task_id", "worker_id", "rank_position", "propensity", "policy_id")


def _stage_rng(world_seed: int, spawn_key: tuple) -> np.random.Generator:
    seed_seq = np.random.SeedSequence(entropy=world_seed, spawn_key=spawn_key)
    return np.random.default_rng(seed_seq)


def _validate_epsilon(epsilon) -> None:
    if not isinstance(epsilon, (int, float)) or isinstance(epsilon, bool) or not (0 < epsilon <= 1):
        raise ValueError(f"exposure_policy: epsilon must satisfy 0 < epsilon <= 1, got {epsilon!r}")


def _validate_top_n(top_n) -> None:
    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
        raise ValueError(f"exposure_policy: top_n must be an integer >= 1, got {top_n!r}")


def _bridge_grants(taxonomy: dict) -> dict:
    """skill_id -> set(grants_categories), bridge skills only. Mirrors
    candidate_filter._bridge_grants -- a small, self-contained duplicate
    rather than importing another module's private helper."""
    return {b["skill_id"]: set(b.get("grants_categories") or []) for b in (taxonomy.get("bridge_skills") or [])}


def _category_match_score(task_category, worker_declared_category, worker_tags, bridge_grants) -> float:
    """
    Graded category-match component of the heuristic (see module docstring's
    PROVISIONAL CALIBRATION CHOICES). Every worker passed here has already
    cleared candidate_filter's eligibility check, so 0.0 (mismatch) is
    unreachable in practice -- kept only for a total, defensively-correct
    function.
    """
    if task_category is None or (isinstance(task_category, float) and pd.isna(task_category)):
        return 1.0
    if worker_declared_category == task_category:
        return 1.0
    if any(task_category in bridge_grants.get(tag, ()) for tag in worker_tags):
        return 0.5
    return 0.0


def deterministic_heuristic_ranking(
    task: pd.Series,
    candidate_workers: pd.DataFrame,
    taxonomy: dict,
    centroids: dict,
    detour_factor: float,
) -> pd.DataFrame:
    """
    The deterministic branch's full ranking of `candidate_workers` (assumed
    to already be W(q) -- this function does not itself apply eligibility
    filtering): category match descending, distance ascending, worker_id
    ascending as the final tie-break (canonical-architecture.md Section 11).
    Pure -- no RNG parameter, structurally incapable of consuming
    randomness. Ranks the ENTIRE input pool, not a truncated top-N.

    The distance quantity is `haversine_km(worker_zone, task_zone) *
    detour_factor` -- the exact same numerator candidate_filter's W(q)
    eligibility test and suitability.py's feasibility_term both use
    (canonical-architecture.md Section 9: "the same distance definition
    reused... so there is exactly one notion of distance in the system").
    detour_factor is constant within a task, so multiplying by it never
    changes the relative ordering among candidates -- this is a semantic
    consistency correction, not an ordering change.

    Returns a DataFrame with worker_id, heuristic_rank (1-indexed),
    category_match_score, distance_km (already detour-scaled) -- sorted
    ascending by heuristic_rank.
    """
    candidate_workers = candidate_workers.reset_index(drop=True)
    n = len(candidate_workers)
    if n == 0:
        return pd.DataFrame(columns=["worker_id", "heuristic_rank", "category_match_score", "distance_km"])

    task_category = task["declared_category"]
    bridge_grants = _bridge_grants(taxonomy)
    category_match_score = np.array([
        _category_match_score(task_category, declared_category, tags, bridge_grants)
        for declared_category, tags in zip(candidate_workers["declared_category"], candidate_workers["declared_subskill_tags"])
    ])

    task_lat, task_lon = centroids[task["zone_id"]]
    worker_lat = np.array([centroids[z][0] for z in candidate_workers["zone_id"]])
    worker_lon = np.array([centroids[z][1] for z in candidate_workers["zone_id"]])
    distance_km = haversine_km(worker_lat, worker_lon, task_lat, task_lon) * detour_factor

    ranking = pd.DataFrame({
        "worker_id": candidate_workers["worker_id"].to_numpy(),
        "category_match_score": category_match_score,
        "distance_km": distance_km,
    })
    ranking = ranking.sort_values(
        by=["category_match_score", "distance_km", "worker_id"],
        ascending=[False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranking["heuristic_rank"] = np.arange(1, len(ranking) + 1)
    return ranking[["worker_id", "heuristic_rank", "category_match_score", "distance_km"]]


def compute_rank_propensity(
    observed_rank: int,
    worker_heuristic_rank: int,
    epsilon: float,
    pool_size: int,
) -> float:
    """
    The exact epsilon-mixture rank propensity (canonical-architecture.md
    Section 12) for a worker whose OWN deterministic heuristic rank is
    `worker_heuristic_rank`, evaluated at the rank `observed_rank` it was
    actually logged at:

        pi(w, r | q) = (1 - epsilon) * 1[r == heuristic_rank(w,q)] + epsilon / |W(q)|

    Always uses the full candidate-pool size (`pool_size`), never a top-N-
    truncated count -- so |W(q)|=1 always yields pi=1.0 regardless of
    epsilon: (1-epsilon)*1 + epsilon/1 == 1.
    """
    if pool_size <= 0:
        raise ValueError("compute_rank_propensity: pool_size must be positive")
    indicator = 1.0 if observed_rank == worker_heuristic_rank else 0.0
    return (1.0 - epsilon) * indicator + epsilon / pool_size


def apply_exposure_policy(
    task: pd.Series,
    candidate_workers: pd.DataFrame,
    taxonomy: dict,
    centroids: dict,
    detour_factor: float,
    epsilon: float,
    top_n: int,
    policy_id: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """
    Apply the epsilon-mixture exposure policy to one task's full candidate
    pool `candidate_workers` (assumed to already be W(q)) and return exposure
    records for the top-N SHOWN workers only: EXPOSURE_COLUMNS
    (task_id, worker_id, rank_position, propensity, policy_id).

    One branch-selection draw decides, for this task, whether the ENTIRE
    pool is ordered deterministically or via a uniformly random permutation
    of the ENTIRE pool -- never sampled/decided per worker, and the random
    branch always permutes the full pool before any top-N truncation
    (canonical-architecture.md Section 11). Propensity is always computed
    against the full pool size, never a top-N-restricted count (Section 12).

    `rng` is consumed only by the branch-selection draw and, when the random
    branch is taken, the full-pool permutation -- the deterministic branch
    (deterministic_heuristic_ranking) never touches it. An empty pool
    consumes no RNG at all and returns an empty (but correctly-columned)
    result rather than failing.
    """
    _validate_epsilon(epsilon)
    _validate_top_n(top_n)

    n = len(candidate_workers)
    if n == 0:
        return pd.DataFrame(columns=EXPOSURE_COLUMNS)

    ranking = deterministic_heuristic_ranking(task, candidate_workers, taxonomy, centroids, detour_factor)
    heuristic_rank_by_worker = dict(zip(ranking["worker_id"], ranking["heuristic_rank"]))

    if rng.random() < epsilon:
        shown_order = rng.permutation(candidate_workers["worker_id"].to_numpy()).tolist()
    else:
        shown_order = ranking["worker_id"].tolist()

    n_shown = min(top_n, n)
    shown = shown_order[:n_shown]
    rank_positions = list(range(1, n_shown + 1))
    propensities = [
        compute_rank_propensity(r, heuristic_rank_by_worker[w], epsilon, n)
        for r, w in zip(rank_positions, shown)
    ]

    return pd.DataFrame({
        "task_id": task["task_id"],
        "worker_id": shown,
        "rank_position": rank_positions,
        "propensity": propensities,
        "policy_id": policy_id,
    })


def generate_exposure(
    world_seed: int,
    observable_tasks: pd.DataFrame,
    observable_workers: pd.DataFrame,
    taxonomy: dict,
    zones: dict,
    detour_factor: float,
    epsilon: float,
    top_n: int,
    policy_id: str = DEFAULT_POLICY_ID,
) -> pd.DataFrame:
    """
    Generate exposure records for every task in `observable_tasks`, in the
    given row order, against `observable_workers` (never hidden state).
    Owns exactly one exposure-randomization RNG stream for the whole call
    (SeedSequence(world_seed, spawn_key=(7,))), consumed sequentially across
    tasks -- the same "one stage, one owned stream" discipline every other
    generation stage follows (canonical-architecture.md Section 26).

    Each task's candidate pool is recomputed via
    candidate_filter.compute_candidate_pool -- never a second, independently
    -maintained eligibility definition, and never hidden suitability.
    """
    _validate_epsilon(epsilon)
    _validate_top_n(top_n)

    if len(observable_tasks) == 0:
        return pd.DataFrame(columns=EXPOSURE_COLUMNS)

    centroids = zone_centroids(zones)
    rng = _stage_rng(world_seed, EXPOSURE_SPAWN_KEY)

    frames = []
    for _, task in observable_tasks.iterrows():
        pool = compute_candidate_pool(task, observable_workers, taxonomy, centroids, detour_factor)
        frames.append(apply_exposure_policy(task, pool, taxonomy, centroids, detour_factor, epsilon, top_n, policy_id, rng))

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=EXPOSURE_COLUMNS)
