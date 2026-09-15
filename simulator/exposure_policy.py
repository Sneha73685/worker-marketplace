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

M16 (Deterministic Event/RNG Semantics for Stateful Marketplace
Simulation): `generate_exposure` derives a FRESH `task_keyed_rng(world_seed,
EXPOSURE_SPAWN_KEY, task_id)` Generator per task rather than sharing one
Generator sequentially across tasks -- so a task's exposure draw depends
only on its own task_id, never on iteration order (see `task_keyed_rng`'s
own docstring). This is an intentional, disclosed change to realized
numeric output relative to the pre-M16 sequential-stream design; `apply_
exposure_policy` itself, and everything about the probability model
(branch-selection epsilon, the deterministic heuristic, top-N truncation,
propensity), is completely unchanged by M16.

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


def _extract_id_int(id_str: str) -> int:
    """
    Small, self-contained duplicate of `simulator.behavior_model.
    _extract_id_int` (module docstring convention: every module owning an
    RNG-construction helper duplicates it rather than importing a sibling
    module's private helper) -- identical logic: recover the integer
    suffix from a canonical "<prefix>_<digits>" id, never Python's built-in
    hashing, never object identity.
    """
    if not isinstance(id_str, str) or "_" not in id_str:
        raise ValueError(f"_extract_id_int: id_str must be '<prefix>_<digits>', got {id_str!r}")
    suffix = id_str.rsplit("_", 1)[-1]
    if not suffix.isdigit():
        raise ValueError(f"_extract_id_int: id_str must be '<prefix>_<digits>', got {id_str!r}")
    return int(suffix)


def task_keyed_rng(world_seed: int, spawn_key: tuple, task_id: str) -> np.random.Generator:
    """
    M16 (Deterministic Event/RNG Semantics for Stateful Marketplace
    Simulation): a FRESH, independent Generator for exactly one task,
    derived from `SeedSequence(entropy=world_seed, spawn_key=spawn_key +
    (task_id_int,))` -- never Python's built-in hashing, never traversal
    order.

    WHY A SINGLE PER-TASK GENERATOR SUFFICES (unlike behavior's per-
    (task,worker,stage) keying): `apply_exposure_policy` consumes AT MOST
    two draws for one task -- the branch-selection draw (`rng.random()`,
    always) and, only when the epsilon branch is taken, the full-pool
    permutation draw (`rng.permutation(...)`) -- and this internal order is
    a FIXED function of that task's own inputs, never of any OTHER task's
    processing. A single fresh Generator per task therefore already gives
    every task's exposure decision an identity independent of iteration
    order; no further per-draw-name sub-keying is needed the way behavior's
    multiple workers/stages need it (see `simulator.behavior_model.
    KeyedGenerationDrawSource`).

    Public (not `_`-prefixed): reused by `simulator.worker_capacity.
    generate_marketplace_with_capacity` for its own per-task exposure draw,
    exactly like `apply_exposure_policy`/`EXPOSURE_SPAWN_KEY`/`DEFAULT_
    POLICY_ID` already are -- consistent with this codebase's own
    established convention of importing PUBLIC symbols across simulator/
    internal modules (only PRIVATE helpers are duplicated per module).
    """
    task_id_int = _extract_id_int(task_id)
    seed_seq = np.random.SeedSequence(entropy=world_seed, spawn_key=spawn_key + (task_id_int,))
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
    Owns exactly the named exposure-randomization namespace (SeedSequence(
    world_seed, spawn_key=(7,))) -- but (M16: Deterministic Event/RNG
    Semantics) derives a FRESH `task_keyed_rng(world_seed, EXPOSURE_
    SPAWN_KEY, task_id)` Generator per task, rather than one shared stream
    threaded sequentially across `observable_tasks`' row order. This makes
    a task's exposure decision depend only on its own logical identity,
    never on iteration order or on how many draws any other task consumed
    -- see `task_keyed_rng`'s own docstring, and M16's final report for the
    disclosed, intentional change to realized numeric output this causes
    relative to the pre-M16 sequential-stream design (same distributions,
    same determinism -- not the same literal random numbers).

    Each task's candidate pool is recomputed via
    candidate_filter.compute_candidate_pool -- never a second, independently
    -maintained eligibility definition, and never hidden suitability.
    """
    _validate_epsilon(epsilon)
    _validate_top_n(top_n)

    if len(observable_tasks) == 0:
        return pd.DataFrame(columns=EXPOSURE_COLUMNS)

    centroids = zone_centroids(zones)

    frames = []
    for _, task in observable_tasks.iterrows():
        pool = compute_candidate_pool(task, observable_workers, taxonomy, centroids, detour_factor)
        rng = task_keyed_rng(world_seed, EXPOSURE_SPAWN_KEY, task["task_id"])
        frames.append(apply_exposure_policy(task, pool, taxonomy, centroids, detour_factor, epsilon, top_n, policy_id, rng))

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=EXPOSURE_COLUMNS)


# ---------------------------------------------------------------------------
# M14-B: SOFTMAX TOP-1 + DETERMINISTIC HEURISTIC FILL -- ADDITIVE ONLY.
#
# Nothing above this banner is modified by this section: `apply_exposure_
# policy`, `generate_exposure`, `compute_rank_propensity`, `EXPOSURE_SPAWN_
# KEY`, `DEFAULT_POLICY_ID` (baseline_v1) are all byte-for-byte unchanged.
# This is a SECOND, independent logging-policy family, never a replacement.
#
# DEFINITION: for task q with candidate pool W(q) (|W(q)|=m), rank the pool
# via the SAME `deterministic_heuristic_ranking` baseline_v1 itself uses
# (never re-derived, never a new scoring formula over category/distance/
# experience/etc.) to get each candidate's 1-based heuristic_rank h(w,q).
# Define the scalar score s(w,q) = -h(w,q) (rank only, nothing else). Draw
# ONE candidate as the rank-1 slot via softmax(s/T) over heuristic ranks;
# the remaining m-1 candidates fill ranks 2..m in their ORIGINAL heuristic
# order (never re-ranked, never re-sampled). This is a genuinely different
# TWO-STAGE construction from baseline_v1's own single-branch-selection
# mixture -- not "full Plackett-Luce" (only the top-1 draw is stochastic;
# the fill is a deterministic function of the draw), matching M14-A's own
# scoped design (rank-1 estimand only).
#
# EXACT MARGINAL PROPENSITY, DERIVED (never approximated, never Monte
# Carlo, never a placeholder, never a copy of the top-1 probability onto
# non-top-1 candidates): let p(k) = P(heuristic rank k is the selected
# rank-1 draw), k=1..m (`softmax_top1_probabilities`). For a candidate x
# with its own heuristic rank h:
#
#   - x IS the selected candidate (observed rank 1):
#         pi(x, r=1 | q) = p(h)
#
#   - x is NOT selected. Removing the selected candidate (heuristic rank
#     h_sel) from the original heuristic order and re-filling ranks 2..m
#     with the rest, in their original relative order, gives x's observed
#     rank as a DETERMINISTIC function of h_sel (proof: removing an
#     element ranked strictly before x shifts everyone from that point on
#     up by one slot in the "remaining" list, but the fill starts at rank
#     2 instead of 1, so the two shifts exactly cancel; removing an
#     element ranked strictly after x does not touch x's own position in
#     the "remaining" list at all, so x's fill rank is one more than its
#     position, i.e. h+1):
#
#         h_sel < h  =>  x observed at rank h        (unchanged)
#         h_sel > h  =>  x observed at rank h+1
#
#     These are the ONLY two ranks a non-selected candidate can ever be
#     observed at. Because "h_sel < h" and "h_sel > h" are mutually
#     exclusive events partitioning {1,...,m}\{h} (h_sel = h is exactly
#     "x itself was selected", covered above), the exact marginal
#     propensity of x's REALIZED observed rank is:
#
#         pi(x, r=h   | q) = P(h_sel < h) = sum_{k=1}^{h-1} p(k)
#         pi(x, r=h+1 | q) = P(h_sel > h) = sum_{k=h+1}^{m} p(k)
#
#     Edge cases verified directly from this formula: h=1 (the heuristic's
#     own top pick) can only be observed at rank 1 (if selected, pi=p(1))
#     or rank 2 (if not selected, pi=1-p(1) -- the sum-over-k<1 term is
#     the empty sum, 0, matching "x can never be observed at rank h=1
#     without being the one selected"); h=m (the heuristic's own last
#     pick) can only be observed at rank 1 or rank m (never m+1, since no
#     candidate exists beyond the pool -- the sum-over-k>m term is the
#     empty sum, 0, matching "the last-ranked candidate is never bumped
#     further back than its own original position").
#
# RNG: owns a NEW namespace, SeedSequence(world_seed, spawn_key=(9,)) --
# verified collision-free against every namespace already in use anywhere
# in this codebase before choosing it: (1) worker-hidden, (2) worker-emit,
# (3) customer-hidden, (4) customer-emit, (5) task-gen, (6) suitability,
# (7) baseline exposure (EXPOSURE_SPAWN_KEY, untouched), (8) behavior,
# (1000, task_id, worker_id, stage) replay. Exactly one categorical draw
# per task (the rank-1 selection) -- the fill step is deterministic and
# consumes no further randomness.
# ---------------------------------------------------------------------------

SOFTMAX_TOP1_POLICY_ID = "softmax_top1_heuristic_fill"

#: New, collision-free namespace -- see banner above.
SOFTMAX_TOP1_SPAWN_KEY = (9,)


def _validate_temperature(temperature) -> None:
    if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or temperature <= 0:
        raise ValueError(f"exposure_policy: temperature must be a positive number, got {temperature!r}")


def softmax_top1_probabilities(pool_size: int, temperature: float) -> np.ndarray:
    """
    `p(k)` for `k=1..pool_size`, `k` a 1-based heuristic rank: the exact
    softmax-over-heuristic-rank top-1 selection distribution,
    `p(k) = exp(-k/T) / sum_j exp(-j/T)` (banner above, "DEFINITION").
    Numerically stabilized by subtracting the max logit before
    exponentiating (a standard softmax-stability transform that leaves the
    resulting probabilities mathematically unchanged, never an
    approximation). `pool_size=1` returns `array([1.0])` exactly -- the
    sole candidate is deterministically "selected" -- mirroring `compute_
    rank_propensity`'s own documented `pool_size=1` edge case for
    baseline_v1.
    """
    if not isinstance(pool_size, (int, np.integer)) or pool_size <= 0:
        raise ValueError(f"softmax_top1_probabilities: pool_size must be a positive integer, got {pool_size!r}")
    _validate_temperature(temperature)

    ranks = np.arange(1, pool_size + 1, dtype=float)
    logits = -ranks / temperature
    shifted = logits - logits.max()
    weights = np.exp(shifted)
    return weights / weights.sum()


def _softmax_marginal_propensity(heuristic_rank: int, observed_rank: int, top1_probabilities: np.ndarray) -> float:
    """
    Exact marginal propensity of a candidate whose own heuristic rank is
    `heuristic_rank`, observed at `observed_rank`, under the two-stage
    softmax-select/heuristic-fill construction -- banner above, "EXACT
    MARGINAL PROPENSITY, DERIVED". `top1_probabilities[k-1]` is `p(k)`.
    Raises `ValueError` for any `observed_rank` other than the (at most)
    two this construction can ever produce for the given `heuristic_rank`
    -- never silently returns a wrong or approximate value for an
    unreachable combination.
    """
    m = len(top1_probabilities)
    if not (1 <= observed_rank <= m):
        raise ValueError(
            f"_softmax_marginal_propensity: observed_rank={observed_rank} is outside the valid rank range "
            f"[1, {m}] for a pool of size {m} -- rank {m + 1} does not exist in this pool"
        )
    if observed_rank == 1:
        return float(top1_probabilities[heuristic_rank - 1])
    if observed_rank == heuristic_rank:
        return float(top1_probabilities[: heuristic_rank - 1].sum())
    if observed_rank == heuristic_rank + 1:
        return float(top1_probabilities[heuristic_rank:].sum())
    raise ValueError(
        f"_softmax_marginal_propensity: heuristic_rank={heuristic_rank} (pool size {m}) cannot produce "
        f"observed_rank={observed_rank} under the two-stage softmax-select/heuristic-fill construction -- "
        f"only 1, {heuristic_rank}, or {heuristic_rank + 1} are reachable"
    )


def apply_softmax_top1_heuristic_fill_policy(
    task: pd.Series,
    candidate_workers: pd.DataFrame,
    taxonomy: dict,
    centroids: dict,
    detour_factor: float,
    temperature: float,
    top_n: int,
    rng: np.random.Generator,
    policy_id: str = SOFTMAX_TOP1_POLICY_ID,
) -> pd.DataFrame:
    """
    Apply the softmax-top1-heuristic-fill policy to one task's full
    candidate pool `candidate_workers` (assumed to already be W(q)) and
    return exposure records for the top-N SHOWN workers only:
    EXPOSURE_COLUMNS (task_id, worker_id, rank_position, propensity,
    policy_id) -- the identical schema `apply_exposure_policy` returns, so
    every downstream consumer (`evaluation.harness.ActualExposure`, etc.)
    needs no special-casing for this policy.

    One categorical draw (via `rng`, from the caller-supplied `(9,)`-
    namespace generator) selects which heuristic rank is promoted to
    rank 1; the remaining candidates fill ranks 2..m in their ORIGINAL
    `deterministic_heuristic_ranking` order (banner above). Every shown
    worker's `propensity` is the EXACT marginal (`_softmax_marginal_
    propensity`), never approximate.
    """
    _validate_top_n(top_n)
    _validate_temperature(temperature)

    n = len(candidate_workers)
    if n == 0:
        return pd.DataFrame(columns=EXPOSURE_COLUMNS)

    heuristic = deterministic_heuristic_ranking(task, candidate_workers, taxonomy, centroids, detour_factor)
    heuristic_rank_by_worker = dict(zip(heuristic["worker_id"], heuristic["heuristic_rank"]))
    worker_by_heuristic_rank = dict(zip(heuristic["heuristic_rank"], heuristic["worker_id"]))

    top1_probabilities = softmax_top1_probabilities(n, temperature)
    selected_heuristic_rank = int(rng.choice(np.arange(1, n + 1), p=top1_probabilities))
    selected_worker = worker_by_heuristic_rank[selected_heuristic_rank]

    heuristic_worker_order = heuristic["worker_id"].tolist()
    ordered_worker_ids = [selected_worker] + [w for w in heuristic_worker_order if w != selected_worker]

    n_shown = min(top_n, n)
    shown = ordered_worker_ids[:n_shown]
    rank_positions = list(range(1, n_shown + 1))
    propensities = [
        _softmax_marginal_propensity(heuristic_rank_by_worker[w], r, top1_probabilities)
        for w, r in zip(shown, rank_positions)
    ]

    return pd.DataFrame({
        "task_id": task["task_id"],
        "worker_id": shown,
        "rank_position": rank_positions,
        "propensity": propensities,
        "policy_id": policy_id,
    })


def generate_softmax_top1_exposure(
    world_seed: int,
    observable_tasks: pd.DataFrame,
    observable_workers: pd.DataFrame,
    taxonomy: dict,
    zones: dict,
    detour_factor: float,
    temperature: float,
    top_n: int,
    policy_id: str = SOFTMAX_TOP1_POLICY_ID,
) -> pd.DataFrame:
    """
    Generate softmax-top1-heuristic-fill exposure records for every task in
    `observable_tasks`, in the given row order -- mirrors `generate_
    exposure`'s own per-world orchestration exactly: one shared RNG stream
    for the whole call (`SeedSequence(world_seed, spawn_key=SOFTMAX_TOP1_
    SPAWN_KEY)`, `(9,)` -- never `EXPOSURE_SPAWN_KEY`, `(7,)`), consumed
    sequentially across tasks. Each task's candidate pool is recomputed via
    `candidate_filter.compute_candidate_pool` -- the identical, unmodified
    W(q) definition `generate_exposure` itself uses.
    """
    _validate_top_n(top_n)
    _validate_temperature(temperature)

    if len(observable_tasks) == 0:
        return pd.DataFrame(columns=EXPOSURE_COLUMNS)

    centroids = zone_centroids(zones)
    rng = _stage_rng(world_seed, SOFTMAX_TOP1_SPAWN_KEY)

    frames = []
    for _, task in observable_tasks.iterrows():
        pool = compute_candidate_pool(task, observable_workers, taxonomy, centroids, detour_factor)
        frames.append(apply_softmax_top1_heuristic_fill_policy(
            task, pool, taxonomy, centroids, detour_factor, temperature, top_n, rng, policy_id,
        ))

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=EXPOSURE_COLUMNS)


# ---------------------------------------------------------------------------
# M15: REPEATED INDEPENDENT LOGGING/EXPOSURE REALIZATIONS -- ADDITIVE ONLY.
#
# Nothing above this banner is modified: `generate_exposure` (baseline_v1,
# namespace (7,)) and `generate_softmax_top1_exposure` (namespace (9,)) are
# byte-for-byte unchanged and remain the CANONICAL realization for every
# world -- M15's own realization_id=1 delegates to them directly (see
# experiments/m15_realization_replication_experiment.py's own module
# docstring for why that delegation happens at the experiments layer, not
# here), never through the functions below.
#
# The two functions below are realization-AWARE SIBLINGS, for
# realization_id >= 2 ONLY -- they reuse `apply_exposure_policy`/`apply_
# softmax_top1_heuristic_fill_policy` per task, UNMODIFIED (no probability
# or selection logic is duplicated), and differ from `generate_exposure`/
# `generate_softmax_top1_exposure` in exactly one respect: which RNG
# namespace supplies the draws.
#
# NEW NAMESPACES: `(10,)` (baseline replication) and `(11,)` (softmax
# replication), each additionally keyed by `realization_id` --
# `spawn_key=(10, realization_id)` / `(11, realization_id)`. Verified
# collision-free against every namespace already in use anywhere in this
# codebase: (1)-(6) hidden-state/task generation, (7) baseline_v1 exposure
# (untouched), (8) behavior (untouched), (9) softmax exposure (untouched),
# (1000, task_id, worker_id, stage) replay (untouched). Calling either
# function with realization_id=2..10 for a fixed world_seed produces a
# DETERMINISTIC, INDEPENDENT stream per realization_id (a fresh
# `SeedSequence` per call, never a shared cursor); calling with the SAME
# `(world_seed, realization_id)` twice reproduces the identical exposure
# realization exactly.
# ---------------------------------------------------------------------------

#: New, collision-free namespace for baseline_v1 EXPOSURE replication
#: (realization_id >= 2 only -- realization_id == 1 must use `generate_
#: exposure` itself, unmodified, for canonical M14-B continuity).
BASELINE_EXPOSURE_REPLICATION_SPAWN_KEY = (10,)

#: New, collision-free namespace for softmax_top1_heuristic_fill EXPOSURE
#: replication (realization_id >= 2 only -- realization_id == 1 must use
#: `generate_softmax_top1_exposure` itself, unmodified).
SOFTMAX_EXPOSURE_REPLICATION_SPAWN_KEY = (11,)


def _validate_realization_id(realization_id) -> None:
    if not isinstance(realization_id, int) or isinstance(realization_id, bool) or realization_id < 2:
        raise ValueError(
            f"exposure_policy: realization_id must be an integer >= 2 for a replication-namespace "
            f"call (realization_id == 1 must use the canonical, unmodified generation function "
            f"directly), got {realization_id!r}"
        )


def generate_exposure_realization(
    world_seed: int,
    realization_id: int,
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
    Realization-aware sibling of `generate_exposure` -- IDENTICAL contract
    and return shape (`EXPOSURE_COLUMNS`), differing only in RNG source:
    `SeedSequence(world_seed, spawn_key=BASELINE_EXPOSURE_REPLICATION_
    SPAWN_KEY + (realization_id,))` instead of `EXPOSURE_SPAWN_KEY=(7,)`.
    `policy_id` still defaults to `DEFAULT_POLICY_ID` ("baseline_v1") --
    this is the SAME logging-policy FORM, a different stochastic
    realization of it, never a new logging policy. Only for
    `realization_id >= 2`; raises `ValueError` otherwise (module banner).
    """
    _validate_realization_id(realization_id)
    _validate_epsilon(epsilon)
    _validate_top_n(top_n)

    if len(observable_tasks) == 0:
        return pd.DataFrame(columns=EXPOSURE_COLUMNS)

    centroids = zone_centroids(zones)
    rng = _stage_rng(world_seed, BASELINE_EXPOSURE_REPLICATION_SPAWN_KEY + (realization_id,))

    frames = []
    for _, task in observable_tasks.iterrows():
        pool = compute_candidate_pool(task, observable_workers, taxonomy, centroids, detour_factor)
        frames.append(apply_exposure_policy(task, pool, taxonomy, centroids, detour_factor, epsilon, top_n, policy_id, rng))

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=EXPOSURE_COLUMNS)


def generate_softmax_top1_exposure_realization(
    world_seed: int,
    realization_id: int,
    observable_tasks: pd.DataFrame,
    observable_workers: pd.DataFrame,
    taxonomy: dict,
    zones: dict,
    detour_factor: float,
    temperature: float,
    top_n: int,
    policy_id: str = SOFTMAX_TOP1_POLICY_ID,
) -> pd.DataFrame:
    """
    Realization-aware sibling of `generate_softmax_top1_exposure` --
    IDENTICAL contract and return shape, differing only in RNG source:
    `SeedSequence(world_seed, spawn_key=SOFTMAX_EXPOSURE_REPLICATION_
    SPAWN_KEY + (realization_id,))` instead of `SOFTMAX_TOP1_SPAWN_KEY=
    (9,)`. `temperature` must still be supplied by the caller unchanged
    (M15 never derives a new temperature -- see experiments/m15_
    realization_replication_experiment.py). Only for `realization_id >=
    2`; raises `ValueError` otherwise (module banner).
    """
    _validate_realization_id(realization_id)
    _validate_top_n(top_n)
    _validate_temperature(temperature)

    if len(observable_tasks) == 0:
        return pd.DataFrame(columns=EXPOSURE_COLUMNS)

    centroids = zone_centroids(zones)
    rng = _stage_rng(world_seed, SOFTMAX_EXPOSURE_REPLICATION_SPAWN_KEY + (realization_id,))

    frames = []
    for _, task in observable_tasks.iterrows():
        pool = compute_candidate_pool(task, observable_workers, taxonomy, centroids, detour_factor)
        frames.append(apply_softmax_top1_heuristic_fill_policy(
            task, pool, taxonomy, centroids, detour_factor, temperature, top_n, rng, policy_id,
        ))

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=EXPOSURE_COLUMNS)
