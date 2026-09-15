"""
features/point_in_time.py

The single shared point-in-time aggregation engine (canonical-architecture.md
Section 14): every interaction-derived feature and its smoothing prior,
computed as a function of an explicit `as_of` timestamp (always the scored
task's own `posted_at`), filtering `interactions` strictly to rows before it
(Section 19: "use only interactions rows with posted_at < t ... never any
row from q itself, never anything at or after t").

MODULE SCOPE, EXPANDED (Milestone A design decision, not a canonical
mandate -- see the B0/B1 Design Resolution Pass): this module also hosts
the six B0/B1 STATIC and TASK-WORKER-MATCHING features (`distance_ratio`,
`category_match`, `lexical_overlap`, `years_experience`, `price_fit`,
`verification_flag`). None of these six take an `as_of` argument and none
of them read `interactions` at all -- they are point-in-time-safe BY
CONSTRUCTION (every source field involved is static per task/worker, so
there is no temporal leakage surface to actively filter), not by any
`as_of`-filtering mechanism like `smoothed_reputation`'s. Placing them here
rather than in a new module is a deliberate choice to avoid adding a file
the frozen repository tree (Section 3) does not name, for six small
functions with no natural home elsewhere among the four existing
`features/` files -- not a claim that they are conceptually "point-in-time"
in the temporal sense `smoothed_reputation` is. `price_fit` is the one
exception with any fitted-state dependency at all, and that dependency is
a SPLIT-FITTED statistic (Section 19's other named category, distinct from
point-in-time statistics), fitted once in `features/feature_sets.py` and
passed into `price_fit` here as an explicit, already-frozen argument -- this
module never inspects `split.parquet` or any split label itself, for any
feature, ever.

PURE, EXPLICIT-INPUT DESIGN: this module performs NO file I/O of any kind --
no `pd.read_parquet`, no path/store access. `simulator.persistence` is
forbidden to `features/` (enforced by tests/test_no_leakage_imports.py,
`SIMULATOR_INTERNALS` includes `simulator.persistence`), and even where a
package isn't mechanically forbidden, the architecture's own data-flow
(experiments/ loads observable parquet tables, then calls into features/)
means this module simply never needs to read anything itself -- every
function here takes already-loaded observable DataFrames as plain
arguments, exactly like `simulator.behavior_model.run_cascade` and
`simulator.replay.replay_funnel` already do for the simulator side of the
codebase.

`interactions.parquet` does NOT carry `posted_at` (that's a `tasks.parquet`
column, Section 5) -- every function below OWNS the join against
`tasks[["task_id", "posted_at"]]` internally, rather than trusting a caller
to have pre-joined it correctly. This closes off a leakage-shaped footgun
at the API level: there is no way to call a function here with an
incorrectly-joined frame that silently skips the `as_of` filter.

TEMPORAL RULE, STRICT: an interaction contributes to a feature at
`as_of=t` only when its OWNING TASK's `posted_at < t` -- strictly less
than, never `<=`, never a split boundary, never "now," never a global
dataset cutoff. The cutoff is always the owning task's `posted_at`, never
`completed_at`/`booked_at`/the rating's own timestamp -- an earlier task
whose completion happens to finish late (after some other task's `as_of`)
still counts, because what matters is when the customer POSTED the task
that produced this interaction, not when the interaction's outcome chain
eventually resolved.

Split-independence follows for free from this rule: `as_of` is anchored to
each scored task's own `posted_at`, never to `split.parquet`'s
train/val/test boundaries (Section 20) -- this module never reads or
accepts a split label at all, so there is no code path by which split
assignment could influence a computed value.

FORBIDDEN AS A FEATURE SOURCE (Section 19, restated for this module
specifically): `rank_position`, `policy_id`, any hidden-state or
suitability field, and any interaction timestamped at or after the scored
task. None of these are read by any function here -- `smoothed_reputation`
below reads exactly `interactions.worker_id`, `interactions.booking_outcome`,
`interactions.rating`, and `tasks.posted_at` (joined by `task_id`).

PROVISIONAL CALIBRATION CHOICE (canonical-architecture.md Section 32 names
"the category-level smoothing constants" among the behavior/feature
numeric values explicitly left open for implementation -- Section 15's own
table entry for `smoothed_reputation` specifies only the SHAPE, "shrinkage
toward as_of-filtered global prior," not a literal formula or numeric
strength): `smoothed_reputation` uses a standard Bayesian/Laplace shrinkage
estimator --

    smoothed_reputation(w, t) = (sum_ratings(w, t) + k * global_prior(t))
                                 / (n_ratings(w, t) + k)

-- with `k = SHRINKAGE_PRIOR_STRENGTH` a fixed pseudo-count (how many
"phantom" average-rated completions a brand-new worker is implicitly
credited with), mirroring the same "simple, interpretable, round base-10
constant" discipline already used elsewhere in this codebase (e.g.
hidden_state.CUSTOMER_TRAIT_CONCENTRATION,
behavior_model.MAX_COMPARISON_CANDIDATES). This formula is well-defined at
n=0 WITHOUT a special-case branch: substituting n=0, sum=0 collapses
algebraically to exactly `global_prior(t)` -- the same "no special-casing,
the required behavior falls out of the shape itself" discipline
behavior_model.py's own probability functions already follow.

`global_prior(t)` itself is computed only from eligible (completed,
as_of-filtered) ratings across ALL workers -- never an unconditional
full-dataset mean, which would leak future information into an early
task's prior (Section 19). `GLOBAL_PRIOR_FALLBACK` (the scale midpoint, 3.0
on the canonical 1-5 rating scale, Section 5) is used only in the
degenerate case where there are zero eligible ratings anywhere in the
supplied data as of `t` -- a model-agnostic, leakage-safe default that does
not depend on knowing anything about the hidden rating-generation
calibration (behavior_model.RATING_BASE is explicitly NOT reused here --
features/ must never depend on a value that only exists to calibrate the
hidden generative process).
"""

import re

import numpy as np
import pandas as pd

_LEXICAL_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

# PROVISIONAL CALIBRATION CHOICE (see module docstring): pseudo-count
# strength of the shrinkage-toward-global-prior estimator.
SHRINKAGE_PRIOR_STRENGTH = 10.0

# PROVISIONAL CALIBRATION CHOICE (see module docstring): fallback prior when
# there are zero eligible ratings anywhere as of `t` -- the rating scale's
# own midpoint (Section 5: rating is an int 1-5), not derived from any
# hidden generative-process constant.
GLOBAL_PRIOR_FALLBACK = 3.0

# PROVISIONAL CALIBRATION CHOICE (M10-lite, mirrors GLOBAL_PRIOR_FALLBACK's
# own justification exactly): fallback prior for `completion_rate`/
# `contact_booking_conversion` when there are zero eligible historical
# bookings/contacts anywhere as of `t` -- the midpoint of the [0, 1] rate
# scale those two features live on, not derived from any hidden
# generative-process constant (in particular, never `behavior_model.py`'s
# own calibration constants, for the identical reason `GLOBAL_PRIOR_
# FALLBACK` above is never derived from `behavior_model.RATING_BASE`).
RATE_PRIOR_FALLBACK = 0.5


def _eligible_past_interactions(
    interactions: pd.DataFrame,
    tasks: pd.DataFrame,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    """
    The single shared point-in-time join+filter step EVERY history-based
    feature in this module builds on (Section 19: "use only interactions
    rows with posted_at < t"): `interactions` joined to
    `tasks[["task_id", "posted_at"]]` (owned here, never trusted to a
    caller), filtered to strictly `posted_at < as_of`. Unlike
    `_eligible_completed_ratings` (which additionally requires
    `booking_outcome == "completed"` for its own rating-specific purpose),
    this helper applies NO outcome filter -- it returns every column
    `interactions` already carries, plus the joined `posted_at`, so a
    caller can apply whatever outcome/funnel_depth condition its own
    feature needs (`completion_rate`/`contact_booking_conversion` below;
    `_eligible_completed_ratings` also now builds on this exact helper,
    rather than duplicating the join).

    TEMPORAL RULE, STRICT (module docstring, unchanged): the cutoff is
    always the owning task's OWN `posted_at`, never `contacted_at`/
    `booked_at`/`completed_at`/the interaction's own outcome timestamp --
    an interaction whose outcome chain resolves late still counts as
    eligible as of `t` if its owning task was posted before `t`, for the
    identical reason `smoothed_reputation` already treats a late-
    completing early task as eligible (module docstring, "TEMPORAL RULE,
    STRICT").
    """
    return interactions.merge(
        tasks[["task_id", "posted_at"]], on="task_id", how="left",
    ).loc[lambda df: df["posted_at"] < as_of]


def _eligible_completed_ratings(
    interactions: pd.DataFrame,
    tasks: pd.DataFrame,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    """
    `smoothed_reputation`'s own eligible population: `_eligible_past_
    interactions` (the shared join+temporal-filter step), additionally
    restricted to `booking_outcome == "completed"` (the only rows with a
    populated `rating`, Section 5). Returns just the two columns
    downstream aggregation needs: `worker_id`, `rating`.
    """
    eligible = _eligible_past_interactions(interactions, tasks, as_of)
    return eligible.loc[eligible["booking_outcome"] == "completed", ["worker_id", "rating"]]


def smoothed_reputation(
    interactions: pd.DataFrame,
    tasks: pd.DataFrame,
    worker_ids,
    as_of: pd.Timestamp,
) -> pd.Series:
    """
    Canonical-architecture.md Section 15, row 7: worker reputation shrunk
    toward the as_of-filtered global prior. Vectorized -- scores every
    worker in `worker_ids` (a candidate set for one task) in one call, using
    exactly the SAME `as_of`-filtered global prior for all of them (Section
    19: the prior itself is as_of-filtered, computed once, never per
    candidate).

    Parameters
    ----------
    interactions : DataFrame with at least worker_id, task_id,
        booking_outcome, rating columns (the canonical observable
        interactions schema, Section 5) -- already loaded by the caller
        (experiments/), never read from disk here.
    tasks : DataFrame with at least task_id, posted_at columns (the
        canonical observable tasks schema) -- already loaded by the caller.
        Used only to look up each interaction's OWNING task's posted_at;
        this function owns that join internally.
    worker_ids : any iterable of worker_id strings -- the candidates being
        scored for one task. May contain a worker with zero eligible prior
        completions (cold start, handled without a special case -- see
        module docstring).
    as_of : pd.Timestamp -- the scored task's own posted_at. Never a split
        boundary, never "now."

    Returns
    -------
    pd.Series indexed by worker_id (same order as `worker_ids`), named
    "smoothed_reputation".
    """
    worker_ids = list(worker_ids)
    eligible = _eligible_completed_ratings(interactions, tasks, as_of)

    if len(eligible) == 0:
        global_prior = GLOBAL_PRIOR_FALLBACK
    else:
        global_prior = float(eligible["rating"].mean())

    per_worker = eligible.groupby("worker_id")["rating"].agg(["sum", "count"])

    values = []
    for worker_id in worker_ids:
        if worker_id in per_worker.index:
            worker_sum = float(per_worker.loc[worker_id, "sum"])
            worker_count = float(per_worker.loc[worker_id, "count"])
        else:
            worker_sum = 0.0
            worker_count = 0.0
        values.append(
            (worker_sum + SHRINKAGE_PRIOR_STRENGTH * global_prior)
            / (worker_count + SHRINKAGE_PRIOR_STRENGTH)
        )

    return pd.Series(values, index=pd.Index(worker_ids, name="worker_id"), name="smoothed_reputation")


# ---------------------------------------------------------------------------
# Static / task-worker-matching features (canonical-architecture.md Section
# 15, rows 1, 2, 3, 4, 5, 6 -- B0's and the rest of B1's feature set). See
# the module docstring's "MODULE SCOPE, EXPANDED" paragraph for why these
# live here rather than in a new module, and why none of them take an
# `as_of` argument. Each duplicates a small, self-contained helper
# (`_haversine_km`, `_zone_centroids`, `_bridge_grants`) rather than
# importing simulator internals -- `features/` is forbidden from importing
# `simulator.candidate_filter` (or any other simulator module) regardless
# of how small the shared logic is; this mirrors the exact "small
# self-contained duplicate per module" convention already used three times
# over inside simulator/ (candidate_filter.py, exposure_policy.py,
# behavior_model.py each carry their own copy of these same helpers).
# ---------------------------------------------------------------------------

def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    """
    Great-circle distance in km -- the exact same formula
    simulator/candidate_filter.py's own `haversine_km` uses (Section 9: "the
    same distance definition reused as the distance_ratio feature's
    numerator, so there is exactly one notion of distance in the system").
    Independently duplicated here, never imported, per the import boundary.
    """
    r_earth_km = 6371.0
    lat1_r, lon1_r, lat2_r, lon2_r = np.radians(lat1), np.radians(lon1), np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r_earth_km * np.arcsin(np.sqrt(a))


def _zone_centroids(zones: dict) -> dict:
    """zone_id -> (lat, long), from an already-loaded zones.yaml-shaped dict
    (never read from disk here -- Section 4: features/ may read config/, but
    every function in this module receives it as a plain already-loaded
    argument, exactly like `smoothed_reputation` receives its DataFrames)."""
    return {z["zone_id"]: (z["lat"], z["long"]) for z in (zones.get("zones") or [])}


def _bridge_grants(taxonomy: dict) -> dict:
    """skill_id -> set(grants_categories), bridge skills only, from an
    already-loaded taxonomy.yaml-shaped dict."""
    return {b["skill_id"]: set(b.get("grants_categories") or []) for b in (taxonomy.get("bridge_skills") or [])}


def distance_ratio(
    workers: pd.DataFrame,
    task: pd.Series,
    worker_ids,
    zones: dict,
    detour_factor: float,
) -> pd.Series:
    """
    Canonical-architecture.md Section 15, row 1:
    haversine_km(worker_zone_centroid, task_zone_centroid) * detour_factor /
    worker.service_radius_km -- the exact same numerator as
    simulator/candidate_filter.py's W(q) eligibility test and
    suitability.py's feasibility_term (Section 9's "exactly one notion of
    distance in the system"), independently duplicated here per the import
    boundary rather than imported.

    Parameters
    ----------
    workers : DataFrame with at least worker_id, zone_id, service_radius_km.
    task : Series (a single task row) with at least zone_id -- only one
        task's zone is ever needed here, unlike smoothed_reputation, which
        needs the full tasks table to join against many historical
        interactions' owning tasks.
    worker_ids : ordered iterable of candidate worker_id strings for this
        task -- output is aligned to this exact order, never reordered.
    zones : already-loaded zones.yaml-shaped dict ({"zones": [...]})
        -- never read from disk here.
    detour_factor : float, a world-config parameter (no default -- Section
        7: world config, not a feature-layer calibration choice).

    Returns
    -------
    pd.Series indexed by worker_id (same order as `worker_ids`), named
    "distance_ratio". `service_radius_km` is schema-guaranteed positive
    (Section 5) -- no zero-division special case is needed or added.
    """
    worker_ids = list(worker_ids)
    centroids = _zone_centroids(zones)
    task_lat, task_lon = centroids[task["zone_id"]]
    workers_idx = workers.set_index("worker_id")

    values = []
    for worker_id in worker_ids:
        w = workers_idx.loc[worker_id]
        worker_lat, worker_lon = centroids[w["zone_id"]]
        distance_km = _haversine_km(worker_lat, worker_lon, task_lat, task_lon)
        values.append(distance_km * detour_factor / float(w["service_radius_km"]))

    return pd.Series(values, index=pd.Index(worker_ids, name="worker_id"), name="distance_ratio")


def category_match(
    workers: pd.DataFrame,
    task: pd.Series,
    worker_ids,
    taxonomy: dict,
) -> pd.Series:
    """
    Canonical-architecture.md Section 15, row 2: {1.0 exact match, 0.5
    bridge-skill grant, 0.0 mismatch, NaN when the task's declared_category
    is missing}.

    DELIBERATELY NOT a reuse of the existing simulator-internal
    `_category_match_score` duplicates (candidate_filter.py's eligibility
    check is boolean; exposure_policy.py's/behavior_model.py's own graded
    duplicates return 1.0, not NaN, for a null task category -- a "no-op
    tie" for THEIR purposes). The B0/B1 Design Resolution Pass identified
    this exact divergence: the MODEL FEATURE's missing-task-category value
    is genuine NaN (Section 15's own table entry), which this function
    preserves -- it is never folded to 0 or any other constant here. Section
    14: "so B1's and M3's shared features ... can never silently drift into
    two different implementations" -- category_match must be identical
    regardless of which model eventually consumes it; a model-local
    NaN-to-constant fold (if any model needs one) is that model's own
    concern, never this function's.

    Parameters
    ----------
    workers : DataFrame with at least worker_id, declared_category,
        declared_subskill_tags.
    task : Series (a single task row) with at least declared_category.
    worker_ids : ordered iterable of candidate worker_id strings.
    taxonomy : already-loaded taxonomy.yaml-shaped dict.

    Returns
    -------
    pd.Series indexed by worker_id (same order as `worker_ids`), named
    "category_match".
    """
    worker_ids = list(worker_ids)
    task_category = task["declared_category"]
    task_category_missing = task_category is None or (isinstance(task_category, float) and pd.isna(task_category))
    bridge_grants = _bridge_grants(taxonomy)
    workers_idx = workers.set_index("worker_id")

    values = []
    for worker_id in worker_ids:
        if task_category_missing:
            values.append(np.nan)
            continue
        w = workers_idx.loc[worker_id]
        if w["declared_category"] == task_category:
            values.append(1.0)
        elif any(task_category in bridge_grants.get(tag, ()) for tag in w["declared_subskill_tags"]):
            values.append(0.5)
        else:
            values.append(0.0)

    return pd.Series(values, index=pd.Index(worker_ids, name="worker_id"), name="category_match")


def lexical_overlap(
    workers: pd.DataFrame,
    task: pd.Series,
    worker_ids,
) -> pd.Series:
    """
    Canonical-architecture.md Section 15, row 3 -- genuinely UNSPECIFIED by
    the frozen document beyond "fraction overlap" (the B0/B1 Design
    Resolution Pass's Decision 1). This is therefore a DESIGN DECISION, not
    canonical fact: worker-tag coverage --

        lexical_overlap = |worker_tag_set ∩ task_token_set| / |worker_tag_set|

    -- deliberately NOT Jaccard, NOT intersection-over-task-token-count, and
    deliberately free of stopword removal, stemming, lemmatization, or any
    corpus-level fitting (that machinery belongs to the later, separate
    `semantic_similarity` feature in features/semantic.py, milestone M5 --
    never here). `declared_subskill_tags` is already list[string] (Section
    5) and used as-is, with no case normalization applied to it (only
    `free_text` is lowercased, per the design decision's own exact
    specification); `free_text` is tokenized via
    `re.findall(r"[a-z0-9]+", free_text.lower())`. A pure per-(worker, task)
    set computation -- structurally incapable of depending on any other
    row, needing no `as_of` argument and no fitted state.

    Parameters
    ----------
    workers : DataFrame with at least worker_id, declared_subskill_tags.
    task : Series (a single task row) with at least free_text.
    worker_ids : ordered iterable of candidate worker_id strings.

    Returns
    -------
    pd.Series indexed by worker_id (same order as `worker_ids`), named
    "lexical_overlap". 0.0 when the worker has no declared tags, or when
    `free_text` yields zero tokens -- both fall out of the formula without
    a special-case branch (an empty intersection is always empty).
    """
    worker_ids = list(worker_ids)
    free_text = task["free_text"]
    if free_text is None or (isinstance(free_text, float) and pd.isna(free_text)):
        task_tokens = set()
    else:
        task_tokens = set(_LEXICAL_TOKEN_PATTERN.findall(free_text.lower()))
    workers_idx = workers.set_index("worker_id")

    values = []
    for worker_id in worker_ids:
        tags = set(workers_idx.loc[worker_id, "declared_subskill_tags"])
        if len(tags) == 0:
            values.append(0.0)
        else:
            values.append(len(tags & task_tokens) / len(tags))

    return pd.Series(values, index=pd.Index(worker_ids, name="worker_id"), name="lexical_overlap")


def years_experience(workers: pd.DataFrame, worker_ids) -> pd.Series:
    """
    Canonical-architecture.md Section 15, row 4: log1p(years_experience).
    Static, worker-only -- no task dependency, no `as_of`. "0 valid" per
    Section 15's Missingness column: log1p(0) == 0.0, no special-casing.

    Parameters
    ----------
    workers : DataFrame with at least worker_id, years_experience.
    worker_ids : ordered iterable of candidate worker_id strings.

    Returns
    -------
    pd.Series indexed by worker_id (same order as `worker_ids`), named
    "years_experience".
    """
    worker_ids = list(worker_ids)
    workers_idx = workers.set_index("worker_id")
    values = [float(np.log1p(workers_idx.loc[worker_id, "years_experience"])) for worker_id in worker_ids]
    return pd.Series(values, index=pd.Index(worker_ids, name="worker_id"), name="years_experience")


def verification_flag(workers: pd.DataFrame, worker_ids) -> pd.Series:
    """
    Canonical-architecture.md Section 15, row 6: raw passthrough of
    workers.verification_flag. Static, worker-only -- no task dependency,
    no `as_of`. Schema-guaranteed non-null (Section 5) -- no missing-value
    handling is added.

    Parameters
    ----------
    workers : DataFrame with at least worker_id, verification_flag.
    worker_ids : ordered iterable of candidate worker_id strings.

    Returns
    -------
    pd.Series indexed by worker_id (same order as `worker_ids`), named
    "verification_flag".
    """
    worker_ids = list(worker_ids)
    workers_idx = workers.set_index("worker_id")
    values = [bool(workers_idx.loc[worker_id, "verification_flag"]) for worker_id in worker_ids]
    return pd.Series(values, index=pd.Index(worker_ids, name="worker_id"), name="verification_flag")


def price_fit(
    workers: pd.DataFrame,
    task: pd.Series,
    worker_ids,
    fitted_price_state: dict,
) -> pd.Series:
    """
    Canonical-architecture.md Section 15, row 5: budget_used /
    declared_price, clipped to [0, 1] (both the clipping bounds and the
    "larger is better" direction are DESIGN DECISIONS per the B0/B1 Design
    Resolution Pass's Decision 2 -- not literally spelled out by Section 15
    for the feature itself, though strongly implied by precedent). Never
    NaN (Section 15's own Missingness column): when `task.budget` is null,
    `budget_used` comes from `fitted_price_state` instead of the task's own
    (missing) budget.

    THIS FUNCTION NEVER INSPECTS THE TRAIN/TEST SPLIT ITSELF -- it only
    ever receives an already-fitted, already-frozen `fitted_price_state`
    (produced once by `features.feature_sets.fit_price_fallback_state` from
    training-split data only, Section 19's split-fitted-statistic
    discipline) as a plain argument. This function does not read
    `split.parquet`, does not read raw `tasks`/`workers` beyond the single
    scored task and the candidate workers, and performs no fitting of any
    kind itself.

    Parameters
    ----------
    workers : DataFrame with at least worker_id, declared_price (schema-
        guaranteed > 0, Section 5 -- no missing/zero/invalid handling is
        added since it cannot occur).
    task : Series (a single task row) with at least budget, declared_category.
    worker_ids : ordered iterable of candidate worker_id strings.
    fitted_price_state : dict shaped {"category_medians": {category:
        median_budget}, "global_median": float} -- see
        features.feature_sets.fit_price_fallback_state for exactly how this
        is produced. Treated here as an opaque, already-correct, frozen
        input -- never mutated, never refit.

    Returns
    -------
    pd.Series indexed by worker_id (same order as `worker_ids`), named
    "price_fit".
    """
    worker_ids = list(worker_ids)
    budget = task["budget"]
    if budget is None or (isinstance(budget, float) and pd.isna(budget)):
        category = task["declared_category"]
        category_missing = category is None or (isinstance(category, float) and pd.isna(category))
        if category_missing:
            budget_used = fitted_price_state["global_median"]
        else:
            budget_used = fitted_price_state["category_medians"].get(category, fitted_price_state["global_median"])
    else:
        budget_used = float(budget)

    workers_idx = workers.set_index("worker_id")
    values = []
    for worker_id in worker_ids:
        declared_price = float(workers_idx.loc[worker_id, "declared_price"])
        ratio = budget_used / declared_price
        values.append(min(max(ratio, 0.0), 1.0))

    return pd.Series(values, index=pd.Index(worker_ids, name="worker_id"), name="price_fit")


# ---------------------------------------------------------------------------
# M10-lite additions (canonical-architecture.md Section 15, rows 8, 14, 12,
# 13 -- urgency, budget_missing, completion_rate, contact_booking_
# conversion). All four names are already members of `features.boundary.
# CANONICAL_FEATURE_NAMES`; this module only newly IMPLEMENTS them.
#
# `urgency`/`budget_missing` are TASK-ONLY features (Section 15's own
# "Constant within task?" column: **Yes** for both, unlike every one of the
# seven B0/B1 features above, which are worker-level or worker-task-pair-
# level and therefore genuinely vary across the candidates on one task).
# Each candidate worker on the same task receives the IDENTICAL value --
# these functions therefore take `task`/`worker_ids` only, never `workers`,
# and exist purely to broadcast one task-level scalar into a properly
# worker_id-indexed, properly-ordered Series (the shape every other
# primitive in this module already returns, so `features.feature_sets.
# build_candidate_feature_frame`'s alignment check applies identically).
#
# `completion_rate`/`contact_booking_conversion` are historical, worker-
# level, `as_of`-filtered aggregates -- the SAME shape as `smoothed_
# reputation` above (shrinkage toward an as_of-filtered global prior,
# well-defined at n=0), built on the same `_eligible_past_interactions`
# helper, deliberately NOT a copy-pasted reimplementation of `smoothed_
# reputation`'s own join+filter step.
# ---------------------------------------------------------------------------

def urgency(task: pd.Series, worker_ids) -> pd.Series:
    """
    Canonical-architecture.md Section 15, row 8: raw passthrough of
    `tasks.urgency` (an ordinal int, `simulator/task_gen.py`'s own
    `URGENCY_LEVELS` draw) -- no transformation, exactly like
    `verification_flag`'s own "raw" convention above. TASK-ONLY: the same
    value is returned for every candidate on this task (Section 15:
    "Constant within task? Yes") -- this function reads no worker-side
    field at all.

    Available at recommendation time, no interaction/outcome dependency,
    no hidden-state dependency, no current-task future information: `task.
    urgency` is set at task-creation time, before any candidate is ever
    examined, viewed, contacted, or booked (`simulator/task_gen.py`) --
    there is no leakage surface to filter, unlike the history-based
    features below.

    Parameters
    ----------
    task : Series (a single task row) with at least urgency.
    worker_ids : ordered iterable of candidate worker_id strings for this
        task -- used only to build the output Series' index/order; the
        returned value never depends on which worker_id it is.

    Returns
    -------
    pd.Series indexed by worker_id (same order as `worker_ids`), named
    "urgency", the identical int value repeated once per candidate.
    """
    worker_ids = list(worker_ids)
    value = int(task["urgency"])
    return pd.Series([value] * len(worker_ids), index=pd.Index(worker_ids, name="worker_id"), name="urgency")


def budget_missing(task: pd.Series, worker_ids) -> pd.Series:
    """
    Canonical-architecture.md Section 15, row 14: `bool(tasks.budget.
    isna())` -- whether the ORIGINAL observable task budget was present,
    computed directly from `task["budget"]` itself, never inferred from
    `price_fit`'s own post-processed, fallback-substituted output (that
    output is never NaN, by `price_fit`'s own design -- Section 15's row 5
    Missingness column: "fallback substitution, never NaN" -- so it could
    never even distinguish the two cases this feature exists to
    distinguish). Uses the EXACT same missingness check `price_fit` above
    already applies to this same raw field, not a second, independently-
    invented one.

    TASK-ONLY, exactly like `urgency` above (Section 15: "Constant within
    task? Yes") -- every candidate on this task receives the identical
    boolean. Missingness column: "is the indicator itself" -- this
    feature is always defined (never NaN), by construction.

    Parameters
    ----------
    task : Series (a single task row) with at least budget.
    worker_ids : ordered iterable of candidate worker_id strings for this
        task -- used only to build the output Series' index/order.

    Returns
    -------
    pd.Series indexed by worker_id (same order as `worker_ids`), named
    "budget_missing", the identical bool value repeated once per candidate.
    """
    worker_ids = list(worker_ids)
    budget = task["budget"]
    missing = bool(budget is None or (isinstance(budget, float) and pd.isna(budget)))
    return pd.Series(
        [missing] * len(worker_ids), index=pd.Index(worker_ids, name="worker_id"), name="budget_missing",
    )


def completion_rate(
    interactions: pd.DataFrame,
    tasks: pd.DataFrame,
    worker_ids,
    as_of: pd.Timestamp,
) -> pd.Series:
    """
    Canonical-architecture.md Section 15, row 12: of this worker's own
    historical BOOKINGS (`funnel_depth >= 3`) strictly before `as_of` (by
    the owning task's own `posted_at`, identical temporal discipline to
    `smoothed_reputation` -- never `booked_at`/`completed_at`), what
    fraction went on to be COMPLETED (`funnel_depth >= 4`)? `funnel_depth`
    is read directly (Section 5's canonical {0,1,2,3,4} encoding), never
    inferred from `booking_outcome`/timestamp columns -- the same
    convention `evaluation.ips.extract_reward` already uses for BOOKING/
    COMPLETION reward extraction, reused here rather than reinvented.

    Shrunk toward the as_of-filtered GLOBAL completion rate (completions /
    bookings, pooled over every worker's own eligible bookings) via the
    identical Laplace/Bayesian pseudo-count construction `smoothed_
    reputation` already uses -- `SHRINKAGE_PRIOR_STRENGTH` reused
    VERBATIM, a deliberate choice (same "how many phantom average
    observations a brand-new worker is implicitly credited with"
    semantics, dimensionless, applies identically to a rate as to a 1-5
    rating), not a blindly-copied assumption: there is no principled way
    to derive a DIFFERENT pseudo-count for this feature without real data
    to calibrate against, so this module makes the same provisional,
    documented choice `smoothed_reputation` already makes, rather than
    inventing an unjustified second constant. Well-defined at n=0 (a
    worker with zero eligible bookings): collapses algebraically to
    exactly the global prior, exactly like `smoothed_reputation`'s own
    n=0 behavior -- never NaN.

    EXPOSURE-SELECTION CAVEAT (read before treating this as a "quality"
    signal -- module docstring's own discipline, restated here because
    this is the first feature in this module for which it is load-
    bearing): every contributing row is, by construction, an interaction
    the LOGGING POLICY chose to expose and progress at least to booking.
    This is an as_of-filtered OBSERVED historical completion rate among
    exposed, booked engagements -- a legitimate, point-in-time-safe
    feature, but NOT an unbiased estimate of a worker's latent
    `true_reliability` (the hidden quantity that actually dominates
    completion, `simulator/behavior_model.py::completion_probability`). A
    worker who is rarely exposed or rarely booked has a thin or cold-start
    history regardless of true quality -- this module makes NO correction
    for that selection (mirrors `experiments/reward_training_data.py`'s
    own identical, explicit non-correction for M9's training population).

    Parameters
    ----------
    interactions : DataFrame with at least task_id, worker_id, funnel_depth.
    tasks : DataFrame with at least task_id, posted_at.
    worker_ids : ordered iterable of candidate worker_id strings.
    as_of : pd.Timestamp -- the scored task's own posted_at.

    Returns
    -------
    pd.Series indexed by worker_id (same order as `worker_ids`), named
    "completion_rate", values in [0, 1].
    """
    worker_ids = list(worker_ids)
    eligible = _eligible_past_interactions(interactions, tasks, as_of)
    eligible_bookings = eligible.loc[eligible["funnel_depth"] >= 3]

    total_bookings = len(eligible_bookings)
    if total_bookings > 0:
        global_prior = float((eligible_bookings["funnel_depth"] >= 4).sum()) / total_bookings
    else:
        global_prior = RATE_PRIOR_FALLBACK

    is_completion = (eligible_bookings["funnel_depth"] >= 4).astype(float)
    per_worker = is_completion.groupby(eligible_bookings["worker_id"]).agg(["sum", "count"])

    values = []
    for worker_id in worker_ids:
        if worker_id in per_worker.index:
            worker_completions = float(per_worker.loc[worker_id, "sum"])
            worker_bookings = float(per_worker.loc[worker_id, "count"])
        else:
            worker_completions = 0.0
            worker_bookings = 0.0
        values.append(
            (worker_completions + SHRINKAGE_PRIOR_STRENGTH * global_prior)
            / (worker_bookings + SHRINKAGE_PRIOR_STRENGTH)
        )

    return pd.Series(values, index=pd.Index(worker_ids, name="worker_id"), name="completion_rate")


def category_specific_completion_count(
    interactions: pd.DataFrame,
    tasks: pd.DataFrame,
    worker_ids,
    task_declared_category,
    as_of: pd.Timestamp,
) -> pd.Series:
    """
    Canonical-architecture.md Section 15's `category_specific_completion_count`
    row (M11 Category History milestone; the name was already reserved in
    `features.boundary.CANONICAL_FEATURE_NAMES` before this milestone
    implemented it). Of this worker's own historical interactions strictly
    before `as_of` (identical `_eligible_past_interactions` temporal
    discipline as `completion_rate`/`smoothed_reputation` -- the owning
    task's own `posted_at`, never `completed_at`), how many were COMPLETED
    (`funnel_depth >= 4`, the identical threshold `completion_rate` already
    uses) on a task whose OWN `declared_category` equals `task_declared_
    category` (the CURRENT task being scored)?

    RAW COUNT, DELIBERATELY NOT A RATE (M11 Category History milestone's own
    explicit design decision, following the prior Signal Expansion audit's
    empirical finding): a prior audit of this exact quantity found severe
    sparsity even at the richest available `as_of` -- median positive count
    1, only ~2.4% of (worker, category) cells reaching >=3, ~93% at zero.
    A shrinkage-toward-prior RATE (mirroring `completion_rate`'s own
    construction) would be dominated by an equally thin, equally noisy
    category-specific prior at this support level -- so, UNLIKE every other
    historical feature in this module, this one applies NO shrinkage and NO
    prior of any kind. A raw count is well-defined at any sample size,
    including zero, with no special-casing needed: a worker with no matching
    history simply counts zero matching rows.

    MISSING TASK CATEGORY: when `task_declared_category` is `None`/NaN (the
    current task's own declared_category was not stated -- Section 9's
    deliberate ambiguity mechanism), NO historical task's own `declared_
    category` can be confirmed EQUAL to it (an equality comparison against
    `None`/NaN is never true, for any historical category value, including
    another missing one) -- so every candidate's count is naturally,
    mechanically 0, with NO explicit `if category_missing` branch needed at
    all. This is deliberately NOT `category_match`'s own NaN convention
    (that function is a MATCH SCORE where "cannot assess" and "confirmed
    mismatch" are two genuinely different states worth distinguishing); a
    COUNT of matches against an unspecified category has no comparable
    ambiguity -- there is nothing to match, so the count is exactly zero,
    not undefined. This also means this feature is ALWAYS a finite,
    non-negative integer, in every scenario, with no NaN-fold needed
    anywhere downstream (unlike `category_match`/`verification_flag`/
    `budget_missing`, which every `_design_matrix` in `models/` explicitly
    folds).

    EXPOSURE-SELECTION CAVEAT (identical discipline to `completion_rate`'s
    own docstring, restated because it applies unchanged here, conditioned
    further by category): every contributing row is, by construction, an
    interaction the LOGGING POLICY chose to expose, and which happened to
    progress to a completed booking in the SAME category as the task now
    being scored. This is an as_of-filtered, category-conditioned OBSERVED
    historical count among exposed, booked, completed engagements -- a
    legitimate, point-in-time-safe feature, but NOT an unbiased census of a
    worker's true category-specific completion history. This module makes
    NO correction for that selection.

    Parameters
    ----------
    interactions : DataFrame with at least task_id, worker_id, funnel_depth.
    tasks : DataFrame with at least task_id, posted_at, declared_category.
        Unlike every other function in this module, this one needs an
        ADDITIONAL tasks column (declared_category) beyond what `_eligible_
        past_interactions`'s own shared join already supplies (posted_at) --
        handled here via one small additional merge on top of that shared
        helper's output, never a second, independently-reimplemented
        temporal-filter/join.
    worker_ids : ordered iterable of candidate worker_id strings.
    task_declared_category : the CURRENT task's own declared_category value
        (may be None/NaN -- see "MISSING TASK CATEGORY" above).
    as_of : pd.Timestamp -- the scored task's own posted_at.

    Returns
    -------
    pd.Series indexed by worker_id (same order as `worker_ids`), named
    "category_specific_completion_count", integer-valued (as float64, per
    this module's own established convention of returning plain numeric
    Series -- never a pandas nullable Int64 dtype), always >= 0, never NaN.
    """
    worker_ids = list(worker_ids)
    eligible = _eligible_past_interactions(interactions, tasks, as_of)
    eligible_with_category = eligible.merge(
        tasks[["task_id", "declared_category"]], on="task_id", how="left",
    )
    same_category = eligible_with_category.loc[eligible_with_category["declared_category"] == task_declared_category]
    completions = same_category.loc[same_category["funnel_depth"] >= 4]

    counts = completions.groupby("worker_id").size()

    values = [float(counts.get(worker_id, 0)) for worker_id in worker_ids]
    return pd.Series(
        values, index=pd.Index(worker_ids, name="worker_id"), name="category_specific_completion_count",
    )


#: M14 Worker Capacity & Availability milestone: mirrors `simulator.
#: world_builder.DEFAULT_COMMITMENT_DURATION_DAYS` in VALUE only (an
#: independent, documented choice, never imported across the features/ <->
#: simulator/ boundary, which `tests/test_no_leakage_imports.py` forbids in
#: this direction too -- features/ must never import simulator/). Used only
#: as this function's own default when a caller does not supply a world's
#: actual configured duration explicitly.
DEFAULT_COMMITMENT_DURATION_DAYS = 2


def worker_active_commitment_count(
    interactions: pd.DataFrame,
    worker_ids,
    as_of: pd.Timestamp,
    commitment_duration_days: float = DEFAULT_COMMITMENT_DURATION_DAYS,
) -> pd.Series:
    """
    M14 Worker Capacity & Availability milestone: how many of this worker's
    own BOOKINGS (`funnel_depth >= 3`, the identical threshold `completion_
    rate` already uses) are still "active" as of `as_of` -- i.e. `booked_at
    < as_of < booked_at + commitment_duration_days` -- reconstructed
    PIT-safely, purely from already-observable, already-persisted
    `interactions` columns (`worker_id`, `funnel_depth`, `booked_at`),
    exactly mirroring the SAME `booked_at + duration` release rule
    `simulator.worker_capacity.CapacityState`/`generate_marketplace_with_
    capacity` uses during generation (see that module's own docstring,
    "OCCUPANCY WINDOW / RELEASE RULE") -- this function never reads or
    imports anything from `simulator/` (mechanically enforced for all of
    `features/` by `tests/test_no_leakage_imports.py`'s `SIMULATOR_
    INTERNALS`), it only reconstructs the same quantity from data a
    recommender could legitimately observe.

    WHY THIS FILTERS ON `booked_at` DIRECTLY, NOT THE OWNING TASK'S OWN
    `posted_at` (unlike every OTHER history-based feature in this module,
    which all build on the shared `_eligible_past_interactions` helper):
    `booked_at` is always strictly AFTER its own task's `posted_at`
    (booking follows posting), so filtering on owning-task `posted_at <
    as_of` (the `_eligible_past_interactions` convention) would incorrectly
    admit a booking whose OWNING TASK was posted long ago but whose ACTUAL
    booking event has not yet occurred as of `as_of` -- exactly the kind of
    leakage this milestone's own Section 3/12 explicitly warns against
    ("Do NOT use future bookings... booking timestamp < t" is the literal
    rule specified there). This function therefore does NOT build on
    `_eligible_past_interactions` and does NOT need a `tasks` argument at
    all -- a deliberate, narrower, more precise temporal condition than
    every sibling feature in this module, not an oversight.

    NO SPECIAL-CASING NEEDED FOR THE CURRENT TASK'S OWN OUTCOME: the task
    currently being scored has `as_of == that task's own posted_at`, and
    ANY interaction belonging to that same task (for any candidate,
    including the one being scored) necessarily has `booked_at > posted_at
    == as_of` (booking always follows posting) -- so `booked_at < as_of`
    structurally excludes it, with no explicit filter needed, mirroring
    this module's own "the required behavior falls out of the formula"
    discipline used throughout (e.g. `smoothed_reputation`'s n=0 case).

    WELL-DEFINED FOR ANY WORLD, CAPACITY-ENABLED OR NOT: `booked_at` exists
    in `interactions` regardless of whether `simulator.worker_capacity`'s
    mechanism was enabled for the world that produced it -- for a capacity-
    DISABLED world this simply reports "how many bookings has this worker
    had in the trailing `commitment_duration_days` window," a well-defined
    diagnostic quantity that just happens not to CAUSALLY constrain
    anything in that world (no leakage risk either way, since it is always
    computed from strictly-past bookings only).

    Parameters
    ----------
    interactions : DataFrame with at least worker_id, funnel_depth, booked_at.
    worker_ids : ordered iterable of candidate worker_id strings.
    as_of : pd.Timestamp -- the scored task's own posted_at.
    commitment_duration_days : float -- the same occupancy-window length
        `simulator.worker_capacity` used to generate this world (a world-
        config value, never a magic number); defaults to `DEFAULT_
        COMMITMENT_DURATION_DAYS` for a caller that does not know/need a
        world-specific value.

    Returns
    -------
    pd.Series indexed by worker_id (same order as `worker_ids`), named
    "worker_active_commitment_count", non-negative integers (as float64,
    this module's own established convention), never NaN.
    """
    worker_ids = list(worker_ids)
    duration = pd.Timedelta(days=commitment_duration_days)

    bookings = interactions.loc[(interactions["funnel_depth"] >= 3) & interactions["booked_at"].notna()]
    active = bookings.loc[(bookings["booked_at"] < as_of) & ((bookings["booked_at"] + duration) > as_of)]
    counts = active.groupby("worker_id").size()

    values = [float(counts.get(worker_id, 0)) for worker_id in worker_ids]
    return pd.Series(
        values, index=pd.Index(worker_ids, name="worker_id"), name="worker_active_commitment_count",
    )


def contact_booking_conversion(
    interactions: pd.DataFrame,
    tasks: pd.DataFrame,
    worker_ids,
    as_of: pd.Timestamp,
) -> pd.Series:
    """
    Canonical-architecture.md Section 15, row 13: of this worker's own
    historical CONTACTS (`funnel_depth >= 2`) strictly before `as_of` (by
    the owning task's own `posted_at` -- identical temporal discipline to
    `completion_rate`/`smoothed_reputation`), what fraction went on to be
    BOOKED (`funnel_depth >= 3`)? "Contact" means `funnel_depth >= 2`, not
    a specific `contacted_at` timestamp: `booking_outcome` alone cannot
    distinguish "contacted but not booked" from "not even viewed" (Section
    5: `booking_outcome` is populated ONLY once `funnel_depth >= 3`), so
    `funnel_depth`'s own canonical {0,1,2,3,4} progress encoding is the
    only field that can express this distinction at all -- the identical
    reasoning `evaluation.ips.extract_reward` already applies for BOOKING/
    COMPLETION.

    Shrunk toward the as_of-filtered GLOBAL contact->booking conversion
    rate via the same shrinkage construction as `completion_rate`
    (`SHRINKAGE_PRIOR_STRENGTH` reused verbatim, `RATE_PRIOR_FALLBACK` when
    there are zero eligible contacts anywhere as of `t`). Well-defined at
    n=0 (a worker with zero eligible contacts): collapses to exactly the
    global prior.

    FLAGGED FOR SCRUTINY (canonical-architecture.md Section 15, row 13's
    own annotation -- carried forward here deliberately, not softened):
    this is the one feature of the four added in M10-lite the architecture
    itself explicitly flags as needing extra scrutiny before being trusted
    as a ranking signal. The reason is structural, not merely cautionary:
    "contact" is ITSELF already a consequence of the logging policy's own
    exposure/ranking decision (a worker is only ever contacted after being
    shown), so this feature's denominator population is doubly exposure-
    selected (shown, AND then contacted) -- a materially thinner and more
    selection-prone population than `completion_rate`'s own (booked)
    denominator. See the module docstring's exposure-selection discipline;
    this module makes NO correction for it here either.

    Parameters
    ----------
    interactions : DataFrame with at least task_id, worker_id, funnel_depth.
    tasks : DataFrame with at least task_id, posted_at.
    worker_ids : ordered iterable of candidate worker_id strings.
    as_of : pd.Timestamp -- the scored task's own posted_at.

    Returns
    -------
    pd.Series indexed by worker_id (same order as `worker_ids`), named
    "contact_booking_conversion", values in [0, 1].
    """
    worker_ids = list(worker_ids)
    eligible = _eligible_past_interactions(interactions, tasks, as_of)
    eligible_contacts = eligible.loc[eligible["funnel_depth"] >= 2]

    total_contacts = len(eligible_contacts)
    if total_contacts > 0:
        global_prior = float((eligible_contacts["funnel_depth"] >= 3).sum()) / total_contacts
    else:
        global_prior = RATE_PRIOR_FALLBACK

    is_booking = (eligible_contacts["funnel_depth"] >= 3).astype(float)
    per_worker = is_booking.groupby(eligible_contacts["worker_id"]).agg(["sum", "count"])

    values = []
    for worker_id in worker_ids:
        if worker_id in per_worker.index:
            worker_bookings = float(per_worker.loc[worker_id, "sum"])
            worker_contacts = float(per_worker.loc[worker_id, "count"])
        else:
            worker_bookings = 0.0
            worker_contacts = 0.0
        values.append(
            (worker_bookings + SHRINKAGE_PRIOR_STRENGTH * global_prior)
            / (worker_contacts + SHRINKAGE_PRIOR_STRENGTH)
        )

    return pd.Series(values, index=pd.Index(worker_ids, name="worker_id"), name="contact_booking_conversion")
