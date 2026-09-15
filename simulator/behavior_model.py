"""
simulator/behavior_model.py

The stochastic customer behavior cascade (canonical-architecture.md Section
13): impression -> examination -> view -> contact -> booking decision ->
completion -> rating. Converts one task's exposed (shown) workers into
observable Interaction rows plus hidden behavior-draw ground-truth rows.

`run_cascade(shown_list, hidden_state_bundle, rng)` is the single pure,
stateless function Section 13 requires -- reused, unchanged, by
simulator/replay.py once that milestone exists ("run_cascade() must be a
single PURE, STATELESS function, reused both by world_builder.py (baseline-
policy generation) and by simulator/replay.py"). It reads only its three
plain arguments: no filesystem access, no global state, no model
predictions, no persistence calls. `hidden_state_bundle` keeps the exact
parameter name Section 13 locks for both call sites even though, alongside
true hidden traits, it also carries the small set of already-observable
task/worker signals (urgency, category match, price fit, verification_flag)
the cascade legitimately needs -- the frozen API has no second parameter for
that, and inventing one here would diverge from what replay.py will later
call.

This module MAY read hidden state (true_reliability, true_competence,
suitability S) because it is generation-side machinery, not a downstream
consumer (canonical-architecture.md's observable/hidden split, Section 6).
It must NEVER be imported by features/ or models/ (enforced by
tests/test_no_leakage_imports.py) and NEVER write a hidden column into the
observable interactions table -- only the canonical Interaction schema
fields cross that boundary; funnel_depth/booking_outcome/rating/timestamps
are OUTCOMES of hidden-influenced draws, never the hidden values themselves.

RNG: this stage owns exactly one named namespace (canonical-architecture.md
Section 26): SeedSequence(world_seed, spawn_key=(8,)) -- independent of
namespaces (1)-(7). `generate_behavior` (the world-level orchestrator, the
"generation orchestration [that] may live elsewhere" Section 22 allows
outside the pure cascade) derives a FRESH, task-keyed draw source per task
from this namespace (M16: Deterministic Event/RNG Semantics for Stateful
Marketplace Simulation -- see `KeyedGenerationDrawSource` below), never a
single Generator threaded sequentially across `observable_tasks`' row
order. Prior to M16, this stage used exactly that sequential-threading
design (`SequentialDrawSource`, still defined below); M16 changed it
because `simulator.worker_capacity.generate_marketplace_with_capacity`
must visit tasks in `(posted_at, task_id)` order for correct stateful
availability, and sharing a sequential stream across two DIFFERENT
visitation orders (native task_id order here vs. chronological order
there) silently reassigned which random draw landed on which task --
exactly the contamination M15's control/treatment diagnostic discovered.
Under the current, keyed design, a task's realized draws depend only on
its own logical identity, never on iteration order, so this is no longer
possible. See M16's own final report for the exact, disclosed change to
realized numeric output this caused (same distributions, same
determinism -- not the same literal random numbers as before M16).

RNG PLUMBING (approved design, RNG Plumbing Design Review; extended by
M16): `run_cascade`'s `rng` parameter is a small draw-source abstraction,
not a raw np.random.Generator directly -- it exposes exactly one method,
`for_stage(worker_id, stage) -> np.random.Generator`, and every stochastic
draw site below calls that before ever calling `.random()`/`.normal(...)`.
Three implementations live in this module:

  - `SequentialDrawSource` wraps a single shared Generator; `for_stage`
    ignores its arguments and always returns that same Generator -- a pure
    pass-through adapter. No longer `generate_behavior`'s default (M16),
    but kept defined and tested as a general-purpose adapter over any
    single shared stream (e.g. a caller-supplied ad hoc Generator).

  - `KeyedGenerationDrawSource` (M16; constructed from `world_seed` and
    `task_id`) derives a FRESH, independent Generator per (task_id,
    worker_id, stage) triple via SeedSequence(entropy=world_seed,
    spawn_key=(8, task_id_int, worker_id_int, STAGE_SEED_INDEX[stage])) --
    never Python hash(), never traversal order, never model identity. This
    is `generate_behavior`'s current default (both the disabled path,
    unchanged ordering, and `simulator.worker_capacity`'s
    chronologically-ordered path use the identical derivation, so a task
    unaffected by capacity draws the identical numbers in both).

  - `KeyedReplayDrawSource` (constructed from `world_seed` and `task_id`)
    derives a FRESH, independent Generator per (task_id, worker_id, stage)
    triple via SeedSequence(entropy=world_seed, spawn_key=(1000,
    task_id_int, worker_id_int, STAGE_SEED_INDEX[stage])) -- never Python
    hash(), never traversal order, never model identity. This is what
    simulator/replay.py uses; it is what makes paired counterfactual
    comparison across different rankings sound: a worker's draw at a given
    stage is the same raw realization regardless of what rank it is
    assigned or which other workers share the ranking. Rank is deliberately
    never part of this key -- rank only ever changes a rank-dependent
    PROBABILITY (examination_probability, view_probability), never the
    underlying stochastic realization compared against it.
    `KeyedGenerationDrawSource` and `KeyedReplayDrawSource` are rooted at
    different namespaces ((8,...) vs (1000,...)) precisely so replay's
    counterfactual draws remain independent of the original generation-time
    outcome, exactly as before M16 -- this module's replay-facing surface
    is otherwise completely unmodified by M16.

All three classes cover all SIX stochastic draw points in the cascade
(examination, view, contact, booking_decision, completion, rating) via the
fixed, named `STAGE_SEED_INDEX` below -- not just the four
BEHAVIOR_DRAW_STAGES that happen to produce a persisted behavior_draws row.
`task_id`/`worker_id` are converted to ints via `_extract_id_int` (the
zero-padded numeric-suffix convention every ID family in this codebase
already uses), never `hash()`, never object identity.

ANTI-CHEATING DISCIPLINE (Section 26 of the milestone brief): every
suitability(S)-influenced probability (contact/booking/completion) is passed
through a bounded logistic and then hard-clipped to [PROB_FLOOR, PROB_CEIL]
-- never S itself, never a bare threshold on S. This clipping is a
structural guarantee, not just a documentation promise: even an S near the
theoretical extremes of the observed empirical range still carries a real
(if small) chance of the opposite outcome, so a highly suitable worker can
fail to be contacted/booked/complete and a moderately suitable worker can
succeed -- meaningful stochastic overlap by construction, not by accident of
calibration.

PROVISIONAL CALIBRATION CHOICES (canonical-architecture.md Section 32: the
literal behavior-model probability functions and their numeric calibration
values are explicitly left open for M2 implementation) are called out
individually below, next to each constant. None of this is empirically
validated and none of it was tuned against oracle-test results (forbidden by
Section 25 of the milestone brief) -- these are simple, interpretable,
documented starting points, not claims of realism.
"""

import numpy as np
import pandas as pd

# Named RNG namespace for behavior generation (canonical-architecture.md
# Section 26): SeedSequence(world_seed, spawn_key=(8,)).
BEHAVIOR_SPAWN_KEY = (8,)

# ---------------------------------------------------------------------------
# Canonical schemas (canonical-architecture.md Section 5)
# ---------------------------------------------------------------------------

INTERACTION_COLUMNS = (
    "interaction_id",
    "task_id",
    "worker_id",
    "rank_position",
    "funnel_depth",
    "booking_outcome",
    "rating",
    "viewed_at",
    "contacted_at",
    "booked_at",
    "completed_at",
    "policy_id",
)

BEHAVIOR_DRAW_COLUMNS = (
    "task_id",
    "worker_id",
    "stage",
    "draw_probability",
    "outcome",
    "customer_rule_fired",
)

# Only these four stages ever produce a hidden behavior-draw row (Section 12
# of the milestone brief) -- completion and rating are NOT draw stages; their
# outcomes surface only inside the observable interaction row itself
# (booking_outcome/completed_at/rating), never a fifth/sixth draw stage.
BEHAVIOR_DRAW_STAGES = ("examination", "view", "contact", "booking_decision")

# Fixed, one-label-per-stage customer_rule_fired vocabulary -- simple and
# consistent rather than a dynamic "which factor dominated" computation
# (explicitly discouraged: "Do not create an excessively complicated rule
# taxonomy"). Drawn from the milestone brief's own example vocabulary.
_RULE_FIRED_BY_STAGE = {
    "examination": "comparison_budget",
    "view": "observable_preference",
    "contact": "suitability_preference",
    "booking_decision": "booking_threshold",
}

# Every S-influenced probability (contact/booking/completion) is clipped
# into this range -- a structural anti-determinism guarantee (see module
# docstring), not merely a calibration choice.
PROB_FLOOR = 0.03
PROB_CEIL = 0.97


def _stage_rng(world_seed: int, spawn_key: tuple) -> np.random.Generator:
    seed_seq = np.random.SeedSequence(entropy=world_seed, spawn_key=spawn_key)
    return np.random.default_rng(seed_seq)


# ---------------------------------------------------------------------------
# RNG plumbing: draw-source abstraction (RNG Plumbing Design Review,
# approved). See the module docstring's "RNG PLUMBING" paragraph above for
# the full rationale. This section adds no new probability/calibration
# logic -- it only changes WHERE run_cascade's random numbers come from.
# ---------------------------------------------------------------------------

def _extract_id_int(id_str: str) -> int:
    """
    Deterministically recover the integer suffix from a canonical generated
    ID of the form "<prefix>_<digits>" -- e.g. "worker_000001" -> 1,
    "task_000042" -> 42 -- the zero-padded numeric-suffix convention every ID
    family in this codebase already uses (hidden_state.generate_worker_ids /
    generate_task_ids). Used only to build a SeedSequence spawn_key: never
    Python hash(), never object identity, never process-specific state, so
    the result is reproducible across processes and machines.

    Fails loudly with ValueError on any id_str that doesn't match this
    convention -- deliberately never guesses or falls back silently, since a
    silently-wrong id-to-int mapping would corrupt reproducibility in a way
    that could pass undetected.
    """
    if not isinstance(id_str, str) or "_" not in id_str:
        raise ValueError(f"_extract_id_int: id_str must be '<prefix>_<digits>', got {id_str!r}")
    suffix = id_str.rsplit("_", 1)[-1]
    if not suffix.isdigit():
        raise ValueError(f"_extract_id_int: id_str must be '<prefix>_<digits>', got {id_str!r}")
    return int(suffix)


# Fixed, named stage index (canonical-architecture.md Section 26's "named
# spawn_key integers, not positional .spawn(N)" principle, applied here) --
# covers all six stochastic draw points in run_cascade, including
# completion/rating, which never produce a persisted behavior_draws row but
# are stochastic draws nonetheless and must not accidentally share a stream
# with any other stage.
STAGE_SEED_INDEX = {
    "examination": 0,
    "view": 1,
    "contact": 2,
    "booking_decision": 3,
    "completion": 4,
    "rating": 5,
}


class SequentialDrawSource:
    """
    Generation-time draw source (namespace (8,)): wraps the single Generator
    `generate_behavior` owns for the whole world-build call. `for_stage`
    ignores worker_id/stage entirely and always returns that SAME wrapped
    Generator -- a pure pass-through adapter. Because the call order/count
    run_cascade makes is unchanged by this indirection, this preserves
    today's exact sequential draw sequence and values byte-for-byte; it is
    not a new behavior, only a new call shape.
    """

    def __init__(self, rng: np.random.Generator):
        self._rng = rng

    def for_stage(self, worker_id, stage) -> np.random.Generator:
        return self._rng


class KeyedGenerationDrawSource:
    """
    M16 (Deterministic Event/RNG Semantics for Stateful Marketplace
    Simulation): generation-time draw source rooted at the GENERATION
    behavior namespace `BEHAVIOR_SPAWN_KEY` (`(8,)`) rather than replay's
    `(1000,)` -- otherwise the IDENTICAL derivation `KeyedReplayDrawSource`
    uses: one FRESH, independent Generator per (task_id, worker_id, stage)
    triple, via `SeedSequence(entropy=world_seed, spawn_key=BEHAVIOR_
    SPAWN_KEY + (task_id_int, worker_id_int, STAGE_SEED_INDEX[stage]))`.

    WHY THIS EXISTS (M16 problem statement): `generate_behavior`'s prior
    default, `SequentialDrawSource`, wraps ONE shared Generator threaded
    sequentially across whatever order tasks/workers happen to be visited
    in. That is exactly correct when tasks are always visited in one fixed
    order (the disabled path's own native `task_id` order always was) --
    but `simulator.worker_capacity.generate_marketplace_with_capacity`
    must visit tasks in `(posted_at, task_id)` order for correct stateful
    availability, and sharing that SAME sequential-stream design across a
    DIFFERENT visitation order silently reassigns which random draw lands
    on which task -- M15's own discovered contamination. This class fixes
    that by keying each triple's draw to its own LOGICAL IDENTITY, never to
    loop position, so `generate_behavior`'s realized draws no longer
    depend on which order `observable_tasks`/a task's own shown-list happen
    to be iterated in.

    NAMESPACE INDEPENDENCE FROM REPLAY, PRESERVED: rooting at `(8,
    task_id_int, worker_id_int, stage_index)` instead of `(1000, task_id_
    int, worker_id_int, stage_index)` means this class's draws are, by
    construction, always DIFFERENT numbers from `KeyedReplayDrawSource`'s
    own draws for the identical (task_id, worker_id, stage) -- `numpy.
    random.SeedSequence` treats spawn_key tuples with a different leading
    element as fully independent entropy, never a shared prefix/subspace.
    Replay's own counterfactual independence from the original generation-
    time outcome (module docstring, "RNG") is therefore completely
    unaffected by this class's existence; `KeyedReplayDrawSource` itself is
    not modified by this milestone in any way.

    Never Python's built-in hashing, never traversal order, never model
    identity -- identical guarantee to `KeyedReplayDrawSource`, via the
    same `_extract_id_int` conversion.
    """

    def __init__(self, world_seed: int, task_id: str):
        self._world_seed = world_seed
        self._task_id_int = _extract_id_int(task_id)

    def for_stage(self, worker_id, stage) -> np.random.Generator:
        worker_id_int = _extract_id_int(worker_id)
        seed_seq = np.random.SeedSequence(
            entropy=self._world_seed,
            spawn_key=BEHAVIOR_SPAWN_KEY + (self._task_id_int, worker_id_int, STAGE_SEED_INDEX[stage]),
        )
        return np.random.default_rng(seed_seq)


class KeyedReplayDrawSource:
    """
    Replay-time draw source (namespace (1000,)): one FRESH, independent
    Generator per (task_id, worker_id, stage) triple, derived from
    SeedSequence(entropy=world_seed, spawn_key=(1000, task_id_int,
    worker_id_int, STAGE_SEED_INDEX[stage])). Constructed once per replayed
    task from (world_seed, task_id) only -- never a model name/id/ordering,
    so replaying the same task under different rankings is always
    model-identity-independent (canonical-architecture.md Section 13/26).

    Every for_stage() call is a fresh, self-contained derivation with no
    shared mutable cursor between calls, so:
      - a worker's draw at a given stage never depends on what rank it is
        assigned, what order for_stage() happens to be called in, or which
        other workers are present in the ranking (traversal-order-
        independent -- the property the pre-refactor single-shared-Generator
        design did not have, see the RNG Plumbing Design Review);
      - a worker never reaching a stage has zero effect on any other
        worker's or stage's draw, since there is no shared stream to shift.

    Rank is deliberately never part of the key: rank only ever changes a
    rank-dependent PROBABILITY (examination_probability, view_probability),
    never the underlying stochastic realization it is compared against.
    """

    def __init__(self, world_seed: int, task_id: str):
        self._world_seed = world_seed
        self._task_id_int = _extract_id_int(task_id)

    def for_stage(self, worker_id, stage) -> np.random.Generator:
        worker_id_int = _extract_id_int(worker_id)
        seed_seq = np.random.SeedSequence(
            entropy=self._world_seed,
            spawn_key=(1000, self._task_id_int, worker_id_int, STAGE_SEED_INDEX[stage]),
        )
        return np.random.default_rng(seed_seq)


# ---------------------------------------------------------------------------
# Effective comparison budget / examination probability (Sections 5-6)
#
# WHAT THE FROZEN ARCHITECTURE ACTUALLY SPECIFIES vs. WHAT'S CALIBRATION:
# canonical-architecture.md Section 13 names an "effective_budget mechanism"
# only CONCEPTUALLY ("rank-decay x customer's comparison_thoroughness,
# itself scaled down by task urgency via an effective_budget mechanism") --
# it prescribes no literal formula. Section 32 explicitly lists "the
# examination-decay curve's steepness" as one of exactly two areas NOT
# frozen, left open for M1/M2 implementation. So the formula below is
# calibration, not architecture, and there is nothing in canonical-
# architecture.md to be in or out of compliance with here.
#
# A separate, non-architectural illustrative formula appeared in this
# milestone's implementation brief: round(thoroughness * (1 -
# urgency_scaling)). This implementation deliberately does NOT use that
# literal form. Reason, verified quantitatively (not assumed): thoroughness
# and (1 - urgency_scaling) are each <= 1, so their product is always <= 1,
# meaning round(...) can only ever output 0 or 1 -- and sampling the actual
# Beta-distributed comparison_thoroughness this codebase generates
# (hidden_state.CUSTOMER_TYPE_PROFILES) through that formula shows all three
# customer types (comparer/satisficer/urgency_driven) collapse to the
# identical constant 0 with 100% probability at urgency=3 (the maximum
# defined urgency level) -- eliminating every trace of customer-type
# heterogeneity at exactly the urgency level where behavioral differences
# matter most. That directly conflicts with Section 5's requirements that
# the mechanism "must make it possible for comparers to examine more
# candidates; satisficers fewer; urgency-driven customers to become more
# selective as urgency increases" and "produce stochastic overlap between
# customer types," and with its explicit warning to "avoid brittle hard-
# coded rank cutoffs." Instead, this implementation rescales
# comparison_thoroughness into a continuous candidate-count-like parameter
# (MAX_COMPARISON_CANDIDATES x thoroughness x (1 - urgency_scaling), never
# rounded) that preserves real separation between customer types at every
# urgency level and never hard-cuts off any rank -- this is a departure from
# the MILESTONE BRIEF'S illustrative suggestion, made to satisfy the actual
# architectural requirements in Section 5 more faithfully than the literal
# suggestion could; it is NOT a departure from canonical-architecture.md
# itself, which prescribes no formula to depart from.
# ---------------------------------------------------------------------------

# PROVISIONAL CALIBRATION CHOICE: urgency (observable, {1,2,3} per
# task_gen.URGENCY_LEVELS) linearly shrinks the effective comparison budget,
# capped so urgency can never eliminate it outright. Deliberately independent
# of task_gen.py's URGENCY_LEVELS domain (no cross-module coupling) -- works
# correctly for any urgency >= 1.
URGENCY_SCALING_PER_LEVEL = 0.25
URGENCY_SCALING_MAX = 0.75

# PROVISIONAL CALIBRATION CHOICE: converts comparison_thoroughness (a [0,1]
# fraction, Section 5's hidden customer trait) into a candidate-count scale.
# 10 is a "how many candidates would a maximally thorough, zero-urgency
# customer meaningfully weigh" ceiling -- not derived from data. See the
# section banner above for why this is continuous/rescaled rather than the
# milestone brief's literal round(thoroughness * (1 - urgency_scaling)).
MAX_COMPARISON_CANDIDATES = 10.0

# Floor so effective_budget is always strictly positive -- avoids a 0/0 at
# rank_position=1 in examination_probability below, never a hard rank cutoff.
MIN_EFFECTIVE_BUDGET = 0.5


def urgency_scaling(urgency: int) -> float:
    """
    Fraction by which task urgency shrinks the effective comparison budget,
    clipped to [0, URGENCY_SCALING_MAX]. PROVISIONAL CALIBRATION CHOICE
    (canonical-architecture.md Section 32) -- see URGENCY_SCALING_PER_LEVEL.
    """
    return float(min(URGENCY_SCALING_MAX, max(0.0, (urgency - 1) * URGENCY_SCALING_PER_LEVEL)))


def effective_comparison_budget(comparison_thoroughness: float, urgency: int) -> float:
    """
    Implements Section 13's conceptually-named "effective_budget mechanism"
    (no literal formula is prescribed there; see the section banner above
    for the full calibration-vs-architecture distinction): comparison_
    thoroughness scaled down by task urgency via urgency_scaling. This is a
    CONTINUOUS scale parameter fed into examination_probability's rank-decay
    below, never a hard "examine only the top effective_budget candidates"
    cutoff -- Section 5 explicitly warns against brittle hard-coded rank
    cutoffs, and a hard cutoff would also eliminate the "stochastic overlap
    between customer types" the same section requires.
    """
    budget = comparison_thoroughness * MAX_COMPARISON_CANDIDATES * (1.0 - urgency_scaling(urgency))
    return max(budget, MIN_EFFECTIVE_BUDGET)


def examination_probability(rank_position: int, comparison_thoroughness: float, urgency: int) -> float:
    """
    Interpretable, rank-dependent examination probability (Section 6):
    decreasing in rank, higher for more-thorough customers, further reduced
    by task urgency via effective_comparison_budget. Deterministic given its
    inputs; consumes no RNG itself (the caller draws the actual Bernoulli
    outcome) -- structurally cannot depend on hidden suitability S or any
    true worker trait, since neither is a parameter here.

    PROVISIONAL CALIBRATION CHOICE: a hyperbolic rank-decay,
    budget / (budget + (rank_position - 1)) -- always exactly 1.0 at
    rank_position=1 (regardless of customer type: everyone looks at the top
    result), decaying smoothly and asymptotically toward, but never exactly
    reaching, 0 as rank grows past the budget -- the "no brittle hard
    cutoff, stochastic overlap" property Section 5 requires falls out of
    this shape directly rather than needing a separate floor.
    """
    budget = effective_comparison_budget(comparison_thoroughness, urgency)
    p = budget / (budget + (rank_position - 1))
    return float(min(max(p, 0.0), 1.0))


# ---------------------------------------------------------------------------
# Small observable-signal helpers (local duplicates of the identical few-line
# helpers already independently duplicated in candidate_filter.py,
# suitability.py, and exposure_policy.py -- the established repo convention:
# a small, self-contained duplicate per module rather than importing
# another module's private helper across simulator/ internals).
# ---------------------------------------------------------------------------

def _bridge_grants(taxonomy: dict) -> dict:
    return {b["skill_id"]: set(b.get("grants_categories") or []) for b in (taxonomy.get("bridge_skills") or [])}


def _category_match_score(task_category, worker_declared_category, worker_tags, bridge_grants) -> float:
    if task_category is None or (isinstance(task_category, float) and pd.isna(task_category)):
        return 1.0
    if worker_declared_category == task_category:
        return 1.0
    if any(task_category in bridge_grants.get(tag, ()) for tag in worker_tags):
        return 0.5
    return 0.0


def _price_fit(declared_price, budget) -> float:
    if budget is None or (isinstance(budget, float) and np.isnan(budget)):
        return 1.0
    if declared_price is None or declared_price <= 0:
        return 1.0
    return float(min(max(budget / declared_price, 0.0), 1.0))


# ---------------------------------------------------------------------------
# View probability (Section 7) -- observable presentation signals only.
# ---------------------------------------------------------------------------

# PROVISIONAL CALIBRATION CHOICE (Section 32): an additive base-rate model
# over purely observable signals -- verification_flag, category_match_score,
# price_fit, a small further rank decay. No hidden suitability, no true
# worker trait.
VIEW_BASE_RATE = 0.55
VIEW_VERIFIED_BONUS = 0.15
VIEW_CATEGORY_MATCH_WEIGHT = 0.15
VIEW_PRICE_FIT_WEIGHT = 0.10
VIEW_RANK_DECAY = 0.01


def view_probability(category_match_score: float, verification_flag: bool, price_fit: float, rank_position: int) -> float:
    """
    Once examined, the probability the customer actually opens/views the
    profile (Section 7). Stochastic (the caller draws the Bernoulli outcome
    against this), never a deterministic rule; inputs are strictly
    observable (category match, verification_flag, price fit, rank) -- no
    suitability S, no true competence/reliability/specialization, no hidden
    customer trait.
    """
    p = (
        VIEW_BASE_RATE
        + (VIEW_VERIFIED_BONUS if verification_flag else 0.0)
        + VIEW_CATEGORY_MATCH_WEIGHT * category_match_score
        + VIEW_PRICE_FIT_WEIGHT * (price_fit - 0.5)
        - VIEW_RANK_DECAY * (rank_position - 1)
    )
    return float(min(max(p, 0.0), 1.0))


# ---------------------------------------------------------------------------
# Contact probability (Section 8) -- first stage suitability S may influence.
# ---------------------------------------------------------------------------

# PROVISIONAL CALIBRATION CHOICE (Section 32): a bounded logistic over S,
# customer price_sensitivity x price_fit, customer trust_sensitivity x
# verification_flag (an observable trust proxy), and category match --
# never a bare S comparison. Clipped to [PROB_FLOOR, PROB_CEIL] (see module
# docstring's anti-cheating discipline).
CONTACT_BASE_LOGIT = -0.5
CONTACT_S_WEIGHT = 2.0
CONTACT_PRICE_SENSITIVITY_WEIGHT = 1.0
CONTACT_TRUST_WEIGHT = 1.0
CONTACT_CATEGORY_MATCH_WEIGHT = 0.5


def contact_probability(
    S: float,
    price_sensitivity: float,
    trust_sensitivity: float,
    price_fit: float,
    category_match_score: float,
    verification_flag: bool,
) -> float:
    """
    Once viewed, the probability the customer contacts this worker (Section
    8) -- explicitly NOT `contact_probability = S` or any deterministic
    threshold on S (forbidden, Section 26): S only shifts a bounded logit
    alongside customer price/trust sensitivity and observable signals, then
    passes through a sigmoid and a hard [PROB_FLOOR, PROB_CEIL] clip, so
    even an extreme S never collapses to a certain outcome.
    """
    logit = (
        CONTACT_BASE_LOGIT
        + CONTACT_S_WEIGHT * (S - 0.5)
        + CONTACT_PRICE_SENSITIVITY_WEIGHT * price_sensitivity * (price_fit - 0.5)
        + CONTACT_TRUST_WEIGHT * trust_sensitivity * (0.5 if verification_flag else -0.5)
        + CONTACT_CATEGORY_MATCH_WEIGHT * (category_match_score - 0.5)
    )
    p = 1.0 / (1.0 + np.exp(-logit))
    return float(min(max(p, PROB_FLOOR), PROB_CEIL))


# ---------------------------------------------------------------------------
# Booking probability (Section 9)
# ---------------------------------------------------------------------------

# PROVISIONAL CALIBRATION CHOICE (Section 32): same bounded-logistic shape as
# contact, with a stronger S weight (booking is the actual hiring decision)
# and a customer_type offset -- satisficers/urgency-driven customers book
# more readily once contacted; comparers hold out longer. Never
# `booking = S > threshold`.
BOOKING_BASE_LOGIT = -0.3
BOOKING_S_WEIGHT = 2.5
BOOKING_PRICE_SENSITIVITY_WEIGHT = 1.0
BOOKING_TRUST_WEIGHT = 1.0
BOOKING_TYPE_OFFSET = {"comparer": -0.3, "satisficer": 0.4, "urgency_driven": 0.5}


def booking_probability(
    S: float,
    price_sensitivity: float,
    trust_sensitivity: float,
    price_fit: float,
    verification_flag: bool,
    customer_type: str,
) -> float:
    """
    Once contacted, the probability THIS candidate is the one booked
    (Section 9) -- a stochastic decision, never `S > threshold`. Clipped to
    [PROB_FLOOR, PROB_CEIL] for the same structural anti-determinism reason
    as contact_probability.
    """
    logit = (
        BOOKING_BASE_LOGIT
        + BOOKING_S_WEIGHT * (S - 0.5)
        + BOOKING_PRICE_SENSITIVITY_WEIGHT * price_sensitivity * (price_fit - 0.5)
        + BOOKING_TRUST_WEIGHT * trust_sensitivity * (0.5 if verification_flag else -0.5)
        + BOOKING_TYPE_OFFSET.get(customer_type, 0.0)
    )
    p = 1.0 / (1.0 + np.exp(-logit))
    return float(min(max(p, PROB_FLOOR), PROB_CEIL))


# ---------------------------------------------------------------------------
# Completion probability (Section 10) -- primarily true_reliability.
# ---------------------------------------------------------------------------

# PROVISIONAL CALIBRATION CHOICE (Section 32): reliability weighted 3x more
# heavily than S ("primarily reliability, secondarily suitability/fit"), a
# positive base logit since most real bookings do complete. Never
# `completion = S > threshold`; true_reliability itself never crosses into
# the observable interaction row -- only this Bernoulli outcome does.
COMPLETION_BASE_LOGIT = 0.8
COMPLETION_RELIABILITY_WEIGHT = 3.0
COMPLETION_S_WEIGHT = 1.0


def completion_probability(true_reliability: float, S: float) -> float:
    """
    Once booked, the probability the worker actually completes the task
    (Section 10) -- a distinct decision from "was selected," dominated by
    hidden true_reliability, only secondarily by S. Clipped to
    [PROB_FLOOR, PROB_CEIL].
    """
    logit = (
        COMPLETION_BASE_LOGIT
        + COMPLETION_RELIABILITY_WEIGHT * (true_reliability - 0.5)
        + COMPLETION_S_WEIGHT * (S - 0.5)
    )
    p = 1.0 / (1.0 + np.exp(-logit))
    return float(min(max(p, PROB_FLOOR), PROB_CEIL))


# ---------------------------------------------------------------------------
# Rating generation (Section 11) -- primarily true_competence, with noise.
# ---------------------------------------------------------------------------

# PROVISIONAL CALIBRATION CHOICE (Section 32): rating ~ Normal(mean, sigma),
# mean = RATING_BASE + RATING_COMPETENCE_WEIGHT * (true_competence - 0.5),
# clipped to [1,5] and rounded to the nearest integer. Never a copy of S,
# never `rating = competence * constant` (Section 26) -- the additive
# Gaussian noise (RATING_NOISE_STD) is not optional decoration, it is what
# keeps two workers of equal competence from always rating identically.
#
# Distributional note (verified empirically, not assumed): RATING_BASE=3.5
# sits above the scale's neutral midpoint (3.0), so the mean rating for an
# average-competence worker is elevated -- but this is a MEAN SHIFT, not
# necessarily positive statistical skew. Sampling the actual population
# (true_competence ~ hidden_state.py's Beta(2,2)) through this formula gives
# a rating distribution centered around mean~3.5 with median 4, and a
# Fisher-Pearson skewness very close to zero and very slightly NEGATIVE --
# driven by asymmetric clipping (a competence=1 worker's unclipped mean
# sits right at the 5.0 ceiling and gets compressed down by clipping more
# than a competence=0 worker's unclipped mean, which sits comfortably above
# the 1.0 floor, is compressed). So "elevated central tendency, mildly
# marketplace-like" is accurate; "positive skew" in the classical sense is
# not. This is intentional and does not warrant a formula change -- the
# elevated-mean behavior itself is what was wanted.
RATING_BASE = 3.5
RATING_COMPETENCE_WEIGHT = 3.0
RATING_NOISE_STD = 0.6


def generate_rating(true_competence: float, rng: np.random.Generator) -> int:
    """
    Draw a completed booking's rating (Section 11): only ever called for a
    completed interaction. Consumes `rng` directly (unlike the pure
    probability_* functions above) since this is a continuous outcome draw,
    not a probability the caller flips a coin against.
    """
    mean = RATING_BASE + RATING_COMPETENCE_WEIGHT * (true_competence - 0.5)
    raw = rng.normal(mean, RATING_NOISE_STD)
    clipped = min(max(raw, 1.0), 5.0)
    return int(round(clipped))


# ---------------------------------------------------------------------------
# Timestamps (Section 16) -- simple deterministic offsets from posted_at.
# ---------------------------------------------------------------------------

# PROVISIONAL CALIBRATION CHOICE, explicitly sanctioned by Section 16 ("A
# simple deterministic offset mechanism based on task posted_at and
# rank/stage is acceptable if documented"): each stage adds a fixed base
# offset plus a small rank-dependent spread (always >= 1 minute, so the
# chain posted_at < viewed_at < contacted_at < booked_at < completed_at is
# strictly increasing regardless of rank_position -- never an arbitrary
# random future date, never usable as a hidden quality signal since it
# depends only on rank_position, itself already observable).
_STAGE_OFFSET_BASE = {
    "view": pd.Timedelta(minutes=5),
    "contact": pd.Timedelta(minutes=20),
    "booking": pd.Timedelta(hours=2),
    "completion": pd.Timedelta(days=2),
}


def _stage_offset(stage: str, rank_position: int) -> pd.Timedelta:
    return _STAGE_OFFSET_BASE[stage] + pd.Timedelta(minutes=rank_position)


# ---------------------------------------------------------------------------
# The cascade itself (Sections 3, 21, 22)
# ---------------------------------------------------------------------------

def run_cascade(shown_list: pd.DataFrame, hidden_state_bundle: dict, rng) -> dict:
    """
    Run the full behavior cascade for one task's shown workers (Section 3):
    impression -> examination -> view -> contact -> booking decision, then
    completion -> rating for the (at most one) booked worker. Pure and
    stateless: reads only `shown_list`/`hidden_state_bundle`/`rng`, performs
    no filesystem or global-state access, calls no persistence and no model
    prediction -- reusable, unmodified, by simulator/replay.py once that
    milestone substitutes a candidate model's ranking for `shown_list`
    (canonical-architecture.md Section 13).

    Parameters
    ----------
    shown_list : DataFrame with at least worker_id, rank_position columns
        (one row per shown worker for this task -- e.g. one task's slice of
        exposure_policy.generate_exposure's output). Processed in ascending
        rank_position order regardless of input row order.
    hidden_state_bundle : dict shaped
        {
          "customer": {"customer_type", "price_sensitivity",
                       "trust_sensitivity", "comparison_thoroughness"},
          "urgency": int, "posted_at": pd.Timestamp,
          "workers": {worker_id: {"S", "true_reliability", "true_competence",
                                   "category_match_score", "price_fit",
                                   "verification_flag"}, ...},
        }
        Named "hidden_state_bundle" per Section 13's locked parameter name
        for both generation and replay call sites (see module docstring).
    rng : draw-source abstraction exposing for_stage(worker_id, stage) -> np.random.Generator
        NOT a raw np.random.Generator directly (RNG Plumbing Design Review,
        approved) -- either a SequentialDrawSource (generation call site,
        wraps the canonical (8,) namespace Generator, preserves today's
        exact sequential draw sequence) or a KeyedReplayDrawSource (replay
        call site, namespace (1000,), one independent Generator per
        (task_id, worker_id, stage)). run_cascade itself never constructs a
        SeedSequence and never knows which kind of source it was given --
        it only ever calls `rng.for_stage(worker_id, stage)` and then
        `.random()`/`.normal(...)` on the result, at each of its six
        stochastic draw points (examination, view, contact,
        booking_decision, completion, rating).

    A worker who fails any stage does not proceed to later stages (Section
    3): examination failure -> funnel_depth 0, no further draws for that
    worker in this pass. Every shown worker independently runs the
    examination/view/contact sequence (rank-decayed attention, not gated by
    whether an earlier-ranked worker was already booked); booking is then
    decided in a SEPARATE pass over exactly the contacted workers, in
    ascending rank order, stopping at the first success (Section 9: "For
    each candidate that reaches contact: generate booking_decision. If
    succeeds: stop further booking consideration") -- so at most one worker
    is booked per task, and workers ranked after the booked one are
    unaffected in their own already-computed examination/view/contact
    outcomes.

    Returns
    -------
    dict: {"interactions": [row dicts, one per shown worker, missing
    task_id/interaction_id/policy_id -- the caller (generate_behavior) adds
    those], "behavior_draws": [row dicts, one per REACHED stage only,
    missing task_id]}.
    """
    customer = hidden_state_bundle["customer"]
    urgency = hidden_state_bundle["urgency"]
    posted_at = hidden_state_bundle["posted_at"]
    worker_bundles = hidden_state_bundle["workers"]

    ordered = shown_list.sort_values("rank_position").reset_index(drop=True)

    interactions = []
    draws = []
    contacted_worker_ids = []  # ascending rank order, exactly the workers eligible for booking

    for _, row in ordered.iterrows():
        worker_id = row["worker_id"]
        rank_position = int(row["rank_position"])
        wb = worker_bundles[worker_id]

        funnel_depth = 0
        viewed_at = contacted_at = booked_at = completed_at = pd.NaT

        exam_p = examination_probability(rank_position, customer["comparison_thoroughness"], urgency)
        exam_outcome = bool(rng.for_stage(worker_id, "examination").random() < exam_p)
        draws.append({
            "worker_id": worker_id, "stage": "examination", "draw_probability": exam_p,
            "outcome": exam_outcome, "customer_rule_fired": _RULE_FIRED_BY_STAGE["examination"],
        })

        if exam_outcome:
            view_p = view_probability(wb["category_match_score"], wb["verification_flag"], wb["price_fit"], rank_position)
            view_outcome = bool(rng.for_stage(worker_id, "view").random() < view_p)
            draws.append({
                "worker_id": worker_id, "stage": "view", "draw_probability": view_p,
                "outcome": view_outcome, "customer_rule_fired": _RULE_FIRED_BY_STAGE["view"],
            })

            if view_outcome:
                funnel_depth = 1
                viewed_at = posted_at + _stage_offset("view", rank_position)

                contact_p = contact_probability(
                    wb["S"], customer["price_sensitivity"], customer["trust_sensitivity"],
                    wb["price_fit"], wb["category_match_score"], wb["verification_flag"],
                )
                contact_outcome = bool(rng.for_stage(worker_id, "contact").random() < contact_p)
                draws.append({
                    "worker_id": worker_id, "stage": "contact", "draw_probability": contact_p,
                    "outcome": contact_outcome, "customer_rule_fired": _RULE_FIRED_BY_STAGE["contact"],
                })

                if contact_outcome:
                    funnel_depth = 2
                    contacted_at = viewed_at + _stage_offset("contact", rank_position)
                    contacted_worker_ids.append(worker_id)

        interactions.append({
            "worker_id": worker_id,
            "rank_position": rank_position,
            "funnel_depth": funnel_depth,
            "booking_outcome": None,
            "rating": np.nan,
            "viewed_at": viewed_at,
            "contacted_at": contacted_at,
            "booked_at": booked_at,
            "completed_at": completed_at,
        })

    by_worker_id = {r["worker_id"]: r for r in interactions}

    booked_worker_id = None
    for worker_id in contacted_worker_ids:
        wb = worker_bundles[worker_id]
        book_p = booking_probability(
            wb["S"], customer["price_sensitivity"], customer["trust_sensitivity"],
            wb["price_fit"], wb["verification_flag"], customer["customer_type"],
        )
        book_outcome = bool(rng.for_stage(worker_id, "booking_decision").random() < book_p)
        draws.append({
            "worker_id": worker_id, "stage": "booking_decision", "draw_probability": book_p,
            "outcome": book_outcome, "customer_rule_fired": _RULE_FIRED_BY_STAGE["booking_decision"],
        })
        if book_outcome:
            booked_worker_id = worker_id
            row = by_worker_id[worker_id]
            row["funnel_depth"] = 3
            row["booked_at"] = row["contacted_at"] + _stage_offset("booking", row["rank_position"])
            break  # at most one booking per task -- stop further booking consideration

    if booked_worker_id is not None:
        row = by_worker_id[booked_worker_id]
        wb = worker_bundles[booked_worker_id]
        complete_p = completion_probability(wb["true_reliability"], wb["S"])
        complete_outcome = bool(rng.for_stage(booked_worker_id, "completion").random() < complete_p)
        if complete_outcome:
            row["funnel_depth"] = 4
            row["booking_outcome"] = "completed"
            row["completed_at"] = row["booked_at"] + _stage_offset("completion", row["rank_position"])
            row["rating"] = generate_rating(wb["true_competence"], rng.for_stage(booked_worker_id, "rating"))
        else:
            row["booking_outcome"] = "not_completed"

    return {"interactions": interactions, "behavior_draws": draws}


# ---------------------------------------------------------------------------
# Generation-side orchestration (Section 22: "Generation orchestration may
# live elsewhere" -- kept here, co-located with the cascade it drives, the
# same pattern suitability.compute_suitability and
# exposure_policy.generate_exposure already establish: a per-pair/per-task
# pure core plus one world-level looping entry point in the same module).
# ---------------------------------------------------------------------------

def build_task_hidden_state_bundle(
    observable_task_row: pd.Series,
    customer_row: pd.Series,
    shown_worker_ids,
    hidden_workers_idx: pd.DataFrame,
    observable_workers_idx: pd.DataFrame,
    suitability_by_pair: dict,
    taxonomy: dict,
) -> dict:
    """
    Assemble the single-task hidden_state_bundle run_cascade needs, purely
    from already-loaded in-memory DataFrames/Series (no filesystem access):
    hidden customer traits, the task's observable urgency/posted_at, and
    per-shown-worker hidden traits (true_reliability, true_competence),
    precomputed suitability S (looked up, never recomputed -- Section 17),
    and the small observable per-worker signals view/contact/booking
    probability are permitted to use.

    PUBLIC (Ground-Truth Reconstruction + Evaluation Input Seam milestone):
    this is the single canonical implementation of hidden_state_bundle
    construction -- `generate_behavior` below (world-generation time) and
    `simulator.replay` (re-exporting this exact function for evaluation-/
    experiments-side replay, alongside `KeyedReplayDrawSource`) both call
    it, unchanged. No second copy of this assembly logic exists anywhere in
    the repository. Deterministic and free of randomness: every value here
    is either read directly from an already-generated ground-truth/
    observable table or recomputed from purely OBSERVABLE fields
    (`category_match_score`, `price_fit` -- the same small heuristics
    `simulator.exposure_policy`/`simulator.candidate_filter` independently
    duplicate for their own purposes, never a hidden-truth substitute);
    `S` (suitability) is looked up from an already-computed table, never
    used as a stand-in for `true_competence`/`true_reliability`, which are
    read from hidden worker state directly and independently of it.
    """
    bridge_grants = _bridge_grants(taxonomy)
    task_id = observable_task_row["task_id"]
    task_category = observable_task_row["declared_category"]
    budget = observable_task_row["budget"]

    workers = {}
    for worker_id in shown_worker_ids:
        hw = hidden_workers_idx.loc[worker_id]
        ow = observable_workers_idx.loc[worker_id]
        workers[worker_id] = {
            "S": suitability_by_pair[(task_id, worker_id)],
            "true_reliability": float(hw["true_reliability"]),
            "true_competence": float(hw["true_competence"]),
            "category_match_score": _category_match_score(
                task_category, ow["declared_category"], ow["declared_subskill_tags"], bridge_grants
            ),
            "price_fit": _price_fit(ow["declared_price"], budget),
            "verification_flag": bool(ow["verification_flag"]),
        }

    return {
        "customer": {
            "customer_type": customer_row["customer_type"],
            "price_sensitivity": float(customer_row["price_sensitivity"]),
            "trust_sensitivity": float(customer_row["trust_sensitivity"]),
            "comparison_thoroughness": float(customer_row["comparison_thoroughness"]),
        },
        "urgency": int(observable_task_row["urgency"]),
        "posted_at": observable_task_row["posted_at"],
        "workers": workers,
    }


def generate_behavior(
    world_seed: int,
    observable_tasks: pd.DataFrame,
    observable_workers: pd.DataFrame,
    hidden_workers: pd.DataFrame,
    hidden_customers: pd.DataFrame,
    suitability: pd.DataFrame,
    exposure: pd.DataFrame,
    taxonomy: dict,
):
    """
    Generate the canonical observable interactions table and hidden
    behavior-draws table for every task, from already-generated `exposure`
    output (Section 17: "Do NOT recompute the exposure policy inside
    behavior_model.py... Do NOT create a second exposure definition") and
    already-generated `suitability` (Section 17: consumed, never
    recomputed).

    RNG (M16: Deterministic Event/RNG Semantics): still owns exactly the
    named behavior-generation namespace, SeedSequence(world_seed,
    spawn_key=(8,)) -- but each task now derives its OWN fresh, independent
    `KeyedGenerationDrawSource(world_seed, task_id)` (module docstring, "M16
    problem statement") rather than sharing one sequential Generator across
    every task, so a task's realized draws depend on its own logical
    identity (task_id, worker_id, stage), never on `observable_tasks`' row
    order or on how many draws any OTHER task consumed first. This is an
    INTENTIONAL, disclosed departure from the exact numeric sequence the
    prior `SequentialDrawSource`-based implementation produced (see M16's
    own final report for the compatibility contract: same distributions,
    same determinism, same schemas -- not the same literal random numbers)
    -- `SequentialDrawSource` itself remains defined and tested, but is no
    longer this function's default draw source.

    Returns (interactions_df, behavior_draws_df) with exactly
    INTERACTION_COLUMNS / BEHAVIOR_DRAW_COLUMNS. Tasks with no exposure rows
    (should not occur given a non-empty W(q), but handled defensively) are
    skipped -- only shown workers ever receive interaction or draw rows.
    """
    if len(exposure) == 0:
        return pd.DataFrame(columns=INTERACTION_COLUMNS), pd.DataFrame(columns=BEHAVIOR_DRAW_COLUMNS)

    hidden_workers_idx = hidden_workers.set_index("worker_id")
    observable_workers_idx = observable_workers.set_index("worker_id")
    hidden_customers_idx = hidden_customers.set_index("customer_id")
    observable_tasks_idx = observable_tasks.set_index("task_id", drop=False)
    suitability_by_pair = {
        (t, w): s for t, w, s in zip(suitability["task_id"], suitability["worker_id"], suitability["S"])
    }
    exposure_by_task = dict(tuple(exposure.groupby("task_id")))

    all_interactions = []
    all_draws = []
    interaction_counter = 0
    id_width = max(6, len(str(len(exposure))))

    for task_id in observable_tasks["task_id"]:
        shown = exposure_by_task.get(task_id)
        if shown is None or len(shown) == 0:
            continue

        task_row = observable_tasks_idx.loc[task_id]
        customer_row = hidden_customers_idx.loc[task_row["customer_id"]]
        shown_worker_ids = shown["worker_id"].tolist()

        bundle = build_task_hidden_state_bundle(
            task_row, customer_row, shown_worker_ids,
            hidden_workers_idx, observable_workers_idx, suitability_by_pair, taxonomy,
        )
        rng = KeyedGenerationDrawSource(world_seed, task_id)
        outcome = run_cascade(shown[["worker_id", "rank_position"]], bundle, rng)

        policy_id_by_worker = dict(zip(shown["worker_id"], shown["policy_id"]))
        for row in outcome["interactions"]:
            interaction_counter += 1
            all_interactions.append({
                "interaction_id": f"interaction_{interaction_counter:0{id_width}d}",
                "task_id": task_id,
                "worker_id": row["worker_id"],
                "rank_position": row["rank_position"],
                "funnel_depth": row["funnel_depth"],
                "booking_outcome": row["booking_outcome"],
                "rating": row["rating"],
                "viewed_at": row["viewed_at"],
                "contacted_at": row["contacted_at"],
                "booked_at": row["booked_at"],
                "completed_at": row["completed_at"],
                "policy_id": policy_id_by_worker[row["worker_id"]],
            })
        for draw in outcome["behavior_draws"]:
            all_draws.append({"task_id": task_id, **draw})

    interactions_df = pd.DataFrame(all_interactions, columns=INTERACTION_COLUMNS)
    draws_df = pd.DataFrame(all_draws, columns=BEHAVIOR_DRAW_COLUMNS)
    return interactions_df, draws_df
