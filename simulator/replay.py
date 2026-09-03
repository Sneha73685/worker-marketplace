"""
simulator/replay.py

The single, narrow entry point evaluation/ is permitted to import from
simulator/ (canonical-architecture.md Sections 4, 13, 22). No other simulator
MODULE (hidden_state, suitability, world_builder, candidate_filter,
exposure_policy, behavior_model, worker_gen, customer_gen, task_gen,
persistence) may be imported DIRECTLY by evaluation/ -- enforced by
tests/test_no_leakage_imports.py, which checks which module an `import`
statement names, not a re-exported symbol's true origin. This module
re-exports a small, explicitly curated set of symbols FROM those otherwise-
forbidden modules (KeyedReplayDrawSource and build_task_hidden_state_bundle
from behavior_model; read_hidden_worker_state, read_hidden_customer_state,
and read_suitability from persistence) specifically so evaluation/ can reach
exactly what it needs through this one sanctioned module, never a second
import path. This is the SAME mechanism used for every symbol below, applied
consistently -- not a new "backdoor" invented per symbol.

replay_funnel() is a PURE ADAPTER around simulator.behavior_model.run_cascade
-- the single, unmodified source of truth for the examination/view/contact/
booking/completion/rating cascade. Replay never reimplements any of that
logic; it only converts a candidate model's `ranking` into the shown_list
shape run_cascade already expects, calls run_cascade, and returns its result
unchanged. This makes replay COUNTERFACTUAL evaluation machinery: it answers
"what would this ranking produce", never a reconstruction of the historical
interactions generated at world-build time under the baseline exposure
policy's own sequential (8,)-namespace draws -- replay's draws always come
from the separate, model-identity-independent (1000,) namespace instead (see
`rng` below), regardless of whether the replayed ranking happens to coincide
with the original shown list.

`ranking` is an ordered list[str] of worker_id -- list order defines rank
(rank_position = index + 1), never a separate caller-supplied rank array.

`hidden_state_bundle` is an explicit, task-scoped, already-loaded argument in
exactly the shape run_cascade itself requires -- this function never reads
from disk or exposes a path to arbitrary simulator state; the caller is
responsible for loading/assembling that narrow bundle using its own
already-granted ground-truth access. `build_task_hidden_state_bundle` is
re-exported below (Ground-Truth Reconstruction + Evaluation Input Seam
milestone) specifically so that caller never has to duplicate this
assembly logic -- it is the single canonical implementation, defined in
simulator.behavior_model (co-located with run_cascade, the function it
assembles input for) and used unchanged both at world-generation time and
here. replay_funnel never widens the bundle's shape for its own
bookkeeping (e.g. it does not require or add a task_id key) -- the caller
already knows which task it replayed.

`rng` is an already-constructed draw-source object exposing
for_stage(worker_id, stage) -> Generator-like (simulator.behavior_model's
draw-source abstraction, RNG Plumbing Design Review). At replay time this is
concretely a KeyedReplayDrawSource(world_seed, task_id) -- constructed by the
CALLER, never by this module. KeyedReplayDrawSource is re-exported below
specifically so evaluation/ has a sanctioned way to construct one without
ever importing simulator.behavior_model directly. Its namespace
(SeedSequence(world_seed, spawn_key=(1000, task_id_int, worker_id_int,
stage_index))) is independent of every world-generation namespace (1)-(8)
and, critically, of model identity -- replaying the same task under
different rankings always draws from the same paired stream, which is what
makes counterfactual model comparison sound. replay_funnel itself never
constructs a SeedSequence, never derives a seed, never accepts world_seed as
a parameter, and never calls .random()/.normal() directly -- it only ever
passes `rng` straight through to run_cascade.

replay_funnel is pure with respect to filesystem/global state: no file
reads, no file writes, no data-store or path access, no global mutable
state, no model invocation. It does not recompute candidate-pool
eligibility (that already happened upstream of scoring, per the execution
contract) and it does not compute any evaluation metric (booking rate,
completion rate, oracle metrics, ...) -- those belong to evaluation/.
`build_task_hidden_state_bundle`, also re-exported here, is equally pure in
this sense: it only assembles already-loaded in-memory tables (see its own
docstring in simulator/behavior_model.py) and performs no file I/O and no
random draws of its own.

`read_hidden_worker_state`/`read_hidden_customer_state`/`read_suitability`
(Funnel Evaluation Harness milestone) are re-exported unchanged from
simulator.persistence -- this module still performs no file I/O ITSELF
(replay_funnel/build_task_hidden_state_bundle remain exactly as pure as
before); it only widens the sanctioned re-export surface so
evaluation/funnel_metrics.py's `load_ground_truth` (the one canonical
ground-truth access path -- see that module) can read
data/ground_truth/<world_id>/{hidden_worker_state,hidden_customer_state,
suitability}.parquet without importing simulator.persistence directly,
which tests/test_no_leakage_imports.py forbids for all of evaluation/.
"""

from collections import Counter

import pandas as pd

from simulator.behavior_model import (  # noqa: F401 (re-exported for evaluation/experiments)
    KeyedReplayDrawSource,
    build_task_hidden_state_bundle,
    run_cascade,
)
from simulator.persistence import (  # noqa: F401 (re-exported for evaluation/funnel_metrics.py)
    read_hidden_customer_state,
    read_hidden_worker_state,
    read_suitability,
)

_REQUIRED_TOP_LEVEL_KEYS = ("customer", "urgency", "posted_at", "workers")
_REQUIRED_CUSTOMER_FIELDS = ("customer_type", "price_sensitivity", "trust_sensitivity", "comparison_thoroughness")
_REQUIRED_WORKER_FIELDS = ("S", "true_reliability", "true_competence", "category_match_score", "price_fit", "verification_flag")


def _validate_ranking(ranking) -> None:
    """
    ranking must be a list/tuple of worker_id strings, no duplicates. This is
    a plain type/shape check -- it never parses or validates a worker_id's
    numeric-suffix format; that already happens, once, inside
    KeyedReplayDrawSource.for_stage (simulator/behavior_model.py's
    _extract_id_int) the moment run_cascade reaches a stage for that worker.
    Duplicating that parser here would be a second, driftable copy of
    validation logic that already exists and already fails loudly.
    """
    if not isinstance(ranking, (list, tuple)):
        raise ValueError(f"replay_funnel: ranking must be a list/tuple of worker_id strings, got {ranking!r}")
    for worker_id in ranking:
        if not isinstance(worker_id, str):
            raise ValueError(f"replay_funnel: ranking must contain only worker_id strings, got {worker_id!r}")
    duplicates = sorted(worker_id for worker_id, count in Counter(ranking).items() if count > 1)
    if duplicates:
        raise ValueError(f"replay_funnel: ranking contains duplicate worker_id(s): {duplicates}")


def _validate_hidden_state_bundle(hidden_state_bundle, ranking) -> None:
    """
    hidden_state_bundle must carry exactly run_cascade's required shape --
    never a task_id key (deliberately excluded, see module docstring) -- and
    every worker referenced by `ranking` must have a matching, complete
    entry. A ranked worker absent from hidden_state_bundle["workers"] is
    rejected here rather than left to surface as an opaque KeyError deep
    inside run_cascade; this is also, by construction, replay's only form of
    candidate-pool-membership enforcement (replay never recomputes W(q)
    itself -- the caller is responsible for supplying a bundle scoped to a
    valid candidate set).
    """
    if not isinstance(hidden_state_bundle, dict):
        raise ValueError(f"replay_funnel: hidden_state_bundle must be a dict, got {hidden_state_bundle!r}")

    missing_top_level = [key for key in _REQUIRED_TOP_LEVEL_KEYS if key not in hidden_state_bundle]
    if missing_top_level:
        raise ValueError(f"replay_funnel: hidden_state_bundle missing required key(s): {missing_top_level}")

    customer = hidden_state_bundle["customer"]
    missing_customer_fields = [field for field in _REQUIRED_CUSTOMER_FIELDS if field not in customer]
    if missing_customer_fields:
        raise ValueError(f"replay_funnel: hidden_state_bundle['customer'] missing required field(s): {missing_customer_fields}")

    workers = hidden_state_bundle["workers"]
    for worker_id in ranking:
        if worker_id not in workers:
            raise ValueError(
                f"replay_funnel: ranking references worker_id {worker_id!r} with no matching entry in "
                "hidden_state_bundle['workers'] -- every ranked worker must have explicit state supplied "
                "by the caller (replay never recomputes the candidate pool)"
            )
        missing_worker_fields = [field for field in _REQUIRED_WORKER_FIELDS if field not in workers[worker_id]]
        if missing_worker_fields:
            raise ValueError(
                f"replay_funnel: hidden_state_bundle['workers'][{worker_id!r}] missing required field(s): {missing_worker_fields}"
            )


def _build_shown_list(ranking) -> pd.DataFrame:
    """
    ranking (ordered worker_id list) -> the exact shown_list shape
    run_cascade requires: worker_id + rank_position, rank_position derived
    solely from list order (index + 1) -- never a caller-supplied rank
    array. Pure, deterministic, in-memory only.
    """
    return pd.DataFrame({
        "worker_id": list(ranking),
        "rank_position": list(range(1, len(ranking) + 1)),
    })


def replay_funnel(ranking, hidden_state_bundle, rng) -> dict:
    """
    Pure counterfactual replay: converts `ranking` into run_cascade's
    shown_list shape and calls run_cascade(shown_list, hidden_state_bundle,
    rng) unchanged -- no cascade logic is reimplemented here. Returns
    run_cascade's own {"interactions": [...], "behavior_draws": [...]}
    result exactly as produced, with no added/renamed fields (no task_id,
    model_id, interaction_id, or policy_id) and no computed metrics.

    An empty `ranking` is valid and returns {"interactions": [],
    "behavior_draws": []} without invoking `rng` at all -- run_cascade's own
    empty-shown_list handling already degrades correctly with zero
    stochastic draws, so no special-case branch is needed here.
    """
    _validate_ranking(ranking)
    _validate_hidden_state_bundle(hidden_state_bundle, ranking)

    shown_list = _build_shown_list(ranking)
    return run_cascade(shown_list, hidden_state_bundle, rng)
