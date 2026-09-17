"""
experiments/run_single.py

First vertical slice of the (world_config, model_config, seed) run pipeline
(canonical-architecture.md Section 29): resolve config -> acquire/build a
world -> load its observable tables -> fit train-only feature statistics ->
build per-task candidate feature frames for train/val/test -> construct a
Ranker -> fit -> score. `evaluation.harness.rank_candidates` (a separate,
pure module -- see its own docstring) then turns scores into a model's
full/shown ranking; that step is not duplicated here.

EXPOSURE + REPLAY ORCHESTRATION: a SEPARATE, independent computation from
model ranking -- `compute_actual_exposure` calls
`simulator.exposure_policy.apply_exposure_policy` (unmodified) over the
COMPLETE candidate pool W(q), never over a model's `shown_ranking`. Its
baseline heuristic never consumes a model ranking; the two are parallel
artifacts over the same W(q), not a pipeline where one produces the other.
`replay_actual_exposure` feeds ONLY the actual-exposure ordering into
`simulator.replay.replay_funnel` (also unmodified). Both consume/produce
`evaluation.harness.ActualExposure` (imported from there, not defined
here -- see that module's docstring for why the type itself lives
alongside `TaskRanking`/`RankingResult` rather than with the
simulator-calling functions that build one).

HIDDEN-STATE BUNDLE CONSTRUCTION: `build_replay_hidden_state_bundle` is pure
bookkeeping (indexing/lookup) that delegates ALL assembly semantics to
`simulator.replay.build_task_hidden_state_bundle` -- the single canonical
implementation (defined in `simulator.behavior_model`; see that module for
the real logic). This module never duplicates it. Ground-truth LOADING
(`GroundTruth`/`load_ground_truth`) is imported from
`evaluation.funnel_metrics` (Funnel Evaluation Harness milestone, Part 1 --
the ground-truth access boundary) -- not defined here, and not duplicated
here; that is now the one canonical ground-truth access path.

Evaluation metrics (oracle/funnel/exposure metrics, significance) and the
evaluation-input alignment seam (`evaluation.harness.build_evaluation_input`)
remain out of this module's scope -- this module only produces the pieces
those consume (`RankingResult`-shaped scores via `rank_candidates`
elsewhere, `ActualExposure` via `compute_actual_exposure`, interaction
dicts via `replay_actual_exposure`); it does not itself align them.

ORCHESTRATION, NOT COMPUTATION: every function here only WIRES already-built
pieces together. Candidate membership W(q) is computed exclusively by
`simulator.candidate_filter.compute_candidate_pool` (never re-derived here or
inside features/); feature values are computed exclusively by
`features.feature_sets.build_candidate_feature_frame`/the primitives it
dispatches to (never hand-calculated here); model scoring is computed
exclusively by the `Ranker` protocol's own `fit`/`score` (never reimplemented
here). This module's only job is to supply each of those with the right
already-loaded, observable-only arguments, in the right order, and to
validate the alignment invariants across the seams between them.

`experiments/` is the one package allowed to import `simulator/` freely
(world generation, candidate-pool construction) precisely because it is pure
orchestration -- unlike `features/`, `models/`, and `evaluation/`, it is not
scanned by tests/test_no_leakage_imports.py's `SIMULATOR_INTERNALS` check.
See the Evaluation/Experiment Harness Audit's "Architecture Violations"
section for why this reading of canonical-architecture.md Section 4 is the
correct one despite that section's own prose reading more restrictively in
isolation.

OBSERVABLE-ONLY BOUNDARY: this module reads hidden state nowhere. `build_world`
(called only on a cache miss) returns hidden tables too, but `acquire_world`
below immediately discards everything except the five canonical observable
tables into `ObservableWorld` -- hidden_workers/hidden_customers/hidden_tasks/
suitability/behavior_draws/exposure never cross out of `acquire_world`'s own
function body, in either the build or the cache-reuse path.
"""

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from evaluation.funnel_metrics import GroundTruth, load_ground_truth
from evaluation.harness import ActualExposure
from features.feature_sets import (
    FEATURE_SETS,
    FeatureBuildContext,
    build_candidate_feature_frame,
    fit_price_fallback_state,
)
from features.point_in_time import DEFAULT_COMMITMENT_DURATION_DAYS
from models.b0_nearest import B0Nearest
from models.b1_weighted import B1Weighted
from models.m10_history_lgbm_ranker import M10HistoryLGBMRanker
from models.m10_lite_booking_ranker import M10LiteBookingRanker
from models.m10_lite_lgbm_ranker import M10LiteLGBMRanker
from models.naive_booking_ranker import NaiveBookingRanker
from simulator import candidate_filter
from simulator import exposure_policy
from simulator import persistence
from simulator.replay import build_task_hidden_state_bundle, replay_funnel
from simulator.world_builder import build_world, compute_world_id, current_git_commit

# ---------------------------------------------------------------------------
# World acquisition
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ObservableWorld:
    """
    The five canonical OBSERVABLE tables for one world -- never hidden
    state, never suitability, never behavior_draws. Everything downstream
    of `acquire_world` (candidate-pool computation, feature construction,
    model fit/score) receives only this.
    """

    world_id: str
    workers: pd.DataFrame
    customers: pd.DataFrame
    tasks: pd.DataFrame
    interactions: pd.DataFrame
    split_assignment: pd.DataFrame


def _cache_is_valid(world_id: str, cache_root) -> bool:
    """
    True iff a cached world exists AND its recorded provenance still
    matches the current repository state -- canonical-architecture.md
    Section 25: "Cache validity additionally requires generation_code_commit
    (in world_meta.json) to match the current commit." `world_meta.json`
    merely EXISTING is not sufficient on its own (that was the prior,
    incomplete check); this closes that gap without inventing a new cache
    system -- still the same one file, same one marker, just actually read
    back and compared rather than only checked for existence.

    A missing `world_meta.json` is an ordinary cache miss (`False`). A
    present but malformed one (unreadable JSON, or missing the
    `generation_code_commit` key entirely -- an old-format meta file) is
    NEVER silently trusted: treated as invalid, exactly like a genuine
    commit mismatch, so the world is regenerated rather than reused. A
    `generation_code_commit` of `None` (git was unavailable at generation
    time, per `simulator.world_builder.current_git_commit`'s own graceful
    degradation) is compared against the current value as-is -- if git is
    still unavailable now too, both sides are `None` and the cache is
    accepted (there is no better signal available, and refusing every
    cache in a git-less environment would defeat caching entirely there);
    if git is available now but wasn't at generation time (or vice versa),
    that mismatch alone invalidates the cache.
    """
    meta_path = persistence.world_meta_path(world_id, cache_root=cache_root)
    if not meta_path.exists():
        return False
    try:
        meta = persistence.read_world_meta(world_id, cache_root=cache_root)
    except (OSError, ValueError):
        return False
    if "generation_code_commit" not in meta:
        return False
    return meta["generation_code_commit"] == current_git_commit()


def acquire_world(
    world_seed: int,
    world_config: dict,
    taxonomy: dict,
    zones: dict,
    *,
    ground_truth_root="data/ground_truth",
    observable_root="data/observable",
    cache_root="data/cache/worlds",
) -> ObservableWorld:
    """
    Identify the world `(world_seed, world_config, taxonomy, zones)` names
    (via `simulator.world_builder.compute_world_id` -- the single canonical
    world-identity formula, Section 25), reuse it if already persisted AND
    still valid, and build it exactly once otherwise -- never a second,
    independently maintained generation path.

    Cache check: `_cache_is_valid` -- `data/cache/worlds/<world_id>/
    world_meta.json` existing AND its `generation_code_commit` matching the
    current repository commit (Section 25's actual requirement; matches
    `persistence.py`'s `write_world_meta` docstring framing of
    `world_meta.json` as cache-validity provenance, now actually enforced
    rather than only recorded).

    - Cache hit: read the five observable tables from `observable_root`
      via `simulator.persistence`'s existing read_* functions. Hidden
      state is never read in this path.
    - Cache miss (including a STALE cache -- commit mismatch or malformed
      meta): call `simulator.world_builder.build_world` (which generates
      AND persists every canonical table as its own documented side effect,
      overwriting whatever was there -- no separate invalidation/deletion
      step is needed), then keep only its observable-table entries; its
      hidden_workers/hidden_customers/hidden_tasks/suitability/
      behavior_draws/exposure entries are discarded, never returned.

    Never computes a world itself, never re-implements generation.
    """
    world_id = compute_world_id(world_seed, world_config, taxonomy, zones)
    is_cached = _cache_is_valid(world_id, cache_root)

    if is_cached:
        workers = persistence.read_observable_workers(world_id, observable_root=observable_root)
        customers = persistence.read_observable_customers(world_id, observable_root=observable_root)
        tasks = persistence.read_observable_tasks(world_id, observable_root=observable_root)
        interactions = persistence.read_interactions(world_id, observable_root=observable_root)
        split_assignment = persistence.read_split_assignment(world_id, observable_root=observable_root)
    else:
        built = build_world(
            world_seed,
            world_config,
            taxonomy,
            zones,
            ground_truth_root=ground_truth_root,
            observable_root=observable_root,
            cache_root=cache_root,
        )
        workers = built["observable_workers"]
        customers = built["observable_customers"]
        tasks = built["observable_tasks"]
        interactions = built["interactions"]
        split_assignment = built["split_assignment"]

    return ObservableWorld(
        world_id=world_id,
        workers=workers,
        customers=customers,
        tasks=tasks,
        interactions=interactions,
        split_assignment=split_assignment,
    )


# ---------------------------------------------------------------------------
# Split handling -- the unit of splitting is TASK (canonical-architecture.md
# Sections 5, 20). This module never re-derives a split; it only reads the
# one already persisted/returned by simulator.world_builder.compute_split_assignment.
# ---------------------------------------------------------------------------

SPLIT_NAMES = ("train", "val", "test")


def tasks_for_split(world: ObservableWorld, split_name: str) -> pd.DataFrame:
    """
    The task rows belonging to one split, in deterministic order (posted_at
    ascending, task_id ascending as tie-break -- the same ordering
    `compute_split_assignment` itself sorts by, so this is not a new
    convention). Every candidate row built from this task list inherits its
    task's split membership for free -- candidate rows are never split
    independently.
    """
    joined = world.tasks.merge(
        world.split_assignment[["task_id", "split_name"]], on="task_id", how="inner",
    )
    selected = joined.loc[joined["split_name"] == split_name].drop(columns=["split_name"])
    return selected.sort_values(["posted_at", "task_id"], kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Candidate feature frame construction, one task then one split at a time.
# W(q) is computed HERE, and only here -- never inside features/.
# ---------------------------------------------------------------------------

def build_task_feature_frame(
    task: pd.Series,
    feature_set: str,
    world: ObservableWorld,
    taxonomy: dict,
    zones: dict,
    zone_centroid_map: dict,
    detour_factor: float,
    fitted_price_state: dict,
    *,
    commitment_duration_days: float = DEFAULT_COMMITMENT_DURATION_DAYS,
) -> pd.DataFrame:
    """
    Candidate feature frame for ONE task: compute W(q) via
    `simulator.candidate_filter.compute_candidate_pool` (the only place W(q)
    is computed in this pipeline), fix `worker_ids` from its result, and
    hand that plain ordered list to `features.feature_sets.FeatureBuildContext`
    / `build_candidate_feature_frame` -- which never recomputes candidate
    membership itself.

    `zone_centroid_map` (candidate_filter.zone_centroids(zones)'s output)
    and `zones` (the raw zones.yaml-shaped dict) are deliberately both
    passed in: `compute_candidate_pool` takes the former, `distance_ratio`
    (via FeatureBuildContext.zones) takes the latter -- two different real
    signatures, not a redundancy to collapse.

    `commitment_duration_days` (M20 fix -- keyword-only, DEFAULTS to
    `features.point_in_time.DEFAULT_COMMITMENT_DURATION_DAYS`, so every
    existing caller that does not pass it is completely unaffected):
    forwarded to `FeatureBuildContext`, which already had this exact field
    since M14 but was never handed a non-default value from here -- M15's
    own module docstring (`experiments.m15_capacity_evaluation`) named this
    gap explicitly ("WHY commitment_duration_days IS FIXED AT 2") and M19's
    own evaluation confirmed it as a real, active confound once a world's
    configured duration diverges from the default. A caller that knows its
    world's real `world_config["worker_capacity"]["commitment_duration_days"]`
    (when capacity is enabled) now passes it explicitly here; a caller with
    no such config (capacity absent/disabled, or a caller that simply does
    not need `worker_active_commitment_count` at all) is unaffected.
    """
    candidate_workers = candidate_filter.compute_candidate_pool(
        task, world.workers, taxonomy, zone_centroid_map, detour_factor,
    )
    worker_ids = candidate_workers["worker_id"].tolist()

    context = FeatureBuildContext(
        task=task,
        worker_ids=worker_ids,
        workers=world.workers,
        tasks=world.tasks,
        interactions=world.interactions,
        taxonomy=taxonomy,
        zones=zones,
        detour_factor=detour_factor,
        fitted_price_state=fitted_price_state,
        commitment_duration_days=commitment_duration_days,
    )
    return build_candidate_feature_frame(feature_set, context)


def build_split_feature_frame(
    feature_set: str,
    split_tasks: pd.DataFrame,
    world: ObservableWorld,
    taxonomy: dict,
    zones: dict,
    detour_factor: float,
    fitted_price_state: dict,
    *,
    commitment_duration_days: float = DEFAULT_COMMITMENT_DURATION_DAYS,
) -> pd.DataFrame:
    """
    Concatenate `build_task_feature_frame`'s output across every task in
    `split_tasks`, IN THE GIVEN ROW ORDER -- never re-sorted, never
    shuffled. `split_tasks` is expected to already be in the deterministic
    order `tasks_for_split` produces; this function does not re-derive or
    re-check that ordering, it only preserves whatever order it is given
    (mirroring every point_in_time.py primitive's own "preserve the caller's
    order, never impose one" discipline).

    A task whose candidate pool is empty (|W(q)| == 0) contributes zero rows
    -- `build_candidate_feature_frame` already handles an empty
    `worker_ids` list correctly (verified empirically before writing this:
    every primitive degrades to an empty, correctly-shaped Series with no
    special-casing needed), so no task is silently dropped or specially
    branched here; it is processed through the exact same code path as
    every other task and simply contributes nothing to the concatenated
    result.

    `commitment_duration_days` (M20 fix, keyword-only, same default as
    `build_task_feature_frame`'s own -- see that function's docstring):
    forwarded unchanged to every per-task call below, never altered per
    task. Every existing caller that omits it keeps the exact pre-M20
    behavior.
    """
    zone_centroid_map = candidate_filter.zone_centroids(zones)
    feature_names = FEATURE_SETS[feature_set]

    if len(split_tasks) == 0:
        return pd.DataFrame(columns=["task_id", "worker_id", *feature_names])

    frames = [
        build_task_feature_frame(
            task, feature_set, world, taxonomy, zones, zone_centroid_map, detour_factor, fitted_price_state,
            commitment_duration_days=commitment_duration_days,
        )
        for _, task in split_tasks.iterrows()
    ]
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Groups -- task_id per row, passed through to Ranker.fit unchanged. The
# LightGBM group-COUNT conversion belongs to M3 itself, not here (Evaluation/
# Experiment Harness Audit, "Task Groups").
# ---------------------------------------------------------------------------

def build_task_id_groups(feature_frame: pd.DataFrame) -> pd.Series:
    """`groups.iloc[i] == feature_frame.iloc[i]["task_id"]` by construction --
    this IS the task_id column, not a derived/reordered copy of it."""
    return feature_frame["task_id"].reset_index(drop=True)


def validate_groups_alignment(groups: pd.Series, feature_frame: pd.DataFrame) -> None:
    """
    Protects the future M3 contract (Evaluation/Experiment Harness Audit,
    "Task Groups"): confirms `groups` is exactly `feature_frame["task_id"]`,
    row for row, before `Ranker.fit` is ever called. Cheap and local, so
    enforced unconditionally rather than left as a documented-but-unchecked
    invariant.
    """
    if len(groups) != len(feature_frame):
        raise ValueError(
            f"validate_groups_alignment: groups has {len(groups)} row(s), "
            f"feature_frame has {len(feature_frame)} row(s)"
        )
    expected = feature_frame["task_id"].reset_index(drop=True)
    if not groups.reset_index(drop=True).equals(expected):
        raise ValueError(
            "validate_groups_alignment: groups is not exactly feature_frame['task_id'], "
            "row for row -- task-contiguous group boundaries would be silently wrong"
        )


# ---------------------------------------------------------------------------
# Model construction -- B0/B1/naive_booking only. model_type dispatch uses
# the existing config_loader.validate_model_config's own vocabulary; no
# parallel model-selection scheme is introduced.
# ---------------------------------------------------------------------------

# model_type (config_loader.ALLOWED_MODEL_TYPES) -> FEATURE_SETS key. Only
# the three model types actually implemented are listed -- M2/M3/M4 raise,
# deliberately, rather than guessing a naming convention for an undeclared
# FEATURE_SETS entry. naive_booking reuses B1's own 7-feature set verbatim
# (M9: a learned ranker over the identical observable features B1 uses,
# never a new feature set) -- see models/naive_booking_ranker.py.
_SUPPORTED_MODEL_TYPES: Mapping[str, str] = {
    "b0": "B0", "b1": "B1", "naive_booking": "B1",
    # M10-lite: the SAME learner family as naive_booking (M9), fit over the
    # EXPANDED "M10_LITE" feature set instead of "B1" -- a distinct,
    # separately-registered product-track model, never a redefinition of
    # what "naive_booking"/M9 itself is scored on (that mapping, above,
    # is untouched).
    "m10_lite": "M10_LITE",
    # M10_HISTORY + LightGBM: the SAME "M10_HISTORY" feature set the
    # feature-group ablation identified as strongest, fit with a different
    # learner family (models/m10_history_lgbm_ranker.py) -- a model-family
    # control experiment, never a redefinition of naive_booking/m10_lite's
    # own mappings above.
    "m10_history_lgbm": "M10_HISTORY",
    # M10_LITE + LightGBM: the SAME "M10_LITE" feature set m10_lite (the
    # LogisticRegression variant) already uses, fit with the SAME LightGBM
    # learner family as m10_history_lgbm (models/m10_lite_lgbm_ranker.py,
    # a thin subclass) -- isolates whether richer features (urgency,
    # budget_missing added on top of M10_HISTORY's 9) let LightGBM exploit
    # nonlinear structure, never a redefinition of any mapping above.
    "m10_lite_lgbm": "M10_LITE",
}

# model_type values whose fit() needs REWARD-LABELED training rows (task_id,
# worker_id, <features>, booking_reward) -- exposure-selected historical
# interactions, never the plain W(q) candidate frame B0/B1 fit on (they
# need no labels at all). naive_booking (M9), m10_lite, and m10_history_lgbm
# all need this. Built via experiments.reward_training_data.
# build_reward_training_frame -- imported locally, inside run_single()
# itself, never at this module's top level: that module already imports
# FROM this one (ObservableWorld, build_split_feature_frame), so a
# module-level import here would be a circular import; a call-time-only
# import inside the one function that needs it avoids that without any
# change to reward_training_data.py.
_MODEL_TYPES_REQUIRING_REWARD_TRAINING_DATA = frozenset(
    {"naive_booking", "m10_lite", "m10_history_lgbm", "m10_lite_lgbm"}
)


def feature_set_for_model_type(model_type: str) -> str:
    if model_type not in _SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"feature_set_for_model_type: unsupported model_type {model_type!r} -- "
            f"only {sorted(_SUPPORTED_MODEL_TYPES)} are implemented (M2/M3/M4 are later milestones)"
        )
    return _SUPPORTED_MODEL_TYPES[model_type]


def build_ranker(model_config: dict):
    """
    Construct the Ranker named by `model_config["model_type"]` -- an
    already-loaded, already-validated model config (e.g. via
    `simulator.config_loader.load_and_validate_model_config`), never a file
    path. B1 weights are read from `model_config["weights"]` exactly as
    `models/b1_weighted.py`'s own module docstring specifies the harness
    should supply them -- never duplicated as a literal dict here.
    `naive_booking`/`m10_lite`/`m10_history_lgbm`/`m10_lite_lgbm` need no
    config beyond `model_type`/`model_seed` -- none of `NaiveBookingRanker()`,
    `M10LiteBookingRanker()`, `M10HistoryLGBMRanker()`, `M10LiteLGBMRanker()`
    takes constructor arguments (models/naive_booking_ranker.py, models/
    m10_lite_booking_ranker.py, models/m10_history_lgbm_ranker.py, models/
    m10_lite_lgbm_ranker.py).
    """
    model_type = model_config.get("model_type")
    if model_type not in _SUPPORTED_MODEL_TYPES:
        raise ValueError(
            f"build_ranker: unsupported model_type {model_type!r} -- "
            f"only {sorted(_SUPPORTED_MODEL_TYPES)} are implemented (M2/M3/M4 are later milestones)"
        )
    if model_type == "b0":
        return B0Nearest()
    if model_type == "b1":
        return B1Weighted(weights=model_config["weights"])
    if model_type == "m10_lite":
        return M10LiteBookingRanker()
    if model_type == "m10_history_lgbm":
        return M10HistoryLGBMRanker()
    if model_type == "m10_lite_lgbm":
        return M10LiteLGBMRanker()
    return NaiveBookingRanker()


def _build_train_fit_input(
    model_type: str,
    feature_frames: Mapping[str, pd.DataFrame],
    world: ObservableWorld,
    taxonomy: dict,
    zones: dict,
    detour_factor: float,
    fitted_price_state: dict,
    feature_set: str,
) -> pd.DataFrame:
    """
    What gets passed as `ranker.fit`'s `train_features` argument -- the
    plain `feature_frames["train"]` W(q) frame (no labels) for every model
    type except those in `_MODEL_TYPES_REQUIRING_REWARD_TRAINING_DATA`,
    for which it is instead the reward-labeled, exposure-selected frame
    `experiments.reward_training_data.build_reward_training_frame` builds
    (task_id, worker_id, <features>, booking_reward) -- imported locally
    here, not at module level (see `_MODEL_TYPES_REQUIRING_REWARD_TRAINING_
    DATA`'s own comment for why). `tasks_for_split(world, "train")` and
    `fitted_price_state` are reused exactly as already computed by
    `run_single` -- never refit, never re-derived.
    """
    if model_type not in _MODEL_TYPES_REQUIRING_REWARD_TRAINING_DATA:
        return feature_frames["train"]

    from experiments.reward_training_data import build_reward_training_frame

    return build_reward_training_frame(
        world, taxonomy, zones, detour_factor, fitted_price_state,
        tasks_for_split(world, "train"), feature_set=feature_set,
    )


# ---------------------------------------------------------------------------
# Score alignment + result assembly. No ranking, no top-N, no exposure, no
# replay -- this milestone stops at aligned (task_id, worker_id, score).
# ---------------------------------------------------------------------------

def _validate_score_alignment(scores: np.ndarray, feature_frame: pd.DataFrame) -> None:
    if len(scores) != len(feature_frame):
        raise ValueError(
            f"_validate_score_alignment: ranker returned {len(scores)} score(s) for "
            f"{len(feature_frame)} candidate row(s)"
        )


def attach_scores(feature_frame: pd.DataFrame, scores: np.ndarray, *, split_name: str, model_type: str) -> pd.DataFrame:
    """
    (task_id, worker_id, score, split, model_type) -- `scores[i]` paired
    with `feature_frame.iloc[i]`'s own (task_id, worker_id), by direct
    positional assignment, never a join/sort that could silently realign.
    """
    _validate_score_alignment(scores, feature_frame)
    result = feature_frame[["task_id", "worker_id"]].copy()
    result["score"] = np.asarray(scores)
    result["split"] = split_name
    result["model_type"] = model_type
    return result


@dataclass(frozen=True)
class ExperimentRunResult:
    """
    Everything the next milestone (ranking / exposure / replay / evaluation)
    needs to pick up from here. Deliberately not persisted to `runs/` --
    that contract is a later milestone's design decision, not this one's.
    """

    world_id: str
    world_seed: int
    model_seed: int
    model_type: str
    feature_set: str
    feature_frames: Mapping[str, pd.DataFrame]  # split_name -> (task_id, worker_id, <features>)
    scores: Mapping[str, pd.DataFrame]  # split_name -> (task_id, worker_id, score, split, model_type)


def run_single(
    *,
    world_seed: int,
    world_config: dict,
    taxonomy: dict,
    zones: dict,
    model_config: dict,
    ground_truth_root="data/ground_truth",
    observable_root="data/observable",
    cache_root="data/cache/worlds",
) -> ExperimentRunResult:
    """
    The first vertical slice, end to end:

        acquire_world -> fit_price_fallback_state (train only, once) ->
        {train, val, test} candidate feature frames -> build_ranker ->
        ranker.fit(train_fit_input, train_groups, model_seed) ->
        ranker.score(...) for every split -> aligned score frames.

        `train_fit_input` is `feature_frames["train"]` for every model
        type except those needing reward-labeled training rows (currently
        only `naive_booking`), for which it is instead the exposure-
        selected, reward-labeled frame `_build_train_fit_input` builds via
        `experiments.reward_training_data.build_reward_training_frame`
        (unchanged, reused verbatim) -- see that helper's own docstring.

    `world_config["detour_factor"]` is reused as-is (already a required
    world-config field, `simulator.config_loader.validate_world_config`) --
    never re-supplied as a separate parameter. `world_seed` and
    `model_config["model_seed"]` are kept fully independent: `world_seed`
    only ever reaches `acquire_world`; `model_config["model_seed"]` only
    ever reaches `ranker.fit`. Neither is used for anything else here, and
    no new randomness of any kind is introduced by this function.
    """
    world = acquire_world(
        world_seed, world_config, taxonomy, zones,
        ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
    )

    fitted_price_state = fit_price_fallback_state(world.tasks, world.split_assignment)

    model_type = model_config["model_type"]
    feature_set = feature_set_for_model_type(model_type)
    detour_factor = world_config["detour_factor"]

    feature_frames = {
        split_name: build_split_feature_frame(
            feature_set,
            tasks_for_split(world, split_name),
            world,
            taxonomy,
            zones,
            detour_factor,
            fitted_price_state,
        )
        for split_name in SPLIT_NAMES
    }

    ranker = build_ranker(model_config)
    train_groups = build_task_id_groups(feature_frames["train"])
    validate_groups_alignment(train_groups, feature_frames["train"])

    train_fit_input = _build_train_fit_input(
        model_type, feature_frames, world, taxonomy, zones, detour_factor, fitted_price_state, feature_set,
    )

    model_seed = model_config["model_seed"]
    ranker.fit(train_fit_input, train_groups, model_seed)

    scores = {
        split_name: attach_scores(
            feature_frames[split_name],
            ranker.score(feature_frames[split_name]),
            split_name=split_name,
            model_type=model_type,
        )
        for split_name in SPLIT_NAMES
    }

    return ExperimentRunResult(
        world_id=world.world_id,
        world_seed=world_seed,
        model_seed=model_seed,
        model_type=model_type,
        feature_set=feature_set,
        feature_frames=feature_frames,
        scores=scores,
    )


# ---------------------------------------------------------------------------
# Exposure + replay orchestration.
#
# THREE DISTINCT ARTIFACTS OVER THE SAME W(q), NEVER CONFLATED (Exposure +
# Replay Integration milestone):
#   1. model full ranking     -- evaluation.harness.TaskRanking.full_ranking
#   2. model shown ranking    -- evaluation.harness.TaskRanking.shown_ranking
#   3. actual exposure        -- ActualExposure.exposed_ranking, below
#
# (1) and (2) are a candidate MODEL's own opinion, computed by
# evaluation.harness.rank_candidates from that model's scores. (3) is the
# BASELINE policy's actual output, computed by
# simulator.exposure_policy.apply_exposure_policy -- a function that has NO
# parameter for a model ranking at all; its deterministic branch always uses
# its own observable heuristic (category-match + distance), never a
# candidate model's score. These are independent, parallel computations
# over the same candidate pool, not a pipeline where one derives the other
# -- studying how they differ IS the exposure/selection-bias research
# question this project exists to ask. Only (3) ever reaches replay; (1)
# and (2) never do.
#
# `simulator.exposure_policy` and `simulator.replay` are imported directly
# here, not through evaluation/ -- evaluation/ is mechanically forbidden
# from importing `simulator.exposure_policy` at all (tests/
# test_no_leakage_imports.py's FORBIDDEN_FOR_EVALUATION includes it; only
# simulator.replay is the sanctioned back-edge), so this orchestration
# cannot live there without contaminating the pure ranking seam. It stays
# here, in experiments/, which is unrestricted precisely because it is pure
# orchestration -- consistent with how candidate-pool computation already
# lives here rather than in features/.
#
# `ActualExposure` ITSELF (the plain data shape this section's functions
# return/consume) lives in evaluation/harness.py, not here (Funnel
# Evaluation Harness milestone) -- it has no simulator dependency of its
# own, unlike the functions below that build one, so it belongs with its
# evaluation-side siblings (TaskRanking, RankingResult). Imported from
# there at the top of this module.
# ---------------------------------------------------------------------------

def build_exposure_rng(world_seed: int) -> np.random.Generator:
    """
    The sanctioned exposure-randomization RNG source (canonical-
    architecture.md Section 26): SeedSequence(world_seed,
    spawn_key=exposure_policy.EXPOSURE_SPAWN_KEY) -- the exact namespace
    `simulator.exposure_policy.generate_exposure` itself derives internally
    via its own private `_stage_rng`, reconstructed here from that module's
    PUBLIC `EXPOSURE_SPAWN_KEY` constant rather than an invented namespace.

    Exposure RNG is a single SEQUENTIAL stream (unlike replay's
    independently-keyed-per-task RNG) -- construct ONE Generator per
    exposure-computation run and thread it across tasks in order, exactly
    as `generate_exposure` does for a whole world; never construct a fresh
    one per task.
    """
    seed_seq = np.random.SeedSequence(entropy=world_seed, spawn_key=exposure_policy.EXPOSURE_SPAWN_KEY)
    return np.random.default_rng(seed_seq)


def compute_actual_exposure(
    task: pd.Series,
    candidate_workers: pd.DataFrame,
    taxonomy: dict,
    zone_centroid_map: dict,
    detour_factor: float,
    epsilon: float,
    top_n: int,
    rng: np.random.Generator,
    policy_id: str = exposure_policy.DEFAULT_POLICY_ID,
) -> ActualExposure:
    """
    The baseline exposure policy's actual exposure for one task -- a thin
    wrapper around `simulator.exposure_policy.apply_exposure_policy`
    (unmodified; all randomization, the deterministic-heuristic branch, top-N
    truncation, and propensity computation happen there, not here).

    `candidate_workers` MUST be the COMPLETE candidate pool W(q) -- e.g. the
    same DataFrame `simulator.candidate_filter.compute_candidate_pool`
    produced for this task -- never a model's `shown_ranking`-restricted
    subset. apply_exposure_policy's epsilon branch permutes exactly the
    `candidate_workers` it is given; passing anything less than the full
    pool would make that permutation's distribution wrong, and would let a
    model's own ranking silently bias which workers the epsilon branch can
    even reach -- exactly the confound this separation exists to prevent.
    """
    exposure_records = exposure_policy.apply_exposure_policy(
        task, candidate_workers, taxonomy, zone_centroid_map, detour_factor, epsilon, top_n, policy_id, rng,
    )
    ordered = exposure_records.sort_values("rank_position", kind="mergesort")
    return ActualExposure(
        task_id=task["task_id"],
        policy_id=policy_id,
        exposed_ranking=tuple(ordered["worker_id"]),
        exposure_records=exposure_records,
    )


def replay_actual_exposure(exposure: ActualExposure, hidden_state_bundle: dict, rng) -> dict:
    """
    The only sanctioned path from actual exposure to observed behavior:
    `exposure.exposed_ranking` -- never a model's full_ranking or
    shown_ranking -- passed unchanged into `simulator.replay.replay_funnel`
    (also unmodified: same three-argument contract, same validation, same
    pure-adapter-around-run_cascade behavior). This function adds no
    behavior beyond that single call; it exists so the correct causal input
    to replay is named and typed (`ActualExposure`), not merely convention.

    `hidden_state_bundle` and `rng` (a `KeyedReplayDrawSource(world_seed,
    task_id)`, re-exported by `simulator.replay`) are supplied by the
    caller exactly as `replay_funnel` already requires -- constructing a
    real `hidden_state_bundle` from a generated world's ground truth is not
    solved by this module (see module docstring / milestone report); this
    function only wires an already-built bundle to an already-computed
    exposure.
    """
    return replay_funnel(list(exposure.exposed_ranking), hidden_state_bundle, rng)


# ---------------------------------------------------------------------------
# Hidden-state bundle construction (Ground-Truth Reconstruction milestone;
# ground-truth LOADING moved out this milestone -- see below).
#
# `build_replay_hidden_state_bundle` is pure bookkeeping (index by
# worker_id/customer_id, look up the one task's customer row), then a
# single delegating call to `simulator.replay.build_task_hidden_state_bundle`
# -- THE canonical hidden-state-bundle assembly implementation (defined in
# simulator/behavior_model.py). This function never performs a stochastic
# draw, never imports models/features/ranking/exposure, and never uses
# simulator.suitability as a substitute for true_competence/true_reliability
# -- S is a distinct, separately-required replay field (see
# build_task_hidden_state_bundle's own docstring), read from the
# already-computed suitability table, never derived from or replacing
# hidden worker state.
#
# `GroundTruth`/`load_ground_truth` (disk I/O) moved to
# evaluation/funnel_metrics.py this milestone (Funnel Evaluation Harness,
# Part 1 -- the ground-truth access boundary) -- canonical-architecture.md's
# own prose already named that file as owning ground-truth read
# permission, and keeping the loading logic here as well would have left
# two competing implementations. Imported from there at the top of this
# module; this is now the only place that combines it with `ObservableWorld`
# (an experiments-only type evaluation/ must never depend on -- the
# reverse dependency direction).
# ---------------------------------------------------------------------------

def build_replay_hidden_state_bundle(
    task: pd.Series,
    shown_worker_ids: Sequence[str],
    world: ObservableWorld,
    ground_truth: GroundTruth,
    taxonomy: dict,
) -> dict:
    """
    Bookkeeping only: index the already-loaded observable/hidden tables by
    worker_id, look up this one task's customer row by its customer_id,
    then delegate entirely to `simulator.replay.build_task_hidden_state_bundle`
    (re-exported from simulator.behavior_model) for the actual assembly. No
    hidden-state semantics live here -- this function could not silently
    diverge from the canonical implementation even by accident, because it
    never computes a hidden-state field itself.

    `shown_worker_ids` must be exactly the worker_ids about to be replayed
    (e.g. an `ActualExposure.exposed_ranking`) -- never every worker in the
    world and never W(q) "just in case": build_task_hidden_state_bundle
    only ever builds state for the workers it is asked for, and this
    function passes that list straight through unchanged.

    Uses ONLY generated ground truth (`ground_truth`) and already-loaded
    observable data (`world`, `task`) -- never reads observable
    interactions, never infers a hidden value from an observed outcome.
    """
    hidden_customers_idx = ground_truth.hidden_customers.set_index("customer_id")
    customer_row = hidden_customers_idx.loc[task["customer_id"]]
    hidden_workers_idx = ground_truth.hidden_workers.set_index("worker_id")
    observable_workers_idx = world.workers.set_index("worker_id")

    return build_task_hidden_state_bundle(
        task,
        customer_row,
        shown_worker_ids,
        hidden_workers_idx,
        observable_workers_idx,
        ground_truth.suitability_by_pair,
        taxonomy,
    )
