"""
evaluation/harness.py

Two responsibilities live here, deliberately kept in one file rather than
split across a new `evaluation/ranking.py`: canonical-architecture.md
Section 3's frozen repository tree names exactly five files under
`evaluation/` -- `oracle_metrics.py`, `funnel_metrics.py`,
`exposure_metrics.py`, `significance.py`, `harness.py` -- with no
`ranking.py` among them, and `models/base.py`'s own docstring already names
this file specifically: "score() returns one value per row; THE EVALUATION
HARNESS, not the model, sorts descending within a task group." Both are
compelling, concrete reasons to place the ranking seam here rather than
introduce an undeclared file.

1. THE RANKING SEAM: `rank_candidates` turns an aligned (task_id,
   worker_id, score) frame -- e.g. `ExperimentRunResult.scores[split]`
   from experiments/run_single.py, or any equivalently-shaped frame --
   into a deterministic, task-grouped ordering: `score DESC, worker_id
   ASC`, with an explicit full ranking (every candidate) and a shown
   ranking (`full[:top_n]`). Pure: a plain DataFrame in, no randomness, no
   filesystem, no simulator/model/experiments import.

2. ACTUAL EXPOSURE'S SHAPE: `ActualExposure` -- moved here this milestone
   (Funnel Evaluation Harness) from experiments/run_single.py, where it
   was originally defined alongside `compute_actual_exposure` (the
   function that PRODUCES one, which needs `simulator.exposure_policy`
   and therefore cannot live here). The TYPE itself has no such
   dependency -- it is a plain data shape (task_id, policy_id,
   exposed_ranking, exposure_records), exactly like `TaskRanking`/
   `RankingResult` alongside it -- so it belongs with its evaluation-side
   siblings, not with the simulator-calling function that builds it.
   `experiments/run_single.py` now imports it from here (a forward
   dependency, matching the canonical `evaluation -> experiments`
   direction); `compute_actual_exposure` and `replay_actual_exposure`
   still live in `experiments/run_single.py`, unchanged, and still import
   `simulator.exposure_policy`/`simulator.replay` directly.

3. THE EVALUATION INPUT SEAM (Funnel Evaluation Harness milestone):
   `build_task_evaluation_record`/`build_evaluation_input` align model
   ranking, actual exposure, and observed interactions by `(task_id,
   worker_id)` into `TaskEvaluationRecord`/`EvaluationInput` -- the
   canonical, stable structure future metric modules (oracle/funnel/
   exposure) will consume. Equally pure: takes already-in-memory
   `TaskRanking`/`ActualExposure`/interaction dicts, never reads a file,
   never imports `simulator/`, `models/`, or `experiments/`, never
   computes a metric. See the "Evaluation input alignment" section below
   for the full contract.

4. THE TWO METRIC ENTRY POINTS (still deferred, unchanged from the prior
   stub): will orchestrate a (model, split, seed) run into a metrics
   report, exposing TWO distinctly-named entry points (canonical-
   architecture.md Sections 22, 24):

       evaluate_funnel_validation(...)  -- safe inside a tuning/sweep loop
       evaluate_oracle_test(...)        -- called once per frozen configuration

   experiments/run_sweep.py and run_ablation.py must only ever call the
   former in their internal comparison loops. This separation is the
   structural enforcement of "oracle-test metrics cannot enter model
   tuning" (canonical-architecture.md Section 22). Implementation deferred
   to a later milestone (oracle/funnel/exposure metrics, significance).
"""

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

REQUIRED_SCORE_COLUMNS = ("task_id", "worker_id", "score")


@dataclass(frozen=True)
class RankedCandidate:
    """
    One candidate's position within a specific ranking (a `TaskRanking`'s
    `full_ranking` or `shown_ranking`). `rank` is always 1-indexed and
    always derived from the candidate's position in that list at
    construction time -- `rank_candidates` never accepts a caller-supplied
    rank array, and this dataclass has no way to be constructed with a
    rank inconsistent with its own list position (see `_build_task_ranking`
    below, the only place these are ever built).
    """

    worker_id: str
    score: float
    rank: int


@dataclass(frozen=True)
class TaskRanking:
    """
    One task's complete ranking: `full_ranking` orders EVERY candidate that
    appeared for this task in the input score frame (never truncated);
    `shown_ranking` is `full_ranking[:top_n]`, a pure slice of it. Both are
    tuples of `RankedCandidate` -- worker_id, score, and rank travel
    together, so "what was worker W's score and rank for task T" never
    requires rejoining against an unrelated feature frame. A caller that
    wants a plain `list[str]` of worker IDs (e.g. to hand to a future
    `simulator.replay.replay_funnel` call) uses `ranking_worker_ids(...)`
    below rather than a second stored field -- storing both would duplicate
    the same ordering twice for no benefit.
    """

    task_id: str
    full_ranking: tuple[RankedCandidate, ...]
    shown_ranking: tuple[RankedCandidate, ...]


@dataclass(frozen=True)
class RankingResult:
    """
    Every task's ranking from one `rank_candidates` call, plus the `top_n`
    it was truncated to. Deliberately carries no `model_type`/`split`
    metadata -- `rank_candidates` only ever knows `task_id`/`worker_id`/
    `score`; attaching which model or split a result came from is the
    caller's responsibility (e.g. keeping a `dict[str, RankingResult]`
    keyed by split, the same shape `ExperimentRunResult.scores` already
    uses), not this pure seam's.
    """

    top_n: int
    task_rankings: tuple[TaskRanking, ...]


@dataclass(frozen=True)
class ActualExposure:
    """
    One task's actual exposure -- simulator.exposure_policy.apply_exposure_policy's
    own output, unmodified, never a model's shown_ranking and never derived
    from one. Moved here (from experiments/run_single.py) by the Funnel
    Evaluation Harness milestone -- see this module's own docstring, item 2.

    `exposed_ranking` is the authoritative ordering for replay: worker_ids
    sorted by their observed rank_position ascending (rank_position itself
    comes from `exposure_records`, computed entirely inside
    apply_exposure_policy -- never recomputed or re-derived here).

    `exposure_records` is apply_exposure_policy's own returned DataFrame
    (exposure_policy.EXPOSURE_COLUMNS: task_id, worker_id, rank_position,
    propensity, policy_id), carried through unchanged. Its `propensity`
    column already IS pi(w,r|q) -- computed once, inside
    apply_exposure_policy, via the canonical `compute_rank_propensity`;
    nothing in this module recomputes or duplicates that formula. Keeping
    the full frame (not just the ordering) is what lets a future
    evaluation stage answer "what was worker W's observed rank and
    propensity for task T" without reconstructing it from anything else.
    """

    task_id: str
    policy_id: str
    exposed_ranking: tuple[str, ...]
    exposure_records: pd.DataFrame


def ranking_worker_ids(candidates: Sequence[RankedCandidate]) -> list[str]:
    """
    Plain ordered worker_id list from a `full_ranking`/`shown_ranking`
    sequence -- e.g. `["C", "A", "B"]`. `rank_position = index + 1` in this
    list is authoritative and always agrees with each `RankedCandidate`'s
    own `.rank` (both are derived from the same position, never two
    independent sources of truth).
    """
    return [c.worker_id for c in candidates]


def _validate_top_n(top_n) -> None:
    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n <= 0:
        raise ValueError(f"rank_candidates: top_n must be a positive integer, got {top_n!r}")


def _validate_score_frame(score_frame: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_SCORE_COLUMNS if c not in score_frame.columns]
    if missing:
        raise ValueError(f"rank_candidates: score_frame is missing required column(s): {missing}")

    if score_frame["task_id"].isna().any():
        raise ValueError("rank_candidates: score_frame contains null task_id value(s)")
    if score_frame["worker_id"].isna().any():
        raise ValueError("rank_candidates: score_frame contains null worker_id value(s)")

    try:
        numeric_scores = pd.to_numeric(score_frame["score"], errors="raise").to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"rank_candidates: score_frame['score'] contains non-numeric value(s): {exc}") from exc

    if len(numeric_scores) and not np.isfinite(numeric_scores).all():
        bad = score_frame.loc[~np.isfinite(numeric_scores), ["task_id", "worker_id", "score"]]
        raise ValueError(
            f"rank_candidates: score_frame contains non-finite score value(s) "
            f"(NaN/+inf/-inf are never silently dropped or filled):\n{bad}"
        )

    pair_counts = score_frame.groupby(["task_id", "worker_id"]).size()
    duplicate_pairs = pair_counts[pair_counts > 1]
    if len(duplicate_pairs) > 0:
        raise ValueError(
            f"rank_candidates: score_frame contains duplicate (task_id, worker_id) pair(s): "
            f"{list(duplicate_pairs.index)}"
        )


def _build_task_ranking(task_id, group: pd.DataFrame, top_n: int) -> TaskRanking:
    """
    One task's full + shown ranking. Sort key is `score DESC, worker_id ASC`
    -- worker_id ascending is the deterministic tie-break for equal scores,
    never input row order (`kind="mergesort"` for a stable, reproducible
    sort, matching `simulator.exposure_policy.deterministic_heuristic_ranking`'s
    own precedent for exactly this "stable sort, ID ascending as the final
    key" convention). `rank` is `position + 1` in the sorted order, not a
    caller-supplied value.
    """
    ordered = group.sort_values(by=["score", "worker_id"], ascending=[False, True], kind="mergesort")
    full_ranking = tuple(
        RankedCandidate(worker_id=row.worker_id, score=float(row.score), rank=position)
        for position, row in enumerate(ordered.itertuples(index=False), start=1)
    )
    return TaskRanking(task_id=task_id, full_ranking=full_ranking, shown_ranking=full_ranking[:top_n])


def rank_candidates(score_frame: pd.DataFrame, top_n: int) -> RankingResult:
    """
    The canonical ranking seam (Evaluation/Experiment Harness Audit,
    "Ranking Contract"): converts an aligned (task_id, worker_id, score)
    frame -- one row per scored candidate, any extra columns (e.g.
    `ExperimentRunResult.scores[split]`'s own `split`/`model_type`
    columns) simply ignored -- into a `RankingResult` with every task's
    full and shown ranking.

    Ranking is performed independently per task: grouping by `task_id`
    before sorting means no candidate row from one task can ever affect
    another task's ordering, structurally, not as a separately-checked
    precondition. Model-agnostic by construction -- this function reads
    only `task_id`/`worker_id`/`score`, never a model identity, so it
    behaves identically for B0, B1, and every future model in the ladder
    without any per-model branch.

    Task output order is deterministic: `task_id` ascending. This
    function's input contract is exactly (task_id, worker_id, score) --
    it does not require (and must not invent a hidden dependency on) a
    `posted_at` column, so `task_id` ascending is used rather than a
    temporal order a caller may not have supplied.

    Fails loudly (`ValueError`) rather than silently dropping, filling, or
    coercing on: a missing required column; a null `task_id`/`worker_id`;
    a non-numeric or non-finite `score`; a duplicate `(task_id,
    worker_id)` pair; or an invalid `top_n` (must be a positive int).

    Never imports `simulator.exposure_policy`, `simulator.suitability`, or
    any other simulator/model/experiments module; never computes
    propensity, exposure probability, or a metric; never calls replay.
    Those are later milestones, connected to this function's own output
    (`full_ranking`/`shown_ranking`), not implemented by it.

    An empty `score_frame` (e.g. a split with zero tasks) returns
    `RankingResult(top_n, task_rankings=())`. A task_id that never appears
    in `score_frame` at all (an empty W(q), which `experiments.run_single`
    already represents as contributing zero rows rather than a row with
    zero candidates) simply has no `TaskRanking` produced for it -- there
    is no empty-candidate special case to handle here, because there is
    nothing to group.
    """
    _validate_top_n(top_n)
    _validate_score_frame(score_frame)

    task_rankings = [
        _build_task_ranking(task_id, group, top_n)
        for task_id, group in score_frame.groupby("task_id", sort=False)
    ]
    task_rankings.sort(key=lambda task_ranking: task_ranking.task_id)

    return RankingResult(top_n=top_n, task_rankings=tuple(task_rankings))


# ---------------------------------------------------------------------------
# Evaluation input alignment (Funnel Evaluation Harness milestone).
#
# FOUR DISTINCT STAGES, NEVER COLLAPSED: model full ranking ("who would the
# recommender rank?"), model shown ranking ("what would the recommender's
# own top-N be?"), actual exposure ("what did the policy actually show?"),
# observed interaction ("what did the customer do after being shown?").
# `CandidateEvaluationRow` keeps all four visible per worker, per task,
# rather than collapsing any of them into another.
#
# CANONICAL JOIN KEY: (task_id, worker_id) -- never worker_id alone, never
# rank_position alone, never interaction_id. `TaskEvaluationRecord` groups
# by task_id explicitly (a real dataclass field, never row order); within
# one task, `CandidateEvaluationRow.worker_id` is the join key against
# exposure/interaction data.
#
# NO DATA LOSS: `build_task_evaluation_record` iterates
# `ranking.full_ranking` -- EVERY model-ranked candidate, whether exposed
# or not -- never `shown_ranking` and never `exposure.exposed_ranking` as
# its base population. A candidate ranked but never exposed keeps its
# model_score/model_rank/model_shown and gets exposed=False,
# exposure_rank=None, propensity=None, interaction=None -- never dropped,
# never given a fabricated exposure/propensity/interaction.
#
# EXPOSED-BUT-NO-INTERACTION IS NOT UNEXPOSED: `exposed` is read solely
# from `exposure.exposed_ranking`/`exposure_records`, never inferred from
# whether an interaction row exists. `interaction` is independently None
# whenever no matching `(task_id, worker_id)` row is supplied -- which can
# happen for an exposed worker too (e.g. replay not yet run, or a caller
# supplying a partial interaction list) without that ever being
# reinterpreted as non-exposure.
#
# NO DUPLICATION OF UPSTREAM LOGIC: these functions only read already-
# computed `TaskRanking`/`ActualExposure`/interaction dicts -- no ranking
# algorithm, no exposure algorithm, no behavior cascade, no propensity
# formula is reimplemented here. `propensity` is copied verbatim from
# `exposure.exposure_records`, never recomputed, never approximated.
#
# MODEL-/POLICY-AGNOSTIC: no `model_type` or `policy_id` branch exists
# anywhere below. `policy_id` is copied from `exposure.policy_id` (never
# hardcoded "baseline_v1"); model identity, if a caller wants to track it,
# is metadata that caller attaches outside this structure (mirroring
# `RankingResult`'s own deliberate omission of it).
#
# GROUND TRUTH STAYS SEPARATE: nothing below accepts or references hidden
# state / suitability / ground truth of any kind -- these functions
# operate entirely on the observable-adjacent objects (RankingResult,
# ActualExposure, interaction dicts) already established by prior
# milestones. A future oracle-metrics consumer that needs ground truth
# receives it through a wholly separate object (evaluation.funnel_metrics.
# GroundTruth), never merged into these rows.
#
# PURE: no filesystem access, no `ground_truth_root`/`observable_root`/
# `cache_root` knowledge, no randomness. Ground-truth loading is a
# deliberately separate boundary (evaluation/funnel_metrics.py).
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CandidateEvaluationRow:
    """
    One (task_id, worker_id) pair's complete cross-stage view -- everything
    a future metric needs about one model-ranked candidate, without
    rejoining against RankingResult/ActualExposure/interaction data
    independently.

    `exposure_rank`/`propensity`/`interaction` are `None` exactly when
    `exposed` is `False` -- never fabricated, never defaulted to a sentinel
    number. `interaction` can ALSO be `None` while `exposed` is `True`
    (exposed but no observed interaction row was supplied) -- that is a
    distinct, valid state from unexposed, not an error.
    """

    worker_id: str
    model_score: float
    model_rank: int
    model_shown: bool
    exposed: bool
    exposure_rank: int | None
    propensity: float | None
    interaction: Mapping | None


@dataclass(frozen=True)
class TaskEvaluationRecord:
    """
    One task's aligned evaluation input: every model-ranked candidate
    (`candidates`, ordered by `model_rank` ascending -- i.e. exactly
    `ranking.full_ranking`'s own order, never re-sorted), plus the
    `policy_id` actually used for this task's exposure (copied from
    `ActualExposure.policy_id`, present even when nothing was exposed).
    """

    task_id: str
    policy_id: str
    candidates: tuple[CandidateEvaluationRow, ...]


@dataclass(frozen=True)
class EvaluationInput:
    """
    Every task's `TaskEvaluationRecord` from one `build_evaluation_input`
    call, ordered by `task_id` ascending (mirroring `RankingResult`'s own
    task ordering convention). A future metric module iterates
    `task_records` directly -- task boundaries are an explicit field, never
    something to reconstruct from contiguous row order.
    """

    task_records: tuple[TaskEvaluationRecord, ...]


def _validate_task_alignment(ranking: TaskRanking, exposure: ActualExposure, interactions: Sequence[Mapping]) -> None:
    if exposure.task_id != ranking.task_id:
        raise ValueError(
            f"build_task_evaluation_record: task_id mismatch -- ranking.task_id={ranking.task_id!r}, "
            f"exposure.task_id={exposure.task_id!r}"
        )

    full_worker_ids = ranking_worker_ids(ranking.full_ranking)
    if len(full_worker_ids) != len(set(full_worker_ids)):
        duplicates = sorted({w for w in full_worker_ids if full_worker_ids.count(w) > 1})
        raise ValueError(
            f"build_task_evaluation_record: ranking.full_ranking contains duplicate worker_id(s): {duplicates}"
        )

    exposed_ids = list(exposure.exposed_ranking)
    if len(exposed_ids) != len(set(exposed_ids)):
        duplicates = sorted({w for w in exposed_ids if exposed_ids.count(w) > 1})
        raise ValueError(
            f"build_task_evaluation_record: exposure.exposed_ranking contains duplicate worker_id(s): {duplicates}"
        )

    full_worker_id_set = set(full_worker_ids)
    outside_universe = [w for w in exposed_ids if w not in full_worker_id_set]
    if outside_universe:
        raise ValueError(
            "build_task_evaluation_record: exposure.exposed_ranking contains worker_id(s) outside the "
            f"model's ranking universe (ranking.full_ranking): {outside_universe}"
        )

    if exposed_ids:
        expected_ranks = list(range(1, len(exposed_ids) + 1))
        actual_ranks = sorted(int(r) for r in exposure.exposure_records["rank_position"])
        if actual_ranks != expected_ranks:
            raise ValueError(
                f"build_task_evaluation_record: exposure.exposure_records['rank_position'] is not exactly "
                f"1..{len(exposed_ids)} for the exposed list -- got {actual_ranks}"
            )

        ordered_records = exposure.exposure_records.sort_values("rank_position", kind="mergesort")
        records_worker_order = ordered_records["worker_id"].tolist()
        if records_worker_order != exposed_ids:
            raise ValueError(
                f"build_task_evaluation_record: exposure.exposure_records ordered by rank_position "
                f"({records_worker_order}) does not match exposure.exposed_ranking ({exposed_ids})"
            )

        missing_propensity = ordered_records.loc[ordered_records["propensity"].isna(), "worker_id"].tolist()
        if missing_propensity:
            raise ValueError(
                "build_task_evaluation_record: exposure.exposure_records is missing propensity for "
                f"exposed worker(s): {missing_propensity}"
            )

    interaction_worker_ids = [row["worker_id"] for row in interactions]
    if len(interaction_worker_ids) != len(set(interaction_worker_ids)):
        duplicates = sorted({w for w in interaction_worker_ids if interaction_worker_ids.count(w) > 1})
        raise ValueError(f"build_task_evaluation_record: interactions contain duplicate worker_id(s): {duplicates}")

    exposed_id_set = set(exposed_ids)
    outside_exposure = [w for w in interaction_worker_ids if w not in exposed_id_set]
    if outside_exposure:
        raise ValueError(
            "build_task_evaluation_record: interactions reference worker_id(s) not present in "
            f"exposure.exposed_ranking: {outside_exposure}"
        )


def build_task_evaluation_record(
    ranking: TaskRanking,
    exposure: ActualExposure,
    interactions: Sequence[Mapping],
) -> TaskEvaluationRecord:
    """
    Align one task's model ranking, actual exposure, and observed
    interactions into a `TaskEvaluationRecord` -- by `(task_id,
    worker_id)`, never by row order or rank_position alone.

    Parameters
    ----------
    ranking : TaskRanking
        One task's ranking (evaluation.harness.rank_candidates output).
        `ranking.full_ranking` is the base population -- every candidate
        it contains appears in the result, exposed or not.
    exposure : ActualExposure
        The SAME task's actual exposure (experiments.run_single.
        compute_actual_exposure output). Must share `ranking`'s task_id.
        `exposure.exposed_ranking` may be empty (no worker exposed) --
        valid, not an error.
    interactions : Sequence[Mapping]
        The raw interaction dicts for this task (e.g.
        `replay_actual_exposure(...)["interactions"]`) -- each mapping
        shaped like `simulator.behavior_model.run_cascade`'s own per-worker
        interaction rows (worker_id, funnel_depth, booking_outcome,
        rating, ...; no task_id key, matching `replay_funnel`'s own
        documented shape). May be empty (no replay run yet, or every
        exposed worker's row was excluded by the caller) -- valid.

    Raises
    ------
    ValueError
        On any alignment violation (see `_validate_task_alignment`) --
        never silently dropped, filled, or repaired.
    """
    _validate_task_alignment(ranking, exposure, interactions)

    exposed_rank_by_worker = dict(zip(exposure.exposure_records["worker_id"], exposure.exposure_records["rank_position"]))
    propensity_by_worker = dict(zip(exposure.exposure_records["worker_id"], exposure.exposure_records["propensity"]))
    interaction_by_worker = {row["worker_id"]: row for row in interactions}
    shown_worker_id_set = set(ranking_worker_ids(ranking.shown_ranking))

    candidates = tuple(
        CandidateEvaluationRow(
            worker_id=candidate.worker_id,
            model_score=candidate.score,
            model_rank=candidate.rank,
            model_shown=candidate.worker_id in shown_worker_id_set,
            exposed=candidate.worker_id in exposed_rank_by_worker,
            exposure_rank=(
                int(exposed_rank_by_worker[candidate.worker_id])
                if candidate.worker_id in exposed_rank_by_worker else None
            ),
            propensity=(
                float(propensity_by_worker[candidate.worker_id])
                if candidate.worker_id in propensity_by_worker else None
            ),
            interaction=interaction_by_worker.get(candidate.worker_id),
        )
        for candidate in ranking.full_ranking
    )

    return TaskEvaluationRecord(task_id=ranking.task_id, policy_id=exposure.policy_id, candidates=candidates)


def build_evaluation_input(
    ranking_result: RankingResult,
    exposures: Mapping[str, ActualExposure],
    interactions_by_task: Mapping[str, Sequence[Mapping]],
) -> EvaluationInput:
    """
    Build the complete, multi-task `EvaluationInput` for one experiment
    run: every task in `ranking_result` is paired with its matching
    `ActualExposure` (looked up by `task_id` in `exposures` -- required for
    every ranked task, even one whose `exposed_ranking` is empty; a
    genuinely missing entry is a caller error, fails loudly) and whatever
    interaction rows `interactions_by_task` supplies for it (defaults to
    none via `.get(task_id, ())` -- a task with no key, or an empty
    sequence, are treated identically: no observed interaction data).

    Task order is deterministic: `task_id` ascending (mirroring
    `rank_candidates`'s own convention), independent of the order
    `ranking_result.task_rankings`/`exposures`/`interactions_by_task`
    happen to iterate in.
    """
    task_records = []
    for task_ranking in ranking_result.task_rankings:
        task_id = task_ranking.task_id
        if task_id not in exposures:
            raise ValueError(
                f"build_evaluation_input: no ActualExposure supplied for task_id {task_id!r} -- every "
                "ranked task needs a corresponding exposure entry, even one with an empty exposed_ranking"
            )
        interactions = interactions_by_task.get(task_id, ())
        task_records.append(build_task_evaluation_record(task_ranking, exposures[task_id], interactions))

    task_records.sort(key=lambda record: record.task_id)
    return EvaluationInput(task_records=tuple(task_records))
