"""
experiments/m11_population_counterfactual.py

M11: Training-Population Counterfactual Experiment -- fits M11-A and M11-B
(exposed-population vs. full-population learners, sharing one common
rank-1 expected-booking oracle target -- see `experiments.
oracle_population_training`'s module docstring) using `models.
naive_booking_ranker.NaiveBookingRanker`/`models.reward_booking.
BookingRewardModel` completely UNMODIFIED, then ranks the SAME full
candidate population with each, so both are evaluable by M10's own
unmodified `evaluation.oracle_metrics.evaluate_oracle_ranking` against
either oracle objective (suitability, expected booking).

PRIMARY RESULT: M11-B vs. M11-A -- the training-population-composition
effect, conditional on a fixed oracle behavioral target. NEITHER model is
"M9 trained on a different population" and neither is described as an
observed-outcome learner anywhere in this module; M9 itself (`naive_
booking`, real observed `booking_reward`) is included here only as an
optional CONTEXTUAL reference ranking, via `experiments.
oracle_ranking_evaluation.build_model_full_ranking`, completely unmodified.

WHY THE TARGET IS RENAMED ONLY AT THE FIT CALL SITE: `NaiveBookingRanker.
fit` reads a column hardcoded as `models.naive_booking_ranker.
BOOKING_REWARD_COLUMN` ("booking_reward") -- an unavoidable interface
requirement of reusing that class unmodified (the milestone's own
constraint: "Do NOT modify either [NaiveBookingRanker or
BookingRewardModel]"). `_fit_input_for_ranker` below performs that rename
on an EPHEMERAL, throwaway view, immediately before `.fit()`, and nowhere
else -- the frames this module returns/reports (`M11WorldResult`) and the
frames `experiments.oracle_population_training` produces always keep the
honestly-named `M11_TARGET_COLUMN`, never "booking_reward".

FULL-POPULATION EVALUATION (M11 Task 7, non-negotiable): both `m11_a_
ranking` and `m11_b_ranking` below score `evaluation_population_frame` --
ALWAYS the full candidate population (`M11-B`'s own row set), regardless of
which population a given ranker was TRAINED on. A ranker trained on the
smaller exposed population is still scored against every W(q) candidate,
exactly like the one trained on the full population -- never `shown_
ranking`, never each ranker's own training subset.
"""

from dataclasses import dataclass

import pandas as pd

from evaluation.funnel_metrics import GroundTruth, load_ground_truth
from evaluation.harness import RankingResult, rank_candidates
from experiments.oracle_population_training import (
    M11_TARGET_COLUMN,
    build_m11_training_frames,
)
from experiments.oracle_ranking_evaluation import ORACLE_SPLIT_NAME, build_model_full_ranking
from experiments.run_single import (
    acquire_world,
    attach_scores,
    build_task_id_groups,
    fit_price_fallback_state,
    tasks_for_split,
)
from models.naive_booking_ranker import BOOKING_REWARD_COLUMN, NaiveBookingRanker

MODEL_TYPE_M11_A = "m11_a_exposed_oracle"
MODEL_TYPE_M11_B = "m11_b_full_oracle"


@dataclass(frozen=True)
class M11WorldResult:
    """
    One world's complete M11 provenance + outputs (M11 Task 14: "make
    provenance obvious"). `m11_a_ranking`/`m11_b_ranking` are both scored
    over `evaluation_population_row_count` candidates -- the full W(q)
    population, identically for both. `m9_ranking` is the optional,
    real-observed-label contextual reference (`naive_booking`, unmodified),
    included only for the secondary M9-vs-M11-A comparison the M11 design
    memo describes as suggestive, never as a clean label-effect isolation.
    """

    milestone: str
    experiment_name: str
    world_seed: int
    world_id: str
    model_seed: int
    feature_set: str
    population_definition: dict
    target_definition: str
    used_binarization: bool
    binarization_namespace: str
    full_candidate_row_count: int
    exposed_candidate_row_count: int
    m11_a_training_row_count: int
    m11_b_training_row_count: int
    evaluation_population_row_count: int
    m11_a_ranking: RankingResult
    m11_b_ranking: RankingResult
    m9_ranking: RankingResult


def _fit_input_for_ranker(training_frame: pd.DataFrame) -> pd.DataFrame:
    """
    Ephemeral, throwaway view of `training_frame` with `M11_TARGET_COLUMN`
    renamed to `BOOKING_REWARD_COLUMN` -- ONLY so `NaiveBookingRanker.fit`
    (unmodified, hardcoded column name) can be called. See module docstring,
    "WHY THE TARGET IS RENAMED ONLY AT THE FIT CALL SITE". Never returned,
    never persisted, never reused after the `.fit()` call it feeds.
    """
    return training_frame.rename(columns={M11_TARGET_COLUMN: BOOKING_REWARD_COLUMN})


def fit_m11_ranker(training_frame: pd.DataFrame, model_seed: int) -> NaiveBookingRanker:
    """
    Fit a FRESH `NaiveBookingRanker` on `training_frame` (an M11-A or
    M11-B frame from `experiments.oracle_population_training`). No warm
    start, no shared state between separate calls -- each call constructs
    its own `NaiveBookingRanker()` instance (module docstring: "Separate
    fits for A and B... Do not share fitted coefficients"). `model_seed`
    is threaded straight through, unmodified, exactly as `experiments.
    run_single.run_single` already does for every other model.
    """
    ranker = NaiveBookingRanker()
    fit_input = _fit_input_for_ranker(training_frame)
    groups = build_task_id_groups(fit_input)
    ranker.fit(fit_input, groups, model_seed)
    return ranker


def rank_with_ranker(ranker: NaiveBookingRanker, evaluation_population_frame: pd.DataFrame, top_n: int, model_type: str) -> RankingResult:
    """
    Score `ranker` over `evaluation_population_frame` (always the FULL
    candidate population -- module docstring, "FULL-POPULATION EVALUATION")
    and turn the result into a `RankingResult` via `evaluation.harness.
    rank_candidates`, unmodified -- the identical ranking seam M10 uses for
    every model.
    """
    scores = ranker.score(evaluation_population_frame)
    score_frame = attach_scores(
        evaluation_population_frame, scores, split_name=ORACLE_SPLIT_NAME, model_type=model_type,
    )
    return rank_candidates(score_frame, top_n=top_n)


def run_m11_world(
    *,
    world_seed: int,
    world_config: dict,
    taxonomy: dict,
    zones: dict,
    model_seed: int,
    ground_truth_root: str,
    observable_root: str,
    cache_root: str,
    feature_set: str = "B1",
) -> M11WorldResult:
    """
    The complete M11 pipeline for one world (M11 Task 8): acquire the
    world once, build M11-A/M11-B's training frames once (sharing one
    oracle-probability computation and one binarization -- `experiments.
    oracle_population_training.build_m11_training_frames`), fit each
    separately, rank the SAME full candidate population with each, and
    (as contextual reference only) rank with the real, unmodified M9
    `naive_booking` model at the same `model_seed`.

    Returns an `M11WorldResult` carrying every provenance field the M11
    design memo's Task 14 asks for; oracle-metric evaluation itself is left
    to the caller (`evaluation.oracle_metrics.evaluate_oracle_ranking`,
    unmodified -- this function never wraps or duplicates it).
    """
    world = acquire_world(
        world_seed, world_config, taxonomy, zones,
        ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
    )
    ground_truth = load_ground_truth(world.world_id, ground_truth_root=ground_truth_root)
    fitted_price_state = fit_price_fallback_state(world.tasks, world.split_assignment)
    train_tasks = tasks_for_split(world, "train")

    m11_a_frame, m11_b_frame = build_m11_training_frames(
        world, ground_truth, taxonomy, zones, world_config["detour_factor"], fitted_price_state,
        train_tasks, world_seed, feature_set,
    )

    ranker_a = fit_m11_ranker(m11_a_frame, model_seed)
    ranker_b = fit_m11_ranker(m11_b_frame, model_seed)

    top_n = world_config["exposure_top_n"]
    # Both rankers are scored over m11_b_frame -- the full-population frame
    # -- regardless of which population trained them (module docstring).
    m11_a_ranking = rank_with_ranker(ranker_a, m11_b_frame, top_n, MODEL_TYPE_M11_A)
    m11_b_ranking = rank_with_ranker(ranker_b, m11_b_frame, top_n, MODEL_TYPE_M11_B)

    m9_ranking = build_model_full_ranking(
        world_seed=world_seed, world_config=world_config, taxonomy=taxonomy, zones=zones,
        model_config={"model_type": "naive_booking", "model_seed": model_seed},
        ground_truth_root=ground_truth_root, observable_root=observable_root, cache_root=cache_root,
    )

    return M11WorldResult(
        milestone="M11",
        experiment_name="population_composition_counterfactual",
        world_seed=world_seed,
        world_id=world.world_id,
        model_seed=model_seed,
        feature_set=feature_set,
        population_definition={
            "m11_a": "exposure-selected population (build_reward_training_frame's own row set)",
            "m11_b": "full candidate population W(q) (build_split_feature_frame's own row set)",
        },
        target_definition=(
            "rank-1-controlled expected booking probability "
            "(experiments.dgp_feature_audit.ground_truth_booking_probability_frame), "
            "binarized by one deterministic Monte Carlo draw -- NOT an observed outcome"
        ),
        used_binarization=True,
        binarization_namespace="experiments.oracle_label_binarization.M11_ORACLE_BINARIZATION_SPAWN_KEY = (11000,)",
        full_candidate_row_count=len(m11_b_frame),
        exposed_candidate_row_count=len(m11_a_frame),
        m11_a_training_row_count=len(m11_a_frame),
        m11_b_training_row_count=len(m11_b_frame),
        evaluation_population_row_count=len(m11_b_frame),
        m11_a_ranking=m11_a_ranking,
        m11_b_ranking=m11_b_ranking,
        m9_ranking=m9_ranking,
    )
