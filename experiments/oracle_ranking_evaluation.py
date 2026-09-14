"""
experiments/oracle_ranking_evaluation.py

M10: Oracle / Ground-Truth Ranking Evaluation -- the experiments-layer
wiring between existing infrastructure and evaluation.oracle_metrics's
generic (model-agnostic, oracle-agnostic) ranking-alignment metrics.
Nothing in this module implements a new probability formula, a new
estimator, or IPW; it only ORCHESTRATES already-existing pieces:

  - experiments.run_single.run_single -- unmodified, builds a model's
    scores over the FULL candidate feature frame (never exposure-
    truncated) for one (world, model_config).
  - evaluation.harness.rank_candidates -- unmodified, turns a score frame
    into a RankingResult whose `full_ranking` covers every W(q) candidate.
  - experiments.dgp_feature_audit.ground_truth_booking_probability_frame
    (M9.6, unmodified) -- the rank_position=1 controlled expected-booking
    quantity, reused verbatim as this milestone's second oracle objective
    (see `expected_booking_value_by_pair`'s own docstring for why the
    ACTUAL-rank variant is deliberately NOT used here).
  - evaluation.oracle_metrics.evaluate_oracle_ranking -- unmodified,
    generic ranking-vs-value scoring.

WHY THIS LIVES IN experiments/, NOT evaluation/: `expected_booking_value_by_
pair` needs `ground_truth_booking_probability_frame`, which itself needs
`simulator.behavior_model` -- forbidden for evaluation/ by tests/
test_no_leakage_imports.py's FORBIDDEN_FOR_EVALUATION (only simulator.replay
is a sanctioned evaluation-side back-edge). `experiments/` has no such
restriction (matching the existing precedent of experiments/
dgp_feature_audit.py, experiments/heuristic_similarity.py, and
experiments/coefficient_stability.py, all of which combine simulator-facing
and evaluation-facing pieces at this layer). `evaluation/oracle_metrics.py`
itself stays fully generic and simulator-free -- see that module's own
docstring.

TWO ORACLE OBJECTIVES, NEVER MIXED INTO ONE SCORE (M10 non-negotiable
constraint 7): a caller evaluates suitability and expected-booking
separately, by passing `ground_truth.suitability_by_pair` or
`expected_booking_value_by_pair(...)`'s output to
`evaluation.oracle_metrics.evaluate_oracle_ranking` as two independent
calls. Nothing here ever averages, sums, or otherwise combines the two.
"""

import pandas as pd

from evaluation.funnel_metrics import GroundTruth
from evaluation.harness import RankingResult, rank_candidates
from experiments.dgp_feature_audit import ground_truth_booking_probability_frame
from experiments.run_single import ObservableWorld, run_single

#: The split whose full candidate feature frame is scored -- matches the
#: "train" split used throughout M9.5-M9.9's DGP/rank-conditioned audit
#: chain for exactly the same reason: it is the split naive_booking itself
#: is fit on (`experiments.run_single._build_train_fit_input`), so a model
#: comparison at any other split would additionally confound a train/test
#: distinction with the oracle-alignment question this milestone asks.
ORACLE_SPLIT_NAME = "train"


def build_model_full_ranking(
    *,
    world_seed: int,
    world_config: dict,
    taxonomy: dict,
    zones: dict,
    model_config: dict,
    ground_truth_root: str,
    observable_root: str,
    cache_root: str,
    split_name: str = ORACLE_SPLIT_NAME,
) -> RankingResult:
    """
    One model's FULL ranking (every W(q) candidate, never exposure-
    truncated) for one world -- `experiments.run_single.run_single` (fits
    and scores, unmodified) followed by `evaluation.harness.rank_candidates`
    (unmodified) over `world_config["exposure_top_n"]` as `top_n` (the
    ranking seam's own required argument; oracle metrics below only ever
    read `full_ranking`, so this value affects `shown_ranking` alone).
    """
    result = run_single(
        world_seed=world_seed,
        world_config=world_config,
        taxonomy=taxonomy,
        zones=zones,
        model_config=model_config,
        ground_truth_root=ground_truth_root,
        observable_root=observable_root,
        cache_root=cache_root,
    )
    return rank_candidates(result.scores[split_name], top_n=world_config["exposure_top_n"])


def expected_booking_value_by_pair(
    world: ObservableWorld,
    ground_truth: GroundTruth,
    taxonomy: dict,
    split_tasks: pd.DataFrame,
) -> dict:
    """
    The SECOND oracle objective (M10 Task 6): expected booking probability
    at a CONTROLLED rank_position=1, for every full-candidate-population
    (task_id, worker_id) pair in `split_tasks` -- built entirely by
    `experiments.dgp_feature_audit.ground_truth_booking_probability_frame`
    (M9.6, unmodified; reuses the simulator's own examination/view/contact/
    booking probability functions exactly, never a new equation). This
    function only reshapes that frame's `ground_truth_booking_probability`
    column into a `{(task_id, worker_id): float}` mapping -- the shape
    `evaluation.oracle_metrics.evaluate_oracle_ranking` requires.

    WHY RANK=1 CONTROLLED, NOT ACTUAL-RANK (M10 Task 2/6): the actual-rank
    variant (`experiments.dgp_feature_audit.actual_rank_expected_booking_
    frame`) is keyed to `world.interactions`'s own historical rank_position
    -- i.e. to whatever baseline_v1 (the ONE historical logging policy)
    happened to expose a candidate at, independent of which model (B0, B1,
    or naive_booking) is being scored. Using it as a ranking-alignment
    oracle would score every model against a quantity that already bakes in
    one specific historical ranking's rank-dependent examination/view
    attenuation (M9.7's own finding) -- a candidate baseline_v1 happened to
    expose poorly would have an artificially suppressed oracle value
    regardless of true fit, confounding "agrees with the oracle" with
    "agrees with baseline_v1's own historical exposure pattern." That is
    exactly the entanglement M10 Task 2 says to omit rather than force.
    The rank=1 controlled variant equalizes every candidate's attention
    (examination/view evaluated at the same idealized rank for all of
    them), so it varies only with the candidate's own features -- the
    "if attention were equalized" semantics Task 6 asks for -- and is
    consequently valid as a model-independent oracle target.
    """
    frame = ground_truth_booking_probability_frame(world, ground_truth, taxonomy, split_tasks)
    return {
        (task_id, worker_id): float(value)
        for task_id, worker_id, value in zip(
            frame["task_id"], frame["worker_id"], frame["ground_truth_booking_probability"],
        )
    }
