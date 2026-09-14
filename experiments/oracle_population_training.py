"""
experiments/oracle_population_training.py

M11: Training-Population Counterfactual Experiment -- constructs the two
training populations, M11-A and M11-B, that differ ONLY in row membership,
never in target definition, feature set, or anything else.

  M11-A: the exposure-selected population -- EXACTLY the same (task_id,
         worker_id) rows `experiments.reward_training_data.
         build_reward_training_frame` already selects for M9's own
         training (this module reuses that function verbatim to obtain the
         row set; it never re-joins against `world.interactions` itself and
         never reimplements exposure selection).

  M11-B: the full candidate population -- EXACTLY `experiments.run_single.
         build_split_feature_frame`'s own W(q) frame for the split, reused
         verbatim, the same population `experiments.dgp_feature_audit.
         ground_truth_booking_probability_frame` and M10's oracle
         evaluation already treat as canonical.

Both frames are then joined (by `(task_id, worker_id)`, never row order)
against ONE shared oracle-probability mapping and ONE shared binarized
mapping (`experiments.oracle_label_binarization.
binarize_expected_booking_values`), computed ONCE over the full population
before either frame is built -- this is what guarantees a candidate present
in both M11-A and M11-B carries the IDENTICAL probability and the
IDENTICAL binarized target in both places (M11's central correctness
requirement).

NEITHER FRAME IS "OBSERVED": both carry the oracle expected-booking
probability and its Monte Carlo binarization -- never M9's real
`booking_reward` column, never anything derived from `world.interactions`
beyond using it (via `build_reward_training_frame`) to determine WHICH ROWS
belong to the exposed population. See `experiments/
oracle_label_binarization.py`'s own docstring for the full "not an observed
outcome" discipline this module inherits and never weakens.

NO NEW SIMULATOR ACCESS: every simulator-touching computation here is a
verbatim call to already-existing, unmodified functions
(`build_split_feature_frame`, `build_reward_training_frame`,
`ground_truth_booking_probability_frame` via `expected_booking_value_by_pair`)
-- no probability formula, no candidate-pool logic, and no exposure-
selection logic is duplicated or reimplemented in this file.
"""

import pandas as pd

from evaluation.funnel_metrics import GroundTruth
from experiments.oracle_label_binarization import binarize_expected_booking_values
from experiments.oracle_ranking_evaluation import expected_booking_value_by_pair
from experiments.reward_training_data import REWARD_COLUMN, build_reward_training_frame
from experiments.run_single import ObservableWorld, build_split_feature_frame

#: Columns attached by `attach_oracle_target` -- the SAME two values (never
#: recomputed per-frame) for any (task_id, worker_id) pair shared between
#: M11-A and M11-B. `M11_PROBABILITY_COLUMN` is the continuous oracle value
#: (module docstring); `M11_TARGET_COLUMN` is its one Monte Carlo
#: binarization. Neither is ever named "booking_reward" in a frame this
#: module produces -- that renaming, and the reason for it, is confined to
#: `experiments/m11_population_counterfactual.py`'s model-fitting call site
#: (models.naive_booking_ranker.BOOKING_REWARD_COLUMN's own hardcoded
#: interface requirement), never to the stored/reported frames here.
M11_PROBABILITY_COLUMN = "m11_oracle_expected_booking_probability"
M11_TARGET_COLUMN = "m11_oracle_binarized_target"


def full_candidate_population_frame(
    world: ObservableWorld,
    taxonomy: dict,
    zones: dict,
    detour_factor: float,
    fitted_price_state: dict,
    split_tasks: pd.DataFrame,
    feature_set: str = "B1",
) -> pd.DataFrame:
    """
    M11-B's row population, before the oracle target is attached: exactly
    `build_split_feature_frame`'s own W(q) frame for `split_tasks` --
    unmodified reuse, no new candidate-pool logic.
    """
    return build_split_feature_frame(feature_set, split_tasks, world, taxonomy, zones, detour_factor, fitted_price_state)


def exposed_candidate_population_frame(
    world: ObservableWorld,
    taxonomy: dict,
    zones: dict,
    detour_factor: float,
    fitted_price_state: dict,
    split_tasks: pd.DataFrame,
    feature_set: str = "B1",
) -> pd.DataFrame:
    """
    M11-A's row population, before the oracle target is attached: EXACTLY
    the same (task_id, worker_id) rows `build_reward_training_frame`
    selects for M9's own training -- reused verbatim, then its
    `booking_reward` column (M9's real observed label) is dropped, since
    M11 never uses it as a population filter's byproduct target. Only row
    MEMBERSHIP is reused from `build_reward_training_frame`; the label it
    computes plays no further role anywhere in this module.
    """
    exposed = build_reward_training_frame(
        world, taxonomy, zones, detour_factor, fitted_price_state, split_tasks, feature_set=feature_set,
    )
    return exposed.drop(columns=[REWARD_COLUMN])


def attach_oracle_target(
    frame: pd.DataFrame,
    probability_by_pair: dict,
    binarized_by_pair: dict,
) -> pd.DataFrame:
    """
    Join `M11_PROBABILITY_COLUMN`/`M11_TARGET_COLUMN` onto `frame` by
    `(task_id, worker_id)` -- row-order-preserving, never a merge that could
    silently reorder or duplicate rows. Raises `ValueError` if any row's
    pair is missing from either mapping -- never a fabricated/imputed
    value, mirroring `evaluation.harness.build_task_evaluation_record`'s
    own "fail loudly on a missing required value" discipline.
    """
    pairs = list(zip(frame["task_id"], frame["worker_id"]))

    missing_probability = [p for p in pairs if p not in probability_by_pair]
    if missing_probability:
        raise ValueError(
            f"attach_oracle_target: {len(missing_probability)} row(s) missing from probability_by_pair, "
            f"e.g. {missing_probability[:5]}"
        )
    missing_target = [p for p in pairs if p not in binarized_by_pair]
    if missing_target:
        raise ValueError(
            f"attach_oracle_target: {len(missing_target)} row(s) missing from binarized_by_pair, "
            f"e.g. {missing_target[:5]}"
        )

    result = frame.copy()
    result[M11_PROBABILITY_COLUMN] = [probability_by_pair[p] for p in pairs]
    result[M11_TARGET_COLUMN] = [binarized_by_pair[p] for p in pairs]
    return result


def build_m11_training_frames(
    world: ObservableWorld,
    ground_truth: GroundTruth,
    taxonomy: dict,
    zones: dict,
    detour_factor: float,
    fitted_price_state: dict,
    split_tasks: pd.DataFrame,
    world_seed: int,
    feature_set: str = "B1",
):
    """
    Build (m11_a_frame, m11_b_frame) -- M11-A (exposed population) and
    M11-B (full population), respectively, each carrying
    `M11_PROBABILITY_COLUMN`/`M11_TARGET_COLUMN`. The oracle probability
    (`expected_booking_value_by_pair`) and its ONE binarization
    (`binarize_expected_booking_values`, keyed by `world_seed` -- module
    docstring's central correctness property) are each computed EXACTLY
    ONCE, over the FULL population's pairs, before either frame is built --
    so a (task_id, worker_id) pair appearing in both M11-A and M11-B always
    carries the identical probability and the identical binarized target in
    both frames; membership in one population can never influence the
    target assigned in the other.

    `m11_a_frame` is guaranteed (by construction, via `build_reward_
    training_frame`'s own inner join) to cover a subset of `m11_b_frame`'s
    (task_id, worker_id) pairs.
    """
    full_frame = full_candidate_population_frame(
        world, taxonomy, zones, detour_factor, fitted_price_state, split_tasks, feature_set,
    )
    exposed_frame = exposed_candidate_population_frame(
        world, taxonomy, zones, detour_factor, fitted_price_state, split_tasks, feature_set,
    )

    probability_by_pair = expected_booking_value_by_pair(world, ground_truth, taxonomy, split_tasks)
    binarized_by_pair = binarize_expected_booking_values(probability_by_pair, world_seed)

    m11_a_frame = attach_oracle_target(exposed_frame, probability_by_pair, binarized_by_pair)
    m11_b_frame = attach_oracle_target(full_frame, probability_by_pair, binarized_by_pair)
    return m11_a_frame, m11_b_frame
