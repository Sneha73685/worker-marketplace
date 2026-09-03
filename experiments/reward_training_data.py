"""
experiments/reward_training_data.py

Builds the leakage-safe supervised training frame for
`models.reward_booking.BookingRewardModel` (Doubly Robust Evaluation
milestone) -- pure orchestration, exactly like the rest of `experiments/`
(no feature computed here, no candidate pool computed here; both are
delegated to already-existing machinery, unchanged).

    split tasks (e.g. tasks_for_split(world, "train"))
        |
    build_split_feature_frame  <- UNCHANGED, reused verbatim from run_single.py
        |  (task_id, worker_id, <B1 features>) for the COMPLETE candidate
        |   pool W(q) of every task in the split -- exposed or not
        v
    inner-join on (task_id, worker_id) against world.interactions
        |  -- KEEPS ONLY rows with an observed logging-policy outcome;
        |     an unexposed candidate has NO interactions.parquet row and is
        |     therefore DROPPED here, never assigned a reward of 0.0 (module
        |     docstring, "EXPOSURE SELECTION", below)
        v
    booking_reward = evaluation.ips.extract_reward(row, RewardKind.BOOKING)
        |  -- reused VERBATIM from the one existing BOOKING definition
        |     (funnel_depth >= 3), never redefined or approximated here
        v
    (task_id, worker_id, <B1 features>, booking_reward)

WHY THIS LIVES IN experiments/, NOT evaluation/ OR models/: it needs
`ObservableWorld`/`build_split_feature_frame` (experiments-only types/
functions -- `evaluation/` must never depend on them, the same reasoning
`evaluation.funnel_metrics`'s own module docstring already gives for
`GroundTruth` living in `evaluation/` instead of `experiments/`, just
mirrored the other way) AND it needs `evaluation.ips.extract_reward`/
`RewardKind` (an `evaluation/`-owned definition) -- `experiments/` is the
one package already permitted to depend on BOTH `features/`+`models/`
UPSTREAM and `evaluation/` (canonical direction: `... -> models ->
evaluation -> experiments -> ...`), so it is the only layer that can wire
these two together without inverting the dependency direction. `models/
reward_booking.py` itself never imports `evaluation/` at all (see that
module's own docstring) -- this file is the one and only place the two
meet.

EXPOSURE SELECTION (Doubly Robust Evaluation milestone, Part 5 -- read this
before training anything): `world.interactions` is the ORIGINAL, persisted
historical log -- one row per (task, worker) pair the BASELINE epsilon-
mixture LOGGING policy actually exposed at world-generation time
(simulator/behavior_model.py's `generate_behavior`, driven by
`simulator/exposure_policy.py`'s `generate_exposure`; NEVER a per-model
replay -- this file never imports `simulator.replay` or anything replay-
related). This means the population `build_reward_training_frame` returns
is NOT a random sample of W(q): it is exactly the sub-population the
logging policy CHOSE to show. `BookingRewardModel` fit on this frame learns

    P(booking | features, EXPOSED BY THE LOGGING POLICY)

which is NOT necessarily equal to the unconditional
`P(booking | features)` a hypothetical oracle reward model would use --
exposure selection can bias which (feature, outcome) pairs are ever
observed at all. This module makes NO correction for that selection (no
inverse-propensity reweighting of the TRAINING rows themselves -- milestone
Part 5 explicitly asks this NOT be conflated with the separate propensity
correction `evaluation/dr.py`'s DR estimator applies to its own residual
term at EVALUATION time). The resulting reward model is an ordinary,
uncorrected supervised classifier over observational, logging-policy-
selected data -- `evaluation/dr.py`'s own module docstring repeats this
same caveat at the point it actually matters (combining this model's
predictions with the logged propensity correction).

POINT-IN-TIME SAFETY: inherited entirely, unmodified, from
`features/point_in_time.py` -- every B1 feature for a candidate on task T is
computed as of T's own `posted_at`, and `smoothed_reputation` in particular
never reads any interaction whose OWNING task's `posted_at` is not strictly
before T's (see that module's own docstring's "TEMPORAL RULE, STRICT"). This
applies IDENTICALLY whether the row being built is a training row (T is a
train-split task) or a later scoring row (T is a val/test-split task) --
this file adds no new temporal logic of its own, it only chooses WHICH
already-point-in-time-safe rows become supervised examples.
"""

import pandas as pd

from evaluation.ips import RewardKind, extract_reward
from experiments.run_single import ObservableWorld, build_split_feature_frame
from features.feature_sets import FEATURE_SETS

REWARD_COLUMN = "booking_reward"


def build_reward_training_frame(
    world: ObservableWorld,
    taxonomy: dict,
    zones: dict,
    detour_factor: float,
    fitted_price_state: dict,
    split_tasks: pd.DataFrame,
    feature_set: str = "B1",
) -> pd.DataFrame:
    """
    Build the supervised (features, booking_reward) training/evaluation
    frame for `split_tasks` -- see module docstring for the full pipeline.

    Parameters
    ----------
    world : ObservableWorld
        Already-acquired observable tables (e.g. `experiments.run_single.
        acquire_world`'s output) -- `world.interactions` supplies the
        observed logging-policy outcomes; nothing hidden is read.
    taxonomy, zones, detour_factor, fitted_price_state
        Passed straight through to `experiments.run_single.
        build_split_feature_frame`, unchanged -- see that function's own
        docstring for their exact meaning. `fitted_price_state` must
        already be TRAIN-split-fitted (`features.feature_sets.
        fit_price_fallback_state`) regardless of which split `split_tasks`
        itself is -- this function never fits it and never inspects the
        split assignment beyond `split_tasks` itself.
    split_tasks : pd.DataFrame
        The task rows to build training/evaluation examples for -- e.g.
        `experiments.run_single.tasks_for_split(world, "train")`. This
        function does not itself enforce split membership; passing the
        wrong split's tasks here is exactly as much a caller error as
        passing them to `build_split_feature_frame` directly would be
        (mirroring `Ranker.fit`'s identical "the caller chooses which rows"
        discipline).
    feature_set : str
        A `features.feature_sets.FEATURE_SETS` key -- "B1" by default
        (`models.reward_booking.REWARD_FEATURE_NAMES` is fixed to B1's
        seven names; passing a different `feature_set` here without also
        changing the reward model's own expected columns would produce a
        frame `BookingRewardModel` cannot consume -- this function does not
        cross-validate the two, since it has no reward-model dependency at
        all, mirroring how `build_split_feature_frame` itself never knows
        which `Ranker` will eventually consume its output).

    Returns
    -------
    pd.DataFrame with columns `["task_id", "worker_id", *FEATURE_SETS
    [feature_set], "booking_reward"]` -- one row per (task, worker) pair
    that BOTH (a) is a member of that task's candidate pool W(q) and (b)
    has an observed logging-policy interaction row in `world.interactions`.
    An unexposed candidate (in W(q) but absent from `world.interactions`
    for that task) contributes NO row here -- never a row with
    `booking_reward = 0.0` (module docstring, "EXPOSURE SELECTION"; this is
    the exact "missing counterfactual outcome, not negative reward"
    distinction milestone Part 9 requires). `booking_reward` is `float`,
    always exactly `0.0` or `1.0`.
    """
    feature_frame = build_split_feature_frame(
        feature_set, split_tasks, world, taxonomy, zones, detour_factor, fitted_price_state,
    )
    feature_names = FEATURE_SETS[feature_set]

    if len(feature_frame) == 0:
        return feature_frame.assign(**{REWARD_COLUMN: pd.Series(dtype=float)})

    observed = feature_frame.merge(
        world.interactions[["task_id", "worker_id", "funnel_depth", "booking_outcome", "rating"]],
        on=["task_id", "worker_id"], how="inner",
    )
    if len(observed) == 0:
        return feature_frame.iloc[0:0].assign(**{REWARD_COLUMN: pd.Series(dtype=float)})

    booking_reward = observed.apply(
        lambda row: extract_reward(
            {"funnel_depth": row["funnel_depth"], "booking_outcome": row["booking_outcome"], "rating": row["rating"]},
            RewardKind.BOOKING,
        ),
        axis=1,
    )

    result = observed[["task_id", "worker_id", *feature_names]].copy()
    result[REWARD_COLUMN] = booking_reward.to_numpy(dtype=float)
    return result.reset_index(drop=True)
