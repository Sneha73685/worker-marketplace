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

===============================================================================
TARGET ABSTRACTION (Target/Reward Design milestone)
===============================================================================

`target_name` (keyword-only, DEFAULTS to `"booking"` -- every existing
caller passes no `target_name` at all, so this parameter's existence changes
NOTHING for them; verified by this module's own full, unmodified prior test
suite continuing to pass unchanged) selects WHICH observed outcome, already
present on `world.interactions`, becomes the label for a row -- it never
changes WHICH rows are selected (the exposure-selected, PIT-safe population
above is identical regardless of `target_name`) and never changes the
feature columns. Three values are supported, `TARGET_NAMES` below:

  - `"booking"` (default): `evaluation.ips.extract_reward(row, RewardKind.
    BOOKING)` -- the ORIGINAL, unmodified T0 definition, reused verbatim,
    never redefined here. `1.0 iff funnel_depth >= 3`.
  - `"completion"`: `evaluation.ips.extract_reward(row, RewardKind.
    COMPLETION)` -- an EXISTING `evaluation/ips.py` definition (`1.0 iff
    funnel_depth >= 4`), already implemented and used elsewhere (`evaluation/
    dr.py`'s own module docstring names it as a possible future extension);
    this milestone is the first to actually request it here. No new
    evaluation/-owned definition is introduced -- `evaluation/ips.py` is not
    touched.
  - `"funnel_depth_graded"`: the RAW observed `funnel_depth` value (0-4),
    cast to float, read directly from the merged `observed` frame -- never
    routed through `extract_reward` (which only ever returns a binary 0.0/
    1.0 for BOOKING/COMPLETION, by its own module docstring's design). This
    is NOT a new reward definition competing with `evaluation.ips.
    RewardKind` -- it is simply the interaction row's own already-observed
    `funnel_depth` field, unmodified, exposed as a label for a model that
    wants the full ordinal signal instead of a binarized threshold
    (`models.reward_funnel_depth.FunnelDepthRewardModel` is the one
    consumer). No numeric weighting/spacing is invented: the value used IS
    the funnel's own native integer depth, never rescaled or transformed by
    this function (any normalization for a downstream scoring convention is
    the CONSUMING model's concern, not this data-construction function's).

Every `target_name` is well-defined (never `None`/dropped) for every row in
`observed`, because `funnel_depth` is always populated on a real interaction
row (module docstring, "EXPOSURE SELECTION") -- so choosing a different
`target_name` never changes the training POPULATION (row count, which
(task_id, worker_id) pairs appear), only the label attached to each already-
selected row. This is what makes a same-population comparison across targets
possible without dropping any row (Target/Reward Design milestone's own
"same training population" requirement).

The returned column is still always named `REWARD_COLUMN` ("booking_reward")
regardless of `target_name`, for the identical reason `BOOKING_REWARD_COLUMN`
is hard-coded as a literal (never imported) in every `models/` ranker that
already reads it: changing the column's NAME per `target_name` would be a
wider, unrequested refactor of every existing reward-model-backed ranker's
own hard-coded column-name convention, when nothing about the DATA SHAPE
(one label column) actually differs. Callers that need to know which target
produced a given frame already have that information from the `target_name`
argument they themselves passed -- it is not re-derivable from the column
name today, and this milestone does not change that.
"""

import pandas as pd

from evaluation.ips import RewardKind, extract_reward
from experiments.run_single import ObservableWorld, build_split_feature_frame
from features.feature_sets import FEATURE_SETS
from features.point_in_time import DEFAULT_COMMITMENT_DURATION_DAYS

REWARD_COLUMN = "booking_reward"

#: Supported `target_name` values -- see module docstring's "TARGET
#: ABSTRACTION" section for the exact meaning of each.
TARGET_NAMES = ("booking", "completion", "funnel_depth_graded")

_REWARD_KIND_BY_TARGET_NAME = {
    "booking": RewardKind.BOOKING,
    "completion": RewardKind.COMPLETION,
}


def _extract_target(row: pd.Series, target_name: str) -> float:
    if target_name == "funnel_depth_graded":
        return float(row["funnel_depth"])
    return extract_reward(
        {"funnel_depth": row["funnel_depth"], "booking_outcome": row["booking_outcome"], "rating": row["rating"]},
        _REWARD_KIND_BY_TARGET_NAME[target_name],
    )


def build_reward_training_frame(
    world: ObservableWorld,
    taxonomy: dict,
    zones: dict,
    detour_factor: float,
    fitted_price_state: dict,
    split_tasks: pd.DataFrame,
    feature_set: str = "B1",
    *,
    target_name: str = "booking",
    commitment_duration_days: float = DEFAULT_COMMITMENT_DURATION_DAYS,
) -> pd.DataFrame:
    """
    Build the supervised (features, reward) training/evaluation frame for
    `split_tasks` -- see module docstring for the full pipeline.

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
    target_name : str
        One of `TARGET_NAMES` -- `"booking"` by default (module docstring's
        "TARGET ABSTRACTION" section has the full definition of each).
        Raises `ValueError` for any other value.
    commitment_duration_days : float
        M20 fix -- keyword-only, forwarded unchanged to `experiments.
        run_single.build_split_feature_frame` (see that function's own
        docstring). Defaults to `features.point_in_time.DEFAULT_
        COMMITMENT_DURATION_DAYS`, so every existing caller that omits it
        is unaffected; a caller building the `"M14_CAPACITY"` feature set
        for a world whose `worker_capacity.commitment_duration_days`
        differs from the default should pass that real value here.

    Returns
    -------
    pd.DataFrame with columns `["task_id", "worker_id", *FEATURE_SETS
    [feature_set], "booking_reward"]` -- one row per (task, worker) pair
    that BOTH (a) is a member of that task's candidate pool W(q) and (b)
    has an observed logging-policy interaction row in `world.interactions`.
    An unexposed candidate (in W(q) but absent from `world.interactions`
    for that task) contributes NO row here -- never a row with a
    fabricated reward (module docstring, "EXPOSURE SELECTION"; this is the
    exact "missing counterfactual outcome, not negative reward" distinction
    milestone Part 9 requires) -- identically true for every `target_name`,
    since row selection never depends on it. The reward column is `float`,
    always exactly `0.0`/`1.0` for `target_name in ("booking", "completion")`
    and one of `{0.0, 1.0, 2.0, 3.0, 4.0}` for `"funnel_depth_graded"`.
    """
    if target_name not in TARGET_NAMES:
        raise ValueError(f"build_reward_training_frame: target_name must be one of {TARGET_NAMES}, got {target_name!r}")

    feature_frame = build_split_feature_frame(
        feature_set, split_tasks, world, taxonomy, zones, detour_factor, fitted_price_state,
        commitment_duration_days=commitment_duration_days,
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

    reward = observed.apply(lambda row: _extract_target(row, target_name), axis=1)

    result = observed[["task_id", "worker_id", *feature_names]].copy()
    result[REWARD_COLUMN] = reward.to_numpy(dtype=float)
    return result.reset_index(drop=True)
