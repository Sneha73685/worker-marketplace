"""
models/m10_lite_booking_ranker.py

M10-lite: a FEATURE-ISOLATION control experiment for the booking-probability
ranker family -- the SAME learner M9 (`models.naive_booking_ranker.
NaiveBookingRanker`) already uses (plain `sklearn.linear_model.
LogisticRegression`, composed via `models.reward_booking.BookingRewardModel`,
never subclassed or reimplemented), fit and scored over the EXPANDED
`features.feature_sets.FEATURE_SETS["M10_LITE"]` feature set (B1's existing
7 features plus `urgency`, `budget_missing`, `completion_rate`,
`contact_booking_conversion`) instead of M9's 7.

THE QUESTION THIS MODEL EXISTS TO ISOLATE: does expanding the PIT-safe
observable feature set improve the learned booking recommender while
holding the model family, target, training population, and evaluation
infrastructure otherwise identical to M9? Every other axis this class
touches is therefore DELIBERATELY held identical to `NaiveBookingRanker`:
same target (`booking_reward` = `funnel_depth >= 3`, via
`evaluation.ips.extract_reward`/`experiments.reward_training_data.
build_reward_training_frame`, unmodified), same exposure-selected training
population, same `model_seed` -> `LogisticRegression(random_state=seed)`
threading, same single-class-training constant-fallback, same scoring
convention (raw `P(booking=1)`, never negated). See module docstring
"MODEL-COMPARISON GUARANTEE" below for the exact, enumerated parity list.

M9 IS NOT RENAMED, NOT REPLACED, NOT MODIFIED: `models/naive_booking_
ranker.py` is untouched by this module's existence. This is a genuinely
NEW, separate product-track model, reusing M9's own composition pattern
(a private `BookingRewardModel` instance, constructed and fit
independently -- never a shared mutable instance between the two rankers,
identical to `NaiveBookingRanker`'s own "composition, never coupling"
discipline).

HOW THE 11-FEATURE VECTOR IS OBTAINED WITHOUT DUPLICATING INFRASTRUCTURE:
`models.reward_booking.BookingRewardModel` was given one small, additive,
default-preserving parameter this milestone (`feature_names`, defaulting to
`REWARD_FEATURE_NAMES` -- B1's own 7, so `NaiveBookingRanker`'s own
`BookingRewardModel()` call, with zero arguments, is completely
unaffected -- verified by that module's own full, unmodified test suite
continuing to pass). This class is the one and only caller that passes a
non-default `feature_names` (`features.feature_sets.FEATURE_SETS
["M10_LITE"]`) -- never a second, parallel reimplementation of
`_design_matrix`/the single-class fallback/`RewardModelDiagnostics`.

WHAT "NAIVE" STILL MEANS HERE, PRECISELY (identical to M9's own docstring,
restated because it applies unchanged): `fit()` is trained on whatever
reward-labeled rows its CALLER supplies, with NO propensity weighting
applied here or anywhere in this class -- no inverse-propensity weighting,
no synthetic negatives, no oracle labels, no new sampling scheme. Training-
data construction remains entirely the orchestration layer's
responsibility (`experiments.run_single`/`experiments.reward_training_data`,
via the identical `feature_set` parameter both already thread through) --
never this class's.

IMPORTS: only `models.reward_booking` (composition) and numpy/pandas -- no
`simulator/`, `evaluation/`, or `experiments/` import of any kind
(mechanically enforced for all of `models/` by tests/
test_no_leakage_imports.py's `FORBIDDEN_FOR_MODELS`). In particular, this
module never imports `experiments.reward_training_data` -- training-data
construction is an orchestration concern, not a model concern, identical
to `NaiveBookingRanker`'s own discipline.
"""

import numpy as np
import pandas as pd

from features.feature_sets import FEATURE_SETS
from models.reward_booking import BookingRewardModel

#: The exact 11 M10-lite feature names, in features/feature_sets.py's own
#: declared order -- read from the single existing declaration, never a
#: fresh literal list (mirrors models/naive_booking_ranker.py's own
#: REWARD_FEATURE_NAMES-from-FEATURE_SETS precedent, applied to the
#: "M10_LITE" stage instead of "B1").
M10_LITE_FEATURE_NAMES = tuple(FEATURE_SETS["M10_LITE"])

#: Must match experiments.reward_training_data.REWARD_COLUMN's value
#: exactly -- duplicated as a literal here (never imported), for the
#: identical reason models/naive_booking_ranker.py's own
#: BOOKING_REWARD_COLUMN constant is: this module is forbidden from
#: importing experiments/ at all (module docstring). A mismatch would
#: surface immediately as a KeyError the first time fit() is called on a
#: real reward-training frame.
BOOKING_REWARD_COLUMN = "booking_reward"


class M10LiteBookingRanker:
    """`Ranker` protocol implementation (models/base.py). See module
    docstring for the full contract -- identical shape to
    `models.naive_booking_ranker.NaiveBookingRanker`, differing only in
    which `BookingRewardModel(feature_names=...)` it constructs."""

    def __init__(self):
        self._model = BookingRewardModel(feature_names=M10_LITE_FEATURE_NAMES)

    def fit(self, train_features: pd.DataFrame, groups: pd.Series, seed: int) -> None:
        """
        `train_features` must already be the reward-labeled training frame
        (module docstring) -- exactly `M10_LITE_FEATURE_NAMES` plus a
        `booking_reward` column; any other column (e.g. `task_id`/
        `worker_id`) is ignored, mirroring `NaiveBookingRanker.fit`'s own
        convention exactly. `groups` is accepted but never read. Delegates
        entirely to `BookingRewardModel.fit` -- no fitting logic of any
        kind lives in this class.
        """
        features = train_features[list(M10_LITE_FEATURE_NAMES)]
        rewards = train_features[BOOKING_REWARD_COLUMN]
        self._model.fit(features, rewards, seed)

    def score(self, candidate_features: pd.DataFrame) -> np.ndarray:
        """
        One score per input row, in input row order: `P(booking=1)`,
        directly from `BookingRewardModel.predict_proba` -- never negated,
        identical convention to `NaiveBookingRanker.score`. Reads only
        `M10_LITE_FEATURE_NAMES` from `candidate_features` (via
        `BookingRewardModel`'s own `_design_matrix`) -- any extra column,
        including `task_id`/`worker_id`, is ignored.
        """
        return self._model.predict_proba(candidate_features)
