"""
models/naive_booking_ranker.py

M9: the first genuinely LEARNED ranker (`Ranker` protocol, models/base.py).
Deliberately NOT named m2_a/m2_b/m3/m4 -- it does not belong to that
roadmap (M2-A/M2-B are still non-learned per canonical-architecture.md
Section 17; M3/M4 require a new dependency, a pairwise LambdaRank
objective, and six feature rows that do not exist yet). This is a
distinct, smaller research step: does NAIVELY learning from
`baseline_v1`'s exposure-selected historical interactions -- with no
propensity correction -- change ranking behavior relative to B1's
hand-set weights, over the IDENTICAL 7 observable features?

SCORE = P(booking | observable pre-task features), predicted by an
internally-held `models.reward_booking.BookingRewardModel` instance --
reused by COMPOSITION, never by renaming or repurposing that class.
`BookingRewardModel` remains exactly what it always was: an EVALUATION
reward model consumed by `evaluation.dr.compute_dr`. This class holds its
OWN, separately-constructed, separately-fit instance; nothing here makes
DR's reward model "secretly become" the ranking model, and nothing in
`models/reward_booking.py` is modified. The two objects happen to share an
implementation (plain logistic regression over B1's 7 features) because
that implementation is already correct and tested for exactly this
prediction task -- reusing it is not coupling the two ROLES (ranking vs.
DR's outcome-model correction) together, since each is fit independently,
on its own call, wherever it is constructed (`build_ranker` here vs.
`experiments.run_multi.build_world_reward_model` for DR's copy).

WHAT "NAIVE" MEANS, PRECISELY: `fit()` is trained on whatever reward-
labeled rows its CALLER supplies, with NO propensity weighting applied
here or anywhere in this class. This is the deliberate research variable
-- a later, separate milestone may compare an inverse-propensity-weighted
variant; introducing that here would confound two different causes in one
comparison. This class has no propensity/weighting parameter of any kind,
and never will unless that later milestone specifically extends it.

TRAINING DATA IS NOT THIS CLASS'S RESPONSIBILITY: `fit(train_features,
groups, seed)` expects `train_features` to ALREADY be the reward-labeled
frame (`task_id, worker_id, <7 B1 features>, booking_reward` -- exactly
`experiments.reward_training_data.build_reward_training_frame`'s own
output shape) -- this class never computes candidate pools, never joins
against `interactions`, and never decides which candidates were exposed.
That exposure-selection logic (the critical "never treat unexposed as a
negative" discipline) lives in exactly one place,
`experiments.reward_training_data.build_reward_training_frame`, unchanged
by this milestone, and is never duplicated here. `experiments/run_single.py`
is the orchestration layer responsible for building that frame and handing
it to this class's `fit()` -- deliberately kept OUT of `models/`, mirroring
the same "training-data construction belongs to the experiment pipeline,
not the model" discipline `models/reward_booking.py`'s own docstring
already establishes for itself.

`groups` (task_id boundaries) is accepted, per the `Ranker` protocol, but
NEVER read -- this is a plain, row-independent classifier (like
`BookingRewardModel` itself), not a grouped/pairwise learner, exactly
mirroring `B0Nearest`/`B1Weighted`'s own "ignore what you don't need"
precedent for the same parameter.

`model_seed` IS a real parameter here for the first time in this model
ladder: it is threaded straight through to `BookingRewardModel.fit`'s own
`seed` argument (-> `sklearn.linear_model.LogisticRegression(random_state=
seed)`, unchanged). Because that solver (`lbfgs`) is itself deterministic
given fixed data, DIFFERENT `model_seed` values will typically still
produce IDENTICAL scores in practice -- this is an honest, known property
of the underlying estimator (already documented in
`models/reward_booking.py`), not a defect introduced here, and this class
makes no attempt to force seed-dependence with an artificial choice of
solver.

IMPORTS: only `models.reward_booking` (composition) and
numpy/pandas -- no `simulator/`, `evaluation/`, or `experiments/` import
of any kind (mechanically enforced for all of `models/` by
tests/test_no_leakage_imports.py's `FORBIDDEN_FOR_MODELS`, which scans this
whole directory generically). In particular, this module never imports
`experiments.reward_training_data` -- training-data construction is an
orchestration concern, not a model concern.
"""

import numpy as np
import pandas as pd

from models.reward_booking import REWARD_FEATURE_NAMES, BookingRewardModel

#: Must match experiments.reward_training_data.REWARD_COLUMN's value
#: exactly -- duplicated as a literal here (never imported) precisely
#: because this module is forbidden from importing experiments/ at all
#: (module docstring). A mismatch would surface immediately as a KeyError
#: the first time fit() is called on a real reward-training frame.
BOOKING_REWARD_COLUMN = "booking_reward"


class NaiveBookingRanker:
    """`Ranker` protocol implementation (models/base.py). See module
    docstring for the full contract."""

    def __init__(self):
        self._model = BookingRewardModel()

    def fit(self, train_features: pd.DataFrame, groups: pd.Series, seed: int) -> None:
        """
        `train_features` must already be the reward-labeled training frame
        (module docstring) -- exactly `REWARD_FEATURE_NAMES` plus a
        `booking_reward` column; any other column (e.g. `task_id`/
        `worker_id`) is ignored, mirroring `BookingRewardModel`'s own
        `_design_matrix` convention. `groups` is accepted but never read.
        Delegates entirely to `BookingRewardModel.fit` -- no fitting logic
        of any kind lives in this class.
        """
        features = train_features[list(REWARD_FEATURE_NAMES)]
        rewards = train_features[BOOKING_REWARD_COLUMN]
        self._model.fit(features, rewards, seed)

    def score(self, candidate_features: pd.DataFrame) -> np.ndarray:
        """
        One score per input row, in input row order: `P(booking=1)`,
        directly from `BookingRewardModel.predict_proba` -- never negated
        (unlike `B0Nearest`'s `-distance_ratio` trick), since a HIGHER
        booking probability should rank HIGHER and the harness already
        sorts descending by score. Reads only `REWARD_FEATURE_NAMES` from
        `candidate_features` (via `BookingRewardModel`'s own
        `_design_matrix`) -- any extra column, including `task_id`/
        `worker_id`, is ignored.
        """
        return self._model.predict_proba(candidate_features)
