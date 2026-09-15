"""
models/m10_history_lgbm_ranker.py

LightGBM + M10_HISTORY: a MODEL-FAMILY control experiment, mirroring
`models/m10_lite_booking_ranker.py`'s own "feature isolation" framing but
inverted -- here the FEATURE SET is held fixed at `FEATURE_SETS
["M10_HISTORY"]` (B1's 7 + completion_rate + contact_booking_conversion,
the strongest variant identified by the M10-lite feature-group ablation)
and the LEARNER is the only thing that changes, from `sklearn.linear_model.
LogisticRegression` (via `models.reward_booking.BookingRewardModel`) to
`lightgbm.sklearn.LGBMClassifier`.

THE QUESTION THIS MODEL EXISTS TO ISOLATE: does nonlinear model capacity
improve the booking-probability ranker over the best LogisticRegression-
family feature representation identified so far, holding target, training
population, and feature set fixed? Every other axis is therefore
DELIBERATELY held identical to the M10_HISTORY LogisticRegression control
this file exists to be compared against: same target (`booking_reward` =
`funnel_depth >= 3`, via `evaluation.ips.extract_reward`/`experiments.
reward_training_data.build_reward_training_frame`, unmodified), same
exposure-selected training population, same `model_seed` -> `random_state`
threading, same scoring convention (raw `P(booking=1)`, never negated).

WHY A NEW, SMALL PREPROCESSING HELPER RATHER THAN REUSING `models.
reward_booking._design_matrix`: that function (and `RewardModelDiagnostics`/
`_compute_diagnostics`) are private (`_`-prefixed) implementation details of
a DIFFERENT, LogisticRegression-specific class -- reaching across a module
boundary to import another module's private helpers is not this codebase's
convention anywhere in production code (only test files, and `experiments/
interpretability.py`'s own explicitly-flagged one-off introspection module,
ever read another module's private attributes, and always for READING an
already-fitted object, never for composing new behavior). The ~4-line
NaN-fill/bool-cast preprocessing below is therefore intentionally
duplicated in miniature -- not the LEARNER, which is a genuinely different
library, never copied. `M10_HISTORY` has no boolean feature besides
`verification_flag` (unlike M10_LITE, which also has `budget_missing`) --
one fewer cast than `models.reward_booking._design_matrix` needs.

WHAT "NAIVE" STILL MEANS HERE, PRECISELY (identical framing to M9/M10-lite,
restated because it applies unchanged): `fit()` is trained on whatever
reward-labeled rows its CALLER supplies, with NO propensity weighting
applied here or anywhere in this class -- no IPW, no synthetic negatives,
no oracle labels, no new sampling scheme. Training-data construction
remains entirely the orchestration layer's responsibility (`experiments.
run_single`/`experiments.reward_training_data`, via the identical
`feature_set` parameter every model in this ladder already threads
through) -- never this class's.

CONFIGURATION (module docstring, deliberately conservative, NOT tuned --
see `LGBM_PARAMS` below): shallow trees (`max_depth=3`, `num_leaves=8`),
slow learning rate, modest L2 regularization, a fixed, non-swept
`n_estimators` -- chosen once, before any 20-world result was inspected,
and never adjusted in response to them (see module docstring "EARLY
STOPPING" section for why no validation-based early stopping was added).

SINGLE-CLASS TRAINING: `LGBMClassifier.fit` cannot fit a model when its
target column contains only one class -- this class detects that
degenerate case explicitly, exactly like `models.reward_booking.
BookingRewardModel` already does, and falls back to a CONSTANT-PROBABILITY
predictor (the single observed class's empirical rate, 0.0 or 1.0) --
never a crash, never a fabricated training example.

IMPORTS: only `lightgbm` (the new, now-installed dependency) and
numpy/pandas -- no `simulator/`, `evaluation/`, or `experiments/` import of
any kind (mechanically enforced for all of `models/` by tests/
test_no_leakage_imports.py's `FORBIDDEN_FOR_MODELS`). This module never
imports `experiments.reward_training_data` -- training-data construction is
an orchestration concern, not a model concern, identical to every other
model in this ladder.

EARLY STOPPING: NOT used. Incorporating validation-based early stopping
cleanly would require threading a validation `(X, y)` pair into `fit()`'s
existing, fixed three-argument `Ranker` protocol signature
(`train_features, groups, seed`) -- a change to the shared model interface
every other ranker in this codebase also implements, or a parallel,
model-specific fit path outside that protocol. Both are larger changes
than this milestone's own "do not alter the existing split architecture"
instruction permits for a first model-family comparison. A fixed,
conservative `n_estimators=200` is used instead -- reported explicitly as
this deliberate choice, not silently substituted for tuning.
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from features.feature_sets import FEATURE_SETS

#: The exact 9 M10_HISTORY feature names, in features/feature_sets.py's own
#: declared order -- read from the single existing declaration, never a
#: fresh literal list (mirrors every other model in this ladder's own
#: "read the order from FEATURE_SETS, never hard-code it" precedent).
M10_HISTORY_FEATURE_NAMES = tuple(FEATURE_SETS["M10_HISTORY"])

#: Must match experiments.reward_training_data.REWARD_COLUMN's value
#: exactly -- duplicated as a literal here (never imported), for the
#: identical reason every other model in this ladder's own
#: BOOKING_REWARD_COLUMN constant is: this module is forbidden from
#: importing experiments/ at all (module docstring).
BOOKING_REWARD_COLUMN = "booking_reward"

#: PROVISIONAL, DELIBERATELY CONSERVATIVE, NOT TUNED (module docstring):
#: chosen once, before any 20-world result exists, and never adjusted
#: against them. `verbosity=-1` silences LightGBM's own stdout logging --
#: a pure I/O setting, never a behavioral one.
LGBM_PARAMS = dict(
    objective="binary",
    boosting_type="gbdt",
    learning_rate=0.03,
    num_leaves=8,
    max_depth=3,
    min_child_samples=20,
    n_estimators=200,
    reg_lambda=1.0,
    reg_alpha=0.0,
    verbosity=-1,
)


def _design_matrix(features: pd.DataFrame, feature_names=M10_HISTORY_FEATURE_NAMES) -> pd.DataFrame:
    """
    Select and preprocess exactly `feature_names` (default:
    `M10_HISTORY_FEATURE_NAMES` -- the existing, unchanged default) from
    `features`, ignoring any extra column (e.g. `task_id`/`worker_id`
    metadata) -- module docstring's "PREPROCESSING" reasoning. Raises
    `KeyError` (via plain column indexing) if a required feature column is
    missing -- never silently substitutes a default for an entirely absent
    column. `category_match`'s genuine NaN (features/point_in_time.py's own
    documented value when a task's declared_category is missing) is filled
    to 0.0 -- the IDENTICAL folding `models.reward_booking._design_matrix`
    and `models.b1_weighted.B1Weighted.score` already apply, never a new
    convention. Only applied when `category_match` is actually present in
    `feature_names` (true for both M10_HISTORY and M10_LITE today).

    EVERY column is then explicitly cast to float64 (mirroring
    `models.reward_booking._design_matrix`'s own unconditional
    `to_numpy(dtype=float)`) -- empirically required: `experiments.
    reward_training_data.build_reward_training_frame`'s inner-join output
    on a real, larger generated world carries every feature column as
    pandas' generic `object` dtype, not `float64`/`bool` (caught by this
    model's own smoke test against a real generated world). This single
    unconditional cast ALSO correctly handles `budget_missing` (M10_LITE's
    one boolean feature besides `verification_flag`) with no separate
    special-case branch needed -- `.astype(float)` on a bool column works
    identically to `.astype(float)` on `verification_flag`, verified
    empirically before relying on it here (no new casting logic added for
    M10-lite's feature-set generalization; the existing unconditional loop
    already covers it). Returns a labeled DataFrame (not a bare array) so
    LightGBM's own feature-name-aware gain/split importance reporting works
    without a separate name mapping.
    """
    feature_names = tuple(feature_names)
    frame = features[list(feature_names)].copy()
    if "category_match" in feature_names:
        frame["category_match"] = frame["category_match"].fillna(0.0)
    for name in feature_names:
        frame[name] = frame[name].astype(float)
    return frame


class M10HistoryLGBMRanker:
    """`Ranker` protocol implementation (models/base.py). See module
    docstring for the full contract.

    `feature_names` (M10-lite-family addition, keyword-only, DEFAULTS to
    `M10_HISTORY_FEATURE_NAMES` -- the exact, unchanged prior behavior):
    every existing caller (`experiments/run_single.py`'s own
    `model_type="m10_history_lgbm"` dispatch, this module's own full
    pre-existing test suite) constructs `M10HistoryLGBMRanker()` with zero
    arguments and is therefore completely unaffected by this parameter's
    existence -- mirrors `models.reward_booking.BookingRewardModel`'s own
    identical `feature_names` generalization, added for the identical
    reason (feature-set-isolation model-family experiments reusing the
    same learner machinery). `models.m10_lite_lgbm_ranker.
    M10LiteLGBMRanker` is the one caller that passes a non-default value.
    """

    def __init__(self, *, feature_names=M10_HISTORY_FEATURE_NAMES):
        self._feature_names = tuple(feature_names)
        self._model = None  # fitted lightgbm.sklearn.LGBMClassifier, once fit() succeeds
        self._constant_prediction = None  # set instead of _model in the single-class fallback

    def fit(self, train_features: pd.DataFrame, groups: pd.Series, seed: int) -> None:
        """
        `train_features` must already be the reward-labeled training frame
        (module docstring) -- exactly `self._feature_names` plus a
        `booking_reward` column; any other column (e.g. `task_id`/
        `worker_id`) is ignored. `groups` is accepted but never read,
        identical to every other model in this ladder's own discipline.

        Raises `ValueError` if `train_features` is empty -- mirrors
        `models.reward_booking.BookingRewardModel.fit`'s own "refusing to
        silently invent a fallback constant" precedent, never a
        crash-later-with-a-confusing-message from inside LightGBM itself.

        SINGLE-CLASS TRAINING DATA (module docstring): detected explicitly
        before ever calling into LightGBM -- the constant IS the observed
        class (0.0 or 1.0), never smoothed or invented.
        """
        if len(train_features) == 0:
            raise ValueError("M10HistoryLGBMRanker.fit: refusing to fit on zero training rows")

        X = _design_matrix(train_features, self._feature_names)
        y = train_features[BOOKING_REWARD_COLUMN].to_numpy(dtype=float)
        invalid = ~np.isin(y, [0.0, 1.0])
        if invalid.any():
            raise ValueError(
                "M10HistoryLGBMRanker.fit: booking_reward must be binary 0.0/1.0 values, got "
                f"{sorted(set(y[invalid].tolist()))}"
            )

        unique_labels = set(y.tolist())
        if len(unique_labels) < 2:
            self._model = None
            self._constant_prediction = float(next(iter(unique_labels)))
            return None

        self._model = LGBMClassifier(random_state=seed, **LGBM_PARAMS)
        self._model.fit(X, y)
        self._constant_prediction = None
        return None

    def score(self, candidate_features: pd.DataFrame) -> np.ndarray:
        """
        One score per input row, in input row order: `P(booking=1)`,
        directly from `LGBMClassifier.predict_proba` -- never negated,
        identical convention to every other reward-model-backed ranker in
        this ladder. Reads only `self._feature_names` from
        `candidate_features` -- any extra column, including `task_id`/
        `worker_id`, is ignored. Raises `RuntimeError` if called before a
        successful `fit()`.
        """
        if self._model is None and self._constant_prediction is None:
            raise RuntimeError("M10HistoryLGBMRanker.score: call fit() before score()")

        if self._constant_prediction is not None:
            return np.full(len(candidate_features), self._constant_prediction)

        X = _design_matrix(candidate_features, self._feature_names)
        return self._model.predict_proba(X)[:, 1]
