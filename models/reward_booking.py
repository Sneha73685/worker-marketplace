"""
models/reward_booking.py

The first LEARNED reward model in this codebase (Doubly Robust Evaluation
milestone) -- implements `models.base.RewardModel`, NOT `Ranker`. Predicts

    r_hat(w) = P(booking | observable pre-task features for candidate w)

using a plain `sklearn.linear_model.LogisticRegression` over the existing
canonical B1 feature set (`features.feature_sets.FEATURE_SETS["B1"]`) --
`distance_ratio`, `category_match`, `lexical_overlap`, `years_experience`,
`price_fit`, `verification_flag`, `smoothed_reputation`. This class computes
NO features itself: it only consumes an already-built feature frame (the
exact same shape `features.feature_sets.build_candidate_feature_frame`
already produces) and imports nothing from `simulator/`, `evaluation/`, or
`experiments/` -- deliberately, to avoid a circular dependency
(`evaluation/dr.py`, this milestone, imports THIS module; this module must
never import back).

WHAT "BOOKING" MEANS: this class has no opinion at all -- it fits and
predicts a generic binary 0.0/1.0 label, whatever `train_rewards` names it.
The actual decision "booking reward = 1.0 iff funnel_depth >= 3" belongs
entirely to `evaluation.ips.extract_reward`/`RewardKind.BOOKING` (the single
existing definition) and to `experiments.reward_training_data.
build_reward_training_frame`, which reuses that exact function to LABEL the
training rows this class is fit on -- never duplicated or reinterpreted
here. The name "BookingRewardModel" describes the intended USE (this
milestone only trains it on booking labels), not a hard-coded semantic this
class enforces.

PREPROCESSING (mirrors models/b1_weighted.py's OWN documented convention for
the identical two columns, exactly -- "category_match's NaN IS FOLDED HERE,
NEVER IN features/" applies equally to this model): `category_match`'s
genuine NaN (features/point_in_time.py's own documented value when a task's
declared_category is missing) is filled to 0.0; `verification_flag`'s
Python `bool` is cast to 0.0/1.0. Both foldings happen HERE, inside this
model, exactly where B1Weighted.score() does its own identical two
foldings -- `features/point_in_time.py` itself is never modified and never
needs to know which downstream consumer will fold what. No other column
needs any transformation: none of the other five B1 features can be NaN
(features/point_in_time.py's own documented Missingness column) and all are
already real-valued/boolean-castable.

FIT DISCIPLINE: `fit(train_features, train_rewards, seed)` fits on EXACTLY
the rows it is given -- it never reads a split label, never filters, never
looks anything up. Train/validation/test separation is entirely the
CALLER's responsibility (mirroring `Ranker.fit`'s own identical discipline,
and `experiments/run_single.py`'s own "only ever pass `feature_frames
['train']`" pattern) -- this module has no `split.parquet` awareness of any
kind. `train_rewards` must already be a real observed 0.0/1.0 label per row
-- this class never infers, imputes, or assumes a label; an unexposed
candidate with no observed outcome must never be a row here at all (that
exclusion is `experiments.reward_training_data.build_reward_training_frame`'s
job, not this class's -- by the time a row reaches `fit`, it is assumed to
already carry a genuine observed label).

SINGLE-CLASS TRAINING DATA: `sklearn.linear_model.LogisticRegression` cannot
fit when `train_rewards` contains only one class (a real, not even rare,
possibility for a small simulated world/task split) -- rather than let that
raise an opaque sklearn `ValueError` mid-fit, this class detects the
degenerate case explicitly and falls back to a CONSTANT-PROBABILITY
predictor (the single observed class's empirical rate, 0.0 or 1.0) for
every future `predict_proba` call. This is still a well-defined, documented
`P(reward=1 | features)` estimate (constant in the features, but a
legitimate model nonetheless) -- never a crash, never a silently wrong
number.

DETERMINISM: `fit` never touches global/ambient randomness. `seed` is
threaded into `LogisticRegression(random_state=seed)` -- `lbfgs` (the
solver used here, sklearn's default for this problem shape) is itself
already deterministic given fixed data, but `random_state` is still passed
explicitly (module contract, never omitted) so behavior remains correct and
documented even if a future maintainer switches to a solver that DOES use
randomness (e.g. `sag`/`saga`).

NOT A CAUSAL MODEL: this class predicts an OBSERVATIONAL, exposure-selected
conditional probability -- see `experiments/reward_training_data.py`'s own
module docstring, and `evaluation/dr.py`'s module docstring section on
"REWARD-MODEL TRAINING DATA IS EXPOSURE-SELECTED," for the full caveat.
Nothing in this file corrects for that selection; it is a plain supervised
classifier, no more and no less.
"""

import math
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from features.feature_sets import FEATURE_SETS

#: The exact 7 canonical B1 feature names, in FEATURE_SETS's own declared
#: order -- read from the single existing declaration, never a fresh
#: literal list (mirrors models/b1_weighted.py's own REQUIRED_WEIGHT_NAMES
#: precedent, though here order matters too, for sklearn's column matrix).
#: Still the DEFAULT feature set for both `_design_matrix` and
#: `BookingRewardModel` below (M10-lite addition: both now also accept an
#: explicit `feature_names` override -- see their own docstrings) -- every
#: existing call site in this codebase constructs `BookingRewardModel()`
#: with zero arguments (`models/naive_booking_ranker.py`,
#: `experiments/run_multi.py`, `experiments/m13_logging_policy_experiment.py`,
#: `tests/test_reward_model.py`, `tests/test_naive_booking_ranker.py` --
#: verified by repository-wide search before this change), so this default
#: preserves every one of them byte-for-byte.
REWARD_FEATURE_NAMES = tuple(FEATURE_SETS["B1"])


def _design_matrix(features: pd.DataFrame, feature_names: Sequence[str] = REWARD_FEATURE_NAMES) -> np.ndarray:
    """
    Select and preprocess exactly `feature_names` (default:
    `REWARD_FEATURE_NAMES`, B1's own 7 -- M9's unchanged behavior) from
    `features`, ignoring any extra column (e.g. `task_id`/`worker_id`
    metadata) -- module docstring's "PREPROCESSING" section. Raises
    `KeyError` (via plain column indexing) if a required feature column is
    missing -- never silently substitutes a default for an entirely absent
    column, and never silently fabricates a column outside `feature_names`.

    M10-LITE ADDITION: `budget_missing` (a Python `bool` from
    `features/point_in_time.py`, exactly like `verification_flag`) gets the
    IDENTICAL bool -> float cast `verification_flag` already receives --
    same reasoning, same precedent, not a new convention. `urgency`/
    `completion_rate`/`contact_booking_conversion` need no special-casing:
    `urgency` is already a plain int (safely `to_numpy(dtype=float)`-able
    with no prior cast, exactly like `years_experience`/`price_fit`) and
    the two historical-rate features are already real-valued and never NaN
    (features/point_in_time.py's own "well-defined at n=0" guarantee).
    """
    columns = []
    for name in feature_names:
        column = features[name]
        if name == "category_match":
            column = column.fillna(0.0)
        elif name in ("verification_flag", "budget_missing"):
            column = column.astype(float)
        columns.append(column.to_numpy(dtype=float))
    return np.column_stack(columns) if columns else np.empty((len(features), 0))


class RewardModelDiagnostics:
    """
    Basic, non-causal predictive diagnostics over one (features, rewards)
    population -- module docstring / milestone Part 14: "do not turn this
    into a full model-selection project." Usable on training data itself
    (via `BookingRewardModel.fit`'s own returned diagnostics) or on a held-
    out validation/test frame (via `BookingRewardModel.evaluate`) -- the
    SAME class either way, since the computation is identical; only which
    rows are passed in differs.
    """

    def __init__(self, row_count: int, positive_count: int, negative_count: int,
                 positive_rate: float, log_loss: float, brier_score: float):
        self.row_count = row_count
        self.positive_count = positive_count
        self.negative_count = negative_count
        self.positive_rate = positive_rate
        self.log_loss = log_loss
        self.brier_score = brier_score

    def __repr__(self) -> str:
        return (
            f"RewardModelDiagnostics(row_count={self.row_count}, positive_count={self.positive_count}, "
            f"negative_count={self.negative_count}, positive_rate={self.positive_rate!r}, "
            f"log_loss={self.log_loss!r}, brier_score={self.brier_score!r})"
        )


_LOG_LOSS_EPS = 1e-15  # clip predicted probabilities away from exactly 0/1 so log() never diverges


def _compute_diagnostics(rewards: np.ndarray, predicted_proba: np.ndarray) -> RewardModelDiagnostics:
    row_count = len(rewards)
    positive_count = int(np.sum(rewards == 1.0))
    negative_count = int(np.sum(rewards == 0.0))
    positive_rate = (positive_count / row_count) if row_count else math.nan

    if row_count == 0:
        return RewardModelDiagnostics(0, 0, 0, math.nan, math.nan, math.nan)

    clipped = np.clip(predicted_proba, _LOG_LOSS_EPS, 1.0 - _LOG_LOSS_EPS)
    log_loss = float(-np.mean(rewards * np.log(clipped) + (1.0 - rewards) * np.log(1.0 - clipped)))
    brier_score = float(np.mean((predicted_proba - rewards) ** 2))

    return RewardModelDiagnostics(row_count, positive_count, negative_count, positive_rate, log_loss, brier_score)


class BookingRewardModel:
    """
    `models.base.RewardModel` implementation. See module docstring for the
    full contract. Not fitted until `fit()` is called; `predict_proba`
    before `fit()` raises `RuntimeError`.
    """

    def __init__(self, *, C: float = 1.0, feature_names: Sequence[str] = REWARD_FEATURE_NAMES):
        """`C` is sklearn's own inverse-regularization-strength parameter,
        left at its library default (1.0) -- this milestone does not tune
        it (module docstring: "do not turn this into a full model-selection
        project"). Exposed as a constructor parameter, not hard-coded
        inside `fit`, purely so a future caller COULD sweep it without
        editing this file -- not because this milestone does.

        `feature_names` defaults to `REWARD_FEATURE_NAMES` (B1's own 7) --
        M9's `NaiveBookingRanker` constructs `BookingRewardModel()` with no
        arguments and is therefore completely unaffected by this parameter
        existing (M10-lite addition; see `_design_matrix`'s own docstring).
        A caller that passes a different `feature_names` sequence (e.g.
        `features.feature_sets.FEATURE_SETS["M10_LITE"]`) gets a model
        fit/scored over exactly that column set instead -- stored once,
        frozen, never mutated after construction."""
        self._C = C
        self._feature_names = tuple(feature_names)
        self._model = None  # fitted sklearn LogisticRegression, once fit() succeeds
        self._constant_prediction = None  # set instead of _model in the single-class fallback

    def fit(self, train_features: pd.DataFrame, train_rewards: pd.Series, seed: int) -> RewardModelDiagnostics:
        """
        Fit on exactly the given rows (module docstring: "FIT DISCIPLINE").
        Raises `ValueError` if `train_features`/`train_rewards` is empty
        (never silently produces an unfitted or degenerate model from zero
        data -- mirrors `features.feature_sets.fit_price_fallback_state`'s
        own "refusing to silently invent a fallback constant" precedent).
        Returns this fit's own training-population `RewardModelDiagnostics`
        (module docstring / milestone Part 14) so a caller does not need a
        second pass over the same data to inspect it.
        """
        if len(train_features) != len(train_rewards):
            raise ValueError(
                f"BookingRewardModel.fit: train_features has {len(train_features)} row(s), "
                f"train_rewards has {len(train_rewards)} row(s)"
            )
        if len(train_features) == 0:
            raise ValueError("BookingRewardModel.fit: refusing to fit on zero training rows")

        rewards = train_rewards.to_numpy(dtype=float)
        invalid = ~np.isin(rewards, [0.0, 1.0])
        if invalid.any():
            raise ValueError(
                "BookingRewardModel.fit: train_rewards must be binary 0.0/1.0 values, got "
                f"{sorted(set(rewards[invalid].tolist()))}"
            )

        X = _design_matrix(train_features, self._feature_names)
        unique_labels = set(rewards.tolist())

        if len(unique_labels) < 2:
            # Degenerate single-class training set -- see module docstring's
            # "SINGLE-CLASS TRAINING DATA" section. The constant IS the
            # observed class (0.0 or 1.0), never smoothed or invented.
            self._model = None
            self._constant_prediction = float(next(iter(unique_labels)))
            predicted = np.full(len(rewards), self._constant_prediction)
        else:
            self._model = LogisticRegression(C=self._C, random_state=seed)
            self._model.fit(X, rewards)
            self._constant_prediction = None
            predicted = self._model.predict_proba(X)[:, 1]

        return _compute_diagnostics(rewards, predicted)

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """P(reward=1) for each row of `features`, in row order -- module
        docstring. Raises `RuntimeError` if called before a successful
        `fit()`."""
        if self._model is None and self._constant_prediction is None:
            raise RuntimeError("BookingRewardModel.predict_proba: call fit() before predict_proba()")

        if self._constant_prediction is not None:
            return np.full(len(features), self._constant_prediction)

        X = _design_matrix(features, self._feature_names)
        return self._model.predict_proba(X)[:, 1]

    def evaluate(self, features: pd.DataFrame, rewards: pd.Series) -> RewardModelDiagnostics:
        """
        `RewardModelDiagnostics` over an arbitrary held-out (features,
        rewards) population -- e.g. a validation or test frame -- using
        this already-fitted model's own predictions. Never refits, never
        mutates model state; purely a read-only evaluation pass (milestone
        Part 14: "validation metrics if validation is actually used").
        """
        predicted = self.predict_proba(features)
        return _compute_diagnostics(rewards.to_numpy(dtype=float), predicted)
