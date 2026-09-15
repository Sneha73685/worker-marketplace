"""
experiments/observable_oracle.py

M12 Observable Oracle Gap & T0 Information Ceiling milestone: a
nonparametric (k-nearest-neighbors) conditional-expectation estimator of
`E[booking_reward | M10_HISTORY features]` -- the OBSERVABLE-INFORMATION
ORACLE. This represents the empirical ceiling on booking-value ranking
quality achievable using EXACTLY the same observable information T0
(models.reward_booking.BookingRewardModel over M10_HISTORY) already has,
estimated via a flexible, nonparametric functional form instead of T0's
linear-in-features logistic regression -- isolating the MODEL/LEARNING gap
(how much of T0's shortfall against the hidden-state oracle is recoverable
from information T0 already possesses) from the INFORMATION gap (how much
is fundamentally unavailable because it depends on hidden DGP state).

WHY k-NEAREST-NEIGHBORS, NOT ANOTHER LIGHTGBM RUN: a prior milestone
(LightGBM + M10_HISTORY) already established that a more FLEXIBLE
PARAMETRIC/tree-based model does not beat T0's LogisticRegression on this
population -- repeating that comparison would answer nothing new. A k-NN
regressor is a genuinely DIFFERENT kind of estimator: it makes NO
functional-form assumption at all (LR assumes a linear-in-features log-odds
relationship; a gradient-boosted tree still imposes a specific additive/
axis-aligned structure) -- it is the textbook NONPARAMETRIC baseline for
"how much could a maximally flexible, assumption-free conditional-
expectation estimate improve on a parametric model, GIVEN THE SAME
features." `k = round(sqrt(n_train))` is a classic, textbook rule-of-thumb
default (Duda/Hart/Stork; scikit-learn's own docs cite the same heuristic)
-- fixed here BEFORE this milestone ever inspects a single ranking-quality
result, never tuned against oracle/estimator outcomes. This keeps the
observable oracle's construction free of the "hidden test-set tuning" this
milestone's own brief explicitly forbids (Phase 4/20 of the milestone
brief).

WHAT MAKES THIS LEGITIMATELY OBSERVABLE, NOT A LEAKAGE SURFACE:
  - Features: exactly `features.feature_sets.FEATURE_SETS["M10_HISTORY"]`'s
    own 9 names -- the SAME features T0 already uses, computed by the SAME
    `experiments.reward_training_data.build_reward_training_frame` /
    `experiments.run_single.build_split_feature_frame` pipeline, unmodified.
    No hidden field (S, true_competence, true_reliability, true_
    specialization_vector, customer_type, price_sensitivity, trust_
    sensitivity, true_difficulty) is ever read by this module -- it imports
    no `simulator` module at all beyond what `features.feature_sets`
    itself already imports transitively (none).
  - Standardization statistics (mean/std per feature, needed for a
    meaningful Euclidean distance across differently-scaled features): FIT
    ONLY on the TRAIN population, frozen, then applied unchanged to test --
    the identical "split-fitted statistic" discipline `features.
    feature_sets.fit_price_fallback_state` already establishes for
    `price_fit`'s own fallback. Never refit per candidate, never touches
    test labels.
  - Labels: the exact same `booking_reward` (`funnel_depth >= 3`) column
    `experiments.reward_training_data.build_reward_training_frame` already
    produces for T0 -- the SAME exposure-selected training population, same
    target definition, never a test-split outcome (Phase 6 of the milestone
    brief: "the observable oracle must NOT be estimated using test
    outcomes" -- `fit()` below is called ONLY on the training frame,
    exactly mirroring `BookingRewardModel.fit`'s own "fit on exactly the
    rows it is given" discipline).

DELIBERATELY NOT A PERMANENT MODEL ARCHITECTURE: this class is NOT
registered in `models/`, not added to `features.feature_sets.FEATURE_SETS`
dispatch, not wired into `experiments.run_single.build_ranker`, and never
consumed by `simulator.config_loader.ALLOWED_MODEL_TYPES`. It exists solely
as this milestone's own diagnostic ceiling-estimation tool (milestone
brief Phase 23: "Do not create a new permanent model architecture unless
absolutely necessary" -- it is not necessary here, since nothing downstream
of this one experiment needs to construct or dispatch to it by name).
"""

import math
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from features.feature_sets import FEATURE_SETS

#: The exact 9 M10_HISTORY feature names, in features/feature_sets.py's own
#: declared order -- read from the single existing declaration, identical
#: precedent to every other model in this ladder. This milestone's whole
#: point is to isolate the MODEL gap holding the FEATURE SET fixed, so this
#: is deliberately never overridden to a different feature set.
M10_HISTORY_FEATURE_NAMES = tuple(FEATURE_SETS["M10_HISTORY"])

BOOKING_REWARD_COLUMN = "booking_reward"


def _design_matrix(features: pd.DataFrame, feature_names: Sequence[str] = M10_HISTORY_FEATURE_NAMES) -> np.ndarray:
    """
    Identical preprocessing convention to `models.reward_booking.
    _design_matrix`/`models.m10_history_lgbm_ranker._design_matrix`
    (category_match's genuine NaN filled to 0.0, every column cast to
    float) -- intentionally duplicated in miniature rather than importing
    either module's private helper, for the identical cross-module-boundary
    reason both of those modules' own docstrings already give.
    """
    feature_names = tuple(feature_names)
    frame = features[list(feature_names)].copy()
    if "category_match" in feature_names:
        frame["category_match"] = frame["category_match"].fillna(0.0)
    for name in feature_names:
        frame[name] = frame[name].astype(float)
    return frame.to_numpy(dtype=float)


class ObservableInformationOracle:
    """
    Nonparametric conditional-expectation estimator of `E[booking_reward |
    M10_HISTORY features]`, via k-nearest-neighbors regression over
    train-standardized features. See module docstring for the full
    rationale and leakage-safety argument.

    SINGLE-CLASS TRAINING DATA: identical discipline to `models.
    reward_booking.BookingRewardModel` -- if every training row shares the
    same `booking_reward` value, a k-NN average would trivially reproduce
    that same constant everywhere anyway, so this is handled the identical
    way (an explicit constant-prediction fallback), never left to
    accidentally rediscover the same behavior through the neighbor-search
    machinery.

    k IS NOT A TUNABLE PARAMETER OF THIS CLASS in the sense of being swept
    or selected by any caller against outcomes -- it is computed once,
    deterministically, from `n_train` alone (`round(sqrt(n_train))`,
    clamped to `[1, n_train]`), inside `fit()`, before any ranking
    evaluation exists to tune against.
    """

    def __init__(self, *, feature_names: Sequence[str] = M10_HISTORY_FEATURE_NAMES):
        self._feature_names = tuple(feature_names)
        self._scaler = None
        self._model = None
        self._k = None
        self._constant_prediction = None

    def fit(self, train_features: pd.DataFrame, train_rewards: pd.Series) -> None:
        """
        Fit on exactly the given rows -- identical "FIT DISCIPLINE" to
        `models.reward_booking.BookingRewardModel.fit`: never reads a split
        label, never filters, train/validation/test separation is entirely
        the CALLER's responsibility. `train_rewards` must already be a
        real observed 0.0/1.0 booking_reward label per row (e.g.
        `experiments.reward_training_data.build_reward_training_frame`'s
        own `target_name="booking"` output column).

        No `seed`/`random_state` parameter: k-NN with `weights="uniform"`
        and a fixed, deterministic tie-breaking rule (scikit-learn's own
        `KNeighborsRegressor`, which breaks distance ties by training-row
        index order, itself deterministic given fixed input data) has no
        stochastic component to seed -- unlike `BookingRewardModel`'s
        `LogisticRegression(random_state=seed)`, there is no `lbfgs`-style
        solver randomness here to control.
        """
        if len(train_features) != len(train_rewards):
            raise ValueError(
                f"ObservableInformationOracle.fit: train_features has {len(train_features)} row(s), "
                f"train_rewards has {len(train_rewards)} row(s)"
            )
        if len(train_features) == 0:
            raise ValueError("ObservableInformationOracle.fit: refusing to fit on zero training rows")

        rewards = train_rewards.to_numpy(dtype=float)
        invalid = ~np.isin(rewards, [0.0, 1.0])
        if invalid.any():
            raise ValueError(
                "ObservableInformationOracle.fit: train_rewards must be binary 0.0/1.0 values, got "
                f"{sorted(set(rewards[invalid].tolist()))}"
            )

        unique_labels = set(rewards.tolist())
        if len(unique_labels) < 2:
            self._constant_prediction = float(next(iter(unique_labels)))
            self._model = None
            self._scaler = None
            self._k = None
            return None

        n = len(rewards)
        self._k = min(max(1, round(math.sqrt(n))), n)

        X_raw = _design_matrix(train_features, self._feature_names)
        self._scaler = StandardScaler()
        X = self._scaler.fit_transform(X_raw)

        self._model = KNeighborsRegressor(n_neighbors=self._k, weights="uniform")
        self._model.fit(X, rewards)
        self._constant_prediction = None
        return None

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """
        `E[booking_reward | features]` for each row, in row order, always
        in `[0, 1]` (a mean of 0.0/1.0 training labels among the k nearest
        neighbors is always a valid probability-like value -- never
        clipped, since no clipping is structurally needed). Raises
        `RuntimeError` if called before a successful `fit()`.
        """
        if self._model is None and self._constant_prediction is None:
            raise RuntimeError("ObservableInformationOracle.predict_proba: call fit() before predict_proba()")

        if self._constant_prediction is not None:
            return np.full(len(features), self._constant_prediction)

        X_raw = _design_matrix(features, self._feature_names)
        X = self._scaler.transform(X_raw)
        return self._model.predict(X)


# ---------------------------------------------------------------------------
# Feature-identity diagnostics (Phase 14 of the milestone brief): a
# nonparametric estimator structurally cannot distinguish candidates with
# identical observable feature vectors -- this is measured, never patched
# around with a hidden-state tie-break (forbidden by the milestone brief).
# ---------------------------------------------------------------------------

def feature_identity_diagnostics(features: pd.DataFrame, feature_names: Sequence[str] = M10_HISTORY_FEATURE_NAMES) -> dict:
    """
    For one task's candidate feature frame (or any frame of feature rows),
    report how many DISTINCT observable feature vectors are present versus
    how many candidate rows there are -- a candidate pool with `n` rows but
    fewer than `n` distinct vectors contains observably-indistinguishable
    candidates, which no observable-information estimator (nonparametric or
    parametric) can ever separate; only `worker_id`-ascending tie-breaking
    (the existing, unmodified `evaluation.harness.rank_candidates`
    convention) determines their relative order.
    """
    n = len(features)
    if n == 0:
        return {"n_candidates": 0, "n_distinct_vectors": 0, "n_tied_candidates": 0, "fraction_tied": float("nan")}

    design = _design_matrix(features, feature_names)
    _, inverse, counts = np.unique(design, axis=0, return_inverse=True, return_counts=True)
    n_distinct = len(counts)
    n_tied = int((counts[inverse] > 1).sum())
    return {
        "n_candidates": n, "n_distinct_vectors": n_distinct,
        "n_tied_candidates": n_tied, "fraction_tied": n_tied / n,
    }
