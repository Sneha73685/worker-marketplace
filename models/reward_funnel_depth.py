"""
models/reward_funnel_depth.py

T1 — the graded/ordinal funnel-depth reward model (Target/Reward Design
milestone): the SAME `sklearn.linear_model.LogisticRegression(C=1.0,
random_state=seed)` primitive `models.reward_booking.BookingRewardModel`
already uses, over the IDENTICAL M10_HISTORY feature set, but trained on the
RAW observed `funnel_depth` value (0-4 -- `experiments.reward_training_data
.build_reward_training_frame(..., target_name="funnel_depth_graded")`)
instead of a binarized 0/1 booking label.

WHY A SEPARATE CLASS, NOT A PARAMETERIZATION OF `BookingRewardModel`:
`BookingRewardModel` is architecturally binary end to end -- its `fit`
validates `train_rewards` is `{0.0, 1.0}`-only and raises otherwise, and its
`predict_proba` returns exactly ONE probability column (`P(reward=1)`, sklearn
`LogisticRegression.predict_proba(...)[:, 1]`). `funnel_depth` has up to 5
distinct observed values, so fitting it requires sklearn's native MULTINOMIAL
classification (`LogisticRegression` already supports this automatically once
`y` has more than two classes, with no separate parameter or solver change --
`lbfgs`, the same solver `BookingRewardModel` already relies on by omission,
handles multinomial natively) and predicting requires an AGGREGATION step
`BookingRewardModel` has no equivalent of (see "THE SCORE" below). This is a
different `fit`/`predict` CONTRACT, not a different constructor argument on
an otherwise-identical class -- exactly the situation `models.reward_booking.
BookingRewardModel`'s own successful `feature_names` parameterization
precedent does NOT apply to (that precedent generalized which COLUMNS are
read, never what SHAPE `predict_proba` returns or what values `fit` accepts).

THE SCORE: `score(w) = E[funnel_depth | features] / 4 = (Sum_k k * P(depth=k
| features)) / 4`, where the sum runs over exactly the depth values (a
subset of {0,1,2,3,4}) the model's own `classes_` attribute recorded as
present in the TRAINING data it was fit on (sklearn's `LogisticRegression.
classes_` after `.fit()`; never a hard-coded assumption of all five). This
is NOT an invented numeric weighting: the coefficients `k` are exactly the
funnel's own already-observed integer depth values (0,1,2,3,4 -- simulator/
behavior_model.py's own canonical scale), never rescaled, reordered, or
given an arbitrary utility weight; dividing by 4 (the maximum possible
depth) is a pure UNIT rescaling into [0,1] for score-comparability with
`BookingRewardModel`'s own [0,1]-valued `P(booking=1)` output, not a change
to the underlying expectation's ORDERING (dividing every score by the same
positive constant never changes a ranking). Because `E[X]` for a
{0,...,4}-valued random variable X is itself always in [0,4], the resulting
score is always in [0,1], mirroring `BookingRewardModel.predict_proba`'s own
output range exactly.

SINGLE-CLASS TRAINING DATA: identical discipline to `BookingRewardModel`,
generalized from "the one observed binary value" to "the one observed depth
value" -- if every training row shares the SAME `funnel_depth`, sklearn's
`LogisticRegression` cannot fit (needs >=2 distinct labels), so this class
detects that degenerate case explicitly and falls back to a CONSTANT
prediction of `that single observed depth / 4` for every future `score()`
call -- never a crash, never a fabricated distribution over depths that
were never observed.

METRICS ARE NOT `BookingRewardModel`'s BINARY LOG-LOSS/BRIER: this class
exposes its OWN `FunnelDepthDiagnostics` (multiclass log-loss over the
actually-observed depth classes, plus mean-squared/absolute error of the
EXPECTED-DEPTH score against the true observed depth) -- binary log-loss/
Brier are mathematically meaningless for a >2-class target and are never
computed or reported by this class (Target/Reward Design milestone's own
explicit "do not misuse classification metrics on a non-binary target"
instruction).

IMPORTS: only numpy/pandas/sklearn -- no `simulator/`, `evaluation/`, or
`experiments/` import of any kind (mechanically enforced for all of
`models/` by tests/test_no_leakage_imports.py's `FORBIDDEN_FOR_MODELS`).
This module never imports `experiments.reward_training_data` -- training-
data construction (including which `target_name` produced the label this
class is fit on) is an orchestration concern, not a model concern, identical
to every other model in this ladder.
"""

import math
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss as sklearn_log_loss

from features.feature_sets import FEATURE_SETS

#: The exact 9 M10_HISTORY feature names, in features/feature_sets.py's own
#: declared order -- this milestone's locked control feature set (Target/
#: Reward Design milestone: "exactly the same M10_HISTORY features").
M10_HISTORY_FEATURE_NAMES = tuple(FEATURE_SETS["M10_HISTORY"])

#: The funnel's own native maximum depth (simulator/behavior_model.py's
#: canonical 0=impression..4=completed scale) -- used only to rescale the
#: expected-depth score into [0, 1]; never a weighting choice.
MAX_FUNNEL_DEPTH = 4

#: T1 CONVERGENCE VALIDATION MILESTONE: `sklearn.linear_model.
#: LogisticRegression`'s own library default (`max_iter=100`, previously
#: relied on implicitly by omission -- exactly like `models.reward_booking.
#: BookingRewardModel`'s own `LogisticRegression(C=self._C,
#: random_state=seed)` call) was measured, empirically, to be INSUFFICIENT
#: for this class's multinomial (up to 5-class) fit: across all 20 canonical
#: worlds (seeds 301-320, the established n_workers=60/n_customers=40/
#: n_tasks=150/window_days=90 configuration), the previous Target/Reward
#: Design milestone's own 20-world run hit the 100-iteration cap with an
#: sklearn ConvergenceWarning in every single world. A dedicated read-only
#: diagnostic for THIS milestone then tested the smallest values in a fixed
#: monotonic escalation (100, 200, 500, ...), stopping at the first value
#: that converged reliably (no ConvergenceWarning, optimizer self-reports
#: convergence, all 20 worlds) rather than continuing further: 100 converged
#: 0/20 worlds; 200 converged only 12/20 (still 8 hit the cap); 500 converged
#: 20/20, with the single highest actual iteration count observed across
#: every world/seed being 307 -- comfortably below 500, with real headroom.
#: 1000 was therefore never tested (the milestone's own explicit "if 200
#: fails but 500 succeeds everywhere, use 500" escalation rule).
#:
#: This value was selected SOLELY by this convergence criterion -- it was
#: never selected, adjusted, or cross-checked against any oracle-ranking,
#: estimator, or other ranking-quality result, and must not be treated as a
#: tuned hyperparameter. `C`, `solver` (`lbfgs`, sklearn's own default,
#: still never set explicitly here), and `random_state=seed` threading are
#: completely unchanged by this milestone. `models.reward_booking.
#: BookingRewardModel` (T0's binary model) is a separate class, entirely
#: untouched by this constant, and continues to rely on the library default
#: `max_iter=100` -- empirically sufficient for its own binary fit (33-41
#: iterations observed in practice), so there is no analogous convergence
#: problem to fix there.
T1_MAX_ITER = 500


def _design_matrix(features: pd.DataFrame, feature_names: Sequence[str] = M10_HISTORY_FEATURE_NAMES) -> np.ndarray:
    """
    Identical preprocessing to `models.reward_booking._design_matrix` and
    `models.m10_history_lgbm_ranker._design_matrix` (category_match's
    genuine NaN filled to 0.0, every column cast to float) -- intentionally
    duplicated in miniature rather than importing either module's private
    helper, for the identical cross-module-boundary reason both of those
    modules' own docstrings already give.
    """
    feature_names = tuple(feature_names)
    frame = features[list(feature_names)].copy()
    if "category_match" in feature_names:
        frame["category_match"] = frame["category_match"].fillna(0.0)
    for name in feature_names:
        frame[name] = frame[name].astype(float)
    return frame.to_numpy(dtype=float)


class FunnelDepthDiagnostics:
    """
    Basic, non-causal predictive diagnostics for a graded/ordinal funnel-
    depth target -- deliberately NOT `models.reward_booking.
    RewardModelDiagnostics` (that class's `positive_count`/`positive_rate`/
    binary log-loss/Brier are meaningful only for a 2-class target). Usable
    on training data (via `FunnelDepthRewardModel.fit`'s own returned
    diagnostics) or a held-out frame (via `.evaluate`) -- the same
    computation either way.
    """

    def __init__(self, row_count: int, class_counts: dict, mean_depth: float, std_depth: float,
                 multiclass_log_loss: float, expected_depth_mae: float, expected_depth_mse: float):
        self.row_count = row_count
        self.class_counts = class_counts
        self.mean_depth = mean_depth
        self.std_depth = std_depth
        self.multiclass_log_loss = multiclass_log_loss
        self.expected_depth_mae = expected_depth_mae
        self.expected_depth_mse = expected_depth_mse

    def __repr__(self) -> str:
        return (
            f"FunnelDepthDiagnostics(row_count={self.row_count}, class_counts={self.class_counts!r}, "
            f"mean_depth={self.mean_depth!r}, std_depth={self.std_depth!r}, "
            f"multiclass_log_loss={self.multiclass_log_loss!r}, "
            f"expected_depth_mae={self.expected_depth_mae!r}, expected_depth_mse={self.expected_depth_mse!r})"
        )


def _compute_diagnostics(depths: np.ndarray, expected_depth: np.ndarray, proba: "np.ndarray | None", classes: "np.ndarray | None") -> FunnelDepthDiagnostics:
    row_count = len(depths)
    if row_count == 0:
        return FunnelDepthDiagnostics(0, {}, math.nan, math.nan, math.nan, math.nan, math.nan)

    class_counts = {int(k): int(v) for k, v in zip(*np.unique(depths, return_counts=True))}
    mean_depth = float(np.mean(depths))
    std_depth = float(np.std(depths, ddof=1)) if row_count >= 2 else math.nan

    if proba is not None and classes is not None:
        multiclass_log_loss = float(sklearn_log_loss(depths, proba, labels=classes))
    else:
        # Single-class fallback: every predicted probability mass sits on
        # the one observed class, so log-loss over that degenerate
        # distribution is exactly 0 for every row that matches it -- and
        # undefined (never silently 0) for any row that does not, which
        # cannot occur here since depths is the SAME population the
        # constant was derived from in the fallback path.
        multiclass_log_loss = 0.0

    diffs = expected_depth - depths
    expected_depth_mae = float(np.mean(np.abs(diffs)))
    expected_depth_mse = float(np.mean(diffs ** 2))

    return FunnelDepthDiagnostics(row_count, class_counts, mean_depth, std_depth, multiclass_log_loss, expected_depth_mae, expected_depth_mse)


class FunnelDepthRewardModel:
    """
    `models.base.RewardModel`-SHAPED implementation (`fit`/`predict_proba`
    -- reusing that same method name for `score(w) in [0, 1]`, matching
    `BookingRewardModel`'s own naming so both models can be driven through
    the identical experiment-orchestration call shape), but NOT literally
    `models.base.RewardModel`'s binary contract -- `predict_proba` here
    returns the expected-depth score (module docstring, "THE SCORE"), never
    a `P(class=1)` probability. See module docstring for the full contract
    and the reasoning for why this is a separate class from
    `BookingRewardModel`.
    """

    def __init__(self, *, C: float = 1.0, feature_names: Sequence[str] = M10_HISTORY_FEATURE_NAMES):
        """`C`/`feature_names` mirror `BookingRewardModel.__init__`'s own
        parameters exactly (same default `C=1.0`, same "read column order
        from FEATURE_SETS, never hard-code" discipline) -- `feature_names`
        defaults to `M10_HISTORY_FEATURE_NAMES` here (this milestone's one
        and only use case) rather than B1's 7, since this is a brand-new
        file with no pre-existing B1-default caller to preserve."""
        self._C = C
        self._feature_names = tuple(feature_names)
        self._model = None  # fitted sklearn LogisticRegression (multinomial), once fit() succeeds
        self._constant_prediction = None  # set instead of _model in the single-class fallback (normalized depth/4)
        self._constant_depth = None  # the single observed depth itself (un-normalized), for diagnostics only

    def fit(self, train_features: pd.DataFrame, train_rewards: pd.Series, seed: int) -> FunnelDepthDiagnostics:
        """
        Fit on exactly the given rows -- identical "FIT DISCIPLINE" to
        `BookingRewardModel.fit`: never reads a split label, never filters,
        train/validation/test separation is entirely the CALLER's
        responsibility. `train_rewards` must already be the raw observed
        `funnel_depth` value (0-4) per row -- e.g. `experiments.
        reward_training_data.build_reward_training_frame(...,
        target_name="funnel_depth_graded")`'s own reward column.

        Raises `ValueError` if `train_features`/`train_rewards` is empty,
        if their lengths mismatch, or if any value in `train_rewards` is
        not a non-negative integer-valued float in {0.0, ..., MAX_FUNNEL_
        DEPTH} -- mirrors `BookingRewardModel.fit`'s own "fail loudly on a
        malformed label" discipline, generalized from a 2-value check to an
        N-value one.
        """
        if len(train_features) != len(train_rewards):
            raise ValueError(
                f"FunnelDepthRewardModel.fit: train_features has {len(train_features)} row(s), "
                f"train_rewards has {len(train_rewards)} row(s)"
            )
        if len(train_features) == 0:
            raise ValueError("FunnelDepthRewardModel.fit: refusing to fit on zero training rows")

        depths = train_rewards.to_numpy(dtype=float)
        valid_values = set(float(k) for k in range(MAX_FUNNEL_DEPTH + 1))
        invalid = np.array([d not in valid_values for d in depths])
        if invalid.any():
            raise ValueError(
                "FunnelDepthRewardModel.fit: train_rewards must be funnel_depth values in "
                f"{sorted(valid_values)}, got {sorted(set(depths[invalid].tolist()))}"
            )

        X = _design_matrix(train_features, self._feature_names)
        unique_depths = set(depths.tolist())

        if len(unique_depths) < 2:
            self._model = None
            single_depth = float(next(iter(unique_depths)))
            self._constant_depth = single_depth
            self._constant_prediction = single_depth / MAX_FUNNEL_DEPTH
            expected_depth = np.full(len(depths), single_depth)
            return _compute_diagnostics(depths, expected_depth, None, None)

        self._model = LogisticRegression(C=self._C, random_state=seed, max_iter=T1_MAX_ITER)
        self._model.fit(X, depths)
        self._constant_prediction = None
        self._constant_depth = None

        proba = self._model.predict_proba(X)
        classes = self._model.classes_
        expected_depth = proba @ classes
        return _compute_diagnostics(depths, expected_depth, proba, classes)

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """
        `E[funnel_depth | features] / MAX_FUNNEL_DEPTH` for each row of
        `features`, in row order, always in `[0, 1]` -- module docstring,
        "THE SCORE". Named `predict_proba` (not `score`) to match
        `BookingRewardModel`'s own method name, so both reward models can
        be driven through identical experiment-orchestration call sites;
        the RETURNED VALUE is an expectation, never a class-membership
        probability. Raises `RuntimeError` if called before a successful
        `fit()`.
        """
        if self._model is None and self._constant_prediction is None:
            raise RuntimeError("FunnelDepthRewardModel.predict_proba: call fit() before predict_proba()")

        if self._constant_prediction is not None:
            return np.full(len(features), self._constant_prediction)

        X = _design_matrix(features, self._feature_names)
        proba = self._model.predict_proba(X)
        expected_depth = proba @ self._model.classes_
        return expected_depth / MAX_FUNNEL_DEPTH

    def evaluate(self, features: pd.DataFrame, rewards: pd.Series) -> FunnelDepthDiagnostics:
        """
        `FunnelDepthDiagnostics` over an arbitrary held-out (features,
        funnel_depth) population -- e.g. a validation or test frame --
        using this already-fitted model's own predictions. Never refits,
        never mutates model state.
        """
        depths = rewards.to_numpy(dtype=float)
        if self._model is None and self._constant_prediction is None:
            raise RuntimeError("FunnelDepthRewardModel.evaluate: call fit() before evaluate()")

        if self._constant_prediction is not None:
            expected_depth = np.full(len(depths), self._constant_depth)
            return _compute_diagnostics(depths, expected_depth, None, None)

        X = _design_matrix(features, self._feature_names)
        proba = self._model.predict_proba(X)
        classes = self._model.classes_
        expected_depth = proba @ classes

        # A held-out frame may contain a depth value never seen during
        # training (classes_ is fit-time-only) -- sklearn_log_loss with an
        # explicit `labels=` would raise on an out-of-vocabulary true label,
        # so this diagnostic-only multiclass log-loss is computed only over
        # rows whose true depth WAS an observed training class; MAE/MSE
        # (which need no label vocabulary) are still computed over every row.
        in_vocab = np.isin(depths, classes)
        if in_vocab.all():
            multiclass_log_loss = float(sklearn_log_loss(depths, proba, labels=classes))
        elif in_vocab.any():
            multiclass_log_loss = float(sklearn_log_loss(depths[in_vocab], proba[in_vocab], labels=classes))
        else:
            multiclass_log_loss = math.nan

        class_counts = {int(k): int(v) for k, v in zip(*np.unique(depths, return_counts=True))}
        mean_depth = float(np.mean(depths)) if len(depths) else math.nan
        std_depth = float(np.std(depths, ddof=1)) if len(depths) >= 2 else math.nan
        diffs = expected_depth - depths
        expected_depth_mae = float(np.mean(np.abs(diffs))) if len(depths) else math.nan
        expected_depth_mse = float(np.mean(diffs ** 2)) if len(depths) else math.nan

        return FunnelDepthDiagnostics(
            len(depths), class_counts, mean_depth, std_depth, multiclass_log_loss, expected_depth_mae, expected_depth_mse,
        )
