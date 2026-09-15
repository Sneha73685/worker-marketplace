"""
models/m10_lite_lgbm_ranker.py

LightGBM + M10_LITE: the second half of a two-model comparison isolating
whether RICHER PIT-safe feature signal (`urgency`, `budget_missing` added
on top of M10_HISTORY's 9) lets LightGBM exploit nonlinear structure it did
not exploit with the smaller M10_HISTORY feature set (models/
m10_history_lgbm_ranker.py, where LightGBM lost 20/20 worlds against
LogisticRegression on behavioral Kendall tau).

THIS FILE IS DELIBERATELY THE SMALLEST POSSIBLE CHANGE: `M10HistoryLGBMRanker`
was made generic this milestone (`feature_names`, keyword-only, defaulting to
`M10_HISTORY_FEATURE_NAMES` -- every existing caller is completely
unaffected, verified by that module's own full, unmodified 41-test suite
continuing to pass). `M10LiteLGBMRanker` is a thin subclass that supplies no
new logic at all -- only a different `feature_names` default
(`features.feature_sets.FEATURE_SETS["M10_LITE"]`, read from the single
existing registry declaration, never a fresh literal list, mirroring
`models/m10_lite_booking_ranker.py`'s own identical precedent for the
LogisticRegression side of this same comparison). `fit`/`score`/
`_design_matrix`/the single-class fallback/`LGBM_PARAMS` are all inherited
unchanged from `M10HistoryLGBMRanker` -- there is no second, parallel
implementation of any of them here.

WHY A SUBCLASS RATHER THAN A SECOND PARAMETERIZED CALL SITE IN run_single.py:
`experiments/run_single.py::build_ranker`'s existing if/elif dispatch
constructs each model type with zero constructor arguments
(`M10HistoryLGBMRanker()`, `M10LiteBookingRanker()`, ...) -- this class
preserves that exact dispatch shape (`M10LiteLGBMRanker()`, still zero
arguments at the call site) rather than requiring `build_ranker` to learn a
new "pass feature_names through" branch for only one model type.

EVERY OTHER AXIS IS HELD IDENTICAL to `M10HistoryLGBMRanker` and to
`M10LiteBookingRanker`: same target (`booking_reward` = `funnel_depth >= 3`),
same exposure-selected training population, same `model_seed` ->
`random_state` threading, same scoring convention (raw `P(booking=1)`,
never negated), same fixed, non-tuned `LGBM_PARAMS` (objective="binary",
boosting_type="gbdt", learning_rate=0.03, num_leaves=8, max_depth=3,
min_child_samples=20, n_estimators=200, reg_lambda=1.0, reg_alpha=0.0,
verbosity=-1) -- inherited, never redeclared, so there is no risk of the
two LightGBM variants silently drifting to different hyperparameters.

IMPORTS: only `models.m10_history_lgbm_ranker` (subclassing) and
`features.feature_sets` -- no `simulator/`, `evaluation/`, or `experiments/`
import of any kind (mechanically enforced for all of `models/` by tests/
test_no_leakage_imports.py's `FORBIDDEN_FOR_MODELS`).
"""

from features.feature_sets import FEATURE_SETS
from models.m10_history_lgbm_ranker import M10HistoryLGBMRanker

#: The exact 11 M10-lite feature names, in features/feature_sets.py's own
#: declared order -- read from the single existing declaration, never a
#: fresh literal list (identical precedent to models/m10_lite_booking_
#: ranker.py's own M10_LITE_FEATURE_NAMES).
M10_LITE_FEATURE_NAMES = tuple(FEATURE_SETS["M10_LITE"])


class M10LiteLGBMRanker(M10HistoryLGBMRanker):
    """`Ranker` protocol implementation (models/base.py) -- identical
    behavior to `M10HistoryLGBMRanker` in every respect except which 11 (not
    9) feature columns it reads. See module docstring for the full
    rationale; `fit`/`score` are inherited unchanged."""

    def __init__(self):
        super().__init__(feature_names=M10_LITE_FEATURE_NAMES)
