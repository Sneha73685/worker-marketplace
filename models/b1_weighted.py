"""
models/b1_weighted.py

B1: the fixed hand-crafted linear weighted baseline (canonical-architecture.md
Section 17: "hand-crafted linear weighted score over its 7 features (Section
15), weights from `config/model/b1_weights.yaml`"). Implements the Ranker
protocol (models/base.py) exactly.

CONSTRUCTOR CONTRACT (Ranking Layer design pass, Q1/Q4): `B1Weighted`
receives an ALREADY-LOADED weights mapping, never a config file path or the
full resolved model-config dict. This is the smallest interface consistent
with `simulator/config_loader.py`'s existing convention -- that module
already exposes `load_and_validate_model_config(path) -> dict` as the one
canonical loading+validation entrypoint; the caller (eventually the harness/
experiments layer, not built in this milestone) calls that, extracts the
`"weights"` sub-mapping from the resolved dict, and passes exactly that to
`B1Weighted(weights=...)`. This class has no `model_type`/`model_seed`
awareness at all -- it doesn't need those fields, so it doesn't accept them.
It never opens a file, never knows a config path exists, and never fits or
mutates its weights after construction.

    loaded config/weights
          |
    B1Weighted(weights=...)
          |
    defensive internal copy (self._weights = dict(weights))
          |
    score()

WHY THE KEY-SET CHECK LIVES HERE, NOT IN config_loader.py: `config_loader.py`
already validates that `weights` is a non-empty mapping of non-negative,
finite numbers (simulator/config_loader.py's `model_type == "b1"` branch) --
but it CANNOT also check that the mapping contains exactly the 7 canonical
B1 feature names, because doing so would require importing
`features.feature_sets`, and `simulator/` must never depend on `features/`
(Section 4's dependency direction: `config -> simulator -> data -> features
-> models`; simulator/ sits upstream of features/). `models/` sits
DOWNSTREAM of `features/`, so this class -- and only this class -- is the
correct place for the exact-key-set check, layered on top of (never
replacing) config_loader's generic non-negative/finite check.

WHY category_match's NaN IS FOLDED HERE, NEVER IN features/: Section 15's
table gives `category_match` a genuine NaN when the scored task's declared
category is missing; Section 17 states this is "folded to a structurally
inert constant" for B1 specifically, "no special-case code needed, since a
constant term can't move a linear ranking" -- because a missing task
category is a TASK-level condition, every candidate in that task's group
gets the identical NaN simultaneously, so replacing it with any fixed
constant is provably rank-invariant within the group. Section 14 forbids a
named feature from silently drifting into two different implementations
depending on which model consumes it ("so B1's and M3's shared features ...
can never silently drift into two different implementations") -- so
`features/point_in_time.py::category_match` must keep emitting genuine NaN
for every consumer, and only B1's OWN `score()` may fold it, exactly as
implemented below. `features/` is not modified by this milestone.

`verification_flag` arrives as a real Python `bool` (features/point_in_time.py,
Milestone A) -- cast to 0.0/1.0 here, inside the model, for the same reason:
a pure numeric-representation concern, not a value-semantics change, so it
never belongs in features/.

`fit()` is a true no-op: no learning, no inspection of `train_features`,
`groups`, or `seed`, no weight mutation of any kind (Section 16: "fit is a
no-op for B0/B1 ... weights come from config, not learned").

This module has no knowledge of `features.feature_sets.fit_price_fallback_state`
or any fitted-price state at all -- `price_fit`'s split-fitted fallback is
resolved entirely upstream, inside feature generation, before any frame
ever reaches a model (Ranking Layer design pass, Q13); this class only ever
sees an already-resolved `price_fit` column.
"""

import numpy as np
import pandas as pd

from features.feature_sets import FEATURE_SETS

# The exact 7 canonical B1 feature names (Section 15: "B1 = 7 (rows 1-7)"),
# read from the single existing declaration rather than duplicated as a
# fresh literal list here.
REQUIRED_WEIGHT_NAMES = frozenset(FEATURE_SETS["B1"])


class B1Weighted:
    """Ranker protocol implementation (models/base.py) for B1."""

    def __init__(self, weights: dict):
        """
        `weights` must be an already-loaded mapping containing EXACTLY the
        7 canonical B1 feature names (no missing, no extra) -- validated
        here against `features.feature_sets.FEATURE_SETS["B1"]`, the single
        existing source of truth for that name set (never duplicated as a
        second literal list). Numeric non-negativity/finiteness is NOT
        re-validated here -- that already happens in
        `simulator/config_loader.py`'s `validate_model_config` before this
        constructor is ever called; this constructor only adds the
        key-set check config_loader.py cannot perform (see module
        docstring).

        Stores a defensive copy (`dict(weights)`) so a caller mutating the
        original mapping after construction cannot silently change this
        model's scoring behavior.
        """
        provided = set(weights)
        missing = REQUIRED_WEIGHT_NAMES - provided
        extra = provided - REQUIRED_WEIGHT_NAMES
        if missing or extra:
            raise ValueError(
                "B1Weighted: weights mapping must contain exactly the seven canonical "
                f"B1 feature names {sorted(REQUIRED_WEIGHT_NAMES)} -- "
                f"missing: {sorted(missing)}, extra: {sorted(extra)}"
            )
        self._weights = dict(weights)

    def fit(self, train_features: pd.DataFrame, groups: pd.Series, seed: int) -> None:
        """True no-op: B1's weights come from config, never learned. Accepts
        and ignores all three arguments; never touches `self._weights`."""
        return None

    def score(self, candidate_features: pd.DataFrame) -> np.ndarray:
        """
        One score per input row, in input row order:

            w[distance_ratio]      * (-distance_ratio)
          + w[category_match]      * category_match_filled   (NaN -> 0.0, folded here only)
          + w[lexical_overlap]     * lexical_overlap
          + w[years_experience]    * years_experience
          + w[price_fit]           * price_fit
          + w[verification_flag]   * verification_flag_numeric  (bool -> 0.0/1.0, cast here only)
          + w[smoothed_reputation] * smoothed_reputation

        No normalization, no fitted scaling -- a fixed linear combination
        of exactly the 7 columns already present in `candidate_features`
        (selected upstream; this method neither selects nor constructs a
        feature set of its own).
        """
        w = self._weights
        category_match_filled = candidate_features["category_match"].fillna(0.0).to_numpy()
        verification_numeric = candidate_features["verification_flag"].astype(float).to_numpy()

        return (
            w["distance_ratio"] * (-candidate_features["distance_ratio"].to_numpy())
            + w["category_match"] * category_match_filled
            + w["lexical_overlap"] * candidate_features["lexical_overlap"].to_numpy()
            + w["years_experience"] * candidate_features["years_experience"].to_numpy()
            + w["price_fit"] * candidate_features["price_fit"].to_numpy()
            + w["verification_flag"] * verification_numeric
            + w["smoothed_reputation"] * candidate_features["smoothed_reputation"].to_numpy()
        )
