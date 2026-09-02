"""
models/b0_nearest.py

B0: the deterministic nearest-eligible baseline (canonical-architecture.md
Section 17: "nearest-first sort ... by ascending `distance_ratio`. pandas
only, zero parameters, noise/ambiguity-invariant by construction").

Implements the Ranker protocol (models/base.py) exactly:
`fit()` is a true no-op (Section 16: "fit is a no-op for B0/B1 ... weights
come from config, not learned" -- B0 has no config at all); `score()` reads
only `distance_ratio` and returns one value per input row, order-preserving.

Score is `-distance_ratio`, never raw `distance_ratio`: the harness sorts
descending within a group (Section 16, "the harness, not the model, sorts
descending within a group" -- never the reverse), so negating is what makes
that descending sort reproduce B0's own ascending-distance ranking. This is
the same reasoning that also drives B1's `distance_ratio` term (Ranking
Layer design pass, Decision 2) -- not an invented convention specific to B0.

The "random-among-eligible floor variant" mentioned once in Section 17 is
explicitly DEFERRED, not implemented, and not interpreted as exposure
epsilon or any other mechanism -- the canonical document gives no further
specification anywhere (verified by a repository-wide search during the
Ranking Layer design pass), so nothing is invented here for it.

B0 has zero learned parameters, zero configurable weights, no randomness,
never touches `seed`, performs no filesystem access, and depends on no
feature besides `distance_ratio` -- it never imports `simulator/`,
`evaluation/`, or `experiments/` (mechanically enforced for all of
`models/` by tests/test_no_leakage_imports.py's `FORBIDDEN_FOR_MODELS`).
"""

import numpy as np
import pandas as pd


class B0Nearest:
    """Ranker protocol implementation (models/base.py) for B0."""

    def fit(self, train_features: pd.DataFrame, groups: pd.Series, seed: int) -> None:
        """True no-op: B0 has no config, no learned state, and never reads
        `seed`. Accepts and ignores all three arguments."""
        return None

    def score(self, candidate_features: pd.DataFrame) -> np.ndarray:
        """One score per input row, in input row order: `-distance_ratio`.
        Reads no column besides `distance_ratio` -- any other column present
        in `candidate_features` (including forbidden fields, if a caller
        mistakenly left one in) is never inspected."""
        return -candidate_features["distance_ratio"].to_numpy()
