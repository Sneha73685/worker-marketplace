"""
models/base.py

The common Ranker interface (canonical-architecture.md Section 16) --
a tiny interface illustration frozen by the architecture, not a full
implementation.

fit() is a no-op for B0/B1/M2-A/M2-B (weights come from config, not learned);
real for M3/M4. score() returns one value per row; the evaluation harness,
not the model, sorts descending within a task group. M4's fit() takes one
additional external argument, sample_weight -- otherwise identical to M3's.

RewardModel (Doubly Robust Evaluation milestone) is a SEPARATE, DELIBERATELY
NARROWER protocol -- a reward model PREDICTS an outcome probability for one
candidate; it is not a ranker and has no `score()`/group-sorting concept at
all. Placed here, alongside `Ranker`, because both `models/reward_booking.py`
(the concrete implementation) and `evaluation/dr.py` (the consumer) need to
reference the same structural interface, and `models/` is the lowest layer
both of those already depend on (canonical dependency direction: `models ->
evaluation`, never the reverse) -- see `models/reward_booking.py`'s own
docstring for why the interface is kept this small.
"""

from typing import Protocol

import numpy as np
import pandas as pd


class Ranker(Protocol):
    def fit(self, train_features: pd.DataFrame, groups: pd.Series, seed: int) -> None:
        ...

    def score(self, candidate_features: pd.DataFrame) -> np.ndarray:
        ...


class RewardModel(Protocol):
    """
    A supervised binary-outcome predictor -- NOT a `Ranker` (no `score()`,
    no task-grouped sorting, no ranking semantics of any kind). `fit` learns
    from already-built, already-point-in-time-safe feature rows and their
    observed binary rewards (a plain `pd.Series` of 0.0/1.0 values, never
    computed or inferred by the model itself); `predict_proba` returns
    P(reward=1) for each input row, in input row order, reading only its own
    named feature columns from `features` (any extra column, e.g.
    `task_id`/`worker_id` metadata, is ignored -- mirroring `Ranker.score`'s
    own "reads only what it needs" convention, e.g. `B0Nearest.score`).
    """

    def fit(self, train_features: pd.DataFrame, train_rewards: pd.Series, seed: int) -> None:
        ...

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        ...
