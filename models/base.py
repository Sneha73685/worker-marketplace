"""
models/base.py

The common Ranker interface (canonical-architecture.md Section 16) --
a tiny interface illustration frozen by the architecture, not a full
implementation.

fit() is a no-op for B0/B1/M2-A/M2-B (weights come from config, not learned);
real for M3/M4. score() returns one value per row; the evaluation harness,
not the model, sorts descending within a task group. M4's fit() takes one
additional external argument, sample_weight -- otherwise identical to M3's.
"""

from typing import Protocol

import numpy as np
import pandas as pd


class Ranker(Protocol):
    def fit(self, train_features: pd.DataFrame, groups: pd.Series, seed: int) -> None:
        ...

    def score(self, candidate_features: pd.DataFrame) -> np.ndarray:
        ...
