"""
evaluation/funnel_metrics.py

Will compute the observed-funnel track (canonical-architecture.md Section 21):
fulfillment rate, booking rate (primary), completion/no-show rate, rating,
funnel-stage breakdown (secondary). NOT implemented this milestone (Funnel
Evaluation Harness) -- see evaluation/harness.py's `build_task_evaluation_record`/
`build_evaluation_input` for the input contract these metrics will eventually
consume, and canonical-architecture.md Section 22 for why this file's metric
functions must stay safe to call repeatedly during tuning (evaluate_funnel_
validation), since they never touch ground truth.

THE ONE CANONICAL GROUND-TRUTH ACCESS PATH (Funnel Evaluation Harness
milestone, Part 1): `GroundTruth`/`load_ground_truth` live here, not in
experiments/run_single.py (where they were first written) and not
duplicated in both places. This is the resolution to a real, previously-
identified tension: canonical-architecture.md's own prose already names
this file as "responsible for loading that narrow bundle using its own
already-granted ground-truth read permission" (quoted in
simulator/replay.py's docstring), but the MECHANICAL import-boundary check
(tests/test_no_leakage_imports.py's FORBIDDEN_FOR_EVALUATION) forbids
evaluation/ from importing `simulator.persistence` directly, where the
actual `read_hidden_worker_state`/`read_hidden_customer_state`/
`read_suitability` functions are defined. The fix applied: those three
functions are re-exported, unchanged, through `simulator.replay` -- the
one module evaluation/ IS mechanically permitted to import (the same
already-established mechanism `KeyedReplayDrawSource` and
`build_task_hidden_state_bundle` already use) -- so `load_ground_truth`
below reaches them through `simulator.replay`, never `simulator.persistence`
directly, and the import-boundary test needed no weakening.

`experiments/run_single.py`'s `build_replay_hidden_state_bundle` now
imports `GroundTruth` FROM HERE (a forward `evaluation -> experiments`
dependency, the canonical direction -- never the reverse) rather than
defining a second, competing `GroundTruth`/`load_ground_truth`. Searching
the repository for either name turns up exactly one definition site: this
file.

Obtains behavior outcomes via simulator.replay.replay_funnel -- the ONLY
simulator MODULE this file (or any evaluation/ module) imports (canonical-
architecture.md Sections 4, 13, 22).

Metric-function implementation (evaluate_funnel_validation and friends)
deferred to a later milestone.
"""

from dataclasses import dataclass

import pandas as pd

from simulator.replay import (
    read_hidden_customer_state,
    read_hidden_worker_state,
    read_suitability,
)


@dataclass(frozen=True)
class GroundTruth:
    """
    The ground-truth tables needed to reconstruct a replay-ready
    hidden_state_bundle for any task in one world -- loaded once, reused
    across every task replayed within it. Never exposed to features/
    models/ranking/exposure; consumed only by
    `experiments.run_single.build_replay_hidden_state_bundle`, and, in a
    future milestone, by this file's own oracle-adjacent funnel-metric
    logic if it ever needs ground truth directly.
    """

    hidden_workers: pd.DataFrame
    hidden_customers: pd.DataFrame
    suitability_by_pair: dict


def load_ground_truth(world_id: str, *, ground_truth_root="data/ground_truth") -> GroundTruth:
    """
    Read data/ground_truth/<world_id>/{hidden_worker_state,
    hidden_customer_state, suitability}.parquet via the persistence read
    functions re-exported through simulator.replay (never
    simulator.persistence directly -- see module docstring).
    `suitability_by_pair` mirrors simulator.behavior_model.generate_behavior's
    own construction exactly ({(task_id, worker_id): S, ...}) -- the same
    lookup shape simulator.replay.build_task_hidden_state_bundle already
    expects, built once here rather than per task.
    """
    hidden_workers = read_hidden_worker_state(world_id, ground_truth_root=ground_truth_root)
    hidden_customers = read_hidden_customer_state(world_id, ground_truth_root=ground_truth_root)
    suitability = read_suitability(world_id, ground_truth_root=ground_truth_root)
    suitability_by_pair = {
        (t, w): s for t, w, s in zip(suitability["task_id"], suitability["worker_id"], suitability["S"])
    }
    return GroundTruth(
        hidden_workers=hidden_workers,
        hidden_customers=hidden_customers,
        suitability_by_pair=suitability_by_pair,
    )
