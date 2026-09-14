"""
experiments/oracle_label_binarization.py

M11: Training-Population Counterfactual Experiment -- the ONE new piece of
machinery this milestone requires (see the M11 design memo's Objective 3 /
"CRITICAL QUESTION" section). `models.reward_booking.BookingRewardModel.fit`
hard-validates `train_rewards in {0.0, 1.0}` (`models/reward_booking.py`,
"SINGLE-CLASS TRAINING DATA" / the `np.isin(rewards, [0.0, 1.0])` check) and
cannot consume a continuous probability directly. That file is NOT modified
by this milestone (non-negotiable constraint). This module supplies the
narrow adapter instead: a deterministic Monte Carlo binarization of an
already-computed oracle probability, entirely outside `models/`.

================================================================================
THIS IS NOT AN OBSERVED OUTCOME
================================================================================

The value this module produces for a (task_id, worker_id) pair is ONE
Monte Carlo realization of the simulator's oracle expected-booking
probability (`experiments.oracle_ranking_evaluation.
expected_booking_value_by_pair`, itself `experiments.dgp_feature_audit.
ground_truth_booking_probability_frame`'s rank-1-controlled quantity,
unchanged). It is NEVER an observed outcome, NEVER a replayed cascade
result, and NEVER passed through `simulator.replay`/`KeyedReplayDrawSource`
-- this module reads no simulator module at all. It must never be reported,
logged, or interpreted as "observed booking." Every consumer of this
module's output (M11-A, M11-B) is documented, throughout
`experiments/oracle_population_training.py` and
`experiments/m11_population_counterfactual.py`, as an oracle-behavioral-
target learner, never an observed-outcome learner -- that distinction stays
reserved for M9's `naive_booking`, which this module never touches.

================================================================================
RNG NAMESPACE -- INDEPENDENT OF EVERY SIMULATOR NAMESPACE
================================================================================

Uses `numpy.random.SeedSequence(entropy=world_seed, spawn_key=(M11_ORACLE_
BINARIZATION_SPAWN_KEY[0], task_id_int, worker_id_int))` -- spawn_key prefix
`11000`, deliberately far from every namespace already in use anywhere in
this codebase: generation-side (1)-(8) (`simulator/hidden_state.py`,
`simulator/behavior_model.py`), and replay's (1000,) (`simulator/
behavior_model.py`'s `KeyedReplayDrawSource`). This is a NEW, M11-only
namespace; it is never derived from and never shares entropy with any of
those. `task_id`/`worker_id` are converted to ints via `simulator.
behavior_model._extract_id_int` -- REUSED, not reimplemented, exactly the
same "never Python hash(), never guess, fail loudly on an unexpected ID
shape" discipline `KeyedReplayDrawSource` and every hidden-state generator
already follow (this is the established, repeated pattern for reaching a
`simulator.behavior_model` private helper from outside `simulator/` --
`experiments/dgp_feature_audit.py` already reuses `_bridge_grants`,
`_category_match_score`, `_price_fit` from the same module the identical
way).

KEYED, NOT SEQUENTIAL (M11 requirement, explicit): each (task_id,
worker_id) pair gets its own, independently-derived `Generator` -- there is
no shared cursor consumed across pairs, so the binarized value for one pair
can NEVER shift because another pair was added to or removed from the
input mapping. This is what guarantees a shared candidate receives the
EXACT SAME binary realization whether it appears in M11-A's (exposed) or
M11-B's (full) population -- the single most important correctness
property this milestone's population comparison depends on.
"""

from typing import Mapping, Tuple

import numpy as np

from simulator.behavior_model import _extract_id_int

#: M11-only RNG namespace prefix. `11000` is chosen specifically to sit far
#: outside the simulator's own generation namespaces (1)-(8) and replay's
#: (1000,) -- see module docstring's "RNG NAMESPACE" section. Never reused
#: for anything other than this milestone's oracle-label binarization.
M11_ORACLE_BINARIZATION_SPAWN_KEY = (11000,)

PairKey = Tuple[str, str]


def _pair_rng(world_seed: int, task_id: str, worker_id: str) -> np.random.Generator:
    task_id_int = _extract_id_int(task_id)
    worker_id_int = _extract_id_int(worker_id)
    seed_seq = np.random.SeedSequence(
        entropy=world_seed,
        spawn_key=M11_ORACLE_BINARIZATION_SPAWN_KEY + (task_id_int, worker_id_int),
    )
    return np.random.default_rng(seed_seq)


def binarize_expected_booking_values(
    value_by_pair: Mapping[PairKey, float],
    world_seed: int,
) -> dict:
    """
    Deterministically binarize an oracle expected-booking-probability
    mapping into a `{(task_id, worker_id): 0.0 or 1.0}` mapping -- one
    independent Bernoulli(p) draw per pair, via `_pair_rng` (keyed solely by
    `world_seed` + the pair's own IDs, never by dict size/order/traversal).

    Raises `ValueError` on any probability outside `[0.0, 1.0]` -- never
    silently clips or coerces (mirrors this codebase's established "fail
    loudly on an out-of-domain input" discipline, e.g.
    `models.reward_booking.BookingRewardModel.fit`'s own binary-reward
    validation this module exists specifically to feed).

    Deterministic and ambient-RNG-free: calling this twice with the same
    arguments returns identical output; nothing here ever touches
    `numpy.random`'s global state or any caller-supplied `Generator`.
    """
    result = {}
    for (task_id, worker_id), probability in value_by_pair.items():
        probability = float(probability)
        if not (0.0 <= probability <= 1.0):
            raise ValueError(
                f"binarize_expected_booking_values: probability for (task_id={task_id!r}, "
                f"worker_id={worker_id!r}) is out of [0.0, 1.0]: {probability!r}"
            )
        rng = _pair_rng(world_seed, task_id, worker_id)
        result[(task_id, worker_id)] = 1.0 if rng.random() < probability else 0.0
    return result
