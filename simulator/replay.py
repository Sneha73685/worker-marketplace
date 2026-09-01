"""
simulator/replay.py

The single, narrow entry point evaluation/ is permitted to import from
simulator/ (canonical-architecture.md Sections 4, 13, 22). No other simulator
symbol (hidden_state, suitability, world_builder, candidate_filter,
exposure_policy, behavior_model, worker_gen, customer_gen, task_gen,
persistence) may be imported by evaluation/ -- enforced by
tests/test_no_leakage_imports.py.

replay_funnel() will call the same behavior_model.run_cascade() used by
baseline-policy generation, substituting a candidate model's ranking for the
policy's shown list. Its RNG must be derived from a namespace keyed only on
(world_seed, task_id) -- NEVER on model identity -- so that replaying the
same task under different models draws from an identical stream
(canonical-architecture.md Section 26).

hidden_state_bundle is an explicit, task-scoped, already-loaded argument --
this function never reads from disk or exposes a path to arbitrary simulator
state; the caller (evaluation/funnel_metrics.py) is responsible for loading
that narrow bundle using its own already-granted ground-truth read
permission.

Implementation deferred to M2/M7.
"""


def replay_funnel(ranking, hidden_state_bundle, rng):
    """
    Pure function: replays the cascade for one task under a candidate model's
    ranking. Tiny interface illustration only -- implementation deferred.
    """
    raise NotImplementedError("replay_funnel is implemented in milestones M2/M7.")
