"""
simulator/behavior_model.py

Will implement the sequential customer behavior cascade
(canonical-architecture.md Section 13): impression -> examination -> view ->
contact -> booking -> completion -> rating.

run_cascade() must be a single PURE, STATELESS function, reused both by
world_builder.py (baseline-policy generation) and by simulator/replay.py
(candidate-model evaluation replay) -- never two separate implementations.

Implementation deferred to M2.
"""


def run_cascade(shown_list, hidden_state_bundle, rng):
    """
    Pure, stateless cascade function (canonical-architecture.md Section 13).
    Tiny interface illustration only -- implementation deferred to M2.
    """
    raise NotImplementedError("run_cascade is implemented in milestone M2.")
