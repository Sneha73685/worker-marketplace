"""
evaluation/funnel_metrics.py

Will compute the observed-funnel track (canonical-architecture.md Section 21):
fulfillment rate, booking rate (primary), completion/no-show rate, rating,
funnel-stage breakdown (secondary).

Obtains outcomes via simulator.replay.replay_funnel -- the ONLY simulator
import this module (or any evaluation/ module) is permitted to make
(canonical-architecture.md Sections 4, 13, 22). Safe to call repeatedly
during tuning via evaluate_funnel_validation, since it never touches ground
truth.

Implementation deferred to milestone M3 (wired into the harness).
"""
