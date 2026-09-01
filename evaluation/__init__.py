"""
evaluation package.

The only package besides simulator/ permitted to read data/ground_truth/
(oracle + exposure tracks only), and the only package permitted to import
from simulator -- and even then, ONLY simulator.replay.replay_funnel, never
simulator.hidden_state, simulator.suitability, simulator.world_builder, or
simulator.behavior_model directly (canonical-architecture.md Sections 4, 22)
-- enforced by tests/test_no_leakage_imports.py.
"""
