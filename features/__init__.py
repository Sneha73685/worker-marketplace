"""
features package.

Reads data/observable/ and config/ only. Never imports simulator.hidden_state,
simulator.suitability, simulator.world_builder, or anything under
data/ground_truth/ (canonical-architecture.md Section 4) -- enforced by
tests/test_no_leakage_imports.py.

No feature-computation logic lives here yet (M0 establishes scaffolding only).
"""
