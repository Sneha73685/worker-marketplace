"""
experiments/config_expand.py

Will expand one experiment config into concrete (world_config, model_config,
seed) triples -- one run per triple (canonical-architecture.md Section 24).
Builds on simulator.config_loader.resolve_experiment_config (implemented at
M0) but adds the seed x model_config cartesian expansion, which is an
experiment-orchestration concern, not a config-validation one.

Implementation deferred to milestone M3 (run_single) and extended for
sweeps/ablations at M8-M9.
"""
