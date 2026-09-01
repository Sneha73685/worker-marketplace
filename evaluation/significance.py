"""
evaluation/significance.py

Will implement the statistical layer (canonical-architecture.md Section 23):
paired Wilcoxon signed-rank (primary) and paired t-test (cross-check) over
the seed-level results table, joined on world_seed; bootstrap CI plus
median/IQR over seeds.

Implementation deferred to milestone M8 (multi-seed experiments).
"""
