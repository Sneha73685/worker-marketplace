"""
evaluation/exposure_metrics.py

Will compute the exposure/cold-start/distributional track
(canonical-architecture.md Section 21): worker exposure share, Gini
coefficient, exposure-S correlation, catalog coverage,
performance-by-history-bucket, cold-start-bucket outcomes.

Gini and coverage are observable-only and safe to inspect during tuning.
exposure-S correlation additionally reads suitability.parquet and is
TEST-ONLY, same discipline as oracle_metrics.py (canonical-architecture.md
Section 22) -- this split is NOT uniform across the whole exposure track.

Implementation deferred to milestone M3 (wired into the harness).
"""
