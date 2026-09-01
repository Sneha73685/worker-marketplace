"""
evaluation/oracle_metrics.py

Will compute the oracle/match-quality track (canonical-architecture.md
Section 21): NDCG@K (continuous S as gain), Kendall's tau, best-worker
hit-rate@K -- computed per task, averaged per (model, seed).

Reads suitability.parquet, joined to model output by ID strictly AFTER scores
exist. TEST-ONLY (canonical-architecture.md Section 22): called once per
frozen model configuration via evaluate_oracle_test, never from a
sweep/ablation tuning loop.

Implementation deferred to milestone M3 (wired into the harness) and used in
earnest from M6 onward.
"""
