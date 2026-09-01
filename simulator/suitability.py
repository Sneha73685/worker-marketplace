"""
simulator/suitability.py

Will compute S(w,q) for the full W(q) candidate pool (canonical-architecture.md
Section 10): specialization_match_term, competence_term, reliability_term,
feasibility_term, price_fit_term, plus noise_term. Computed only inside
simulator/, called only from world_builder.py, stored only in
suitability.parquet (ground truth). Never reachable from features/ or models/
(enforced by tests/test_no_leakage_imports.py).

Literal component formulas/weights are a CALIBRATION decision
(canonical-architecture.md Section 32), not fixed by this stub.

Implementation deferred to M1.
"""
