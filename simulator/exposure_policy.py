"""
simulator/exposure_policy.py

Will implement the baseline exposure policy (canonical-architecture.md
Sections 11-12): an epsilon-mixture policy -- deterministic observable
heuristic-score ranking (category-match + distance, ties broken by
worker_id ascending) with probability (1 - epsilon), or a uniform random
permutation of W(q) with probability epsilon -- followed by top-N truncation
into logged Interaction rows.

Also will provide the exact propensity function:

    pi(w, r | q) = (1 - epsilon) * 1[r == heuristic_rank(w, q)] + epsilon / |W(q)|

evaluated at the actually logged rank, used externally by M4 to build
clipped inverse-propensity training weights. This is NOT Plackett-Luce
(considered and rejected -- canonical-architecture.md Section 34).

epsilon itself is a CALIBRATION value (Section 32), required to be > 0 by
architecture (Section 11), validated in simulator/config_loader.py.

Implementation deferred to M2.
"""
