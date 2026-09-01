"""
features/boundary.py

Will hold the feature whitelist that every declared feature name in
feature_sets.py is validated against at load time (canonical-architecture.md
Section 14) -- the mechanism that keeps a forbidden field (an ID, S, hidden
state, rank_position, raw exposure count, policy_id) from silently entering a
model's feature frame.

Implementation deferred to the milestone that implements feature engineering
(M3+, per the M0-M11 sequence).
"""
