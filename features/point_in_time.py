"""
features/point_in_time.py

Will be the single shared point-in-time aggregation engine
(canonical-architecture.md Sections 14, 19): every interaction-derived
feature and its smoothing prior, computed as a function of an explicit
as_of timestamp (always the scored task's own posted_at), filtering
interactions strictly to rows before it.

Split-fitted statistics (TF-IDF vocabulary, category-median price fallback)
are NOT computed here -- they are fit once per split from static fields and
belong elsewhere, per the Section 19 distinction between split-fitted and
point-in-time statistics.

Implementation deferred to the milestone that implements feature engineering.
"""
