"""
demo/app.py

Will be a thin, read-only demonstration layer, built LAST
(canonical-architecture.md Sections 4, 30, M11): calls
simulator.candidate_filter (observable-only, so permitted) to get W(q),
calls features/ to build the feature frame, calls a frozen models/ ranker's
score(). The model itself never calls candidate_filter -- the demo does, as
orchestration, and hands the model only the resulting feature frame.

No auth/payments/production posting flows -- a minimal UI demonstrating the
recommender, not a full app (scope-decisions.md).

Implementation deferred to milestone M11.
"""
