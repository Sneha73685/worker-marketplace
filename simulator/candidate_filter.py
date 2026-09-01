"""
simulator/candidate_filter.py

Will compute W(q), the observable-only eligibility filter
(canonical-architecture.md Section 9): joined_at point-in-time eligibility,
category eligibility (exact match / bridge-skill grant via taxonomy.yaml's
grants_categories / null-category admits all), and
haversine x detour_factor <= service_radius_km distance eligibility.

This module uses ONLY observable data + taxonomy/zones config -- never S,
never hidden task type, never any hidden worker trait. It is the one simulator
module the demo/ package is permitted to call directly, since it contains no
hidden-state access (canonical-architecture.md Section 4).

Implementation deferred to M1.
"""
