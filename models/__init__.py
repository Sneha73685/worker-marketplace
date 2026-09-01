"""
models package.

Consumes only feature frames produced by features/. Never touches raw data
stores (observable or ground truth) or any simulator internals
(canonical-architecture.md Section 4) -- enforced by
tests/test_no_leakage_imports.py.
"""
