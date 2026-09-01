"""
evaluation/harness.py

Will orchestrate a (model, split, seed) run into a metrics report, exposing
TWO distinctly-named entry points (canonical-architecture.md Sections 22, 24):

    evaluate_funnel_validation(...)  -- safe inside a tuning/sweep loop
    evaluate_oracle_test(...)        -- called once per frozen configuration

experiments/run_sweep.py and run_ablation.py must only ever call the former
in their internal comparison loops. This separation is the structural
enforcement of "oracle-test metrics cannot enter model tuning"
(canonical-architecture.md Section 22).

Implementation deferred to milestone M3.
"""
