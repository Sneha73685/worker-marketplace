"""
simulator package.

Owns generation of both the observable and ground-truth stores. Per
canonical-architecture.md Section 4, this is the ONLY package permitted to
construct or read hidden state. No generation logic lives here yet (M0
establishes scaffolding only) -- see world_builder.py, hidden_state.py,
worker_gen.py, customer_gen.py, task_gen.py, suitability.py,
candidate_filter.py, exposure_policy.py, behavior_model.py for the modules
that will implement generation starting at M1.
"""
