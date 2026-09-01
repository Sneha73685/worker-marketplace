"""
simulator/world_builder.py

Will orchestrate the full generation order (canonical-architecture.md
Section 8): static config -> hidden worker generation -> observable worker
emission -> hidden customer generation -> observable customer emission ->
time-ordered task generation -> candidate filtering -> full-pool suitability
-> baseline exposure -> behavior cascade -> completion/rating -> persistence.

Owns the root world_seed and derives every generation stage's RNG stream via
a fixed named spawn_key (canonical-architecture.md Section 26) -- never a
shared sequential stream.

Full orchestration is still deferred. M1-A added compute_world_id, the
world-identity helper (Section 25). M1-B added sample_join_times, the timing
helper worker_gen.py/customer_gen.py use for observable joined_at. M1-C adds
no new helper here -- task_gen.py reuses WORLD_START directly (see its
_sample_posted_at) to keep task postings on the same timeline as worker/
customer joins, rather than introducing a second temporal system. Neither
helper imports worker_gen/customer_gen/task_gen, so no import cycle exists
yet; a future orchestrator that calls into those modules from this one
should do so with a local (function-scope) import if it also wants to keep
exposing these helpers at module scope.
"""

import hashlib
import json

import numpy as np
import pandas as pd

# Provisional calibration constants (canonical-architecture.md Section 32):
# the reference epoch and how far before it worker/customer joined_at may
# fall. Neither is architecturally frozen -- chosen only to give every world
# a mix of long-tenured and recently-joined (cold-start) actors without
# inventing churn or an availability flag (Section 5's only observable
# availability gate is joined_at itself).
WORLD_START = pd.Timestamp("2024-01-01")
PRE_WINDOW_JOIN_DAYS = 365


def sample_join_times(rng: np.random.Generator, n: int, window_days: int) -> pd.Series:
    """
    Uniformly-at-random join timestamps across
    [WORLD_START - PRE_WINDOW_JOIN_DAYS days, WORLD_START + window_days days),
    so a task posted anywhere in the observation window has both
    long-tenured and just-joined candidates available.
    """
    total_days = PRE_WINDOW_JOIN_DAYS + window_days
    offsets_days = rng.uniform(0.0, total_days, size=n)
    start = WORLD_START - pd.Timedelta(days=PRE_WINDOW_JOIN_DAYS)
    return pd.Series(start + pd.to_timedelta(offsets_days, unit="D"))


def compute_world_id(world_seed: int, world_config: dict, taxonomy: dict, zones: dict) -> str:
    """
    world_id = hash(world_seed, resolved_world_config_content,
    taxonomy_content_hash, zones_content_hash) -- canonical-architecture.md
    Section 25: the cache key must include the static reference files'
    content, not just the world-config, so a taxonomy/zones edit is never
    silently masked by an unchanged world_id.

    Implementation detail: SHA-256 over a sorted-key JSON serialization of
    all four inputs, truncated to 16 hex characters -- short enough to be a
    usable directory name, long enough that accidental collision is not a
    practical concern at this project's scale.
    """
    payload = {
        "world_seed": world_seed,
        "world_config": world_config,
        "taxonomy": taxonomy,
        "zones": zones,
    }
    canonical = json.dumps(payload, sort_keys=True, default=str)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return digest[:16]
