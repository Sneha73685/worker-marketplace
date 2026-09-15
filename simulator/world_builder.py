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

M1-A added compute_world_id, the world-identity helper (Section 25). M1-B
added sample_join_times, the timing helper worker_gen.py/customer_gen.py use
for observable joined_at. M1-C reused WORLD_START directly in task_gen.py's
_sample_posted_at rather than adding a new helper here. M1-D completed M1's
canonical scope (Section 30's M1 row) with compute_split_assignment,
build_world_meta, and build_world. A later pass extended build_world through
candidate pool / suitability (Sections 9, 10) by calling
simulator.candidate_filter (via simulator.suitability) and persisting
suitability.parquet. This pass completes Section 8's generation order:
baseline exposure (simulator.exposure_policy, Sections 11-12) -> behavior
cascade -> interaction log (simulator.behavior_model, Section 13) --
finishing M2's canonical scope (Section 30's M2 row). Exposure's output is
an intermediate in-memory artifact only (no exposure.parquet is persisted --
Section 9: W(q)/exposure are cheap to recompute and persisting them would
create a second source of truth); only the resulting interactions.parquet
(observable) and behavior_draws.parquet (ground truth) are written.
"""

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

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

# M14 Worker Capacity & Availability milestone: the default commitment
# occupancy window (see simulator/worker_capacity.py's own module
# docstring, "OCCUPANCY WINDOW / RELEASE RULE") when a `worker_capacity`
# config block enables the mechanism but omits `commitment_duration_days`
# -- deliberately matching `simulator/behavior_model.py`'s own existing
# `_STAGE_OFFSET_BASE["completion"]` base value (2 days) for consistency
# with the DGP's own pre-existing completion-latency convention, never a
# newly-invented magic number, and never something this module derives
# from behavior_model.py's own PRIVATE constant (an independent, documented
# choice that happens to match it, exactly the "small self-contained
# duplicate" convention already used throughout simulator/).
DEFAULT_COMMITMENT_DURATION_DAYS = 2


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


# ---------------------------------------------------------------------------
# Split assignment (canonical-architecture.md Sections 5, 20)
# ---------------------------------------------------------------------------

# The temporal 60/20/20 split fractions are the one part of split.parquet
# Section 20 gives an exact number for; "random_debug" is named there only
# as "a distinctly-named alternate assignment for pipeline sanity-checks
# only" with no generation mechanics specified (is it a random 60/20/20
# re-partition, or a single flat label for a full-dataset smoke pass?).
# Because that mechanism is genuinely unspecified and belongs more to
# experiments/-level split-strategy selection (out of scope this milestone),
# compute_split_assignment implements ONLY the fully-specified temporal
# strategy: split_name always in {train, val, test}. split_name is stored as
# a plain string column, not a fixed enum, so adding random_debug later
# requires no schema change.
SPLIT_TRAIN_FRACTION = 0.6
SPLIT_VAL_FRACTION = 0.2


def compute_split_assignment(tasks: pd.DataFrame, world_start: pd.Timestamp = WORLD_START) -> pd.DataFrame:
    """
    The canonical temporal split (Section 20): sort tasks by posted_at,
    ties broken deterministically by task_id, then assign the first 60% to
    train, the next 20% to val, and the remaining 20% to test. Purely
    deterministic -- no RNG namespace is consumed or needed.

    Returns a DataFrame with exactly task_id, split_name, day_index
    (Section 5), day_index being the integer number of days between
    WORLD_START and each task's posted_at (its calendar day within the
    generation window).
    """
    if len(tasks) == 0:
        raise ValueError("compute_split_assignment: tasks is empty")

    ordered = tasks[["task_id", "posted_at"]].sort_values(["posted_at", "task_id"]).reset_index(drop=True)
    n = len(ordered)
    train_cutoff = int(np.floor(n * SPLIT_TRAIN_FRACTION))
    val_cutoff = int(np.floor(n * (SPLIT_TRAIN_FRACTION + SPLIT_VAL_FRACTION)))

    split_name = np.empty(n, dtype=object)
    split_name[:train_cutoff] = "train"
    split_name[train_cutoff:val_cutoff] = "val"
    split_name[val_cutoff:] = "test"

    day_index = (ordered["posted_at"].dt.normalize() - world_start).dt.days

    return pd.DataFrame({
        "task_id": ordered["task_id"].to_numpy(),
        "split_name": split_name,
        "day_index": day_index.to_numpy(),
    })


# ---------------------------------------------------------------------------
# World metadata (canonical-architecture.md Sections 5, 25)
# ---------------------------------------------------------------------------

def current_git_commit(repo_root: Path = None):
    """
    Best-effort current git commit hash (Section 25: generation_code_commit
    must cover the entire simulator/ package -- i.e. the whole repository
    commit, since simulator/ is versioned with everything else). Returns
    None if not run inside a git repository or git is unavailable --
    provenance metadata that generation should degrade gracefully without,
    not something worth failing a build over.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root or Path(__file__).resolve().parent.parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return None


def build_world_meta(
    world_seed: int,
    world_id: str,
    *,
    generation_code_commit=None,
    generation_timestamp: datetime = None,
) -> dict:
    """
    world_meta.json content (Section 5): world_seed, config_hash,
    generation_code_commit, generation_timestamp, and generation-affecting
    dependency versions (numpy, pandas).

    config_hash reuses world_id itself -- compute_world_id is the single
    canonical world-identity formula (Section 25); this never computes a
    second, separately-defined hash.
    """
    return {
        "world_seed": world_seed,
        "config_hash": world_id,
        "generation_code_commit": (
            generation_code_commit if generation_code_commit is not None else current_git_commit()
        ),
        "generation_timestamp": (generation_timestamp or datetime.now(timezone.utc)).isoformat(),
        "dependency_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }


# ---------------------------------------------------------------------------
# Full M1 orchestration (Section 8's worker/customer/task portion)
# ---------------------------------------------------------------------------

def build_world(
    world_seed: int,
    world_config: dict,
    taxonomy: dict,
    zones: dict,
    *,
    ground_truth_root="data/ground_truth",
    observable_root="data/observable",
    cache_root="data/cache/worlds",
) -> dict:
    """
    Runs Section 8's full generation order: hidden worker -> observable
    worker -> hidden customer -> observable customer -> hidden task ->
    observable task -> split assignment -> world metadata -> candidate pool
    / suitability (Sections 9, 10) -> baseline exposure (Sections 11-12) ->
    behavior cascade / interaction log (Section 13) -- and persists every
    canonical table. Exposure's output is consumed in-memory only (never
    persisted as its own table).

    world_config, taxonomy, zones are assumed already loaded/validated via
    simulator.config_loader -- this function does not re-validate them.
    """
    from simulator.behavior_model import generate_behavior
    from simulator.customer_gen import generate_observable_customers
    from simulator.exposure_policy import generate_exposure
    from simulator.hidden_state import (
        generate_hidden_customers,
        generate_hidden_tasks,
        generate_hidden_workers,
    )
    from simulator.persistence import (
        write_behavior_draws,
        write_hidden_customer_state,
        write_hidden_task_state,
        write_hidden_worker_state,
        write_interactions,
        write_observable_customers,
        write_observable_tasks,
        write_observable_workers,
        write_split_assignment,
        write_suitability,
        write_world_meta,
    )
    from simulator.suitability import compute_suitability
    from simulator.task_gen import generate_observable_tasks
    from simulator.worker_gen import generate_observable_workers

    world_id = compute_world_id(world_seed, world_config, taxonomy, zones)

    hidden_workers = generate_hidden_workers(world_seed, world_config["n_workers"], taxonomy)
    observable_workers = generate_observable_workers(hidden_workers, world_seed, taxonomy, zones, world_config)

    hidden_customers = generate_hidden_customers(world_seed, world_config["n_customers"])
    observable_customers = generate_observable_customers(hidden_customers, world_seed, zones, world_config)

    hidden_tasks = generate_hidden_tasks(world_seed, world_config["n_tasks"], taxonomy)
    observable_tasks = generate_observable_tasks(
        hidden_tasks, world_seed, taxonomy, observable_customers, world_config
    )

    split_assignment = compute_split_assignment(observable_tasks)
    meta = build_world_meta(world_seed, world_id)

    suitability = compute_suitability(
        world_seed,
        world_id,
        hidden_workers,
        observable_workers,
        hidden_tasks,
        observable_tasks,
        taxonomy,
        zones,
        world_config["detour_factor"],
    )

    # M14 Worker Capacity & Availability milestone: entirely opt-in --
    # `worker_capacity.enabled` absent or False (every world config that
    # predates this milestone, and any new config that simply omits the
    # block) takes the EXACT, UNCHANGED disabled-path call sequence below,
    # byte-for-byte identical to before this milestone. Only an explicit
    # `worker_capacity: {enabled: true, ...}` takes the new, capacity-aware
    # path (simulator.worker_capacity.generate_marketplace_with_capacity),
    # which replaces the two separate generate_exposure/generate_behavior
    # calls with one interleaved, (posted_at, task_id)-ordered pass -- see
    # that module's own docstring for the full causal design. Neither
    # `generate_exposure` nor `generate_behavior` is modified by this
    # milestone; the disabled branch calls them exactly as before.
    worker_capacity_cfg = world_config.get("worker_capacity") or {}
    if worker_capacity_cfg.get("enabled", False):
        from simulator.worker_capacity import generate_marketplace_with_capacity

        interactions, behavior_draws, exposure = generate_marketplace_with_capacity(
            world_seed,
            observable_tasks,
            observable_workers,
            hidden_workers,
            hidden_customers,
            suitability,
            taxonomy,
            zones,
            world_config["detour_factor"],
            world_config["baseline_policy_epsilon"],
            world_config["exposure_top_n"],
            capacity_min=worker_capacity_cfg["min"],
            capacity_max=worker_capacity_cfg["max"],
            commitment_duration_days=worker_capacity_cfg.get(
                "commitment_duration_days", DEFAULT_COMMITMENT_DURATION_DAYS
            ),
        )
    else:
        exposure = generate_exposure(
            world_seed,
            observable_tasks,
            observable_workers,
            taxonomy,
            zones,
            world_config["detour_factor"],
            world_config["baseline_policy_epsilon"],
            world_config["exposure_top_n"],
        )

        interactions, behavior_draws = generate_behavior(
            world_seed,
            observable_tasks,
            observable_workers,
            hidden_workers,
            hidden_customers,
            suitability,
            exposure,
            taxonomy,
        )

    write_hidden_worker_state(hidden_workers, world_id, ground_truth_root=ground_truth_root)
    write_observable_workers(observable_workers, world_id, observable_root=observable_root)
    write_hidden_customer_state(hidden_customers, world_id, ground_truth_root=ground_truth_root)
    write_observable_customers(observable_customers, world_id, observable_root=observable_root)
    write_hidden_task_state(hidden_tasks, world_id, ground_truth_root=ground_truth_root)
    write_observable_tasks(observable_tasks, world_id, observable_root=observable_root)
    write_split_assignment(split_assignment, world_id, observable_root=observable_root)
    write_world_meta(meta, world_id, cache_root=cache_root)
    write_suitability(suitability, world_id, ground_truth_root=ground_truth_root)
    write_interactions(interactions, world_id, observable_root=observable_root)
    write_behavior_draws(behavior_draws, world_id, ground_truth_root=ground_truth_root)

    return {
        "world_id": world_id,
        "hidden_workers": hidden_workers,
        "observable_workers": observable_workers,
        "hidden_customers": hidden_customers,
        "observable_customers": observable_customers,
        "hidden_tasks": hidden_tasks,
        "observable_tasks": observable_tasks,
        "split_assignment": split_assignment,
        "world_meta": meta,
        "suitability": suitability,
        "exposure": exposure,
        "interactions": interactions,
        "behavior_draws": behavior_draws,
    }
