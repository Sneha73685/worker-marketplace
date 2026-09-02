"""
simulator/persistence.py

Persistence for the observable and ground-truth stores
(canonical-architecture.md Sections 5, 6, 25).

M0 provided the canonicalization helper used by the reproducibility test
scaffold. M1-A connects it to a real table -- data/ground_truth/<world_id>/
hidden_worker_state.parquet -- and extends it to correctly canonicalize a
list-valued column (true_specialization_vector), the one wrinkle M0
explicitly deferred. Read/write for every other observable/ground-truth
table is still out of scope until later M1 work.

Reproducibility, per canonical-architecture.md Section 25, is defined as
deterministic LOGICAL data equivalence under the same seed/config/code/
dependency versions -- explicitly NOT byte-identical Parquet files, since
Parquet library/version differences can change file bytes without changing
logical content. The helpers below implement that canonicalization step.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _normalize_array_like_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert any column whose cells are list/ndarray-valued (e.g. a Parquet
    list<double> or list<string> column -- true_specialization_vector,
    declared_subskill_tags -- which a round-trip through pyarrow may surface
    as numpy arrays rather than the plain Python lists they were written
    with) into tuples, preserving each cell's own element dtype (float vector
    or string tags alike). Tuple equality is a well-defined bool, so
    DataFrame.equals() can compare these columns without risking numpy's
    "truth value of an array is ambiguous" error.
    """
    df = df.copy()
    for col in df.columns:
        if len(df) and isinstance(df[col].iloc[0], (list, np.ndarray)):
            df[col] = df[col].apply(lambda v: tuple(v.tolist()) if isinstance(v, np.ndarray) else tuple(v))
    return df


def canonicalize_dataframe(df: pd.DataFrame, primary_key) -> pd.DataFrame:
    """
    Produce a canonical form of a dataframe for logical-equivalence comparison:
      - sort rows by the given primary key column(s)
      - reset the index
      - enforce a fixed (sorted) column order
      - normalize any list/ndarray-valued column to tuples (see above)

    This performs no byte-level or file-format comparison whatsoever.
    """
    if isinstance(primary_key, str):
        primary_key = [primary_key]

    missing = [k for k in primary_key if k not in df.columns]
    if missing:
        raise ValueError(f"canonicalize_dataframe: primary key column(s) not found: {missing}")

    canonical = df.sort_values(list(primary_key)).reset_index(drop=True)
    canonical = canonical[sorted(canonical.columns)]
    canonical = _normalize_array_like_columns(canonical)
    return canonical


def dataframes_logically_equal(left: pd.DataFrame, right: pd.DataFrame, primary_key) -> bool:
    """
    Compare two dataframes for logical equivalence after canonicalization --
    the reproducibility criterion used by M1's world-regeneration checks
    (canonical-architecture.md Section 25), never a byte-for-byte file
    comparison.
    """
    left_canon = canonicalize_dataframe(left, primary_key)
    right_canon = canonicalize_dataframe(right, primary_key)
    return left_canon.equals(right_canon)


# ---------------------------------------------------------------------------
# Hidden worker state (canonical-architecture.md Section 5) -- M1-A's one
# persisted table. Every other observable/ground-truth table's read/write is
# out of scope until later M1 work.
# ---------------------------------------------------------------------------

HIDDEN_WORKER_STATE_FILENAME = "hidden_worker_state.parquet"


def hidden_worker_state_path(world_id: str, ground_truth_root="data/ground_truth") -> Path:
    return Path(ground_truth_root) / world_id / HIDDEN_WORKER_STATE_FILENAME


def write_hidden_worker_state(
    df: pd.DataFrame, world_id: str, ground_truth_root="data/ground_truth"
) -> Path:
    """Write to data/ground_truth/<world_id>/hidden_worker_state.parquet."""
    path = hidden_worker_state_path(world_id, ground_truth_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def read_hidden_worker_state(world_id: str, ground_truth_root="data/ground_truth") -> pd.DataFrame:
    """Read data/ground_truth/<world_id>/hidden_worker_state.parquet."""
    return pd.read_parquet(hidden_worker_state_path(world_id, ground_truth_root))


# ---------------------------------------------------------------------------
# M1-B tables: observable workers, hidden customer state, observable
# customers. Interactions/suitability/tasks/split are still out of scope.
# ---------------------------------------------------------------------------

OBSERVABLE_WORKERS_FILENAME = "workers.parquet"
HIDDEN_CUSTOMER_STATE_FILENAME = "hidden_customer_state.parquet"
OBSERVABLE_CUSTOMERS_FILENAME = "customers.parquet"


def observable_workers_path(world_id: str, observable_root="data/observable") -> Path:
    return Path(observable_root) / world_id / OBSERVABLE_WORKERS_FILENAME


def write_observable_workers(
    df: pd.DataFrame, world_id: str, observable_root="data/observable"
) -> Path:
    """Write to data/observable/<world_id>/workers.parquet."""
    path = observable_workers_path(world_id, observable_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def read_observable_workers(world_id: str, observable_root="data/observable") -> pd.DataFrame:
    """Read data/observable/<world_id>/workers.parquet."""
    return pd.read_parquet(observable_workers_path(world_id, observable_root))


def hidden_customer_state_path(world_id: str, ground_truth_root="data/ground_truth") -> Path:
    return Path(ground_truth_root) / world_id / HIDDEN_CUSTOMER_STATE_FILENAME


def write_hidden_customer_state(
    df: pd.DataFrame, world_id: str, ground_truth_root="data/ground_truth"
) -> Path:
    """Write to data/ground_truth/<world_id>/hidden_customer_state.parquet."""
    path = hidden_customer_state_path(world_id, ground_truth_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def read_hidden_customer_state(world_id: str, ground_truth_root="data/ground_truth") -> pd.DataFrame:
    """Read data/ground_truth/<world_id>/hidden_customer_state.parquet."""
    return pd.read_parquet(hidden_customer_state_path(world_id, ground_truth_root))


def observable_customers_path(world_id: str, observable_root="data/observable") -> Path:
    return Path(observable_root) / world_id / OBSERVABLE_CUSTOMERS_FILENAME


def write_observable_customers(
    df: pd.DataFrame, world_id: str, observable_root="data/observable"
) -> Path:
    """Write to data/observable/<world_id>/customers.parquet."""
    path = observable_customers_path(world_id, observable_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def read_observable_customers(world_id: str, observable_root="data/observable") -> pd.DataFrame:
    """Read data/observable/<world_id>/customers.parquet."""
    return pd.read_parquet(observable_customers_path(world_id, observable_root))


# ---------------------------------------------------------------------------
# M1-C tables: observable tasks, hidden task state. split.parquet and every
# later table (interactions, suitability, ...) are still out of scope.
# ---------------------------------------------------------------------------

OBSERVABLE_TASKS_FILENAME = "tasks.parquet"
HIDDEN_TASK_STATE_FILENAME = "hidden_task_state.parquet"


def observable_tasks_path(world_id: str, observable_root="data/observable") -> Path:
    return Path(observable_root) / world_id / OBSERVABLE_TASKS_FILENAME


def write_observable_tasks(
    df: pd.DataFrame, world_id: str, observable_root="data/observable"
) -> Path:
    """Write to data/observable/<world_id>/tasks.parquet."""
    path = observable_tasks_path(world_id, observable_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def read_observable_tasks(world_id: str, observable_root="data/observable") -> pd.DataFrame:
    """Read data/observable/<world_id>/tasks.parquet."""
    return pd.read_parquet(observable_tasks_path(world_id, observable_root))


def hidden_task_state_path(world_id: str, ground_truth_root="data/ground_truth") -> Path:
    return Path(ground_truth_root) / world_id / HIDDEN_TASK_STATE_FILENAME


def write_hidden_task_state(
    df: pd.DataFrame, world_id: str, ground_truth_root="data/ground_truth"
) -> Path:
    """Write to data/ground_truth/<world_id>/hidden_task_state.parquet."""
    path = hidden_task_state_path(world_id, ground_truth_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def read_hidden_task_state(world_id: str, ground_truth_root="data/ground_truth") -> pd.DataFrame:
    """Read data/ground_truth/<world_id>/hidden_task_state.parquet."""
    return pd.read_parquet(hidden_task_state_path(world_id, ground_truth_root))


# ---------------------------------------------------------------------------
# M1-D: split assignment (observable) and world metadata (cache/provenance).
# These complete M1's canonical scope (Section 30's M1 row: "Hidden+
# observable generation, world_meta, split.parquet"). No later-milestone
# table (interactions, suitability, ...) is added here.
# ---------------------------------------------------------------------------

SPLIT_ASSIGNMENT_FILENAME = "split.parquet"


def split_assignment_path(world_id: str, observable_root="data/observable") -> Path:
    return Path(observable_root) / world_id / SPLIT_ASSIGNMENT_FILENAME


def write_split_assignment(
    df: pd.DataFrame, world_id: str, observable_root="data/observable"
) -> Path:
    """Write to data/observable/<world_id>/split.parquet."""
    path = split_assignment_path(world_id, observable_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def read_split_assignment(world_id: str, observable_root="data/observable") -> pd.DataFrame:
    """Read data/observable/<world_id>/split.parquet."""
    return pd.read_parquet(split_assignment_path(world_id, observable_root))


WORLD_META_FILENAME = "world_meta.json"


def world_meta_path(world_id: str, cache_root="data/cache/worlds") -> Path:
    return Path(cache_root) / world_id / WORLD_META_FILENAME


def write_world_meta(meta: dict, world_id: str, cache_root="data/cache/worlds") -> Path:
    """
    Write to data/cache/worlds/<world_id>/world_meta.json -- the repository's
    existing data/cache/worlds/ root (canonical-architecture.md Section 3),
    matching Section 25's framing of world_meta.json as cache-validity
    provenance rather than a generated data table.
    """
    path = world_meta_path(world_id, cache_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    return path


def read_world_meta(world_id: str, cache_root="data/cache/worlds") -> dict:
    """Read data/cache/worlds/<world_id>/world_meta.json."""
    path = world_meta_path(world_id, cache_root)
    with path.open("r") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Suitability (ground truth). One row per (task_id, worker_id) in W(q) --
# candidate_pool.parquet does not exist separately (canonical-architecture.md
# Section 9): this row set IS W(q) at generation time.
# ---------------------------------------------------------------------------

SUITABILITY_FILENAME = "suitability.parquet"


def suitability_path(world_id: str, ground_truth_root="data/ground_truth") -> Path:
    return Path(ground_truth_root) / world_id / SUITABILITY_FILENAME


def write_suitability(
    df: pd.DataFrame, world_id: str, ground_truth_root="data/ground_truth"
) -> Path:
    """Write to data/ground_truth/<world_id>/suitability.parquet."""
    path = suitability_path(world_id, ground_truth_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def read_suitability(world_id: str, ground_truth_root="data/ground_truth") -> pd.DataFrame:
    """Read data/ground_truth/<world_id>/suitability.parquet."""
    return pd.read_parquet(suitability_path(world_id, ground_truth_root))


# ---------------------------------------------------------------------------
# Interactions (observable) and hidden behavior draws (ground truth) --
# canonical-architecture.md Section 5. One interaction row per SHOWN worker
# (never per full W(q)); behavior draws are debug/ground-truth artifacts,
# one row only for stages actually reached (simulator/behavior_model.py).
# No exposure.parquet exists -- exposure is an intermediate in-memory
# artifact consumed to produce interactions, never persisted on its own.
# ---------------------------------------------------------------------------

INTERACTIONS_FILENAME = "interactions.parquet"
BEHAVIOR_DRAWS_FILENAME = "behavior_draws.parquet"


def interactions_path(world_id: str, observable_root="data/observable") -> Path:
    return Path(observable_root) / world_id / INTERACTIONS_FILENAME


def write_interactions(
    df: pd.DataFrame, world_id: str, observable_root="data/observable"
) -> Path:
    """Write to data/observable/<world_id>/interactions.parquet."""
    path = interactions_path(world_id, observable_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def read_interactions(world_id: str, observable_root="data/observable") -> pd.DataFrame:
    """Read data/observable/<world_id>/interactions.parquet."""
    return pd.read_parquet(interactions_path(world_id, observable_root))


def behavior_draws_path(world_id: str, ground_truth_root="data/ground_truth") -> Path:
    return Path(ground_truth_root) / world_id / BEHAVIOR_DRAWS_FILENAME


def write_behavior_draws(
    df: pd.DataFrame, world_id: str, ground_truth_root="data/ground_truth"
) -> Path:
    """Write to data/ground_truth/<world_id>/behavior_draws.parquet."""
    path = behavior_draws_path(world_id, ground_truth_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def read_behavior_draws(world_id: str, ground_truth_root="data/ground_truth") -> pd.DataFrame:
    """Read data/ground_truth/<world_id>/behavior_draws.parquet."""
    return pd.read_parquet(behavior_draws_path(world_id, ground_truth_root))
