"""
Reproducibility test SCAFFOLD (canonical-architecture.md Section 25 / M0
objective 9).

At M0 there is no simulator output yet -- no world generator exists to
regenerate and compare. This file therefore does NOT fake a world generator
merely to make a test pass. Instead it exercises the reusable canonicalization
helper (simulator/persistence.py) on small synthetic DataFrames, proving the
helper correctly implements "deterministic LOGICAL data equivalence" (sorted
by primary key, fixed column order, no byte/file-format comparison) rather
than requiring literal row order or column order to match.

Milestone M1 will connect this same helper to actual generated worlds:
regenerate a world twice from an identical (world_seed, config, code commit)
and assert dataframes_logically_equal(...) holds for every table. That
connection does not exist yet and this file makes no claim that it does.
"""

import pandas as pd
import pytest

from simulator.persistence import canonicalize_dataframe, dataframes_logically_equal


def test_canonicalization_ignores_row_order():
    df_a = pd.DataFrame({"worker_id": ["w1", "w2", "w3"], "value": [1, 2, 3]})
    df_b = pd.DataFrame({"worker_id": ["w3", "w1", "w2"], "value": [3, 1, 2]})
    assert dataframes_logically_equal(df_a, df_b, primary_key="worker_id")


def test_canonicalization_ignores_column_order():
    df_a = pd.DataFrame({"worker_id": ["w1", "w2"], "value": [1, 2], "other": ["x", "y"]})
    df_b = pd.DataFrame({"other": ["x", "y"], "value": [1, 2], "worker_id": ["w1", "w2"]})
    assert dataframes_logically_equal(df_a, df_b, primary_key="worker_id")


def test_canonicalization_detects_a_genuine_difference():
    df_a = pd.DataFrame({"worker_id": ["w1", "w2"], "value": [1, 2]})
    df_b = pd.DataFrame({"worker_id": ["w1", "w2"], "value": [1, 999]})
    assert not dataframes_logically_equal(df_a, df_b, primary_key="worker_id")


def test_canonicalization_with_composite_primary_key():
    """
    Exercises the shape suitability.parquet actually has: composite
    (task_id, worker_id) primary key (canonical-architecture.md Section 5).
    """
    df_a = pd.DataFrame({
        "task_id": ["t1", "t1", "t2"],
        "worker_id": ["w2", "w1", "w1"],
        "score": [0.5, 0.9, 0.2],
    })
    df_b = pd.DataFrame({
        "task_id": ["t2", "t1", "t1"],
        "worker_id": ["w1", "w1", "w2"],
        "score": [0.2, 0.9, 0.5],
    })
    assert dataframes_logically_equal(df_a, df_b, primary_key=["task_id", "worker_id"])


def test_missing_primary_key_column_raises():
    df = pd.DataFrame({"value": [1, 2]})
    with pytest.raises(ValueError):
        canonicalize_dataframe(df, primary_key="worker_id")


def test_canonicalize_dataframe_output_is_sorted_and_index_reset():
    df = pd.DataFrame({"worker_id": ["w3", "w1", "w2"], "value": [3, 1, 2]})
    canon = canonicalize_dataframe(df, primary_key="worker_id")
    assert list(canon["worker_id"]) == ["w1", "w2", "w3"]
    assert list(canon.index) == [0, 1, 2]
