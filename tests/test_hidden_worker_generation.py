"""
M1-A tests: hidden worker generation (canonical-architecture.md Section 5)
and its RNG namespace (Section 26).

These are the "real generation" tests the M0 scaffolds
(tests/test_reproducibility.py, tests/test_rng_independence.py) explicitly
deferred to M1: here they are exercised against the actual
generate_hidden_workers() implementation and a real persisted
hidden_worker_state.parquet, not synthetic stand-ins.
"""

import numpy as np
import pandas as pd
import pytest

from simulator.config_loader import load_and_validate_taxonomy
from simulator.hidden_state import (
    HIDDEN_WORKER_COLUMNS,
    generate_hidden_workers,
    generate_worker_ids,
)
from simulator.persistence import (
    dataframes_logically_equal,
    read_hidden_worker_state,
    write_hidden_worker_state,
)
from simulator.world_builder import compute_world_id


def make_small_taxonomy(n_sub_skills: int = 4) -> dict:
    return {
        "categories": [{"category_id": "plumbing"}],
        "sub_skills": [
            {"skill_id": f"skill_{i}", "category_id": "plumbing"} for i in range(n_sub_skills)
        ],
        "crosscutting_skills": [{"skill_id": "crosscutting_professionalism"}],
        "bridge_skills": [],
        "task_types": [{"task_type_id": "t1", "category_weights": {"plumbing": 1.0}}],
    }


@pytest.fixture
def real_taxonomy(project_root) -> dict:
    return load_and_validate_taxonomy(project_root / "config" / "taxonomy.yaml")


# ---------------------------------------------------------------------------
# 1. Worker count
# ---------------------------------------------------------------------------

def test_correct_worker_count():
    df = generate_hidden_workers(world_seed=1, n_workers=37, taxonomy=make_small_taxonomy())
    assert len(df) == 37


# ---------------------------------------------------------------------------
# 2. Schema
# ---------------------------------------------------------------------------

def test_hidden_schema_has_exactly_the_canonical_columns():
    df = generate_hidden_workers(world_seed=1, n_workers=5, taxonomy=make_small_taxonomy())
    assert set(df.columns) == set(HIDDEN_WORKER_COLUMNS)


def test_hidden_schema_dtypes():
    df = generate_hidden_workers(world_seed=1, n_workers=5, taxonomy=make_small_taxonomy())
    assert df["worker_id"].map(type).eq(str).all()
    assert df["true_specialization_vector"].map(type).eq(list).all()
    assert pd.api.types.is_float_dtype(df["true_competence"])
    assert pd.api.types.is_float_dtype(df["true_reliability"])
    assert pd.api.types.is_float_dtype(df["bio_quality_noise"])


# ---------------------------------------------------------------------------
# 3. Worker IDs
# ---------------------------------------------------------------------------

def test_worker_ids_unique():
    df = generate_hidden_workers(world_seed=1, n_workers=200, taxonomy=make_small_taxonomy())
    assert df["worker_id"].is_unique


def test_worker_ids_deterministic_and_draw_order_independent():
    # generate_worker_ids never touches RNG at all -- same n_workers gives
    # the same IDs regardless of any hidden-trait draw.
    assert generate_worker_ids(5) == generate_worker_ids(5)
    assert generate_worker_ids(3) == ["worker_000001", "worker_000002", "worker_000003"]


# ---------------------------------------------------------------------------
# 4. Taxonomy-derived dimensionality
# ---------------------------------------------------------------------------

def test_specialization_dimensionality_matches_small_synthetic_taxonomy():
    taxonomy = make_small_taxonomy(n_sub_skills=6)
    df = generate_hidden_workers(world_seed=1, n_workers=5, taxonomy=taxonomy)
    assert all(len(v) == 6 for v in df["true_specialization_vector"])


def test_specialization_dimensionality_matches_real_committed_taxonomy(real_taxonomy):
    expected_dims = len(real_taxonomy["sub_skills"])
    df = generate_hidden_workers(world_seed=1, n_workers=5, taxonomy=real_taxonomy)
    assert all(len(v) == expected_dims for v in df["true_specialization_vector"])
    # Not hard-coded: this must track whatever taxonomy.yaml currently declares.
    assert expected_dims == len(real_taxonomy["sub_skills"])


def test_specialization_dimensionality_excludes_crosscutting_skills():
    """
    crosscutting_skills feed reliability, not specialization-match
    (canonical-architecture.md Section 5) -- adding crosscutting skills to a
    taxonomy must not change the specialization-vector's dimensionality.
    """
    taxonomy = make_small_taxonomy(n_sub_skills=4)
    taxonomy["crosscutting_skills"] = [
        {"skill_id": "crosscutting_professionalism"},
        {"skill_id": "crosscutting_safety"},
        {"skill_id": "crosscutting_communication"},
    ]
    df = generate_hidden_workers(world_seed=1, n_workers=5, taxonomy=taxonomy)
    assert all(len(v) == 4 for v in df["true_specialization_vector"])


# ---------------------------------------------------------------------------
# 5. Specialization vector constraints (Dirichlet skill-budget)
# ---------------------------------------------------------------------------

def test_specialization_vector_non_negative_and_sums_to_one():
    df = generate_hidden_workers(world_seed=7, n_workers=100, taxonomy=make_small_taxonomy())
    for vec in df["true_specialization_vector"]:
        arr = np.asarray(vec)
        assert np.all(arr >= 0.0)
        assert arr.sum() == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------------
# 6-7. Competence / reliability domain
# ---------------------------------------------------------------------------

def test_competence_within_unit_interval():
    df = generate_hidden_workers(world_seed=3, n_workers=500, taxonomy=make_small_taxonomy())
    assert df["true_competence"].between(0.0, 1.0).all()


def test_reliability_within_unit_interval():
    df = generate_hidden_workers(world_seed=3, n_workers=500, taxonomy=make_small_taxonomy())
    assert df["true_reliability"].between(0.0, 1.0).all()


# ---------------------------------------------------------------------------
# 8. Competence and reliability are distinct variables
# ---------------------------------------------------------------------------

def test_competence_and_reliability_are_not_the_same_draw():
    df = generate_hidden_workers(world_seed=3, n_workers=200, taxonomy=make_small_taxonomy())
    competence = df["true_competence"].to_numpy()
    reliability = df["true_reliability"].to_numpy()
    assert not np.array_equal(competence, reliability)
    correlation = np.corrcoef(competence, reliability)[0, 1]
    assert abs(correlation) < 0.5  # independent Beta draws, not a deterministic function of one another


def test_reliability_unaffected_by_competence_calibration_change():
    """
    Structural check that reliability is not derived from competence:
    changing ONLY competence_beta must leave reliability bit-identical,
    since they are drawn from separate RNG namespaces ((1,1) vs (1,2)).
    """
    taxonomy = make_small_taxonomy()
    df_a = generate_hidden_workers(
        world_seed=9, n_workers=50, taxonomy=taxonomy, competence_beta=(2.0, 2.0)
    )
    df_b = generate_hidden_workers(
        world_seed=9, n_workers=50, taxonomy=taxonomy, competence_beta=(5.0, 1.5)
    )
    assert not np.array_equal(df_a["true_competence"], df_b["true_competence"])
    assert np.array_equal(df_a["true_reliability"], df_b["true_reliability"])


# ---------------------------------------------------------------------------
# 9. bio_quality_noise independent of specialization
# ---------------------------------------------------------------------------

def test_bio_quality_noise_unaffected_by_specialization_calibration_change():
    """
    Structural independence check: changing dirichlet_alpha only perturbs the
    specialization draw's shape (and, via numpy's rejection-sampling gamma
    generator, potentially how many underlying uniform draws it consumes).
    Because bio_quality_noise is drawn from its own namespace ((1,3)), it
    must come back bit-identical regardless.
    """
    taxonomy = make_small_taxonomy()
    df_a = generate_hidden_workers(world_seed=11, n_workers=50, taxonomy=taxonomy, dirichlet_alpha=1.0)
    df_b = generate_hidden_workers(world_seed=11, n_workers=50, taxonomy=taxonomy, dirichlet_alpha=8.0)

    assert not all(
        va == vb for va, vb in zip(df_a["true_specialization_vector"], df_b["true_specialization_vector"])
    )
    assert np.array_equal(df_a["true_competence"], df_b["true_competence"])
    assert np.array_equal(df_a["true_reliability"], df_b["true_reliability"])
    assert np.array_equal(df_a["bio_quality_noise"], df_b["bio_quality_noise"])


# ---------------------------------------------------------------------------
# 10-11. Reproducibility across seeds
# ---------------------------------------------------------------------------

def test_same_world_seed_produces_logically_identical_output():
    taxonomy = make_small_taxonomy()
    df_a = generate_hidden_workers(world_seed=42, n_workers=80, taxonomy=taxonomy)
    df_b = generate_hidden_workers(world_seed=42, n_workers=80, taxonomy=taxonomy)
    assert dataframes_logically_equal(df_a, df_b, primary_key="worker_id")


def test_different_world_seeds_produce_different_output():
    taxonomy = make_small_taxonomy()
    df_a = generate_hidden_workers(world_seed=42, n_workers=80, taxonomy=taxonomy)
    df_b = generate_hidden_workers(world_seed=43, n_workers=80, taxonomy=taxonomy)
    assert not dataframes_logically_equal(df_a, df_b, primary_key="worker_id")


# ---------------------------------------------------------------------------
# 12. Independence from future-stage RNG consumption
# ---------------------------------------------------------------------------

def test_worker_hidden_stream_independent_of_other_stage_consumption():
    """
    The worker-hidden stream comes from SeedSequence(world_seed,
    spawn_key=(1,)) alone (canonical-architecture.md Section 26). Simulating
    "n_tasks changed" by consuming a wildly different amount of an unrelated
    namespace's stream (spawn_key=(5,), TASK_GEN) before/after generating
    hidden workers must not change a single worker-hidden draw.
    """
    world_seed = 321
    taxonomy = make_small_taxonomy()

    df_a = generate_hidden_workers(world_seed=world_seed, n_workers=60, taxonomy=taxonomy)

    other_stage_seq = np.random.SeedSequence(entropy=world_seed, spawn_key=(5,))
    _ = np.random.default_rng(other_stage_seq).random(5000)  # simulate a much larger n_tasks

    df_b = generate_hidden_workers(world_seed=world_seed, n_workers=60, taxonomy=taxonomy)

    assert dataframes_logically_equal(df_a, df_b, primary_key="worker_id")


# ---------------------------------------------------------------------------
# Persistence round-trip
# ---------------------------------------------------------------------------

def test_hidden_worker_state_persistence_round_trip(tmp_path):
    taxonomy = make_small_taxonomy()
    df = generate_hidden_workers(world_seed=5, n_workers=25, taxonomy=taxonomy)

    world_config = {"world_seed": 5, "n_workers": 25}
    zones = {"zones": [{"zone_id": "z1"}]}
    world_id = compute_world_id(5, world_config, taxonomy, zones)

    written_path = write_hidden_worker_state(df, world_id, ground_truth_root=tmp_path)
    assert written_path.exists()
    assert written_path == tmp_path / world_id / "hidden_worker_state.parquet"

    df_read = read_hidden_worker_state(world_id, ground_truth_root=tmp_path)
    assert dataframes_logically_equal(df, df_read, primary_key="worker_id")


def test_compute_world_id_is_deterministic_and_config_sensitive():
    taxonomy = make_small_taxonomy()
    zones = {"zones": [{"zone_id": "z1"}]}
    world_config = {"world_seed": 1, "n_workers": 10}

    id_a = compute_world_id(1, world_config, taxonomy, zones)
    id_b = compute_world_id(1, world_config, taxonomy, zones)
    assert id_a == id_b

    changed_taxonomy = make_small_taxonomy(n_sub_skills=5)
    id_c = compute_world_id(1, world_config, changed_taxonomy, zones)
    assert id_a != id_c
