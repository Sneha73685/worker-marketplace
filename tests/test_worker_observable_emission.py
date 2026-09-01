"""
M1-B tests: observable worker emission (canonical-architecture.md Section 5)
and its RNG namespace (Section 26).
"""

import pandas as pd
import pytest

from simulator.config_loader import load_and_validate_taxonomy, load_and_validate_zones
from simulator.hidden_state import generate_hidden_workers
from simulator.persistence import (
    dataframes_logically_equal,
    read_observable_workers,
    write_observable_workers,
)
from simulator.worker_gen import OBSERVABLE_WORKER_COLUMNS, generate_observable_workers

HIDDEN_WORKER_ONLY_FIELDS = {
    "true_specialization_vector", "true_competence", "true_reliability", "bio_quality_noise",
}


def make_small_taxonomy() -> dict:
    return {
        "categories": [
            {"category_id": "plumbing"}, {"category_id": "electrical"}, {"category_id": "carpentry"},
        ],
        "sub_skills": [
            {"skill_id": "plumbing_a", "category_id": "plumbing"},
            {"skill_id": "plumbing_b", "category_id": "plumbing"},
            {"skill_id": "electrical_a", "category_id": "electrical"},
            {"skill_id": "electrical_b", "category_id": "electrical"},
            {"skill_id": "carpentry_a", "category_id": "carpentry"},
        ],
        "crosscutting_skills": [{"skill_id": "crosscutting_professionalism"}],
        "bridge_skills": [
            {"skill_id": "bridge_x", "grants_categories": ["plumbing", "electrical"]},
        ],
        "task_types": [{"task_type_id": "t1", "category_weights": {"plumbing": 1.0}}],
    }


def make_small_zones() -> dict:
    return {
        "zones": [
            {"zone_id": "z1", "name": "Z1", "lat": 12.9, "long": 77.6, "density_tier": "high"},
            {"zone_id": "z2", "name": "Z2", "lat": 13.0, "long": 77.5, "density_tier": "medium"},
        ]
    }


def make_world_config(**overrides) -> dict:
    cfg = {"world_seed": 100, "window_days": 90}
    cfg.update(overrides)
    return cfg


@pytest.fixture
def hidden_workers() -> pd.DataFrame:
    return generate_hidden_workers(world_seed=100, n_workers=60, taxonomy=make_small_taxonomy())


def _observable(hidden, world_seed=100, taxonomy=None, zones=None, world_config=None):
    return generate_observable_workers(
        hidden,
        world_seed,
        taxonomy or make_small_taxonomy(),
        zones or make_small_zones(),
        world_config or make_world_config(world_seed=world_seed),
    )


# ---------------------------------------------------------------------------
# 1. Schema
# ---------------------------------------------------------------------------

def test_observable_worker_schema_matches_canonical(hidden_workers):
    df = _observable(hidden_workers)
    assert set(df.columns) == set(OBSERVABLE_WORKER_COLUMNS)


# ---------------------------------------------------------------------------
# 2. No hidden fields
# ---------------------------------------------------------------------------

def test_observable_workers_contain_no_hidden_fields(hidden_workers):
    df = _observable(hidden_workers)
    assert not (set(df.columns) & HIDDEN_WORKER_ONLY_FIELDS)


# ---------------------------------------------------------------------------
# 3. worker_id 1:1
# ---------------------------------------------------------------------------

def test_worker_ids_match_hidden_population_one_to_one(hidden_workers):
    df = _observable(hidden_workers)
    assert list(df["worker_id"]) == list(hidden_workers["worker_id"])


# ---------------------------------------------------------------------------
# 4. Zone IDs valid
# ---------------------------------------------------------------------------

def test_zone_ids_are_valid_zone_references(hidden_workers):
    zones = make_small_zones()
    valid_zone_ids = {z["zone_id"] for z in zones["zones"]}
    df = _observable(hidden_workers, zones=zones)
    assert set(df["zone_id"]).issubset(valid_zone_ids)


def test_zone_ids_valid_against_real_committed_zones_yaml(project_root):
    zones = load_and_validate_zones(project_root / "config" / "zones.yaml")
    taxonomy = load_and_validate_taxonomy(project_root / "config" / "taxonomy.yaml")
    valid_zone_ids = {z["zone_id"] for z in zones["zones"]}
    hidden = generate_hidden_workers(world_seed=1, n_workers=40, taxonomy=taxonomy)
    df = _observable(hidden, world_seed=1, taxonomy=taxonomy, zones=zones)
    assert set(df["zone_id"]).issubset(valid_zone_ids)


# ---------------------------------------------------------------------------
# 5. service_radius_km valid
# ---------------------------------------------------------------------------

def test_service_radius_is_positive(hidden_workers):
    df = _observable(hidden_workers)
    assert (df["service_radius_km"] > 0).all()


# ---------------------------------------------------------------------------
# 6. declared_category valid
# ---------------------------------------------------------------------------

def test_declared_category_is_valid_taxonomy_category(hidden_workers):
    taxonomy = make_small_taxonomy()
    valid_categories = {c["category_id"] for c in taxonomy["categories"]}
    df = _observable(hidden_workers, taxonomy=taxonomy)
    assert set(df["declared_category"]).issubset(valid_categories)
    assert df["declared_category"].notna().all()


# ---------------------------------------------------------------------------
# 7. declared_subskill_tags valid taxonomy ids (domain + bridge)
# ---------------------------------------------------------------------------

def test_declared_subskill_tags_reference_valid_taxonomy_skill_ids(hidden_workers):
    taxonomy = make_small_taxonomy()
    valid_ids = {s["skill_id"] for s in taxonomy["sub_skills"]} | {b["skill_id"] for b in taxonomy["bridge_skills"]}
    df = _observable(hidden_workers, taxonomy=taxonomy)
    for tags in df["declared_subskill_tags"]:
        assert set(tags).issubset(valid_ids)


# ---------------------------------------------------------------------------
# 8. Bridge skills appear only through declared_subskill_tags
# ---------------------------------------------------------------------------

def test_no_separate_bridge_skill_column_exists(hidden_workers):
    df = _observable(hidden_workers)
    assert set(df.columns) == set(OBSERVABLE_WORKER_COLUMNS)


def test_bridge_skill_declarations_surface_inside_declared_subskill_tags(hidden_workers):
    taxonomy = make_small_taxonomy()
    df = _observable(hidden_workers, taxonomy=taxonomy)
    bridge_ids = {b["skill_id"] for b in taxonomy["bridge_skills"]}
    seen = set()
    for tags in df["declared_subskill_tags"]:
        seen |= (set(tags) & bridge_ids)
    # Deterministic given the fixed seed/fixture above -- not a statistical
    # flake risk; asserts the declaration mechanism actually fires at least
    # once across 60 workers.
    assert seen, "expected at least one worker to declare the bridge skill"


# ---------------------------------------------------------------------------
# 9. years_experience valid
# ---------------------------------------------------------------------------

def test_years_experience_is_non_negative_int(hidden_workers):
    df = _observable(hidden_workers)
    assert (df["years_experience"] >= 0).all()
    assert pd.api.types.is_integer_dtype(df["years_experience"])


# ---------------------------------------------------------------------------
# 10. declared_price valid
# ---------------------------------------------------------------------------

def test_declared_price_is_positive(hidden_workers):
    df = _observable(hidden_workers)
    assert (df["declared_price"] > 0).all()


# ---------------------------------------------------------------------------
# 11. verification_flag boolean
# ---------------------------------------------------------------------------

def test_verification_flag_is_boolean(hidden_workers):
    df = _observable(hidden_workers)
    assert pd.api.types.is_bool_dtype(df["verification_flag"])


# ---------------------------------------------------------------------------
# 12. bio_text non-empty
# ---------------------------------------------------------------------------

def test_bio_text_is_non_empty_string(hidden_workers):
    df = _observable(hidden_workers)
    assert df["bio_text"].map(lambda s: isinstance(s, str) and len(s) > 0).all()


# ---------------------------------------------------------------------------
# 13. joined_at valid
# ---------------------------------------------------------------------------

def test_joined_at_is_a_valid_timestamp(hidden_workers):
    df = _observable(hidden_workers)
    assert pd.api.types.is_datetime64_any_dtype(df["joined_at"])
    assert df["joined_at"].notna().all()


# ---------------------------------------------------------------------------
# Distributional sanity (catch gross bugs, not exact distribution claims)
# ---------------------------------------------------------------------------

def test_workers_do_not_all_receive_the_same_category(hidden_workers):
    df = _observable(hidden_workers)
    assert df["declared_category"].nunique() > 1


def test_workers_are_spread_across_more_than_one_zone(hidden_workers):
    df = _observable(hidden_workers)
    assert df["zone_id"].nunique() > 1


def test_hidden_traits_are_not_accidentally_copied_into_any_observable_column(hidden_workers):
    df = _observable(hidden_workers)
    hidden_competence = set(hidden_workers["true_competence"].round(6))
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            assert not (set(df[col].round(6)) & hidden_competence), (
                f"column {col!r} appears to leak true_competence values"
            )


# ---------------------------------------------------------------------------
# Persistence round trip
# ---------------------------------------------------------------------------

def test_observable_worker_persistence_round_trip(hidden_workers, tmp_path):
    df = _observable(hidden_workers)
    world_id = "test_world"
    path = write_observable_workers(df, world_id, observable_root=tmp_path)
    assert path.exists()
    df_read = read_observable_workers(world_id, observable_root=tmp_path)
    assert dataframes_logically_equal(df, df_read, primary_key="worker_id")
