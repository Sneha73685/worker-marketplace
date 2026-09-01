"""
M1-D tests: world_meta.json (canonical-architecture.md Sections 5, 25).
"""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from simulator.persistence import read_world_meta, write_world_meta
from simulator.world_builder import (
    _current_git_commit,
    build_world_meta,
    compute_world_id,
)


def make_taxonomy_zones_config():
    taxonomy = {
        "categories": [{"category_id": "plumbing"}],
        "sub_skills": [{"skill_id": "plumbing_a", "category_id": "plumbing"}],
        "crosscutting_skills": [],
        "bridge_skills": [],
        "task_types": [{"task_type_id": "t1", "category_weights": {"plumbing": 1.0}}],
    }
    zones = {"zones": [{"zone_id": "z1"}]}
    world_config = {"world_seed": 1, "n_workers": 10}
    return world_config, taxonomy, zones


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

def test_world_meta_has_exactly_the_canonical_fields():
    world_config, taxonomy, zones = make_taxonomy_zones_config()
    world_id = compute_world_id(1, world_config, taxonomy, zones)
    meta = build_world_meta(1, world_id, generation_code_commit="abc123")
    assert set(meta.keys()) == {
        "world_seed", "config_hash", "generation_code_commit",
        "generation_timestamp", "dependency_versions",
    }
    assert set(meta["dependency_versions"].keys()) == {"numpy", "pandas"}


def test_dependency_versions_match_installed_versions():
    world_config, taxonomy, zones = make_taxonomy_zones_config()
    world_id = compute_world_id(1, world_config, taxonomy, zones)
    meta = build_world_meta(1, world_id)
    assert meta["dependency_versions"]["numpy"] == np.__version__
    assert meta["dependency_versions"]["pandas"] == pd.__version__


# ---------------------------------------------------------------------------
# config_hash reuses the single canonical world_id formula
# ---------------------------------------------------------------------------

def test_config_hash_equals_world_id_not_a_second_hash_scheme():
    world_config, taxonomy, zones = make_taxonomy_zones_config()
    world_id = compute_world_id(1, world_config, taxonomy, zones)
    meta = build_world_meta(1, world_id)
    assert meta["config_hash"] == world_id


# ---------------------------------------------------------------------------
# generation_code_commit
# ---------------------------------------------------------------------------

def test_generation_code_commit_override_is_used_verbatim():
    world_config, taxonomy, zones = make_taxonomy_zones_config()
    world_id = compute_world_id(1, world_config, taxonomy, zones)
    meta = build_world_meta(1, world_id, generation_code_commit="deadbeef")
    assert meta["generation_code_commit"] == "deadbeef"


def test_current_git_commit_returns_a_plausible_hash_or_none():
    """
    This repo is a real git checkout, so this should succeed -- but the
    helper must degrade to None rather than raise if it can't (e.g. not a
    git repo, git unavailable), since provenance metadata should never
    block generation.
    """
    commit = _current_git_commit()
    assert commit is None or (isinstance(commit, str) and len(commit) == 40)


def test_build_world_meta_default_commit_matches_current_git_commit():
    world_config, taxonomy, zones = make_taxonomy_zones_config()
    world_id = compute_world_id(1, world_config, taxonomy, zones)
    meta = build_world_meta(1, world_id)
    assert meta["generation_code_commit"] == _current_git_commit()


# ---------------------------------------------------------------------------
# generation_timestamp
# ---------------------------------------------------------------------------

def test_generation_timestamp_is_iso_parseable():
    world_config, taxonomy, zones = make_taxonomy_zones_config()
    world_id = compute_world_id(1, world_config, taxonomy, zones)
    meta = build_world_meta(1, world_id)
    parsed = datetime.fromisoformat(meta["generation_timestamp"])
    assert parsed.tzinfo is not None


def test_generation_timestamp_override_is_used_verbatim():
    world_config, taxonomy, zones = make_taxonomy_zones_config()
    world_id = compute_world_id(1, world_config, taxonomy, zones)
    fixed = datetime(2024, 6, 1, tzinfo=timezone.utc)
    meta = build_world_meta(1, world_id, generation_timestamp=fixed)
    assert meta["generation_timestamp"] == fixed.isoformat()


# ---------------------------------------------------------------------------
# Persistence round trip
# ---------------------------------------------------------------------------

def test_world_meta_persistence_round_trip(tmp_path):
    world_config, taxonomy, zones = make_taxonomy_zones_config()
    world_id = compute_world_id(1, world_config, taxonomy, zones)
    meta = build_world_meta(1, world_id, generation_code_commit="abc123")

    path = write_world_meta(meta, world_id, cache_root=tmp_path)
    assert path.exists()
    assert path.name == "world_meta.json"

    meta_read = read_world_meta(world_id, cache_root=tmp_path)
    assert meta_read == meta
