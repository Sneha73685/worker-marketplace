"""
Configuration validation tests (canonical-architecture.md Section 7 / M0
objectives 3, 4, 5, 10).

These test the validator functions directly against small synthetic
valid/invalid configurations built in-memory -- not against files expected
to exist elsewhere, per the M0 task's explicit instruction.
"""

import yaml
import pytest

from simulator import config_loader as cl


# ---------------------------------------------------------------------------
# Synthetic fixtures
# ---------------------------------------------------------------------------

def make_valid_world_config(**overrides) -> dict:
    cfg = {
        "world_seed": 42,
        "n_workers": 500,
        "n_customers": 200,
        "n_tasks": 4000,
        "window_days": 90,
        "sensitivity_parameters": {
            name: {"level": "medium", "allowed_levels": ["low", "medium", "high"]}
            for name in cl.SENSITIVITY_PARAMETERS
        },
        "exposure_top_n": 8,
        "detour_factor": 1.3,
        "baseline_policy_epsilon": 0.15,
    }
    cfg.update(overrides)
    return cfg


def make_valid_b0_model_config(**overrides) -> dict:
    cfg = {"model_type": "b0", "model_seed": 1}
    cfg.update(overrides)
    return cfg


def make_valid_naive_booking_model_config(**overrides) -> dict:
    """M9: needs nothing beyond model_type/model_seed -- no hand-set
    weights, no lightgbm_params, no propensity_clip_max."""
    cfg = {"model_type": "naive_booking", "model_seed": 5}
    cfg.update(overrides)
    return cfg


def make_valid_m10_lite_model_config(**overrides) -> dict:
    """M10-lite: identical validation shape to naive_booking -- needs
    nothing beyond model_type/model_seed. The feature-set expansion lives
    entirely in features/feature_sets.py's FEATURE_SETS["M10_LITE"], never
    in the model config itself."""
    cfg = {"model_type": "m10_lite", "model_seed": 5}
    cfg.update(overrides)
    return cfg


def make_valid_b1_model_config(**overrides) -> dict:
    cfg = {
        "model_type": "b1",
        "model_seed": 2,
        "weights": {
            "category_match": 0.25,
            "lexical_overlap": 0.20,
            "distance_ratio": 0.20,
            "years_experience": 0.07,
            "price_fit": 0.10,
            "verification_flag": 0.03,
            "smoothed_reputation": 0.15,
        },
    }
    cfg.update(overrides)
    return cfg


def make_valid_m4_model_config(**overrides) -> dict:
    cfg = {
        "model_type": "m4",
        "model_seed": 4,
        "lightgbm_params": {"num_leaves": 31, "learning_rate": 0.05, "num_boost_round": 100},
        "propensity_clip_max": 20.0,
    }
    cfg.update(overrides)
    return cfg


def _write_yaml(path, data):
    with open(path, "w") as f:
        yaml.safe_dump(data, f)


# ---------------------------------------------------------------------------
# World config
# ---------------------------------------------------------------------------

def test_valid_world_config_passes():
    cl.validate_world_config(make_valid_world_config())  # must not raise


def test_missing_world_seed_fails():
    cfg = make_valid_world_config()
    del cfg["world_seed"]
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_world_config(cfg)


def test_non_integer_world_seed_fails():
    cfg = make_valid_world_config(world_seed=42.5)
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_world_config(cfg)


def test_malformed_world_config_missing_volume_param_fails():
    cfg = make_valid_world_config()
    del cfg["n_tasks"]
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_world_config(cfg)


def test_missing_sensitivity_parameter_fails():
    cfg = make_valid_world_config()
    del cfg["sensitivity_parameters"]["worker_density"]
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_world_config(cfg)


def test_sensitivity_parameter_level_not_in_allowed_levels_fails():
    cfg = make_valid_world_config()
    cfg["sensitivity_parameters"]["worker_density"]["level"] = "extreme"
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_world_config(cfg)


def test_epsilon_zero_fails():
    cfg = make_valid_world_config(baseline_policy_epsilon=0)
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_world_config(cfg)


def test_epsilon_greater_than_one_fails():
    cfg = make_valid_world_config(baseline_policy_epsilon=1.5)
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_world_config(cfg)


def test_epsilon_equal_one_passes():
    cfg = make_valid_world_config(baseline_policy_epsilon=1.0)
    cl.validate_world_config(cfg)  # must not raise -- epsilon=1 is a valid architectural value


def test_epsilon_missing_fails():
    cfg = make_valid_world_config()
    del cfg["baseline_policy_epsilon"]
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_world_config(cfg)


# ---------------------------------------------------------------------------
# M14 Worker Capacity & Availability: worker_capacity config block
# ---------------------------------------------------------------------------

def test_world_config_without_worker_capacity_key_passes_unchanged():
    """The mandatory backward-compatibility case: make_valid_world_config's
    own fixture never declares worker_capacity at all (exactly like every
    pre-M14 world config) -- must pass exactly as before this milestone."""
    cfg = make_valid_world_config()
    assert "worker_capacity" not in cfg
    cl.validate_world_config(cfg)  # must not raise


def test_worker_capacity_enabled_false_passes():
    cfg = make_valid_world_config(worker_capacity={"enabled": False})
    cl.validate_world_config(cfg)  # must not raise


def test_worker_capacity_absent_min_max_when_disabled_still_passes():
    """min/max are only required when enabled=True -- an explicitly-
    disabled block with no min/max at all is still valid."""
    cfg = make_valid_world_config(worker_capacity={"enabled": False})
    assert "min" not in cfg["worker_capacity"]
    cl.validate_world_config(cfg)  # must not raise


def test_worker_capacity_enabled_true_with_valid_min_max_passes():
    cfg = make_valid_world_config(worker_capacity={"enabled": True, "min": 1, "max": 3})
    cl.validate_world_config(cfg)  # must not raise


def test_worker_capacity_enabled_true_with_optional_duration_passes():
    cfg = make_valid_world_config(
        worker_capacity={"enabled": True, "min": 1, "max": 3, "commitment_duration_days": 1.5},
    )
    cl.validate_world_config(cfg)  # must not raise


def test_worker_capacity_not_a_mapping_fails():
    cfg = make_valid_world_config(worker_capacity="yes")
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_world_config(cfg)


def test_worker_capacity_enabled_not_a_bool_fails():
    cfg = make_valid_world_config(worker_capacity={"enabled": 1})
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_world_config(cfg)


def test_worker_capacity_enabled_true_missing_min_fails():
    cfg = make_valid_world_config(worker_capacity={"enabled": True, "max": 3})
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_world_config(cfg)


def test_worker_capacity_enabled_true_missing_max_fails():
    cfg = make_valid_world_config(worker_capacity={"enabled": True, "min": 1})
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_world_config(cfg)


def test_worker_capacity_min_zero_fails():
    cfg = make_valid_world_config(worker_capacity={"enabled": True, "min": 0, "max": 3})
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_world_config(cfg)


def test_worker_capacity_max_less_than_min_fails():
    cfg = make_valid_world_config(worker_capacity={"enabled": True, "min": 3, "max": 2})
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_world_config(cfg)


def test_worker_capacity_min_equals_max_passes():
    """Homogeneous/fixed capacity -- a valid, common configuration."""
    cfg = make_valid_world_config(worker_capacity={"enabled": True, "min": 2, "max": 2})
    cl.validate_world_config(cfg)  # must not raise


def test_worker_capacity_negative_duration_fails():
    cfg = make_valid_world_config(
        worker_capacity={"enabled": True, "min": 1, "max": 2, "commitment_duration_days": -1},
    )
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_world_config(cfg)


def test_worker_capacity_zero_duration_fails():
    cfg = make_valid_world_config(
        worker_capacity={"enabled": True, "min": 1, "max": 2, "commitment_duration_days": 0},
    )
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_world_config(cfg)


def test_negative_exposure_top_n_fails():
    cfg = make_valid_world_config(exposure_top_n=-1)
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_world_config(cfg)


def test_negative_detour_factor_fails():
    cfg = make_valid_world_config(detour_factor=-0.5)
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_world_config(cfg)


# ---------------------------------------------------------------------------
# Model config
# ---------------------------------------------------------------------------

def test_valid_b0_model_config_passes():
    cl.validate_model_config(make_valid_b0_model_config())


def test_valid_b1_model_config_passes():
    cl.validate_model_config(make_valid_b1_model_config())


def test_valid_m4_model_config_passes():
    cl.validate_model_config(make_valid_m4_model_config())


def test_valid_naive_booking_model_config_passes():
    cl.validate_model_config(make_valid_naive_booking_model_config())


def test_naive_booking_model_config_requires_no_extra_fields():
    """Unlike b1 (weights) or m3/m4 (lightgbm_params), naive_booking has
    no model-specific validation branch at all -- model_type/model_seed
    alone must already be sufficient."""
    cfg = {"model_type": "naive_booking", "model_seed": 0}
    cl.validate_model_config(cfg)  # must not raise


def test_valid_m10_lite_model_config_passes():
    cl.validate_model_config(make_valid_m10_lite_model_config())


def test_m10_lite_model_config_requires_no_extra_fields():
    """Identical validation shape to naive_booking's own equivalent test
    -- model_type/model_seed alone must already be sufficient."""
    cfg = {"model_type": "m10_lite", "model_seed": 0}
    cl.validate_model_config(cfg)  # must not raise


def test_valid_m10_history_lgbm_model_config_passes():
    cl.validate_model_config({"model_type": "m10_history_lgbm", "model_seed": 5})


def test_m10_history_lgbm_model_config_requires_no_extra_fields():
    """Identical validation shape to naive_booking/m10_lite's own
    equivalent tests -- model_type/model_seed alone must already be
    sufficient (LightGBM's own hyperparameters are a fixed, conservative,
    non-config-driven constant inside models/m10_history_lgbm_ranker.py,
    unlike M3/M4's config-driven lightgbm_params)."""
    cfg = {"model_type": "m10_history_lgbm", "model_seed": 0}
    cl.validate_model_config(cfg)  # must not raise


def test_valid_m10_lite_lgbm_model_config_passes():
    cl.validate_model_config({"model_type": "m10_lite_lgbm", "model_seed": 5})


def test_m10_lite_lgbm_model_config_requires_no_extra_fields():
    """Identical validation shape to m10_history_lgbm's own equivalent test
    -- model_type/model_seed alone must already be sufficient."""
    cfg = {"model_type": "m10_lite_lgbm", "model_seed": 0}
    cl.validate_model_config(cfg)  # must not raise


def test_unknown_model_type_fails():
    cfg = make_valid_b0_model_config(model_type="not_a_real_model")
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_model_config(cfg)


def test_missing_model_seed_fails():
    cfg = make_valid_b0_model_config()
    del cfg["model_seed"]
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_model_config(cfg)


def test_b1_negative_weight_fails():
    cfg = make_valid_b1_model_config()
    cfg["weights"]["distance_ratio"] = -0.1
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_model_config(cfg)


def test_b1_missing_weights_fails():
    cfg = make_valid_b1_model_config()
    del cfg["weights"]
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_model_config(cfg)


def test_m3_missing_lightgbm_params_fails():
    cfg = {"model_type": "m3", "model_seed": 3}
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_model_config(cfg)


def test_m3_incomplete_lightgbm_params_fails():
    cfg = {
        "model_type": "m3",
        "model_seed": 3,
        "lightgbm_params": {"num_leaves": 31},  # missing learning_rate, num_boost_round
    }
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_model_config(cfg)


def test_negative_m4_propensity_clip_fails():
    cfg = make_valid_m4_model_config(propensity_clip_max=-5)
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_model_config(cfg)


def test_m4_missing_propensity_clip_fails():
    cfg = make_valid_m4_model_config()
    del cfg["propensity_clip_max"]
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_model_config(cfg)


# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------

def make_valid_taxonomy() -> dict:
    return {
        "categories": [{"category_id": "plumbing"}, {"category_id": "electrical"}],
        "sub_skills": [{"skill_id": "s1", "category_id": "plumbing"}],
        "crosscutting_skills": [{"skill_id": "c1"}],
        "bridge_skills": [{"skill_id": "b1", "grants_categories": ["plumbing", "electrical"]}],
        "task_types": [{"task_type_id": "t1", "category_weights": {"plumbing": 1.0}}],
    }


def test_valid_taxonomy_passes():
    cl.validate_taxonomy(make_valid_taxonomy())


def test_invalid_bridge_category_reference_fails():
    taxonomy = make_valid_taxonomy()
    taxonomy["bridge_skills"][0]["grants_categories"] = ["nonexistent_category"]
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_taxonomy(taxonomy)


def test_duplicate_category_id_fails():
    taxonomy = make_valid_taxonomy()
    taxonomy["categories"].append({"category_id": "plumbing"})
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_taxonomy(taxonomy)


def test_task_type_category_weights_sum_to_zero_fails():
    taxonomy = make_valid_taxonomy()
    taxonomy["task_types"][0]["category_weights"] = {"plumbing": 0.0}
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_taxonomy(taxonomy)


def test_real_committed_taxonomy_yaml_passes(project_root):
    cl.load_and_validate_taxonomy(project_root / "config" / "taxonomy.yaml")


# ---------------------------------------------------------------------------
# Zones
# ---------------------------------------------------------------------------

def test_valid_zones_passes():
    zones = {"zones": [{"zone_id": "z1", "name": "Indiranagar", "lat": 12.97, "long": 77.64, "density_tier": "high"}]}
    cl.validate_zones(zones)


def test_invalid_density_tier_fails():
    zones = {"zones": [{"zone_id": "z1", "name": "Indiranagar", "lat": 12.97, "long": 77.64, "density_tier": "extreme"}]}
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_zones(zones)


def test_out_of_range_latitude_fails():
    zones = {"zones": [{"zone_id": "z1", "name": "X", "lat": 200.0, "long": 77.64, "density_tier": "high"}]}
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_zones(zones)


def test_duplicate_zone_id_fails():
    zones = {"zones": [
        {"zone_id": "z1", "name": "A", "lat": 12.0, "long": 77.0, "density_tier": "high"},
        {"zone_id": "z1", "name": "B", "lat": 13.0, "long": 78.0, "density_tier": "low"},
    ]}
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_zones(zones)


def test_real_committed_zones_yaml_passes(project_root):
    cl.load_and_validate_zones(project_root / "config" / "zones.yaml")


# ---------------------------------------------------------------------------
# Experiment config + resolution
# ---------------------------------------------------------------------------

def _build_config_tree(tmp_path):
    config_root = tmp_path / "config"
    (config_root / "world").mkdir(parents=True)
    (config_root / "model").mkdir(parents=True)
    (config_root / "experiment").mkdir(parents=True)

    world_path = config_root / "world" / "w_default.yaml"
    _write_yaml(world_path, make_valid_world_config())

    model_path = config_root / "model" / "b0.yaml"
    _write_yaml(model_path, make_valid_b0_model_config())

    return config_root


def test_valid_experiment_config_passes(tmp_path):
    config_root = _build_config_tree(tmp_path)
    experiment_cfg = {
        "world_config": "w_default.yaml",
        "model_configs": ["b0.yaml"],
        "seeds": [1, 2, 3],
        "split_strategy": "temporal",
    }
    cl.validate_experiment_config(experiment_cfg, config_root)  # must not raise


def test_invalid_split_strategy_fails(tmp_path):
    config_root = _build_config_tree(tmp_path)
    experiment_cfg = {
        "world_config": "w_default.yaml",
        "model_configs": ["b0.yaml"],
        "seeds": [1, 2, 3],
        "split_strategy": "not_a_real_strategy",
    }
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_experiment_config(experiment_cfg, config_root)


def test_random_debug_split_strategy_passes(tmp_path):
    config_root = _build_config_tree(tmp_path)
    experiment_cfg = {
        "world_config": "w_default.yaml",
        "model_configs": ["b0.yaml"],
        "seeds": [1],
        "split_strategy": "random_debug",
    }
    cl.validate_experiment_config(experiment_cfg, config_root)  # must not raise


def test_missing_referenced_world_config_fails(tmp_path):
    config_root = _build_config_tree(tmp_path)
    experiment_cfg = {
        "world_config": "does_not_exist.yaml",
        "model_configs": ["b0.yaml"],
        "seeds": [1],
        "split_strategy": "temporal",
    }
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_experiment_config(experiment_cfg, config_root)


def test_missing_referenced_model_config_fails(tmp_path):
    config_root = _build_config_tree(tmp_path)
    experiment_cfg = {
        "world_config": "w_default.yaml",
        "model_configs": ["does_not_exist.yaml"],
        "seeds": [1],
        "split_strategy": "temporal",
    }
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_experiment_config(experiment_cfg, config_root)


def test_empty_model_configs_list_fails(tmp_path):
    config_root = _build_config_tree(tmp_path)
    experiment_cfg = {
        "world_config": "w_default.yaml",
        "model_configs": [],
        "seeds": [1],
        "split_strategy": "temporal",
    }
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_experiment_config(experiment_cfg, config_root)


def test_non_integer_seed_fails(tmp_path):
    config_root = _build_config_tree(tmp_path)
    experiment_cfg = {
        "world_config": "w_default.yaml",
        "model_configs": ["b0.yaml"],
        "seeds": [1, "two", 3],
        "split_strategy": "temporal",
    }
    with pytest.raises(cl.ConfigValidationError):
        cl.validate_experiment_config(experiment_cfg, config_root)


def test_resolve_experiment_config_is_deterministic(tmp_path):
    config_root = _build_config_tree(tmp_path)
    experiment_path = config_root / "experiment" / "exp1.yaml"
    _write_yaml(experiment_path, {
        "world_config": "w_default.yaml",
        "model_configs": ["b0.yaml"],
        "seeds": [3, 1, 2],
        "split_strategy": "temporal",
    })

    resolved_a = cl.resolve_experiment_config(experiment_path, config_root)
    resolved_b = cl.resolve_experiment_config(experiment_path, config_root)

    assert resolved_a == resolved_b
    assert resolved_a["seeds"] == [1, 2, 3]  # deterministically sorted
    assert resolved_a["world_config_name"] == "w_default.yaml"
    assert "b0.yaml" in resolved_a["model_configs"]


def test_resolve_experiment_config_rejects_invalid_referenced_world(tmp_path):
    config_root = _build_config_tree(tmp_path)
    # corrupt the referenced world config so it fails validation, not just existence
    world_path = config_root / "world" / "w_default.yaml"
    bad_world = make_valid_world_config()
    bad_world["baseline_policy_epsilon"] = 0
    _write_yaml(world_path, bad_world)

    experiment_path = config_root / "experiment" / "exp_bad.yaml"
    _write_yaml(experiment_path, {
        "world_config": "w_default.yaml",
        "model_configs": ["b0.yaml"],
        "seeds": [1],
        "split_strategy": "temporal",
    })

    with pytest.raises(cl.ConfigValidationError):
        cl.resolve_experiment_config(experiment_path, config_root)
