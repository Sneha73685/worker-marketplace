"""
simulator/config_loader.py

Configuration loading and validation, per canonical-architecture.md Section 7.

Plain YAML + PyYAML only -- no configuration framework (Hydra, OmegaConf,
Pydantic-based settings, Dynaconf, etc.), per explicit architectural decision.

This module implements exactly the validation rules already frozen in
canonical-architecture.md. Where a rule is not explicitly specified there,
validation is kept minimal rather than inventing a policy.

No simulator generation logic lives here -- only configuration plumbing.
"""

import math
from pathlib import Path

import yaml


class ConfigValidationError(ValueError):
    """Raised when a configuration file fails validation against the canonical architecture."""


# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

ALLOWED_DENSITY_TIERS = {"high", "medium", "low"}

ALLOWED_SPLIT_STRATEGIES = {"temporal", "random_debug"}

ALLOWED_MODEL_TYPES = {
    "b0", "b1", "m2_a", "m2_b", "m3", "m4",
    "naive_booking", "m10_lite", "m10_history_lgbm", "m10_lite_lgbm",
}

# The seven sensitivity parameters locked in simulator-design.md / data-generation-strategy.md.
SENSITIVITY_PARAMETERS = (
    "worker_density",
    "interaction_sparsity",
    "position_bias_strength",
    "cold_start_proportion",
    "profile_noise",
    "task_description_ambiguity",
    "customer_behavior_heterogeneity",
)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# ---------------------------------------------------------------------------
# Generic YAML loading
# ---------------------------------------------------------------------------

def load_yaml(path) -> dict:
    """Load a YAML file into a plain dict. Returns {} for an empty file."""
    path = Path(path)
    with path.open("r") as f:
        data = yaml.safe_load(f)
    return data if data is not None else {}


# ---------------------------------------------------------------------------
# Taxonomy validation
# ---------------------------------------------------------------------------

def validate_taxonomy(taxonomy: dict) -> None:
    categories = taxonomy.get("categories") or []
    category_ids = [c["category_id"] for c in categories]
    if len(category_ids) != len(set(category_ids)):
        raise ConfigValidationError("taxonomy: duplicate category_id values")
    category_id_set = set(category_ids)

    sub_skills = taxonomy.get("sub_skills") or []
    sub_skill_ids = [s["skill_id"] for s in sub_skills]
    if len(sub_skill_ids) != len(set(sub_skill_ids)):
        raise ConfigValidationError("taxonomy: duplicate sub_skill skill_id values")
    for s in sub_skills:
        if s.get("category_id") not in category_id_set:
            raise ConfigValidationError(
                f"taxonomy: sub_skill {s.get('skill_id')!r} references unknown "
                f"category_id {s.get('category_id')!r}"
            )

    crosscutting = taxonomy.get("crosscutting_skills") or []
    crosscutting_ids = [s["skill_id"] for s in crosscutting]
    if len(crosscutting_ids) != len(set(crosscutting_ids)):
        raise ConfigValidationError("taxonomy: duplicate crosscutting_skill skill_id values")

    bridge_skills = taxonomy.get("bridge_skills") or []
    bridge_ids = [s["skill_id"] for s in bridge_skills]
    if len(bridge_ids) != len(set(bridge_ids)):
        raise ConfigValidationError("taxonomy: duplicate bridge_skill skill_id values")
    for b in bridge_skills:
        grants = b.get("grants_categories") or []
        if not grants:
            raise ConfigValidationError(
                f"taxonomy: bridge_skill {b.get('skill_id')!r} has empty grants_categories"
            )
        for cat in grants:
            if cat not in category_id_set:
                raise ConfigValidationError(
                    f"taxonomy: bridge_skill {b.get('skill_id')!r} grants_categories "
                    f"references unknown category_id {cat!r}"
                )

    task_types = taxonomy.get("task_types") or []
    task_type_ids = [t["task_type_id"] for t in task_types]
    if len(task_type_ids) != len(set(task_type_ids)):
        raise ConfigValidationError("taxonomy: duplicate task_type_id values")
    for t in task_types:
        weights = t.get("category_weights") or {}
        if not weights:
            raise ConfigValidationError(
                f"taxonomy: task_type {t.get('task_type_id')!r} has no category_weights"
            )
        for cat in weights:
            if cat not in category_id_set:
                raise ConfigValidationError(
                    f"taxonomy: task_type {t.get('task_type_id')!r} category_weights "
                    f"references unknown category_id {cat!r}"
                )
        if sum(weights.values()) <= 0:
            raise ConfigValidationError(
                f"taxonomy: task_type {t.get('task_type_id')!r} category_weights "
                f"must sum to a positive value"
            )
        phrasing_bank = t.get("phrasing_bank")
        if phrasing_bank is not None and not isinstance(phrasing_bank, dict):
            raise ConfigValidationError(
                f"taxonomy: task_type {t.get('task_type_id')!r} phrasing_bank "
                f"must be a mapping if present"
            )


def load_and_validate_taxonomy(path) -> dict:
    data = load_yaml(path)
    validate_taxonomy(data)
    return data


# ---------------------------------------------------------------------------
# Zones validation
# ---------------------------------------------------------------------------

def validate_zones(zones: dict) -> None:
    zone_list = zones.get("zones") or []
    zone_ids = [z["zone_id"] for z in zone_list]
    if len(zone_ids) != len(set(zone_ids)):
        raise ConfigValidationError("zones: duplicate zone_id values")

    for z in zone_list:
        if not z.get("name"):
            raise ConfigValidationError(f"zones: zone {z.get('zone_id')!r} missing name")

        lat = z.get("lat")
        if not _is_number(lat) or not (-90 <= lat <= 90):
            raise ConfigValidationError(
                f"zones: zone {z.get('zone_id')!r} has invalid lat {lat!r}"
            )

        lon = z.get("long")
        if not _is_number(lon) or not (-180 <= lon <= 180):
            raise ConfigValidationError(
                f"zones: zone {z.get('zone_id')!r} has invalid long {lon!r}"
            )

        density_tier = z.get("density_tier")
        if density_tier not in ALLOWED_DENSITY_TIERS:
            raise ConfigValidationError(
                f"zones: zone {z.get('zone_id')!r} has invalid density_tier {density_tier!r}; "
                f"must be one of {sorted(ALLOWED_DENSITY_TIERS)}"
            )


def load_and_validate_zones(path) -> dict:
    data = load_yaml(path)
    validate_zones(data)
    return data


# ---------------------------------------------------------------------------
# World config validation
# ---------------------------------------------------------------------------

def validate_world_config(cfg: dict) -> None:
    if "world_seed" not in cfg:
        raise ConfigValidationError("world config: world_seed is required")
    if not _is_int(cfg["world_seed"]):
        raise ConfigValidationError("world config: world_seed must be an integer")

    for key in ("n_workers", "n_customers", "n_tasks", "window_days"):
        if key not in cfg:
            raise ConfigValidationError(f"world config: {key} is required")
        value = cfg[key]
        if not _is_int(value) or value <= 0:
            raise ConfigValidationError(f"world config: {key} must be a positive integer")

    sensitivity = cfg.get("sensitivity_parameters")
    if not isinstance(sensitivity, dict):
        raise ConfigValidationError(
            "world config: sensitivity_parameters must be a mapping of the seven "
            "named parameters (see canonical-architecture.md Section 7)"
        )
    missing = [p for p in SENSITIVITY_PARAMETERS if p not in sensitivity]
    if missing:
        raise ConfigValidationError(f"world config: missing sensitivity parameters {missing}")
    for p in SENSITIVITY_PARAMETERS:
        entry = sensitivity[p]
        if not isinstance(entry, dict) or "level" not in entry or "allowed_levels" not in entry:
            raise ConfigValidationError(
                f"world config: sensitivity parameter {p!r} must declare "
                f"'level' and 'allowed_levels'"
            )
        if entry["level"] not in entry["allowed_levels"]:
            raise ConfigValidationError(
                f"world config: sensitivity parameter {p!r} level {entry['level']!r} "
                f"not in allowed_levels {entry['allowed_levels']}"
            )

    exposure_top_n = cfg.get("exposure_top_n")
    if not _is_int(exposure_top_n) or exposure_top_n <= 0:
        raise ConfigValidationError("world config: exposure_top_n must be a positive integer")

    detour_factor = cfg.get("detour_factor")
    if not _is_number(detour_factor) or detour_factor <= 0:
        raise ConfigValidationError("world config: detour_factor must be a positive number")

    if "baseline_policy_epsilon" not in cfg:
        raise ConfigValidationError("world config: baseline_policy_epsilon is required")
    epsilon = cfg["baseline_policy_epsilon"]
    if not _is_number(epsilon):
        raise ConfigValidationError("world config: baseline_policy_epsilon must be numeric")
    if epsilon <= 0:
        raise ConfigValidationError(
            "world config: baseline_policy_epsilon must be > 0 -- epsilon=0 reintroduces "
            "permanently-zero-exposure workers (canonical-architecture.md Section 11)"
        )
    if epsilon > 1:
        raise ConfigValidationError("world config: baseline_policy_epsilon must be <= 1")

    _validate_worker_capacity_config(cfg.get("worker_capacity"))


def _validate_worker_capacity_config(worker_capacity) -> None:
    """
    M14 Worker Capacity & Availability milestone: `worker_capacity` is an
    OPTIONAL world-config block -- entirely ABSENT (or `None`) is valid and
    means capacity/availability is disabled, preserving every existing
    world config's exact current behavior (this milestone's own mandatory
    backward-compatibility requirement; verified directly by this function
    never raising for the many existing world configs that predate this
    key and therefore never declare it at all). When present, it must be a
    mapping with at least `enabled: bool`; when `enabled` is `True`, `min`/
    `max` (positive integers, `max >= min`) are additionally required --
    `commitment_duration_days` is optional (a positive number, defaulting
    to `simulator.worker_capacity`'s own documented default at the call
    site, never re-derived here) so a caller may omit it and still get a
    well-defined world.
    """
    if worker_capacity is None:
        return
    if not isinstance(worker_capacity, dict):
        raise ConfigValidationError("world config: worker_capacity, if present, must be a mapping")

    enabled = worker_capacity.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ConfigValidationError("world config: worker_capacity.enabled must be a boolean")
    if not enabled:
        return

    capacity_min = worker_capacity.get("min")
    if not _is_int(capacity_min) or capacity_min < 1:
        raise ConfigValidationError("world config: worker_capacity.min must be a positive integer when enabled")
    capacity_max = worker_capacity.get("max")
    if not _is_int(capacity_max) or capacity_max < capacity_min:
        raise ConfigValidationError(
            "world config: worker_capacity.max must be an integer >= worker_capacity.min when enabled"
        )

    if "commitment_duration_days" in worker_capacity:
        duration = worker_capacity["commitment_duration_days"]
        if not _is_number(duration) or duration <= 0:
            raise ConfigValidationError(
                "world config: worker_capacity.commitment_duration_days must be a positive number when present"
            )


def load_and_validate_world_config(path) -> dict:
    data = load_yaml(path)
    validate_world_config(data)
    return data


# ---------------------------------------------------------------------------
# Model config validation
# ---------------------------------------------------------------------------

def validate_model_config(cfg: dict) -> None:
    model_type = cfg.get("model_type")
    if model_type not in ALLOWED_MODEL_TYPES:
        raise ConfigValidationError(
            f"model config: unknown model_type {model_type!r}; "
            f"must be one of {sorted(ALLOWED_MODEL_TYPES)}"
        )

    if "model_seed" not in cfg:
        raise ConfigValidationError("model config: model_seed is required")
    if not _is_int(cfg["model_seed"]):
        raise ConfigValidationError("model config: model_seed must be an integer")

    if model_type == "b1":
        weights = cfg.get("weights")
        if not isinstance(weights, dict) or not weights:
            raise ConfigValidationError("model config (b1): weights mapping is required")
        for name, w in weights.items():
            # Ranking Layer design pass, empirically confirmed gap: a NaN or
            # infinite weight is a valid `float` and `nan < 0`/`inf < 0` are
            # both False, so `w < 0` alone silently accepts either -- the
            # `math.isfinite` check closes exactly that gap. Negative and
            # non-numeric weights were already correctly rejected before
            # this change and still are; zero remains valid (Section 7:
            # "non-negative", not "positive").
            if not _is_number(w) or w < 0 or not math.isfinite(w):
                raise ConfigValidationError(
                    f"model config (b1): weight {name!r} must be a non-negative, finite number, got {w!r}"
                )

    if model_type in ("m3", "m4"):
        lgbm = cfg.get("lightgbm_params")
        if not isinstance(lgbm, dict):
            raise ConfigValidationError(
                f"model config ({model_type}): lightgbm_params mapping is required"
            )
        # Structural validity only. Literal hyperparameter VALUES are a calibration
        # decision (canonical-architecture.md Section 32), not an architecture rule.
        for required_key in ("num_leaves", "learning_rate", "num_boost_round"):
            if required_key not in lgbm:
                raise ConfigValidationError(
                    f"model config ({model_type}): lightgbm_params missing {required_key!r}"
                )

    if model_type == "m4":
        clip_max = cfg.get("propensity_clip_max")
        if not _is_number(clip_max) or clip_max <= 0:
            raise ConfigValidationError(
                "model config (m4): propensity_clip_max must be a positive number"
            )

    feature_set = cfg.get("feature_set")
    if feature_set is not None and not isinstance(feature_set, list):
        raise ConfigValidationError(
            "model config: feature_set, if present, must be a list of feature names "
            "(the canonical per-stage feature contracts live in features/feature_sets.py, "
            "not here -- this is only for an optional override/audit trail)"
        )


def load_and_validate_model_config(path) -> dict:
    data = load_yaml(path)
    validate_model_config(data)
    return data


# ---------------------------------------------------------------------------
# Experiment config validation
# ---------------------------------------------------------------------------

def validate_experiment_config(cfg: dict, config_root) -> None:
    config_root = Path(config_root)

    world_ref = cfg.get("world_config")
    if not world_ref:
        raise ConfigValidationError("experiment config: world_config reference is required")
    world_path = config_root / "world" / world_ref
    if not world_path.exists():
        raise ConfigValidationError(
            f"experiment config: referenced world config {world_ref!r} does not exist "
            f"at {world_path}"
        )

    model_refs = cfg.get("model_configs")
    if not model_refs or not isinstance(model_refs, list):
        raise ConfigValidationError("experiment config: model_configs must be a non-empty list")
    for ref in model_refs:
        model_path = config_root / "model" / ref
        if not model_path.exists():
            raise ConfigValidationError(
                f"experiment config: referenced model config {ref!r} does not exist "
                f"at {model_path}"
            )

    seeds = cfg.get("seeds")
    if not seeds or not isinstance(seeds, list):
        raise ConfigValidationError("experiment config: seeds must be a non-empty list")
    for s in seeds:
        if not _is_int(s):
            raise ConfigValidationError(f"experiment config: seed {s!r} is not an integer")

    split_strategy = cfg.get("split_strategy")
    if split_strategy not in ALLOWED_SPLIT_STRATEGIES:
        raise ConfigValidationError(
            f"experiment config: split_strategy must be one of "
            f"{sorted(ALLOWED_SPLIT_STRATEGIES)}, got {split_strategy!r}"
        )


# ---------------------------------------------------------------------------
# Experiment config resolution
# ---------------------------------------------------------------------------

def resolve_experiment_config(experiment_path, config_root) -> dict:
    """
    Resolve an experiment config into one concrete, deterministic structure:

        experiment config -> world config reference + model config references
                           -> resolved configuration

    Per canonical-architecture.md Sections 7 and 24. The resolved dict is what
    would later be snapshotted verbatim to runs/<run_id>/config.json -- run
    EXECUTION itself is out of scope here and belongs to a later milestone
    (experiments/run_single.py etc.).
    """
    config_root = Path(config_root)
    experiment_cfg = load_yaml(experiment_path)
    validate_experiment_config(experiment_cfg, config_root)

    world_ref = experiment_cfg["world_config"]
    world_cfg = load_yaml(config_root / "world" / world_ref)
    validate_world_config(world_cfg)

    model_cfgs = {}
    for ref in experiment_cfg["model_configs"]:
        model_cfg = load_yaml(config_root / "model" / ref)
        validate_model_config(model_cfg)
        model_cfgs[ref] = model_cfg

    resolved = {
        "experiment_config_name": Path(experiment_path).name,
        "world_config_name": world_ref,
        "world_config": world_cfg,
        "model_configs": model_cfgs,
        "seeds": sorted(experiment_cfg["seeds"]),
        "split_strategy": experiment_cfg["split_strategy"],
    }
    return resolved
