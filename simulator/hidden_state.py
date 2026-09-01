"""
simulator/hidden_state.py

Generates hidden latent state (canonical-architecture.md Section 5):
  - worker: true_specialization_vector, true_competence, true_reliability,
    bio_quality_noise (M1-A).
  - customer: customer_type, price_sensitivity, trust_sensitivity,
    comparison_thoroughness (M1-B).
  - task: true_task_type, true_requirement_vector, true_difficulty (M1-C).

Nothing outside simulator/ may import this module (canonical-architecture.md
Section 4) -- enforced by tests/test_no_leakage_imports.py. Downstream
features/models must never see this module's output; only the (not yet
implemented) observable worker-emission stage consumes it, joined solely on
worker_id.
"""

from typing import Sequence

import numpy as np
import pandas as pd

# Named RNG namespace for worker hidden generation (canonical-architecture.md
# Section 26): SeedSequence(world_seed, spawn_key=(1,)). Worker observable
# emission (a later M1 slice) uses the sibling namespace spawn_key=(2,),
# derived independently off the same world_seed -- not implemented here.
WORKER_HIDDEN_SPAWN_KEY = (1,)

# Sub-keys for this stage's four hidden traits. Extends the same named
# multi-element spawn_key convention canonical-architecture.md Section 26
# already uses for replay (spawn_key=(1000, task_id)), rather than a single
# shared stream or positional .spawn(N): each trait gets its own namespace,
# so e.g. numpy's rejection-sampling Dirichlet/gamma draw (whose internal
# uniform-draw count varies with dirichlet_alpha) can never shift the
# competence/reliability/bio_quality_noise streams. This sub-keying is an
# implementation detail confined entirely inside the (1,) namespace.
_SPEC_KEY = (1, 0)
_COMPETENCE_KEY = (1, 1)
_RELIABILITY_KEY = (1, 2)
_BIO_NOISE_KEY = (1, 3)

# Provisional calibration constants (canonical-architecture.md Section 32:
# literal hidden-trait distributions/parameters are explicitly NOT frozen --
# left open for M1 implementation). Competence and reliability are each
# drawn from a symmetric Beta(2,2): bounded to [0,1], mildly concentrated
# around 0.5, no ad hoc clipping required. Specialization uses a uniform
# (symmetric) Dirichlet alpha, so no sub-skill is a priori favored.
DEFAULT_COMPETENCE_BETA = (2.0, 2.0)
DEFAULT_RELIABILITY_BETA = (2.0, 2.0)
DEFAULT_DIRICHLET_ALPHA = 1.0

HIDDEN_WORKER_COLUMNS = (
    "worker_id",
    "true_specialization_vector",
    "true_competence",
    "true_reliability",
    "bio_quality_noise",
)


def _domain_sub_skill_ids(taxonomy: dict) -> list:
    """
    The specialization-vector dimensions: taxonomy.yaml's domain sub_skills
    only (canonical-architecture.md Section 5). Crosscutting skills feed the
    reliability trait, not specialization-match, and are deliberately
    excluded; bridge skills are an observable declaration/eligibility
    concept (Section 9), not a hidden specialization dimension. Dimension
    count and order are whatever taxonomy.yaml declares -- never hard-coded.
    """
    sub_skills = taxonomy.get("sub_skills") or []
    return [s["skill_id"] for s in sub_skills]


def _stage_rng(world_seed: int, spawn_key: tuple) -> np.random.Generator:
    seed_seq = np.random.SeedSequence(entropy=world_seed, spawn_key=spawn_key)
    return np.random.default_rng(seed_seq)


def generate_worker_ids(n_workers: int) -> list:
    """
    Deterministic worker IDs, unique and stable under the same n_workers,
    independent of any random draw or draw ordering: worker_000001, ...
    """
    width = max(6, len(str(n_workers)))
    return [f"worker_{i:0{width}d}" for i in range(1, n_workers + 1)]


def generate_hidden_workers(
    world_seed: int,
    n_workers: int,
    taxonomy: dict,
    *,
    dirichlet_alpha: float = DEFAULT_DIRICHLET_ALPHA,
    competence_beta: Sequence[float] = DEFAULT_COMPETENCE_BETA,
    reliability_beta: Sequence[float] = DEFAULT_RELIABILITY_BETA,
) -> pd.DataFrame:
    """
    Generate hidden worker state for n_workers workers.

    Deterministic given (world_seed, n_workers, taxonomy content, these
    calibration parameters) and independent of every other generation
    stage's RNG consumption (canonical-architecture.md Section 26).

    Returns a DataFrame with exactly the canonical
    data/ground_truth/<world_id>/hidden_worker_state.parquet schema
    (canonical-architecture.md Section 5):
      - worker_id (str, PK)
      - true_specialization_vector (list[float], one entry per taxonomy
        domain sub-skill; a Dirichlet skill-budget draw -- non-negative,
        sums to 1)
      - true_competence (float in [0, 1])
      - true_reliability (float in [0, 1], generated independently of
        true_competence)
      - bio_quality_noise (float, independent nuisance variable, uncorrelated
        with skill)
    """
    if n_workers <= 0:
        raise ValueError("generate_hidden_workers: n_workers must be positive")

    sub_skill_ids = _domain_sub_skill_ids(taxonomy)
    n_dims = len(sub_skill_ids)
    if n_dims == 0:
        raise ValueError("generate_hidden_workers: taxonomy has no domain sub_skills")

    spec_rng = _stage_rng(world_seed, _SPEC_KEY)
    competence_rng = _stage_rng(world_seed, _COMPETENCE_KEY)
    reliability_rng = _stage_rng(world_seed, _RELIABILITY_KEY)
    bio_rng = _stage_rng(world_seed, _BIO_NOISE_KEY)

    alpha = np.full(n_dims, dirichlet_alpha, dtype=float)
    specialization = spec_rng.dirichlet(alpha, size=n_workers)

    competence = competence_rng.beta(competence_beta[0], competence_beta[1], size=n_workers)
    reliability = reliability_rng.beta(reliability_beta[0], reliability_beta[1], size=n_workers)
    bio_quality_noise = bio_rng.normal(0.0, 1.0, size=n_workers)

    return pd.DataFrame({
        "worker_id": generate_worker_ids(n_workers),
        "true_specialization_vector": [row.tolist() for row in specialization],
        "true_competence": competence,
        "true_reliability": reliability,
        "bio_quality_noise": bio_quality_noise,
    })


# ---------------------------------------------------------------------------
# Hidden customer state (canonical-architecture.md Section 5, M1-B)
# ---------------------------------------------------------------------------

# Named RNG namespace for hidden customer generation (Section 26):
# SeedSequence(world_seed, spawn_key=(3,)). Sub-keyed per trait, same
# rationale as the worker-hidden namespace above.
CUSTOMER_HIDDEN_SPAWN_KEY = (3,)
_CUSTOMER_TYPE_KEY = (3, 0)
_PRICE_SENSITIVITY_KEY = (3, 1)
_TRUST_SENSITIVITY_KEY = (3, 2)
_COMPARISON_THOROUGHNESS_KEY = (3, 3)

CUSTOMER_TYPES = ("comparer", "satisficer", "urgency_driven")

# Provisional calibration (canonical-architecture.md Section 32: the literal
# behavior-model numbers are explicitly left open for M1 implementation).
# Each type's typical (mean) value for the three continuous traits; the
# actual per-customer draw is a Beta distribution centered on this mean with
# CUSTOMER_TRAIT_CONCENTRATION controlling spread around it.
CUSTOMER_TYPE_PROFILES = {
    "comparer":       {"price_sensitivity": 0.60, "trust_sensitivity": 0.50, "comparison_thoroughness": 0.80},
    "satisficer":     {"price_sensitivity": 0.40, "trust_sensitivity": 0.50, "comparison_thoroughness": 0.20},
    "urgency_driven": {"price_sensitivity": 0.30, "trust_sensitivity": 0.60, "comparison_thoroughness": 0.15},
}
CUSTOMER_TRAIT_CONCENTRATION = 10.0

HIDDEN_CUSTOMER_COLUMNS = (
    "customer_id",
    "customer_type",
    "price_sensitivity",
    "trust_sensitivity",
    "comparison_thoroughness",
)


def generate_customer_ids(n_customers: int) -> list:
    """Deterministic customer IDs, same convention as generate_worker_ids."""
    width = max(6, len(str(n_customers)))
    return [f"customer_{i:0{width}d}" for i in range(1, n_customers + 1)]


def _beta_around_mean(rng: np.random.Generator, mean: float, concentration: float, size: int) -> np.ndarray:
    mean = min(max(mean, 1e-6), 1 - 1e-6)
    return rng.beta(mean * concentration, (1.0 - mean) * concentration, size=size)


def generate_hidden_customers(
    world_seed: int,
    n_customers: int,
    *,
    type_profiles: dict = CUSTOMER_TYPE_PROFILES,
    trait_concentration: float = CUSTOMER_TRAIT_CONCENTRATION,
) -> pd.DataFrame:
    """
    Generate hidden customer state for n_customers customers.

    customer_type is drawn first (uniformly across the three named types);
    the three continuous behavioral traits are then drawn per-customer from
    a Beta distribution centered on that type's typical value (Section 5:
    "generated conditionally around the typical values associated with that
    type, with noise"). Uses ONLY the customer-hidden RNG namespace (Section
    26): SeedSequence(world_seed, spawn_key=(3,)).
    """
    if n_customers <= 0:
        raise ValueError("generate_hidden_customers: n_customers must be positive")

    type_rng = _stage_rng(world_seed, _CUSTOMER_TYPE_KEY)
    price_rng = _stage_rng(world_seed, _PRICE_SENSITIVITY_KEY)
    trust_rng = _stage_rng(world_seed, _TRUST_SENSITIVITY_KEY)
    thoroughness_rng = _stage_rng(world_seed, _COMPARISON_THOROUGHNESS_KEY)

    customer_types = type_rng.choice(CUSTOMER_TYPES, size=n_customers)

    price_sensitivity = np.empty(n_customers)
    trust_sensitivity = np.empty(n_customers)
    comparison_thoroughness = np.empty(n_customers)
    for customer_type in CUSTOMER_TYPES:
        mask = customer_types == customer_type
        count = int(mask.sum())
        if count == 0:
            continue
        profile = type_profiles[customer_type]
        price_sensitivity[mask] = _beta_around_mean(
            price_rng, profile["price_sensitivity"], trait_concentration, count
        )
        trust_sensitivity[mask] = _beta_around_mean(
            trust_rng, profile["trust_sensitivity"], trait_concentration, count
        )
        comparison_thoroughness[mask] = _beta_around_mean(
            thoroughness_rng, profile["comparison_thoroughness"], trait_concentration, count
        )

    return pd.DataFrame({
        "customer_id": generate_customer_ids(n_customers),
        "customer_type": customer_types,
        "price_sensitivity": price_sensitivity,
        "trust_sensitivity": trust_sensitivity,
        "comparison_thoroughness": comparison_thoroughness,
    })


# ---------------------------------------------------------------------------
# Hidden task state (canonical-architecture.md Section 5, M1-C)
# ---------------------------------------------------------------------------

# Named RNG namespace for task generation (Section 26): SeedSequence(
# world_seed, spawn_key=(5,)). Sub-keyed per field, same rationale as the
# worker/customer hidden namespaces above. Sub-keys 0-2 are this module's
# (hidden-side); task_gen.py's observable emission uses 3+ under the same
# (5,) namespace -- still one stage, sub-keyed rather than sharing a stream.
TASK_GEN_SPAWN_KEY = (5,)
_TASK_TYPE_KEY = (5, 0)
_REQUIREMENT_VECTOR_KEY = (5, 1)
_DIFFICULTY_KEY = (5, 2)

# Provisional calibration (canonical-architecture.md Section 32 leaves these
# open). Requirement-vector Dirichlet alpha: every domain sub-skill gets a
# small floor alpha (keeps every dimension representable, Dirichlet requires
# strictly positive alpha), plus an amount proportional to its category's
# weight in the chosen task_type -- so the requirement vector concentrates on
# the categories task_type actually calls for, in the same taxonomy
# sub_skill ordering used for true_specialization_vector (directly
# comparable later for specialization_match).
REQUIREMENT_FLOOR_ALPHA = 0.1
REQUIREMENT_ALPHA_SCALE = 5.0

# true_difficulty: Beta(mean, concentration) keyed off the task_type's
# taxonomy difficulty_tag (low/medium/high) -- same "typical value + noise"
# pattern as CUSTOMER_TYPE_PROFILES above.
DIFFICULTY_TAG_MEANS = {"low": 0.25, "medium": 0.5, "high": 0.75}
DIFFICULTY_CONCENTRATION = 8.0

HIDDEN_TASK_COLUMNS = (
    "task_id",
    "true_task_type",
    "true_requirement_vector",
    "true_difficulty",
)


def generate_task_ids(n_tasks: int) -> list:
    """Deterministic task IDs, same convention as generate_worker_ids."""
    width = max(6, len(str(n_tasks)))
    return [f"task_{i:0{width}d}" for i in range(1, n_tasks + 1)]


def generate_hidden_tasks(
    world_seed: int,
    n_tasks: int,
    taxonomy: dict,
    *,
    difficulty_tag_means: dict = DIFFICULTY_TAG_MEANS,
    difficulty_concentration: float = DIFFICULTY_CONCENTRATION,
) -> pd.DataFrame:
    """
    Generate hidden task state for n_tasks tasks.

    true_task_type is drawn uniformly over taxonomy.task_types; the
    requirement vector is a Dirichlet skill-budget draw shaped by that
    task_type's category_weights (same dimensionality/ordering as
    true_specialization_vector -- taxonomy domain sub_skills only); true_
    difficulty is a Beta draw centered on the task_type's difficulty_tag.
    Uses ONLY the task-generation RNG namespace (Section 26): SeedSequence(
    world_seed, spawn_key=(5,)).
    """
    if n_tasks <= 0:
        raise ValueError("generate_hidden_tasks: n_tasks must be positive")

    task_types = taxonomy.get("task_types") or []
    if not task_types:
        raise ValueError("generate_hidden_tasks: taxonomy has no task_types")
    task_type_ids = [t["task_type_id"] for t in task_types]
    category_weights_by_type = {t["task_type_id"]: (t.get("category_weights") or {}) for t in task_types}
    difficulty_tag_by_type = {t["task_type_id"]: t.get("difficulty_tag", "medium") for t in task_types}

    sub_skill_ids = _domain_sub_skill_ids(taxonomy)
    n_dims = len(sub_skill_ids)
    if n_dims == 0:
        raise ValueError("generate_hidden_tasks: taxonomy has no domain sub_skills")
    sub_skill_category_ids = [s["category_id"] for s in (taxonomy.get("sub_skills") or [])]

    type_rng = _stage_rng(world_seed, _TASK_TYPE_KEY)
    requirement_rng = _stage_rng(world_seed, _REQUIREMENT_VECTOR_KEY)
    difficulty_rng = _stage_rng(world_seed, _DIFFICULTY_KEY)

    chosen_types = type_rng.choice(task_type_ids, size=n_tasks)

    requirement_vectors = []
    difficulty = np.empty(n_tasks)
    for i in range(n_tasks):
        task_type = chosen_types[i]
        weights = category_weights_by_type[task_type]
        alpha = np.array([
            REQUIREMENT_FLOOR_ALPHA + REQUIREMENT_ALPHA_SCALE * weights.get(cat, 0.0)
            for cat in sub_skill_category_ids
        ])
        requirement_vectors.append(requirement_rng.dirichlet(alpha))

        mean = difficulty_tag_means.get(difficulty_tag_by_type[task_type], 0.5)
        mean = min(max(mean, 1e-6), 1 - 1e-6)
        difficulty[i] = difficulty_rng.beta(mean * difficulty_concentration, (1.0 - mean) * difficulty_concentration)

    return pd.DataFrame({
        "task_id": generate_task_ids(n_tasks),
        "true_task_type": chosen_types,
        "true_requirement_vector": [v.tolist() for v in requirement_vectors],
        "true_difficulty": difficulty,
    })
