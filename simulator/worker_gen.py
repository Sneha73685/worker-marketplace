"""
simulator/worker_gen.py

Generates the observable Worker table (canonical-architecture.md Section 5)
as a noisy, lossy emission of hidden worker state produced by
hidden_state.py. Takes an already-generated hidden-worker DataFrame as a
plain argument -- this module never constructs or reads hidden state itself,
only worker_id crosses the hidden/observable boundary, and none of
true_specialization_vector / true_competence / true_reliability /
bio_quality_noise is ever written into the returned table.

Nothing outside simulator/ may import this module (canonical-architecture.md
Section 4) -- enforced by tests/test_no_leakage_imports.py.
"""

import numpy as np
import pandas as pd

from simulator.world_builder import sample_join_times

# Named RNG namespace for worker observable emission (canonical-architecture.md
# Section 26): SeedSequence(world_seed, spawn_key=(2,)) -- independent of
# worker hidden generation's (1,) namespace and every other stage. Sub-keyed
# per observable field, same rationale as hidden_state.py's per-trait keys.
WORKER_EMIT_SPAWN_KEY = (2,)
_ZONE_KEY = (2, 0)
_SERVICE_RADIUS_KEY = (2, 1)
_BRIDGE_SKILL_KEY = (2, 2)
_YEARS_EXPERIENCE_NOISE_KEY = (2, 3)
_PRICE_NOISE_KEY = (2, 4)
_VERIFICATION_KEY = (2, 5)
_JOIN_TIME_KEY = (2, 6)

OBSERVABLE_WORKER_COLUMNS = (
    "worker_id",
    "zone_id",
    "service_radius_km",
    "declared_category",
    "declared_subskill_tags",
    "years_experience",
    "declared_price",
    "verification_flag",
    "bio_text",
    "joined_at",
)

# Provisional calibration constants (canonical-architecture.md Section 32:
# literal emission-noise parameters are explicitly left open for M1
# implementation).
MIN_SERVICE_RADIUS_KM = 3.0
MAX_SERVICE_RADIUS_KM = 15.0
# A domain sub-skill is declared if its specialization share exceeds this
# multiple of the flat 1/n_dims average -- adapts automatically to whatever
# dimensionality taxonomy.yaml declares, never a fixed absolute cutoff.
SUBSKILL_DECLARE_THRESHOLD_MULTIPLIER = 1.0
# Bridge skills carry no specialization-vector dimension at all (Section 9:
# a purely observable declaration/eligibility concept), so their declaration
# is an independent per-worker, per-skill coin flip.
BRIDGE_SKILL_DECLARATION_PROB = 0.08
MAX_YEARS_EXPERIENCE = 20.0
YEARS_EXPERIENCE_NOISE_STD = 3.0
BASE_DECLARED_PRICE = 500.0
PRICE_EXPERIENCE_SCALE = 0.03
PRICE_NOISE_SIGMA = 0.2
VERIFICATION_PROB = 0.4
BIO_TOP_K_SKILLS = 2


def _stage_rng(world_seed: int, spawn_key: tuple) -> np.random.Generator:
    seed_seq = np.random.SeedSequence(entropy=world_seed, spawn_key=spawn_key)
    return np.random.default_rng(seed_seq)


def _category_of_max_specialization(specialization, sub_skill_category_ids, category_ids) -> str:
    """
    declared_category: a lossy summary of the full specialization vector --
    sum specialization mass per taxonomy category and take the argmax.
    """
    totals = {c: 0.0 for c in category_ids}
    for value, cat in zip(specialization, sub_skill_category_ids):
        totals[cat] += value
    return max(totals.items(), key=lambda kv: kv[1])[0]


def _declared_subskill_tags(specialization, sub_skill_ids, bridge_tags) -> list:
    """
    declared_subskill_tags: a noisy/thresholded emission of the (continuous,
    hidden) specialization vector -- a domain skill is declared iff its
    share exceeds SUBSKILL_DECLARE_THRESHOLD_MULTIPLIER times the flat
    1/n_dims average, plus whichever bridge-skill tags this worker declared
    (Section 9: bridge skills ride the same declared_subskill_tags list).
    """
    n_dims = len(sub_skill_ids)
    flat_share = 1.0 / n_dims
    cutoff = SUBSKILL_DECLARE_THRESHOLD_MULTIPLIER * flat_share
    tags = [skill_id for skill_id, value in zip(sub_skill_ids, specialization) if value > cutoff]
    tags.extend(bridge_tags)
    return tags


def _bio_text(specialization, sub_skill_ids, bio_quality_noise: float, top_k: int) -> str:
    """
    bio_text: built from the top-K sub-skills by (hidden) specialization
    share plus the independent bio_quality_noise nuisance trait, which picks
    a phrasing tier -- never the raw numeric hidden values themselves.
    """
    order = np.argsort(specialization)[::-1][:top_k]
    labels = [sub_skill_ids[i].replace("_", " ") for i in order]
    if len(labels) <= 1:
        skill_phrase = labels[0] if labels else "general home services"
    else:
        skill_phrase = " and ".join(labels)

    if bio_quality_noise < -0.43:
        return f"do {skill_phrase} work, call me"
    elif bio_quality_noise > 0.43:
        return (
            f"Experienced professional specializing in {skill_phrase}, "
            f"committed to reliable, high-quality service for every customer."
        )
    return f"Experienced in {skill_phrase}."


def generate_observable_workers(
    hidden_workers: pd.DataFrame,
    world_seed: int,
    taxonomy: dict,
    zones: dict,
    world_config: dict,
) -> pd.DataFrame:
    """
    Emit the observable Worker table from already-generated hidden worker
    state. Returns a DataFrame with exactly OBSERVABLE_WORKER_COLUMNS, in
    the same worker_id order as hidden_workers -- no hidden column is ever
    copied through.
    """
    n_workers = len(hidden_workers)
    if n_workers == 0:
        raise ValueError("generate_observable_workers: hidden_workers is empty")

    zone_ids = [z["zone_id"] for z in (zones.get("zones") or [])]
    if not zone_ids:
        raise ValueError("generate_observable_workers: zones config has no zones")

    category_ids = [c["category_id"] for c in (taxonomy.get("categories") or [])]
    sub_skills = taxonomy.get("sub_skills") or []
    sub_skill_ids = [s["skill_id"] for s in sub_skills]
    sub_skill_category_ids = [s["category_id"] for s in sub_skills]
    bridge_skills = taxonomy.get("bridge_skills") or []
    bridge_skill_ids = [b["skill_id"] for b in bridge_skills]

    zone_rng = _stage_rng(world_seed, _ZONE_KEY)
    radius_rng = _stage_rng(world_seed, _SERVICE_RADIUS_KEY)
    bridge_rng = _stage_rng(world_seed, _BRIDGE_SKILL_KEY)
    years_noise_rng = _stage_rng(world_seed, _YEARS_EXPERIENCE_NOISE_KEY)
    price_rng = _stage_rng(world_seed, _PRICE_NOISE_KEY)
    verification_rng = _stage_rng(world_seed, _VERIFICATION_KEY)
    join_rng = _stage_rng(world_seed, _JOIN_TIME_KEY)

    zone_assignment = zone_rng.choice(zone_ids, size=n_workers)
    service_radius = radius_rng.uniform(MIN_SERVICE_RADIUS_KM, MAX_SERVICE_RADIUS_KM, size=n_workers)

    bridge_declared = None
    if bridge_skill_ids:
        bridge_declared = bridge_rng.random((n_workers, len(bridge_skill_ids))) < BRIDGE_SKILL_DECLARATION_PROB

    years_noise = years_noise_rng.normal(0.0, YEARS_EXPERIENCE_NOISE_STD, size=n_workers)
    price_noise = price_rng.lognormal(0.0, PRICE_NOISE_SIGMA, size=n_workers)
    verification_flag = verification_rng.random(n_workers) < VERIFICATION_PROB
    joined_at = sample_join_times(join_rng, n_workers, world_config["window_days"])

    declared_categories = []
    declared_subskill_tags = []
    bio_texts = []
    years_experience = np.empty(n_workers, dtype=int)

    specialization_col = hidden_workers["true_specialization_vector"].to_numpy()
    competence_col = hidden_workers["true_competence"].to_numpy()
    bio_noise_col = hidden_workers["bio_quality_noise"].to_numpy()

    for i in range(n_workers):
        specialization = specialization_col[i]

        declared_categories.append(
            _category_of_max_specialization(specialization, sub_skill_category_ids, category_ids)
        )

        worker_bridge_tags = (
            [bid for bid, declared in zip(bridge_skill_ids, bridge_declared[i]) if declared]
            if bridge_declared is not None else []
        )
        declared_subskill_tags.append(
            _declared_subskill_tags(specialization, sub_skill_ids, worker_bridge_tags)
        )

        bio_texts.append(_bio_text(specialization, sub_skill_ids, bio_noise_col[i], BIO_TOP_K_SKILLS))

        years_experience[i] = max(0, round(competence_col[i] * MAX_YEARS_EXPERIENCE + years_noise[i]))

    declared_price = BASE_DECLARED_PRICE * (1.0 + PRICE_EXPERIENCE_SCALE * years_experience) * price_noise

    return pd.DataFrame({
        "worker_id": hidden_workers["worker_id"].to_numpy(),
        "zone_id": zone_assignment,
        "service_radius_km": service_radius,
        "declared_category": declared_categories,
        "declared_subskill_tags": declared_subskill_tags,
        "years_experience": years_experience,
        "declared_price": declared_price,
        "verification_flag": verification_flag,
        "bio_text": bio_texts,
        "joined_at": joined_at.to_numpy(),
    })
