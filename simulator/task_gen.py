"""
simulator/task_gen.py

Generates the observable Task table (canonical-architecture.md Section 5)
as a noisy, lossy emission of hidden task state produced by
hidden_state.generate_hidden_tasks, tied to already-generated observable
customers for customer_id/zone_id and the posted_at >= joined_at relationship.
Only task_id crosses the hidden/observable boundary; none of true_task_type /
true_requirement_vector / true_difficulty is ever written into the returned
table.

Nothing outside simulator/ may import this module (canonical-architecture.md
Section 4) -- enforced by tests/test_no_leakage_imports.py.
"""

import numpy as np
import pandas as pd

from simulator.world_builder import WORLD_START

# Named RNG namespace for task generation (canonical-architecture.md Section
# 26): SeedSequence(world_seed, spawn_key=(5,)) -- the same stage namespace
# hidden_state.generate_hidden_tasks uses (sub-keys 0-2 there), sub-keyed
# here for the observable-side fields.
TASK_GEN_SPAWN_KEY = (5,)
_CUSTOMER_ASSIGNMENT_KEY = (5, 3)
_DECLARED_CATEGORY_KEY = (5, 4)
_URGENCY_KEY = (5, 5)
_BUDGET_PRESENCE_KEY = (5, 6)
_BUDGET_VALUE_KEY = (5, 7)
_POSTED_AT_KEY = (5, 8)

OBSERVABLE_TASK_COLUMNS = (
    "task_id",
    "customer_id",
    "zone_id",
    "declared_category",
    "free_text",
    "urgency",
    "budget",
    "posted_at",
)

# Provisional calibration constants (canonical-architecture.md Section 32:
# literal emission-noise parameters are explicitly left open for M1
# implementation).
DECLARE_CATEGORY_PROB = 0.7  # else declared_category is null -- Section 9's
                              # deliberate ambiguity mechanism
URGENCY_LEVELS = (1, 2, 3)
BUDGET_PRESENT_PROB = 0.6
BASE_BUDGET = 600.0
BUDGET_NOISE_SIGMA = 0.3


def _stage_rng(world_seed: int, spawn_key: tuple) -> np.random.Generator:
    seed_seq = np.random.SeedSequence(entropy=world_seed, spawn_key=spawn_key)
    return np.random.default_rng(seed_seq)


def _weighted_category_choice(rng: np.random.Generator, category_weights: dict) -> str:
    """
    declared_category (when declared): a category drawn proportional to the
    chosen task_type's category_weights -- reflects a customer's own,
    sometimes-wrong guess at which category their problem falls under, never
    a copy of true_task_type (a different ID namespace entirely).
    """
    categories = list(category_weights.keys())
    weights = np.array([category_weights[c] for c in categories], dtype=float)
    probs = weights / weights.sum()
    return categories[rng.choice(len(categories), p=probs)]


def _free_text(task_type: str, urgency: int, difficulty_tier: int) -> str:
    """
    Deterministic templated free_text from OBSERVABLE task_type/urgency
    labels plus a difficulty-derived phrasing TIER (never the raw hidden
    true_difficulty number itself) -- same "tier, not value" discipline
    worker_gen._bio_text uses for bio_quality_noise. Describing the
    customer's problem in a way that's thematically tied to task_type is the
    intended behavior (it's what later semantic-similarity features key
    off); what's forbidden is a literal machine-readable field like
    "true_task_type=...", which never appears here.
    """
    type_label = task_type.replace("_", " ")
    urgency_phrase = {
        1: "No rush.",
        2: "Would like this handled soon.",
        3: "Need this urgently.",
    }.get(urgency, "")

    if difficulty_tier == 0:
        detail = f"{type_label} issue, please help."
    elif difficulty_tier == 2:
        detail = (
            f"Dealing with a {type_label} problem that's been going on for a while and "
            f"seems more involved than a quick fix."
        )
    else:
        detail = f"Need help with a {type_label} issue at home."

    return f"{detail} {urgency_phrase}".strip()


def _sample_posted_at(rng: np.random.Generator, customer_joined_at: pd.Series, window_days: int) -> pd.Series:
    """
    Uniformly-at-random posted_at within
    [max(customer_joined_at, WORLD_START), WORLD_START + window_days) --
    guarantees customer.joined_at <= task.posted_at by construction, and
    confines task postings to the observation window itself (workers/
    customers may carry pre-window tenure, per M1-B's sample_join_times, but
    tasks are only posted once the window opens). Reuses WORLD_START from
    world_builder.py rather than a second temporal system.
    """
    window_end = WORLD_START + pd.Timedelta(days=window_days)
    task_start = pd.Series(customer_joined_at).reset_index(drop=True).clip(lower=WORLD_START)
    # Clamped at 0: under consistent (world_seed, world_config) usage a
    # customer's joined_at is always < window_end (sample_join_times draws
    # strictly below WORLD_START + window_days), but this keeps the
    # customer.joined_at <= task.posted_at invariant absolute even if ever
    # called with a customer generated under a different window_days.
    span_seconds = np.maximum(0.0, (window_end - task_start).dt.total_seconds().to_numpy())
    offsets = rng.uniform(0.0, 1.0, size=len(task_start)) * span_seconds
    return task_start + pd.to_timedelta(offsets, unit="s")


def generate_observable_tasks(
    hidden_tasks: pd.DataFrame,
    world_seed: int,
    taxonomy: dict,
    observable_customers: pd.DataFrame,
    world_config: dict,
) -> pd.DataFrame:
    """
    Emit the observable Task table from already-generated hidden task state
    and already-generated observable customers. Returns a DataFrame with
    exactly OBSERVABLE_TASK_COLUMNS, in the same task_id order as
    hidden_tasks -- no hidden column is ever copied through.
    """
    n_tasks = len(hidden_tasks)
    if n_tasks == 0:
        raise ValueError("generate_observable_tasks: hidden_tasks is empty")
    n_customers = len(observable_customers)
    if n_customers == 0:
        raise ValueError("generate_observable_tasks: observable_customers is empty")

    task_types = taxonomy.get("task_types") or []
    category_weights_by_type = {t["task_type_id"]: (t.get("category_weights") or {}) for t in task_types}

    customer_rng = _stage_rng(world_seed, _CUSTOMER_ASSIGNMENT_KEY)
    category_rng = _stage_rng(world_seed, _DECLARED_CATEGORY_KEY)
    urgency_rng = _stage_rng(world_seed, _URGENCY_KEY)
    budget_presence_rng = _stage_rng(world_seed, _BUDGET_PRESENCE_KEY)
    budget_value_rng = _stage_rng(world_seed, _BUDGET_VALUE_KEY)
    posted_at_rng = _stage_rng(world_seed, _POSTED_AT_KEY)

    customer_indices = customer_rng.integers(0, n_customers, size=n_tasks)
    assigned_customer_ids = observable_customers["customer_id"].to_numpy()[customer_indices]
    assigned_zone_ids = observable_customers["zone_id"].to_numpy()[customer_indices]
    assigned_customer_joined_at = observable_customers["joined_at"].to_numpy()[customer_indices]

    urgency = urgency_rng.choice(URGENCY_LEVELS, size=n_tasks)

    declare_category_draw = category_rng.random(n_tasks) < DECLARE_CATEGORY_PROB
    budget_present = budget_presence_rng.random(n_tasks) < BUDGET_PRESENT_PROB
    budget_noise = budget_value_rng.lognormal(0.0, BUDGET_NOISE_SIGMA, size=n_tasks)
    # Budget is drawn independently of every hidden field (including true_
    # difficulty) -- never a noisy correlate of difficulty, per M1-C scope.
    budget = np.where(budget_present, BASE_BUDGET * budget_noise, np.nan)

    posted_at = _sample_posted_at(
        posted_at_rng, pd.Series(assigned_customer_joined_at), world_config["window_days"]
    )

    task_types_col = hidden_tasks["true_task_type"].to_numpy()
    difficulty_col = hidden_tasks["true_difficulty"].to_numpy()

    declared_categories = []
    free_texts = []
    for i in range(n_tasks):
        task_type = task_types_col[i]
        weights = category_weights_by_type.get(task_type, {})
        if declare_category_draw[i] and weights:
            declared_categories.append(_weighted_category_choice(category_rng, weights))
        else:
            declared_categories.append(None)

        difficulty_tier = 0 if difficulty_col[i] < 0.33 else (2 if difficulty_col[i] > 0.66 else 1)
        free_texts.append(_free_text(task_type, int(urgency[i]), difficulty_tier))

    return pd.DataFrame({
        "task_id": hidden_tasks["task_id"].to_numpy(),
        "customer_id": assigned_customer_ids,
        "zone_id": assigned_zone_ids,
        "declared_category": declared_categories,
        "free_text": free_texts,
        "urgency": urgency,
        "budget": budget,
        "posted_at": posted_at.to_numpy(),
    })
