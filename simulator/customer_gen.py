"""
simulator/customer_gen.py

Generates the observable Customer table (canonical-architecture.md Section
5): customer_id, zone_id, joined_at only -- customers carry no
personalization feature set anywhere in this architecture (Section 2: "No
customer personalization"). Takes an already-generated hidden-customer
DataFrame as a plain argument; only customer_id crosses the hidden/observable
boundary, and none of customer_type / price_sensitivity / trust_sensitivity /
comparison_thoroughness is ever written into the returned table.

Nothing outside simulator/ may import this module (canonical-architecture.md
Section 4) -- enforced by tests/test_no_leakage_imports.py.
"""

import numpy as np
import pandas as pd

from simulator.world_builder import sample_join_times

# Named RNG namespace for customer observable emission (canonical-architecture.md
# Section 26): SeedSequence(world_seed, spawn_key=(4,)) -- independent of
# customer hidden generation's (3,) namespace and every other stage.
CUSTOMER_EMIT_SPAWN_KEY = (4,)
_ZONE_KEY = (4, 0)
_JOIN_TIME_KEY = (4, 1)

OBSERVABLE_CUSTOMER_COLUMNS = ("customer_id", "zone_id", "joined_at")


def _stage_rng(world_seed: int, spawn_key: tuple) -> np.random.Generator:
    seed_seq = np.random.SeedSequence(entropy=world_seed, spawn_key=spawn_key)
    return np.random.default_rng(seed_seq)


def generate_observable_customers(
    hidden_customers: pd.DataFrame,
    world_seed: int,
    zones: dict,
    world_config: dict,
) -> pd.DataFrame:
    """
    Emit the observable Customer table from already-generated hidden
    customer state. Returns a DataFrame with exactly
    OBSERVABLE_CUSTOMER_COLUMNS, in the same customer_id order as
    hidden_customers -- no hidden column is ever copied through.
    """
    n_customers = len(hidden_customers)
    if n_customers == 0:
        raise ValueError("generate_observable_customers: hidden_customers is empty")

    zone_ids = [z["zone_id"] for z in (zones.get("zones") or [])]
    if not zone_ids:
        raise ValueError("generate_observable_customers: zones config has no zones")

    zone_rng = _stage_rng(world_seed, _ZONE_KEY)
    join_rng = _stage_rng(world_seed, _JOIN_TIME_KEY)

    zone_assignment = zone_rng.choice(zone_ids, size=n_customers)
    joined_at = sample_join_times(join_rng, n_customers, world_config["window_days"])

    return pd.DataFrame({
        "customer_id": hidden_customers["customer_id"].to_numpy(),
        "zone_id": zone_assignment,
        "joined_at": joined_at.to_numpy(),
    })
