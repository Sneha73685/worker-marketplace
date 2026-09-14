"""
Tests for experiments/oracle_label_binarization.py (M11) -- the deterministic
Monte Carlo adapter that lets an oracle probability be fit by
`models.reward_booking.BookingRewardModel` (which requires binary 0.0/1.0
targets) without modifying that model at all.
"""

import numpy as np
import pytest

from experiments.oracle_label_binarization import (
    M11_ORACLE_BINARIZATION_SPAWN_KEY,
    binarize_expected_booking_values,
)


def test_deterministic_same_input_same_output():
    values = {("task_000001", "worker_000001"): 0.4, ("task_000001", "worker_000002"): 0.9}
    a = binarize_expected_booking_values(values, world_seed=42)
    b = binarize_expected_booking_values(values, world_seed=42)
    assert a == b


def test_values_are_exactly_0_or_1():
    values = {("task_000001", f"worker_{i:06d}"): (i % 10) / 10.0 for i in range(1, 30)}
    result = binarize_expected_booking_values(values, world_seed=7)
    assert set(result.values()) <= {0.0, 1.0}


def test_probability_zero_always_binarizes_to_zero():
    values = {("task_000001", "worker_000001"): 0.0}
    for seed in (1, 2, 3, 999):
        result = binarize_expected_booking_values(values, world_seed=seed)
        assert result[("task_000001", "worker_000001")] == 0.0


def test_probability_one_always_binarizes_to_one():
    values = {("task_000001", "worker_000001"): 1.0}
    for seed in (1, 2, 3, 999):
        result = binarize_expected_booking_values(values, world_seed=seed)
        assert result[("task_000001", "worker_000001")] == 1.0


def test_out_of_range_probability_raises_above_one():
    with pytest.raises(ValueError):
        binarize_expected_booking_values({("task_000001", "worker_000001"): 1.5}, world_seed=1)


def test_out_of_range_probability_raises_below_zero():
    with pytest.raises(ValueError):
        binarize_expected_booking_values({("task_000001", "worker_000001"): -0.1}, world_seed=1)


def test_same_pair_same_value_regardless_of_other_pairs_present():
    """M11's central correctness property: adding/removing OTHER pairs from the
    input mapping must never change a shared pair's own binarized value."""
    shared_pair = ("task_000001", "worker_000001")
    small = {shared_pair: 0.5}
    large = {shared_pair: 0.5, **{("task_000002", f"worker_{i:06d}"): 0.5 for i in range(2, 50)}}

    result_small = binarize_expected_booking_values(small, world_seed=13)
    result_large = binarize_expected_booking_values(large, world_seed=13)

    assert result_small[shared_pair] == result_large[shared_pair]


def test_pair_value_independent_of_dict_iteration_order():
    pair_a = ("task_000001", "worker_000001")
    pair_b = ("task_000001", "worker_000002")
    forward = {pair_a: 0.5, pair_b: 0.5}
    backward = {pair_b: 0.5, pair_a: 0.5}

    result_forward = binarize_expected_booking_values(forward, world_seed=5)
    result_backward = binarize_expected_booking_values(backward, world_seed=5)

    assert result_forward[pair_a] == result_backward[pair_a]
    assert result_forward[pair_b] == result_backward[pair_b]


def test_different_world_seeds_generally_differ():
    values = {("task_000001", f"worker_{i:06d}"): 0.5 for i in range(1, 40)}
    result_1 = binarize_expected_booking_values(values, world_seed=1)
    result_2 = binarize_expected_booking_values(values, world_seed=2)
    assert result_1 != result_2


def test_no_ambient_rng_dependence():
    values = {("task_000001", "worker_000001"): 0.5, ("task_000001", "worker_000002"): 0.5}

    np.random.seed(1)
    result_a = binarize_expected_booking_values(values, world_seed=99)
    np.random.seed(999999)
    result_b = binarize_expected_booking_values(values, world_seed=99)

    assert result_a == result_b


def test_empty_mapping_returns_empty():
    assert binarize_expected_booking_values({}, world_seed=1) == {}


def test_invalid_id_format_raises():
    with pytest.raises(ValueError):
        binarize_expected_booking_values({("not-a-canonical-id", "worker_000001"): 0.5}, world_seed=1)


def test_spawn_key_does_not_collide_with_simulator_namespaces():
    """M11's namespace must sit outside every simulator namespace already in
    use: generation-side (1)-(8) and replay's (1000,)."""
    prefix = M11_ORACLE_BINARIZATION_SPAWN_KEY[0]
    assert prefix not in range(1, 9)
    assert prefix != 1000
