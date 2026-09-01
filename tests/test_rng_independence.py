"""
RNG-namespace test scaffold (canonical-architecture.md Section 26 / M0
objective 8).

At M0 no worker/customer/task generation exists yet, so this file tests the
RNG NAMESPACE DESIGN PRINCIPLE ITSELF using synthetic draws -- not the real
generation stages, which do not exist until M1. The purpose is to protect a
future developer from accidentally replacing the named-spawn_key mechanism
with one shared sequential RNG stream (e.g. calling .spawn(N) positionally),
which would silently couple stages that must remain independent.

The named spawn_key constants below mirror canonical-architecture.md Section
26 exactly. When simulator/world_builder.py is implemented at M1, it MUST
use these same constants (or the test below stops describing the real
system) -- this is noted as a forward dependency, not invented as a new
module, since canonical-architecture.md does not name a dedicated
"rng namespace" module in the frozen repository tree.
"""

import numpy as np

# Named spawn keys, canonical-architecture.md Section 26.
WORKER_HIDDEN = 1
WORKER_EMIT = 2
CUSTOMER_HIDDEN = 3
CUSTOMER_EMIT = 4
TASK_GEN = 5
SUITABILITY_NOISE = 6
EXPOSURE_POLICY = 7
BEHAVIOR_GEN = 8
REPLAY_NAMESPACE = 1000

ALL_GENERATION_STAGE_KEYS = (
    WORKER_HIDDEN, WORKER_EMIT, CUSTOMER_HIDDEN, CUSTOMER_EMIT,
    TASK_GEN, SUITABILITY_NOISE, EXPOSURE_POLICY, BEHAVIOR_GEN,
)


def stage_rng(world_seed: int, spawn_key: tuple) -> np.random.Generator:
    """The canonical per-stage RNG derivation: a fixed named spawn_key off world_seed."""
    seed_seq = np.random.SeedSequence(entropy=world_seed, spawn_key=spawn_key)
    return np.random.default_rng(seed_seq)


def test_worker_generation_stream_is_independent_of_task_generation_consumption():
    """
    The core invariant: changing how much the task-generation stream is
    consumed (standing in for "changing n_tasks") must not alter a single
    draw of the worker-generation stream.
    """
    world_seed = 123

    worker_rng_a = stage_rng(world_seed, (WORKER_HIDDEN,))
    task_rng_a = stage_rng(world_seed, (TASK_GEN,))
    _ = task_rng_a.random(10)  # simulate "n_tasks small"
    worker_draws_a = worker_rng_a.random(20)

    worker_rng_b = stage_rng(world_seed, (WORKER_HIDDEN,))
    task_rng_b = stage_rng(world_seed, (TASK_GEN,))
    _ = task_rng_b.random(5000)  # simulate "n_tasks much larger"
    worker_draws_b = worker_rng_b.random(20)

    assert np.array_equal(worker_draws_a, worker_draws_b)


def test_all_named_generation_stages_are_pairwise_distinct_streams():
    world_seed = 999
    draws = [stage_rng(world_seed, (k,)).random(50) for k in ALL_GENERATION_STAGE_KEYS]
    for i in range(len(draws)):
        for j in range(i + 1, len(draws)):
            assert not np.array_equal(draws[i], draws[j]), (
                f"stage keys {ALL_GENERATION_STAGE_KEYS[i]} and "
                f"{ALL_GENERATION_STAGE_KEYS[j]} produced identical streams"
            )


def test_replay_namespace_is_independent_of_model_identity():
    """
    Replay's RNG must never incorporate which model produced the ranking
    being replayed (canonical-architecture.md Sections 13, 26) -- this is
    what makes the funnel-replay comparison across B0/B1/M2/M3 genuinely
    paired.
    """
    world_seed = 555
    task_id = 42

    def replay_rng_for(_model_label_that_must_be_ignored: str) -> np.random.Generator:
        seed_seq = np.random.SeedSequence(entropy=world_seed, spawn_key=(REPLAY_NAMESPACE, task_id))
        return np.random.default_rng(seed_seq)

    draws_b0 = replay_rng_for("B0").random(30)
    draws_b1 = replay_rng_for("B1").random(30)
    draws_m3 = replay_rng_for("M3").random(30)

    assert np.array_equal(draws_b0, draws_b1)
    assert np.array_equal(draws_b1, draws_m3)


def test_replay_namespace_still_varies_by_task():
    world_seed = 555
    draws_task_1 = stage_rng(world_seed, (REPLAY_NAMESPACE, 1)).random(30)
    draws_task_2 = stage_rng(world_seed, (REPLAY_NAMESPACE, 2)).random(30)
    assert not np.array_equal(draws_task_1, draws_task_2)


def test_replay_namespace_is_disjoint_from_every_generation_namespace():
    world_seed = 555
    task_id = 1
    replay_draws = stage_rng(world_seed, (REPLAY_NAMESPACE, task_id)).random(30)
    for key in ALL_GENERATION_STAGE_KEYS:
        generation_draws = stage_rng(world_seed, (key,)).random(30)
        assert not np.array_equal(replay_draws, generation_draws)


def test_model_training_seed_is_a_fully_separate_mechanism_from_world_seed():
    """
    LightGBM's own seed (model_seed) is a mechanically separate concept from
    world_seed -- changing model_seed must not be capable of "regenerating
    the world" because it never touches a SeedSequence derived from
    world_seed at all (canonical-architecture.md Section 26). This test
    documents that separation at the level available in M0: they are simply
    different integers feeding entirely different RNG constructions, with no
    code path connecting them.
    """
    world_seed = 7
    model_seed_a = 111
    model_seed_b = 222

    world_stream = stage_rng(world_seed, (WORKER_HIDDEN,)).random(10)

    # A model_seed is never used to construct a world-namespaced SeedSequence.
    # Demonstrating this "by construction": no function in this test file
    # accepts model_seed as an input to stage_rng/SeedSequence(world_seed, ...).
    assert model_seed_a != model_seed_b
    world_stream_again = stage_rng(world_seed, (WORKER_HIDDEN,)).random(10)
    assert np.array_equal(world_stream, world_stream_again)
