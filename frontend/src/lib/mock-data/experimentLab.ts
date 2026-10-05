import type { ExperimentConfiguration, ExperimentLabResult, ExperimentRun, SensitivityParameterSetting } from '../types'

/**
 * MOCK DATA — Experiment Lab.
 *
 * WHAT IS ACTUALLY IMPLEMENTED, per a full read of experiments/run_single.py,
 * experiments/run_sweep.py, experiments/run_ablation.py,
 * experiments/config_expand.py, experiments/reward_training_data.py, and
 * simulator/config_loader.py before any of this file was written:
 *
 *   - `simulator.config_loader.resolve_experiment_config` — REAL, callable
 *     today. Reads an experiment config YAML, resolves it to ONE world
 *     config + a LIST of model configs + a `seeds` list + `split_strategy`.
 *     `ExperimentConfiguration` below is a camelCase mirror of its exact
 *     return shape.
 *   - `experiments.run_single.run_single` — REAL, callable today. Takes an
 *     explicit `world_seed` + `world_config` + `model_config` and returns
 *     an `ExperimentRunResult` (world_id, world_seed, model_seed,
 *     model_type, feature_set, per-split feature frames, per-split
 *     scores). This is the ONE genuinely implemented run-execution
 *     primitive — it stops at scores; it does not itself rank, expose,
 *     replay, or compute policy value.
 *   - `tests/test_run_single.py::test_resolve_experiment_config_feeds_directly_into_run_single`
 *     is a REAL, passing integration test proving exactly how the two above
 *     connect TODAY: `resolved["seeds"][k]` (never
 *     `resolved["world_config"]["world_seed"]`) is passed to `run_single`
 *     as `world_seed=` — confirming the experiment config's `seeds` list is
 *     WORLD seeds, repeated over the SAME world config, exactly as
 *     canonical-architecture.md states: "A model comparison = one world
 *     config × several model configs × the seed list."
 *
 * WHAT IS NOT IMPLEMENTED (verified by reading every listed file in full —
 * their own module docstrings say so verbatim):
 *
 *   - `experiments.config_expand` — "Implementation deferred to milestone
 *     M3 (run_single) and extended for sweeps/ablations at M8-M9." No
 *     function body exists.
 *   - `experiments.run_sweep` — "Implementation deferred to milestone M9."
 *     No function body exists. The OFAT sensitivity sweep this would run
 *     (canonical-architecture.md: one world config per swept parameter
 *     level, holding the other six at baseline, × the four core model
 *     configs × the seed list) is NOT executed anywhere in this
 *     repository.
 *   - `experiments.run_ablation` — "Implementation deferred to milestone
 *     M9." No function body exists. Its two named ablations (M3-no-text,
 *     M3-no-price) are defined against M3, which the README lists among
 *     the superseded research-ladder stubs (models/m3_lightgbm.py is a
 *     deferred stub). The project's LightGBM work instead became
 *     M10HistoryLGBMRanker — not part of this fixture.
 *   - `experiments.run_multi` IS implemented (README: the cartesian
 *     multi-seed harness that produced the M8–M24 `runs/` artifacts). This
 *     fixture still models one `run_single`-shaped experiment over B0/B1;
 *     it is not a reproduction of any executed M8–M24 run.
 *   - No aggregate/validation metric function exists anywhere in this
 *     codebase — `evaluate_funnel_validation`/`evaluate_oracle_test`,
 *     named in run_sweep.py's/run_ablation.py's own docstrings as what M9
 *     will call, are not defined anywhere (grepped the full repository).
 *   - The executed M8–M24 milestones persist their artifacts under
 *     `runs/` (README), but none of them is served by the demo backend,
 *     so none is shown here as a run row.
 *   - `models.b0_nearest.B0Nearest.fit`/`models.b1_weighted.B1Weighted.fit`
 *     are both, VERBATIM in their own docstrings, "True no-op": neither
 *     model reads `model_seed` for anything. `model_seed` is a required,
 *     validated config field (`config_loader.validate_model_config`) that
 *     is faithfully threaded through this fixture — but it has NO effect
 *     on B0/B1's output this milestone, and the UI must say so rather than
 *     imply otherwise.
 *
 * CONSEQUENCES FOR THIS FIXTURE:
 *
 *   - No sweep, no ablation, no per-run policy value / IPS / SNIPS / DR /
 *     bootstrap CI is shown here — none of that machinery is wired to an
 *     arbitrary experiment run. (Policy Evaluation / Statistical Inference
 *     already own that computation, for the one canonical demonstration
 *     world used throughout this console — a SEPARATE, already-approved
 *     fixture universe from this page's own, smaller world config below.)
 *   - The per-run metric this fixture DOES show is exactly what
 *     `run_single`'s real return shape supports: candidate-row counts per
 *     split, and a model-scoped mean test score. Candidate-pool size is
 *     compared ACROSS model types for the same world seed (honest,
 *     because `compute_candidate_pool` never takes a model as input); mean
 *     test score is compared ONLY within one model type across seeds
 *     (never across b0 vs b1 — their raw score scales are not
 *     commensurable: `B0Nearest.score = -distance_ratio`,
 *     `B1Weighted.score` is a differently-scaled weighted sum).
 *   - `worldConfigName`/`nWorkers`/`nCustomers`/`nTasks`/`windowDays`/
 *     `detourFactor`/`exposureTopN`/`baselinePolicyEpsilon` values below
 *     are taken VERBATIM from `tests/test_run_single.py::make_world_config`
 *     — a real, already-existing test fixture — not invented here.
 *     `sensitivityParameters` (all seven at level "medium") mirrors that
 *     same test file's own
 *     `test_resolve_experiment_config_feeds_directly_into_run_single`.
 *     `weights` for the b1 model config are `config/model/b1_weights.yaml`
 *     verbatim (the same file Ranking Lab's B1 fixture already uses).
 *   - `worldId` per seed is NOT invented: it was produced by actually
 *     calling the real, unmodified `simulator.world_builder.compute_world_id`
 *     with this exact world config plus the real `config/taxonomy.yaml`/
 *     `config/zones.yaml` content, via the project's own `.venv` — see the
 *     Phase 7 final report for the exact command. It is the genuine
 *     SHA-256-derived id that config file combination would actually
 *     receive.
 *   - `trainCandidateCount`/`valCandidateCount`/`testCandidateCount`/
 *     `meanTestCandidatePoolSize`/`meanTestScore` ARE illustrative — they
 *     were not produced by literally executing `simulator.world_builder.
 *     build_world` (a materially heavier operation than this UI milestone
 *     warrants), but are plausible, internally-consistent values built
 *     from the REAL, deterministic formula each field's docstring cites
 *     (60/20/20 task split; identical candidate counts for b0/b1 runs
 *     sharing a world seed). This distinction — real formula, illustrative
 *     magnitude — is stated once here rather than re-stated at every call
 *     site.
 *   - `trainTaskCount`/`valTaskCount`/`testTaskCount` are EXACT, not
 *     illustrative: `simulator.world_builder.compute_split_assignment`'s
 *     documented 60/20/20-by-task-count split, applied to `nTasks: 30`,
 *     gives `floor(30*0.6)=18` train, `floor(30*0.8)-18=6` val,
 *     `30-24=6` test — deterministic for ANY world seed under this world
 *     config (only WHICH tasks land in which split varies by seed, never
 *     the counts).
 */

const SENSITIVITY_PARAMETERS: SensitivityParameterSetting[] = [
  'worker_density',
  'interaction_sparsity',
  'position_bias_strength',
  'cold_start_proportion',
  'profile_noise',
  'task_description_ambiguity',
  'customer_behavior_heterogeneity',
].map((parameter) => ({ parameter, level: 'medium', allowedLevels: ['low', 'medium', 'high'] }))

export const EXPERIMENT_CONFIGURATION: ExperimentConfiguration = {
  experimentConfigName: 'exp_b0_vs_b1_baseline.yaml',
  worldConfig: {
    worldConfigName: 'baseline_small.yaml',
    worldSeed: 800,
    nWorkers: 15,
    nCustomers: 10,
    nTasks: 30,
    windowDays: 60,
    detourFactor: 1.3,
    exposureTopN: 5,
    baselinePolicyEpsilon: 0.15,
    sensitivityParameters: SENSITIVITY_PARAMETERS,
  },
  modelConfigs: [
    { modelConfigName: 'b0.yaml', modelType: 'b0', modelSeed: 0, featureSet: 'B0' },
    { modelConfigName: 'b1_small.yaml', modelType: 'b1', modelSeed: 0, featureSet: 'B1' },
  ],
  seeds: [800, 801, 802],
  splitStrategy: 'temporal',
}

interface WorldRealization {
  worldSeed: number
  worldId: string
  meanTestCandidatePoolSize: number
}

// worldId values computed by actually calling simulator.world_builder.compute_world_id
// with EXPERIMENT_CONFIGURATION.worldConfig (world_seed overridden per seed below) and
// the real config/taxonomy.yaml + config/zones.yaml content — see module docstring.
const WORLD_REALIZATIONS: WorldRealization[] = [
  { worldSeed: 800, worldId: 'e7e9f928b3c8edae', meanTestCandidatePoolSize: 4.83 },
  { worldSeed: 801, worldId: 'edea1c4a17aa3b61', meanTestCandidatePoolSize: 4.17 },
  { worldSeed: 802, worldId: '0d82266582528c59', meanTestCandidatePoolSize: 5.5 },
]

const TRAIN_TASK_COUNT = 18
const VAL_TASK_COUNT = 6
const TEST_TASK_COUNT = 6

// Model-scoped mean test score per world seed — NOT comparable between b0
// and b1 (see module docstring). b0's scale is -distance_ratio (negative,
// small magnitude); b1's scale is a weighted sum with a category_match
// weight of 2.0 (module docstring: config/model/b1_weights.yaml verbatim).
const MEAN_TEST_SCORE: Record<'b0' | 'b1', Record<number, number>> = {
  b0: { 800: -0.284, 801: -0.312, 802: -0.256 },
  b1: { 800: 1.142, 801: 0.987, 802: 1.276 },
}

function buildRuns(): ExperimentRun[] {
  const runs: ExperimentRun[] = []
  let index = 1
  for (const world of WORLD_REALIZATIONS) {
    for (const modelConfig of EXPERIMENT_CONFIGURATION.modelConfigs) {
      const trainCandidateCount = Math.round(world.meanTestCandidatePoolSize * TRAIN_TASK_COUNT)
      const valCandidateCount = Math.round(world.meanTestCandidatePoolSize * VAL_TASK_COUNT)
      const testCandidateCount = Math.round(world.meanTestCandidatePoolSize * TEST_TASK_COUNT)
      runs.push({
        runId: `run_${String(index).padStart(3, '0')}`,
        worldSeed: world.worldSeed,
        worldId: world.worldId,
        modelConfigName: modelConfig.modelConfigName,
        modelType: modelConfig.modelType,
        modelSeed: modelConfig.modelSeed,
        featureSet: modelConfig.featureSet,
        status: 'completed',
        trainCandidateCount,
        valCandidateCount,
        testCandidateCount,
        meanTestCandidatePoolSize: world.meanTestCandidatePoolSize,
        meanTestScore: MEAN_TEST_SCORE[modelConfig.modelType][world.worldSeed],
      })
      index += 1
    }
  }
  return runs
}

export const EXPERIMENT_LAB_RESULT: ExperimentLabResult = {
  configuration: EXPERIMENT_CONFIGURATION,
  runs: buildRuns(),
  trainTaskCount: TRAIN_TASK_COUNT,
  valTaskCount: VAL_TASK_COUNT,
  testTaskCount: TEST_TASK_COUNT,
}

/**
 * Scope notes the Experiments stage renders verbatim — corrected against
 * the README in the redesign's Phase 1 (the earlier copy still said M3
 * was "not built" and that model_seed would matter "once M3 exists").
 */
export const EXPERIMENT_SCOPE_NOTES = {
  modelSeed:
    'model_seed has no effect on B0/B1 output: both fit() implementations are documented no-ops with weights fixed by config. ' +
    'This fixture covers B0/B1 only — the primary recommender M10HistoryLGBMRanker (which does thread model_seed into LightGBM’s random_state) is not part of it.',
  sweep:
    'experiments/run_sweep.py is a stub (“Implementation deferred to milestone M9”). The planned OFAT sweep would vary one sensitivity parameter at a time, holding the other six at baseline. No sweep has been executed; none is shown.',
  ablation:
    'experiments/run_ablation.py is a stub (“Implementation deferred to milestone M9”). Its two planned ablations (M3-no-text, M3-no-price) are defined against M3, a superseded research-ladder stub. No ablation has been executed; none is shown.',
  illustrative:
    'Per-run candidate counts, mean test pool sizes and mean test scores are illustrative magnitudes built from the real formulas (60/20/20 task split; identical pool sizes for B0/B1 runs sharing a world seed). World ids and split task counts are exact — produced by the real compute_world_id and compute_split_assignment.',
  executedRecord:
    'The executed M8–M24 milestones (README) persist their artifacts under runs/ and are not served by the demo backend. They are summarized as a static, README-derived research record on the Brief — never shown here as run rows.',
} as const
