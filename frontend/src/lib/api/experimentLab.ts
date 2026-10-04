import { EXPERIMENT_LAB_RESULT } from '../mock-data/experimentLab'
import type { ExperimentConfiguration, ExperimentLabResult, ExperimentRun, RankingModelId } from '../types'

/**
 * Mock-backed data seam for Experiment Lab — see lib/mock-data/experimentLab.ts
 * for exactly which backend capabilities this reflects (resolve_experiment_config
 * + run_single, both real) and which it deliberately does not (config_expand,
 * run_sweep, run_ablation — all unimplemented stubs). Structured so a future
 * milestone that actually wires config_expand/run_sweep/run_ablation to a
 * real orchestration layer only needs to change this file's implementation,
 * never its call sites in pages/experiment-lab/.
 */

export interface AggregateStat {
  label: string
  mean: number
  min: number
  max: number
  n: number
}

export function getExperimentLabResult(): ExperimentLabResult {
  return EXPERIMENT_LAB_RESULT
}

export function getExperimentConfiguration(): ExperimentConfiguration {
  return EXPERIMENT_LAB_RESULT.configuration
}

export function getExperimentRuns(): ExperimentRun[] {
  return EXPERIMENT_LAB_RESULT.runs
}

export function getRun(runId: string): ExperimentRun | undefined {
  return EXPERIMENT_LAB_RESULT.runs.find((r) => r.runId === runId)
}

function stat(label: string, values: number[]): AggregateStat {
  return { label, mean: values.reduce((a, b) => a + b, 0) / values.length, min: Math.min(...values), max: Math.max(...values), n: values.length }
}

/** Mean test-split candidate-pool size, aggregated across EVERY run —
 * comparable across model types because candidate-pool computation never
 * depends on which model scores it (see fixture docstring). This is the
 * one metric this screen aggregates across the FULL run set. */
export function getCandidatePoolAggregate(): AggregateStat {
  return stat('Mean test candidate pool size', EXPERIMENT_LAB_RESULT.runs.map((r) => r.meanTestCandidatePoolSize))
}

/** Mean test score, aggregated WITHIN one model type only — never mixed
 * with the other model's runs, because the two models' raw score scales
 * are not commensurable (fixture docstring). */
export function getMeanTestScoreAggregate(modelType: RankingModelId): AggregateStat {
  const values = EXPERIMENT_LAB_RESULT.runs.filter((r) => r.modelType === modelType).map((r) => r.meanTestScore)
  return stat(`Mean test score (${modelType.toUpperCase()})`, values)
}

/** Runs grouped by world seed, in seed order — the natural unit for
 * "repeated experiment" comparison (canonical-architecture.md: "one world
 * config × several model configs × the seed list"). */
export function getRunsBySeed(): { worldSeed: number; runs: ExperimentRun[] }[] {
  const seeds = [...new Set(EXPERIMENT_LAB_RESULT.runs.map((r) => r.worldSeed))].sort((a, b) => a - b)
  return seeds.map((worldSeed) => ({ worldSeed, runs: EXPERIMENT_LAB_RESULT.runs.filter((r) => r.worldSeed === worldSeed) }))
}
