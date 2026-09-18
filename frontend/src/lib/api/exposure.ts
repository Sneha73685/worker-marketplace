import { EXPOSURE_POLICY, MOCK_EXPOSURE_RECORDS } from '../mock-data/exposure'
import { getRankingTask, getRankingTaskList } from './ranking'
import type {
  ExposureCandidate,
  ExposureCounts,
  ExposurePolicyConfig,
  ExposureRates,
  ExposureState,
  ExposureTask,
  PooledExposureMetrics,
  PropensityQuantiles,
  RankingModelId,
} from '../types'

/**
 * Mock-backed data seam for Exposure Observatory — see lib/api/README.md.
 * Pages call these functions rather than importing lib/mock-data/exposure
 * directly. This module only joins and aggregates already-computed
 * fixture records (a real join an endpoint would do server-side); it
 * never re-derives a propensity, never re-runs the exposure policy.
 */

export function getExposurePolicyConfig(): ExposurePolicyConfig {
  return EXPOSURE_POLICY
}

export function getExposureTask(taskId: string, modelId: RankingModelId): ExposureTask | undefined {
  const rankingTask = getRankingTask(taskId)
  if (!rankingTask) return undefined
  const records = MOCK_EXPOSURE_RECORDS.get(taskId)

  const candidates: ExposureCandidate[] = rankingTask.candidates
    .map((c) => {
      // getRankingTask (above) only ever returns a MOCK_RANKING_TASKS entry,
      // where b0/b1 are always both populated (never a live task, whose b1
      // is null) — the non-null assertion reflects that real invariant.
      const modelResult = c[modelId]!
      const record = records?.get(c.workerId)
      return {
        workerId: c.workerId,
        modelScore: modelResult.score,
        modelRank: modelResult.rank,
        modelShown: modelResult.rank <= EXPOSURE_POLICY.topN,
        exposed: Boolean(record),
        exposureRank: record?.exposureRank ?? null,
        propensity: record?.propensity ?? null,
      }
    })
    .sort((a, b) => a.modelRank - b.modelRank)

  return {
    taskId: rankingTask.taskId,
    zoneId: rankingTask.zoneId,
    declaredCategory: rankingTask.declaredCategory,
    urgency: rankingTask.urgency,
    budget: rankingTask.budget,
    modelId,
    policy: EXPOSURE_POLICY,
    candidates,
  }
}

/** The four-way partition (evaluation/exposure_metrics.py) as a single
 * derived state — methodological category, never a value judgment. */
export function exposureState(candidate: ExposureCandidate): ExposureState {
  if (candidate.modelShown && candidate.exposed) return 'model_shown_and_exposed'
  if (candidate.modelShown && !candidate.exposed) return 'model_shown_not_exposed'
  if (!candidate.modelShown && candidate.exposed) return 'exposed_outside_model_shown'
  return 'neither'
}

export const EXPOSURE_STATE_LABEL: Record<ExposureState, string> = {
  model_shown_and_exposed: 'Model-shown, exposed',
  model_shown_not_exposed: 'Model-shown, not exposed',
  exposed_outside_model_shown: 'Exposed outside model-shown',
  neither: 'Neither model-shown nor exposed',
}

function safeRate(numerator: number, denominator: number): number {
  return denominator === 0 ? NaN : numerator / denominator
}

function computeCounts(candidates: ExposureCandidate[]): ExposureCounts {
  let candidateCount = 0
  let modelShownCount = 0
  let exposedCount = 0
  let modelShownAndExposedCount = 0
  let modelShownButUnexposedCount = 0
  let exposedButNotModelShownCount = 0
  let rankDisplacementSum = 0

  for (const c of candidates) {
    candidateCount += 1
    if (c.modelShown) modelShownCount += 1
    if (c.exposed) exposedCount += 1
    if (c.modelShown && c.exposed) modelShownAndExposedCount += 1
    if (c.modelShown && !c.exposed) modelShownButUnexposedCount += 1
    if (!c.modelShown && c.exposed) exposedButNotModelShownCount += 1
    if (c.exposed && c.exposureRank !== null) rankDisplacementSum += Math.abs(c.modelRank - c.exposureRank)
  }

  return {
    candidateCount,
    modelShownCount,
    exposedCount,
    unexposedCount: candidateCount - exposedCount,
    notModelShownCount: candidateCount - modelShownCount,
    modelShownAndExposedCount,
    modelShownButUnexposedCount,
    exposedButNotModelShownCount,
    rankDisplacementSum,
  }
}

function computeRates(counts: ExposureCounts): ExposureRates {
  return {
    exposureRate: safeRate(counts.exposedCount, counts.candidateCount),
    modelShownExposureRate: safeRate(counts.modelShownAndExposedCount, counts.modelShownCount),
    nonModelShownExposureRate: safeRate(counts.exposedButNotModelShownCount, counts.notModelShownCount),
    exposedModelShownFraction: safeRate(counts.modelShownAndExposedCount, counts.exposedCount),
    meanRankDisplacement: safeRate(counts.rankDisplacementSum, counts.exposedCount),
  }
}

export function computeExposureDiagnostics(candidates: ExposureCandidate[]): { counts: ExposureCounts; rates: ExposureRates } {
  const counts = computeCounts(candidates)
  return { counts, rates: computeRates(counts) }
}

/** Linear-interpolation quantile — the same method numpy.quantile defaults
 * to, which evaluation/exposure_metrics.py relies on for its own quantiles. */
function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return NaN
  if (sorted.length === 1) return sorted[0]
  const pos = q * (sorted.length - 1)
  const lo = Math.floor(pos)
  const hi = Math.ceil(pos)
  if (lo === hi) return sorted[lo]
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo)
}

function computeQuantiles(values: number[]): PropensityQuantiles {
  const sorted = [...values].sort((a, b) => a - b)
  const [p01, p05, p25, p50, p75, p95, p99] = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99].map((q) => quantile(sorted, q))
  return { p01, p05, p25, p50, p75, p95, p99 }
}

export function getPooledExposureMetrics(modelId: RankingModelId): PooledExposureMetrics {
  const tasks = getRankingTaskList()
    .map((t) => getExposureTask(t.taskId, modelId))
    .filter((t): t is ExposureTask => t !== undefined)

  const allCandidates = tasks.flatMap((t) => t.candidates)
  const { counts, rates } = computeExposureDiagnostics(allCandidates)
  const exposedPropensities = allCandidates
    .filter((c): c is ExposureCandidate & { propensity: number } => c.exposed && c.propensity !== null)
    .map((c) => c.propensity)

  return {
    taskCount: tasks.length,
    counts,
    rates,
    propensityQuantiles: computeQuantiles(exposedPropensities),
    meanCandidatesPerTask: tasks.length ? counts.candidateCount / tasks.length : NaN,
  }
}
