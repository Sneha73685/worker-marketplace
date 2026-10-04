import { getObservedInteraction } from '../mock-data/behavior'
import { getExposureTask } from './exposure'
import { getRankingTaskList } from './ranking'
import type {
  BehaviorCandidate,
  BehaviorTask,
  FunnelCounts,
  FunnelRates,
  PooledBehaviorMetrics,
  RankingModelId,
  RatingDistribution,
} from '../types'

/**
 * Mock-backed data seam for Behavior Lab — see lib/api/README.md. Builds
 * its candidate population by filtering Exposure Observatory's own
 * `getExposureTask` output to `exposed === true` — never a second,
 * independently-derived exposure population — and layers each worker's
 * observed interaction (lib/mock-data/behavior.ts) on top. This module
 * computes no behavior, no propensity, no ranking: it joins and
 * aggregates already-real records, the same "renderer, not an estimator"
 * boundary every prior lib/api module in this app keeps.
 */

export function getBehaviorTask(taskId: string, modelId: RankingModelId): BehaviorTask | undefined {
  const exposureTask = getExposureTask(taskId, modelId)
  if (!exposureTask) return undefined

  const candidates: BehaviorCandidate[] = exposureTask.candidates
    .filter((c) => c.exposed && c.exposureRank !== null && c.propensity !== null)
    .map((c) => ({
      workerId: c.workerId,
      modelRank: c.modelRank,
      modelShown: c.modelShown,
      exposureRank: c.exposureRank as number,
      propensity: c.propensity as number,
      interaction: getObservedInteraction(taskId, c.workerId),
    }))
    .sort((a, b) => a.exposureRank - b.exposureRank)

  return {
    taskId: exposureTask.taskId,
    zoneId: exposureTask.zoneId,
    declaredCategory: exposureTask.declaredCategory,
    urgency: exposureTask.urgency,
    budget: exposureTask.budget,
    modelId,
    policy: exposureTask.policy,
    candidates,
  }
}

function safeRate(numerator: number, denominator: number): number {
  return denominator === 0 ? NaN : numerator / denominator
}

/** evaluation/funnel_metrics.py's own counting loop, verbatim: a null
 * interaction contributes to exposedCount only; funnelDepth thresholds
 * are cumulative (reaching depth d counts at every stage <= d). */
export function computeFunnelCounts(candidates: BehaviorCandidate[]): FunnelCounts {
  let exposedCount = 0
  let viewedCount = 0
  let contactedCount = 0
  let bookedCount = 0
  let completedCount = 0
  let completedRatingCount = 0
  let ratingSum = 0

  for (const c of candidates) {
    exposedCount += 1
    const interaction = c.interaction
    if (!interaction) continue
    if (interaction.funnelDepth >= 1) viewedCount += 1
    if (interaction.funnelDepth >= 2) contactedCount += 1
    if (interaction.funnelDepth >= 3) bookedCount += 1
    if (interaction.funnelDepth >= 4) completedCount += 1
    if (interaction.rating !== null) {
      completedRatingCount += 1
      ratingSum += interaction.rating
    }
  }

  return { exposedCount, viewedCount, contactedCount, bookedCount, completedCount, completedRatingCount, ratingSum }
}

export function computeFunnelRates(counts: FunnelCounts): FunnelRates {
  return {
    viewRateOverExposed: safeRate(counts.viewedCount, counts.exposedCount),
    contactRateAmongViewed: safeRate(counts.contactedCount, counts.viewedCount),
    contactRateOverExposed: safeRate(counts.contactedCount, counts.exposedCount),
    bookingRateAmongContacted: safeRate(counts.bookedCount, counts.contactedCount),
    bookingRateOverExposed: safeRate(counts.bookedCount, counts.exposedCount),
    completionRateAmongBooked: safeRate(counts.completedCount, counts.bookedCount),
    completionRateOverExposed: safeRate(counts.completedCount, counts.exposedCount),
    meanRating: safeRate(counts.ratingSum, counts.completedRatingCount),
  }
}

export function computeFunnelDiagnostics(candidates: BehaviorCandidate[]): { counts: FunnelCounts; rates: FunnelRates } {
  const counts = computeFunnelCounts(candidates)
  return { counts, rates: computeFunnelRates(counts) }
}

export function computeRatingDistribution(candidates: BehaviorCandidate[]): RatingDistribution {
  const distribution: RatingDistribution = { 1: 0, 2: 0, 3: 0, 4: 0, 5: 0 }
  for (const c of candidates) {
    const rating = c.interaction?.rating
    if (rating === null || rating === undefined) continue
    if (rating >= 1 && rating <= 5) distribution[rating as 1 | 2 | 3 | 4 | 5] += 1
  }
  return distribution
}

function mergeDistributions(a: RatingDistribution, b: RatingDistribution): RatingDistribution {
  return { 1: a[1] + b[1], 2: a[2] + b[2], 3: a[3] + b[3], 4: a[4] + b[4], 5: a[5] + b[5] }
}

export function getPooledBehaviorMetrics(modelId: RankingModelId): PooledBehaviorMetrics {
  const tasks = getRankingTaskList()
    .map((t) => getBehaviorTask(t.taskId, modelId))
    .filter((t): t is BehaviorTask => t !== undefined)

  const allCandidates = tasks.flatMap((t) => t.candidates)
  const { counts, rates } = computeFunnelDiagnostics(allCandidates)
  const ratingDistribution = tasks.reduce(
    (acc, t) => mergeDistributions(acc, computeRatingDistribution(t.candidates)),
    { 1: 0, 2: 0, 3: 0, 4: 0, 5: 0 } as RatingDistribution,
  )

  return { taskCount: tasks.length, counts, rates, ratingDistribution }
}
