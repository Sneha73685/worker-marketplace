import type { LiveWorker, ObservableFeatures } from '../lib/types'

/**
 * Customer-readable facts about how a recommended worker fits a request,
 * each read from one served value (features from GET /api/ranking, the
 * worker's own profile, the request's budget). They describe the worker,
 * not the model: M10 reports no per-feature contributions, so nothing
 * here claims to be the reason for a ranking.
 */
export function fitReasons(features: ObservableFeatures, worker: LiveWorker, budget: number | null, categoryLabel: string | null): string[] {
  const reasons: string[] = []
  // category_match: 1.0 exact, 0.5 bridge skill, null when the request names no category
  if (features.categoryMatch !== null && features.categoryMatch >= 1) reasons.push(categoryLabel ? `Offers ${categoryLabel.toLowerCase()}` : 'Offers this service')
  else if (features.categoryMatch !== null && features.categoryMatch > 0) reasons.push('Has related skills for this job')
  // distance_ratio: share of the worker's own service radius (0 = same area)
  if (features.distanceRatio === 0) reasons.push('Based in your area')
  else if (features.distanceRatio <= 0.5) reasons.push('Close to you')
  else reasons.push('Covers your area')
  if (budget !== null && worker.declaredPrice !== null && worker.declaredPrice <= budget) reasons.push('Within your budget')
  if (worker.verificationFlag) reasons.push('Verified profile')
  if (worker.yearsExperience >= 5) reasons.push(`${worker.yearsExperience} years’ experience`)
  return reasons.slice(0, 3)
}

/** "worker_000017" → "Worker 17" — a readable form of the real ID, never a name. */
export function workerDisplayName(workerId: string): string {
  const n = Number(workerId.replace(/^\D+/, ''))
  return Number.isFinite(n) && n > 0 ? `Worker ${n}` : workerId
}

/** "appliance_microwave" → "Appliance microwave" — the declared tag, de-snake-cased. */
export function tagLabel(tag: string): string {
  const words = tag.split('_').join(' ')
  return words.charAt(0).toUpperCase() + words.slice(1)
}
