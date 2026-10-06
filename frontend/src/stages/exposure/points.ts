import type { ExposureCandidate } from '../../lib/types'

export interface TaskPoint {
  id: string
  value: number
}

/** Each exposed candidate's logged propensity, as PropensityDots points. */
export function exposedPropensityPoints(candidates: ExposureCandidate[]): TaskPoint[] {
  return candidates.filter((c) => c.exposed && c.propensity !== null).map((c) => ({ id: c.workerId, value: c.propensity as number }))
}
