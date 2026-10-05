import type { BehaviorCandidate, Category, Zone } from '../types'

/** Linear-interpolation quantile (numpy.quantile's default method) — the
 * one quantile implementation in the frontend. */
export function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return NaN
  if (sorted.length === 1) return sorted[0]
  const pos = q * (sorted.length - 1)
  const lo = Math.floor(pos)
  const hi = Math.ceil(pos)
  return lo === hi ? sorted[lo] : sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo)
}

/** Min / median / max of a small set of actual values — what a handful of
 * propensities can honestly support (never labeled as p01/p99). */
export function minMedianMax(values: number[]): { min: number; median: number; max: number; n: number } {
  const sorted = [...values].sort((a, b) => a - b)
  return { min: sorted[0] ?? NaN, median: quantile(sorted, 0.5), max: sorted[sorted.length - 1] ?? NaN, n: sorted.length }
}

export function zoneName(zones: Zone[], zoneId: string): string {
  return zones.find((z) => z.zoneId === zoneId)?.name ?? zoneId
}

export function categoryLabel(categories: Category[], categoryId: string | null): string | null {
  if (!categoryId) return null
  return categories.find((c) => c.categoryId === categoryId)?.label ?? categoryId
}

/** One worker's observed terminal funnel state — the single label source
 * for every Behavior surface (previously written twice). */
export function terminalStage(candidate: BehaviorCandidate): string {
  const interaction = candidate.interaction
  if (!interaction) return 'No observed interaction'
  switch (interaction.funnelDepth) {
    case 4:
      return interaction.rating !== null ? `Completed, rated ${interaction.rating}` : 'Completed, no rating'
    case 3:
      return interaction.bookingOutcome === 'not_completed' ? 'Booked, not completed' : 'Booked'
    case 2:
      return 'Contacted'
    case 1:
      return 'Viewed'
    default:
      return 'Impression only'
  }
}

/** "Nearest valid fixture choice" for a carried task that a fixture stage
 * does not contain: same declared category, else same zone, else the first
 * fixture task. Returns the reason so the UI can state it. */
export function nearestFixtureTask<T extends { taskId: string; declaredCategory: string | null; zoneId: string }>(
  fixtures: T[],
  carried: { declaredCategory?: string | null; zoneId?: string } | null,
): { task: T; reason: string } | null {
  if (fixtures.length === 0) return null
  if (carried?.declaredCategory) {
    const match = fixtures.find((t) => t.declaredCategory === carried.declaredCategory)
    if (match) return { task: match, reason: `same declared category (${carried.declaredCategory})` }
  }
  if (carried?.zoneId) {
    const match = fixtures.find((t) => t.zoneId === carried.zoneId)
    if (match) return { task: match, reason: `same zone (${carried.zoneId})` }
  }
  return { task: fixtures[0], reason: 'no fixture task shares its category or zone; first fixture task' }
}
