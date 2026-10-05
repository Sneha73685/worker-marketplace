import type { ExposureState } from '../lib/types'
import type { TagState } from '../ui/StateTag'

/** Non-component exports shared by instruments (kept apart so component
 * modules stay Fast-Refresh friendly). */

export function ladderRowDomId(ladderId: string, workerId: string) {
  return `${ladderId}-row-${workerId}`
}

export const EXPOSURE_STATES: ExposureState[] = ['model_shown_and_exposed', 'model_shown_not_exposed', 'exposed_outside_model_shown', 'neither']

export function poolSizeCounts(sizes: number[]): { size: number; count: number }[] {
  const max = Math.max(0, ...sizes)
  return Array.from({ length: max + 1 }, (_, size) => ({ size, count: sizes.filter((s) => s === size).length }))
}

export const BIN_COUNT = 40

export interface Bin {
  lo: number
  hi: number
  count: number
}

export function binReplicates(valid: number[], domainMin: number, domainMax: number): Bin[] {
  const span = domainMax - domainMin || 1
  const bins: Bin[] = Array.from({ length: BIN_COUNT }, (_, i) => ({ lo: domainMin + (i * span) / BIN_COUNT, hi: domainMin + ((i + 1) * span) / BIN_COUNT, count: 0 }))
  for (const v of valid) bins[Math.min(BIN_COUNT - 1, Math.max(0, Math.floor(((v - domainMin) / span) * BIN_COUNT)))].count += 1
  return bins
}

export function bootstrapDomain(valid: number[], estimate: number, ciLow: number, ciHigh: number): [number, number] {
  const lo = Math.min(...valid, ciLow, estimate, 0)
  const hi = Math.max(...valid, ciHigh, estimate, 0)
  const pad = (hi - lo || 1) * 0.04
  return [lo - pad, hi + pad]
}

export type SupportState = 'supported' | 'reward_undefined' | 'unsupported' | 'no_target'

export const SUPPORT_LABEL: Record<SupportState, string> = {
  supported: 'Supported, reward observed',
  reward_undefined: 'Supported, reward undefined',
  unsupported: 'Unsupported',
  no_target: 'No target action',
}

export const SUPPORT_TAG: Record<SupportState, TagState> = {
  supported: 'included',
  reward_undefined: 'undefined',
  unsupported: 'excluded',
  no_target: 'neutral',
}
