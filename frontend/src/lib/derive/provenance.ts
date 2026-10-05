import type { ResourceStatus } from '../api'

/**
 * Provenance for a LIVE-configured panel from its resource state:
 * before the first response → CONNECTING; success → LIVE; failure →
 * UNAVAILABLE. Never LIVE merely because the route is a live one.
 */
export function liveProvenance(status: ResourceStatus): 'connecting' | 'live' | 'unavailable' {
  return status === 'ready' ? 'live' : status === 'error' ? 'unavailable' : 'connecting'
}
