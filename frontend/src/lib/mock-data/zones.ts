import type { Zone } from '../types'

/**
 * Subset of config/zones.yaml — real Bengaluru zone names and density
 * tiers from the project's static zone config, reproduced here as typed
 * mock data (not read from the YAML file: the frontend does not import
 * config/, see lib/api/README for the boundary rule).
 */
export const MOCK_ZONES: Zone[] = [
  { zoneId: 'indiranagar', name: 'Indiranagar', densityTier: 'high' },
  { zoneId: 'koramangala', name: 'Koramangala', densityTier: 'high' },
  { zoneId: 'hsr_layout', name: 'HSR Layout', densityTier: 'medium' },
]
