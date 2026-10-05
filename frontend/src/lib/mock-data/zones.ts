import type { Zone } from '../types'

/**
 * Static reference copy of config/zones.yaml (zone_id, name, density_tier)
 * — the committed config the simulator and candidate filter read. Copied
 * verbatim so live zone ids from demo/app.py can be shown with their
 * names; the backend serves no zone endpoint. Lat/long centroids are
 * deliberately omitted: the console never draws a map (zones are
 * hand-picked centroids compared by haversine distance, not geography).
 * The six Ranking/Exposure/Behavior fixture tasks use three of these.
 */
export const MOCK_ZONES: Zone[] = [
  { zoneId: 'indiranagar', name: 'Indiranagar', densityTier: 'high' },
  { zoneId: 'koramangala', name: 'Koramangala', densityTier: 'high' },
  { zoneId: 'jayanagar', name: 'Jayanagar', densityTier: 'high' },
  { zoneId: 'malleswaram', name: 'Malleswaram', densityTier: 'high' },
  { zoneId: 'basavanagudi', name: 'Basavanagudi', densityTier: 'high' },
  { zoneId: 'rajajinagar', name: 'Rajajinagar', densityTier: 'high' },
  { zoneId: 'hsr_layout', name: 'HSR Layout', densityTier: 'medium' },
  { zoneId: 'btm_layout', name: 'BTM Layout', densityTier: 'medium' },
  { zoneId: 'jp_nagar', name: 'JP Nagar', densityTier: 'medium' },
  { zoneId: 'marathahalli', name: 'Marathahalli', densityTier: 'medium' },
  { zoneId: 'vijayanagar', name: 'Vijayanagar', densityTier: 'medium' },
  { zoneId: 'rt_nagar', name: 'RT Nagar', densityTier: 'medium' },
  { zoneId: 'banashankari', name: 'Banashankari', densityTier: 'medium' },
  { zoneId: 'hebbal', name: 'Hebbal', densityTier: 'medium' },
  { zoneId: 'whitefield', name: 'Whitefield', densityTier: 'low' },
  { zoneId: 'electronic_city', name: 'Electronic City', densityTier: 'low' },
  { zoneId: 'sarjapur_road', name: 'Sarjapur Road', densityTier: 'low' },
  { zoneId: 'yelahanka', name: 'Yelahanka', densityTier: 'low' },
]
