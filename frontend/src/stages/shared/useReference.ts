import { loadTaxonomy, loadZoneReference } from '../../lib/api'
import type { Category, Zone } from '../../lib/types'

/** Static reference data (config/zones.yaml, config/taxonomy.yaml copies) —
 * synchronous, so read directly rather than through a loading path. */
export function useReference(): { zones: Zone[]; categories: Category[] } {
  return { zones: loadZoneReference().data ?? [], categories: loadTaxonomy().data ?? [] }
}
