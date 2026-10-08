import type { ObservableFeatures } from '../lib/types'

/**
 * Plain-language readings of the observable inputs M10 scored for one
 * candidate — a restatement of each served feature value, worded from its
 * definition in features/point_in_time.py. NOT an explanation: M10 is a
 * LightGBM classifier and demo/app.py serves no per-feature contribution,
 * so nothing here says an input raised or lowered the rank. No value is
 * recomputed; each sentence reads one served number.
 */
export interface Signal {
  id: 'category' | 'distance' | 'price' | 'skills' | 'history'
  label: string
  text: string
  /** The served value the phrase reads, for the mono readout (omitted
   * where the phrase already states it exactly). */
  value?: string
}

function percent(x: number): string {
  return `${Math.round(x * 100)}%`
}

/** category_match ∈ {1.0 exact, 0.5 bridge-skill grant, 0.0 mismatch, null when the task has no declared category}. */
function categorySignal(v: number | null): Signal {
  const value = v === null ? 'null' : v.toFixed(1)
  if (v === null) return { id: 'category', label: 'Category', text: 'Request names no category', value }
  if (v >= 1) return { id: 'category', label: 'Category', text: 'Matches the request’s category', value }
  if (v > 0) return { id: 'category', label: 'Category', text: 'Bridge skill for this category', value }
  return { id: 'category', label: 'Category', text: 'Different declared category', value }
}

/** distance_ratio = haversine × detour_factor / service_radius_km. */
function distanceSignal(v: number): Signal {
  // Distances are between zone centroids (config/zones.yaml), so 0 is the same zone.
  const text = v === 0 ? 'Same zone as the request' : `${percent(v)} of their service radius away`
  return { id: 'distance', label: 'Distance', text, value: v.toFixed(3) }
}

/** price_fit = budget_used / declared_price, clipped to [0, 1]; budget_used
 * is the train-split category median when the task states no budget. */
function priceSignal(v: number, budgetStated: boolean): Signal {
  const basis = budgetStated ? 'Budget' : 'Typical category budget'
  const text = v >= 1 ? `${basis} covers their price` : `${basis} covers ${percent(v)} of their price`
  return { id: 'price', label: 'Price', text, value: v.toFixed(3) }
}

/** lexical_overlap = |declared sub-skill tags ∩ request tokens| / |declared tags|. */
function skillsSignal(v: number): Signal {
  const text = v > 0 ? `${percent(v)} named in the request` : 'None named in the request'
  return { id: 'skills', label: 'Sub-skills', text, value: v.toFixed(3) }
}

/** smoothed_reputation (1–5) and completion_rate, each shrunk toward an
 * as_of-filtered prior — so a worker with little history reads near the
 * prior. The view states that once, not per card. */
function historySignal(reputation: number, completion: number | undefined): Signal {
  const text = completion !== undefined ? `${reputation.toFixed(2)} / 5 rating · ${percent(completion)} completion` : `${reputation.toFixed(2)} / 5 rating`
  return { id: 'history', label: 'Track record', text }
}

export function signalsFor(features: ObservableFeatures, budgetStated: boolean): Signal[] {
  return [
    categorySignal(features.categoryMatch),
    distanceSignal(features.distanceRatio),
    priceSignal(features.priceFit, budgetStated),
    skillsSignal(features.lexicalOverlap),
    historySignal(features.smoothedReputation, features.completionRate),
  ]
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
