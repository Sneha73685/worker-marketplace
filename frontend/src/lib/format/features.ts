/**
 * Display formatting for the observable feature vector, keyed by the
 * backend's own snake_case feature names (FEATURE_SETS in
 * features/feature_sets.py). Values are shown as served — transformed only
 * for a human-readable hint (log1p years), never altered.
 */
export function formatFeatureValue(name: string, value: number | boolean | null | undefined): { text: string; hint?: string } {
  if (value === undefined) return { text: '—', hint: 'not returned for this candidate' }
  if (value === null) {
    return name === 'category_match' ? { text: 'null', hint: 'task category not declared (genuine NaN, not 0)' } : { text: 'null' }
  }
  if (typeof value === 'boolean') return { text: value ? 'true' : 'false', hint: value ? 'verified' : 'unverified' }
  if (name === 'verification_flag') return { text: String(value), hint: value === 1 ? 'verified' : 'unverified' }
  if (name === 'years_experience') {
    const years = Math.round(Math.expm1(value))
    return { text: value.toFixed(3), hint: `log1p of ${years} year${years === 1 ? '' : 's'}` }
  }
  if (name === 'smoothed_reputation') return { text: value.toFixed(3) }
  return { text: value.toFixed(3) }
}

/** ObservableFeatures (camelCase UI type) → backend snake_case name. */
export const FEATURE_KEY_TO_NAME = {
  distanceRatio: 'distance_ratio',
  categoryMatch: 'category_match',
  lexicalOverlap: 'lexical_overlap',
  yearsExperience: 'years_experience',
  priceFit: 'price_fit',
  verificationFlag: 'verification_flag',
  smoothedReputation: 'smoothed_reputation',
  completionRate: 'completion_rate',
  contactBookingConversion: 'contact_booking_conversion',
} as const

export type FeatureKey = keyof typeof FEATURE_KEY_TO_NAME
