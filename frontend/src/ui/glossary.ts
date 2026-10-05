/** Notation used across stages, defined once. Wording follows the
 * project's own module docstrings (candidate_filter.py, ips.py, ...). */
export const GLOSSARY = {
  'W(q)': 'The candidate pool for task q: workers eligible using observable data only (joined before the task was posted, category-eligible, and within service radius after the detour factor).',
  'π(w,r|q)': 'Logged propensity: the probability that the logging policy (baseline_v1) exposed worker w at rank r for task q. Recorded when exposure happened; never recomputed by the console.',
  'top-N': 'How many ranked candidates the policy shows. The live demo world uses exposure_top_n from GET /api/world.',
  ε: 'Epsilon: the share of exposure the baseline_v1 epsilon-mixture logging policy spends off its deterministic heuristic ranking.',
  IPS: 'Inverse propensity scoring: Σ I·r/π over N. Reweights supported logged outcomes by inverse exposure propensity.',
  SNIPS: 'Self-normalized IPS: Σ I·r/π over Σ I/π. Normalizes the inverse-propensity weights across supported observations.',
  DR: 'Doubly robust: r̂ + I/π (r − r̂). Combines a reward model with inverse-propensity correction. Booking reward only.',
  ESS: 'Effective sample size under inverse-propensity weighting: (Σw)² / Σw². Not a count of observations.',
  'Δ': 'Policy A minus Policy B on the same logged data, paired by task.',
} as const

export type GlossaryTerm = keyof typeof GLOSSARY
