import type { ModelInfo, RankingModelId } from '../types'

/**
 * Model lineage — facts about the repository, not mock values, taken from
 * the project README's "Recommender" section (the authoritative source)
 * and checked against models/:
 *
 *   B0 → B1 → booking-reward models → M10_HISTORY → M10HistoryLGBMRanker
 *
 * `M10HistoryLGBMRanker` is the project's selected demo recommender — what
 * demo/app.py fits and serves, and what the M17–M24 evaluation chain is
 * built around. The README is explicit that this is a statement about
 * implementation progression, not a claim of universal optimality.
 *
 * `m2_a.py`, `m2_b.py`, `m3_lightgbm.py`, `m4_debiased.py` are deferred
 * stubs the README describes as placeholders for canonical-architecture.md's
 * original M2/M3/M4 ladder that the project's actual progression (M8–M24)
 * "superseded rather than pursued in that original order". They are
 * therefore `superseded`, never "not built yet" (which would imply they
 * are still planned) and never `implemented`.
 *
 * No accuracy/quality metric is included: none is served by the demo
 * backend, and this file must not fabricate one.
 */
export const MODEL_LINEAGE: ModelInfo[] = [
  {
    modelId: 'b0',
    name: 'B0 — Nearest',
    shortLabel: 'B0',
    featureCount: 1,
    featureSummary: 'distance_ratio only; zero-parameter nearest-first baseline',
    lifecycle: 'implemented',
    role: 'baseline',
    sourceRef: 'models/b0_nearest.py',
  },
  {
    modelId: 'b1',
    name: 'B1 — Weighted',
    shortLabel: 'B1',
    featureCount: 7,
    featureSummary: 'fixed, hand-set linear weights over seven observable features',
    lifecycle: 'implemented',
    sourceRef: 'models/b1_weighted.py, config/model/b1_weights.yaml',
  },
  {
    modelId: 'booking_reward',
    name: 'Booking-reward models',
    shortLabel: 'BR',
    featureSummary: 'logistic-regression booking-probability models trained on exposure-selected, reward-labeled data',
    lifecycle: 'implemented',
    sourceRef: 'models/reward_booking.py, models/naive_booking_ranker.py',
  },
  {
    modelId: 'm10_history',
    name: 'M10_HISTORY feature set',
    shortLabel: 'M10_HISTORY',
    featureCount: 9,
    featureSummary: "B1's seven features + completion_rate + contact_booking_conversion — the strongest variant of a feature-group ablation over the booking-reward family",
    lifecycle: 'implemented',
    sourceRef: 'features/feature_sets.py',
  },
  {
    modelId: 'm10_history_lgbm',
    name: 'M10HistoryLGBMRanker',
    shortLabel: 'M10',
    featureCount: 9,
    featureSummary: 'LGBMClassifier on the M10_HISTORY feature set; scores raw P(booking=1)',
    lifecycle: 'implemented',
    role: 'primary',
    sourceRef: 'models/m10_history_lgbm_ranker.py',
  },
]

/** Deferred research-ladder stubs the README says were superseded. */
export const SUPERSEDED_STUBS: ModelInfo[] = [
  { modelId: 'm2_a', name: 'M2-A', shortLabel: 'M2-A', featureSummary: 'deferred stub', lifecycle: 'superseded', sourceRef: 'models/m2_a.py' },
  { modelId: 'm2_b', name: 'M2-B', shortLabel: 'M2-B', featureSummary: 'deferred stub', lifecycle: 'superseded', sourceRef: 'models/m2_b.py' },
  { modelId: 'm3', name: 'M3', shortLabel: 'M3', featureSummary: 'deferred stub', lifecycle: 'superseded', sourceRef: 'models/m3_lightgbm.py' },
  { modelId: 'm4', name: 'M4', shortLabel: 'M4', featureSummary: 'deferred stub', lifecycle: 'superseded', sourceRef: 'models/m4_debiased.py' },
]

/** The primary recommender's display identity, in one place. */
export const PRIMARY_MODEL = MODEL_LINEAGE.find((m) => m.role === 'primary')!

/** The nine M10_HISTORY features, in the order models/feature_sets.py and
 * GET /api/world's `feature_names` list them. Used only as a fallback label
 * list when the live backend is unreachable — the live list always wins. */
export const M10_HISTORY_FEATURES = [
  'distance_ratio',
  'category_match',
  'lexical_overlap',
  'years_experience',
  'price_fit',
  'verification_flag',
  'smoothed_reputation',
  'completion_rate',
  'contact_booking_conversion',
] as const

/**
 * The {value, label} options every fixture-stage model control renders.
 * Only b0/b1: the fixture stages (Exposure, Behavior, Evaluation, Inference,
 * Experiments) were authored over B0/B1 only, and the frozen backend serves
 * no exposure/behavior/evaluation data for M10.
 */
export const RANKING_MODEL_OPTIONS: { value: RankingModelId; label: string }[] = (['b0', 'b1'] as const).map((modelId) => ({
  value: modelId,
  label: MODEL_LINEAGE.find((m) => m.modelId === modelId)!.name,
}))
