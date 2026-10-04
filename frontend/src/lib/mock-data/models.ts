import type { ModelInfo, RankingModelId } from '../types'

/**
 * Model roster. Feature counts and status mirror the actual project
 * state (models/b0_nearest.py, models/b1_weighted.py implemented;
 * m2/m3/m4 not yet built) — these are facts about the repository, not
 * mock values. No accuracy/quality metric is included here: the harness
 * that would produce one (evaluation/) is not implemented yet, and this
 * page must not fabricate one.
 */
export const MOCK_MODELS: ModelInfo[] = [
  {
    modelId: 'b0',
    name: 'B0 — Nearest',
    shortLabel: 'B0',
    featureCount: 1,
    featureSummary: 'distance_ratio',
    status: 'implemented',
  },
  {
    modelId: 'b1',
    name: 'B1 — Weighted',
    shortLabel: 'B1',
    featureCount: 7,
    featureSummary: 'observable signals',
    status: 'implemented',
  },
  {
    modelId: 'm2',
    name: 'M2 — Semantic',
    shortLabel: 'M2',
    featureCount: 8,
    featureSummary: 'text + observable signals',
    status: 'not_built',
  },
  {
    modelId: 'm3',
    name: 'M3 — Learned hybrid',
    shortLabel: 'M3',
    featureCount: 14,
    featureSummary: 'LightGBM LambdaRank',
    status: 'not_built',
  },
  {
    modelId: 'm4',
    name: 'M4 — Conditional debiased',
    shortLabel: 'M4',
    featureCount: 14,
    featureSummary: 'propensity-weighted',
    status: 'not_built',
  },
]

/**
 * The {value, label} shape every model-select control across the console
 * (Exposure Observatory, Behavior Lab, Policy Evaluation, Statistical
 * Inference) needs — derived from `MOCK_MODELS` rather than re-typed
 * per page, so a label can never drift between screens. Only b0/b1: the
 * only two `RankingModelId`s any orchestration in this console actually
 * supports (`experiments.run_single`'s `_SUPPORTED_MODEL_TYPES`).
 */
export const RANKING_MODEL_OPTIONS: { value: RankingModelId; label: string }[] = (['b0', 'b1'] as const).map((modelId) => ({
  value: modelId,
  label: MOCK_MODELS.find((m) => m.modelId === modelId)!.name,
}))
