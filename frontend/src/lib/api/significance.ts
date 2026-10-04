import {
  IPS_COMPARISON_B1_VS_B0,
  IPS_TASK_ROWS_B1_VS_B0,
  SNIPS_COMPARISON_B1_VS_B0,
  SNIPS_TASK_ROWS_B1_VS_B0,
  DR_COMPARISON_B1_VS_B0,
  DR_TASK_ROWS_B1_VS_B0,
  SIGNIFICANCE_LOGGING_POLICY_ID,
  SIGNIFICANCE_REWARD_KIND,
} from '../mock-data/significance'
import { getPolicyEvaluationResult } from './policyEvaluation'
import type {
  ComparisonEstimator,
  PolicyComparisonResult,
  TaskComparisonRow,
  SnipsTaskComparisonRow,
  RankingModelId,
} from '../types'

/**
 * Mock-backed data seam for Statistical Inference — see
 * lib/mock-data/significance.ts for how every number here was produced
 * (calling the real `evaluation.significance.compare_ips`/
 * `compare_snips`/`compare_dr` directly, not a reimplementation). Only
 * ONE comparison exists as a fixture — B1 vs B0, booking reward,
 * logging policy baseline_v1 — matching this milestone's "at minimum
 * support B1 vs B0" scope; `getPolicyComparison`'s `swapped` parameter
 * covers the B0-vs-B1 direction by EXACT negation (module-level
 * function below), never a second bootstrap run. The (estimator,
 * modelAId, modelBId) parameter shape is kept general on purpose so a
 * future milestone extending beyond {b0, b1} or beyond booking is a
 * narrow addition, not a rebuild.
 */

export { SIGNIFICANCE_LOGGING_POLICY_ID, SIGNIFICANCE_REWARD_KIND }

function negateSignificance(sig: PolicyComparisonResult['significance']): PolicyComparisonResult['significance'] {
  return {
    ...sig,
    estimate: -sig.estimate,
    confidenceIntervalLow: -sig.confidenceIntervalHigh,
    confidenceIntervalHigh: -sig.confidenceIntervalLow,
  }
}

/** Swapping Policy A/B negates the point estimate, every bootstrap
 * replicate, and the CI bounds — EXACTLY, because a paired bootstrap
 * replicate is a resampled mean/ratio-difference over the SAME task
 * indices for both directions (evaluation/significance.py module
 * docstring section 3/4). This is not an approximation: it is the
 * identical arithmetic the backend would produce calling compare_ips(B0,
 * B1) instead of compare_ips(B1, B0) — verified directly against the
 * real function during fixture generation (see
 * lib/mock-data/significance.ts's docstring). */
function swapComparison(result: PolicyComparisonResult): PolicyComparisonResult {
  return {
    policyAName: result.policyBName,
    policyBName: result.policyAName,
    metric: result.metric,
    estimate: -result.estimate,
    significance: negateSignificance(result.significance),
    replicates: result.replicates.map((r) => (r === null ? null : -r)),
  }
}

function swapTaskRows(rows: TaskComparisonRow[]): TaskComparisonRow[] {
  return rows.map((r) => ({
    taskId: r.taskId,
    aContribution: r.bContribution,
    bContribution: r.aContribution,
    difference: r.difference === null ? null : -r.difference,
    included: r.included,
    aSupported: r.bSupported,
    bSupported: r.aSupported,
    aRewardUndefined: r.bRewardUndefined,
    bRewardUndefined: r.aRewardUndefined,
  }))
}

function swapSnipsTaskRows(rows: SnipsTaskComparisonRow[]): SnipsTaskComparisonRow[] {
  return rows.map((r) => ({
    taskId: r.taskId,
    aNumerator: r.bNumerator,
    aWeight: r.bWeight,
    bNumerator: r.aNumerator,
    bWeight: r.aWeight,
    included: r.included,
    aSupported: r.bSupported,
    bSupported: r.aSupported,
  }))
}

/** `swapped=false` → Policy A=B1, Policy B=B0 (the fixture's canonical,
 * backend-verified direction). `swapped=true` → Policy A=B0, Policy
 * B=B1, produced by exact negation (see `swapComparison` above) — never
 * a second bootstrap. Only IPS/SNIPS/DR × {B1 vs B0} exists as a
 * fixture this milestone (booking reward only — DR is booking-only by
 * the existing backend constraint, and extending IPS/SNIPS to
 * completion/rating here would need three more verified bootstrap
 * fixtures for a comparison the milestone doesn't require). */
export function getPolicyComparison(estimator: ComparisonEstimator, swapped: boolean): PolicyComparisonResult {
  const canonical =
    estimator === 'ips' ? IPS_COMPARISON_B1_VS_B0 : estimator === 'snips' ? SNIPS_COMPARISON_B1_VS_B0 : DR_COMPARISON_B1_VS_B0
  return swapped ? swapComparison(canonical) : canonical
}

export function getIpsTaskRows(swapped: boolean): TaskComparisonRow[] {
  return swapped ? swapTaskRows(IPS_TASK_ROWS_B1_VS_B0) : IPS_TASK_ROWS_B1_VS_B0
}

export function getDrTaskRows(swapped: boolean): TaskComparisonRow[] {
  return swapped ? swapTaskRows(DR_TASK_ROWS_B1_VS_B0) : DR_TASK_ROWS_B1_VS_B0
}

export function getSnipsTaskRows(swapped: boolean): SnipsTaskComparisonRow[] {
  return swapped ? swapSnipsTaskRows(SNIPS_TASK_ROWS_B1_VS_B0) : SNIPS_TASK_ROWS_B1_VS_B0
}

export interface PolicySupportContext {
  modelId: RankingModelId
  modelName: string
  evaluatedCount: number
  supportedCount: number
  effectiveSampleSize: number
  lowestSupportedPropensity: number | null
}

/** Per-policy evidence context (module docstring: "your uncertainty
 * estimate depends on the evidence available in the logged data") —
 * sourced from each policy's OWN, already-computed, already-verified
 * Policy Evaluation result (Phase 5), never a new computation. ESS and
 * lowest propensity are diagnostics over ONE policy's supported tasks,
 * not the paired/aligned population `SignificanceEstimate.nTasks`
 * describes (that field is shown separately, next to the comparison). */
export function getPolicySupportContext(estimator: ComparisonEstimator, modelId: RankingModelId): PolicySupportContext {
  const result = getPolicyEvaluationResult(modelId, 'booking')
  const source = estimator === 'ips' ? result.ips : estimator === 'snips' ? result.snips : result.dr
  const propensities = result.ips.taskEstimates
    .filter((t) => t.supported && t.propensity !== null)
    .map((t) => t.propensity as number)
  return {
    modelId,
    modelName: result.targetPolicyName,
    evaluatedCount: source?.evaluatedCount ?? result.ips.evaluatedCount,
    supportedCount: source?.supportedCount ?? result.ips.supportedCount,
    effectiveSampleSize: source?.effectiveSampleSize ?? Number.NaN,
    lowestSupportedPropensity: propensities.length ? Math.min(...propensities) : null,
  }
}
