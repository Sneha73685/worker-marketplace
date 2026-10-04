import { getObservedInteraction } from '../mock-data/behavior'
import { getRewardModelPrediction } from '../mock-data/policyEvaluation'
import { getExposureTask } from './exposure'
import { getRankingTaskList } from './ranking'
import type {
  DREstimate,
  ExposureCandidate,
  ExposureTask,
  IPSEstimate,
  ObservedInteraction,
  PolicyEvaluationResult,
  RankingModelId,
  RewardKind,
  SNIPSEstimate,
  TargetAction,
  TaskDREstimate,
  TaskIPSEstimate,
} from '../types'

/**
 * Mock-backed data seam for Policy Evaluation — see lib/api/README.md.
 * This module is a line-for-line port of evaluation/ips.py's and
 * evaluation/dr.py's actual arithmetic (per-task contribution rules,
 * pooling, normalization) applied to already-real fixture facts (model
 * rank from lib/api/ranking.ts, exposure/propensity from
 * lib/api/exposure.ts, observed interactions from lib/mock-data/behavior.ts,
 * r̂ from lib/mock-data/policyEvaluation.ts). It is a renderer of the
 * research pipeline's own formulas, not a second implementation invented
 * independently — every branch below is commented with the exact
 * evaluation/ips.py or evaluation/dr.py function it mirrors, and the
 * result was hand-verified against those formulas before this file was
 * written (see the Phase 5 final report).
 *
 * ONLY model_top1_at_rank1 is exposed this milestone — evaluation/ips.py's
 * `model_rank_at_target_rank(k, j)` factory is general, but building a
 * target-rank selector UI for k/j beyond (1,1) would be exactly the
 * "elaborate policy-builder" the milestone brief warns against. The
 * target-action logic below still takes `modelRank`/`targetRank`
 * parameters internally so extending it later is a narrow, not a
 * structural, change.
 */

export const DEFAULT_PROPENSITY_FLOOR = 0.01
export const DEFAULT_INVERSE_PROPENSITY_CEILING = 100.0

export const REWARD_KIND_LABEL: Record<RewardKind, string> = {
  booking: 'Booking',
  completion: 'Completion',
  rating: 'Rating',
}

function safeRate(numerator: number, denominator: number): number {
  return denominator === 0 ? NaN : numerator / denominator
}

/** evaluation/ips.py's `extract_reward` — reads only funnel_depth/
 * booking_outcome/rating, never hidden state. Returns null (never 0) when
 * genuinely undefined for this reward_kind. */
function extractReward(interaction: ObservedInteraction | null, rewardKind: RewardKind): number | null {
  if (!interaction) return null
  if (rewardKind === 'booking') return interaction.funnelDepth >= 3 ? 1 : 0
  if (rewardKind === 'completion') return interaction.funnelDepth >= 4 ? 1 : 0
  // rating: defined only for a rated, completed booking.
  if (interaction.bookingOutcome !== 'completed' || interaction.rating === null) return null
  return interaction.rating
}

/** evaluation/ips.py's `model_rank_at_target_rank(model_rank,
 * target_rank)(task_record)` — reads only modelRank/workerId, called
 * before any exposure/interaction/reward data is consulted. */
function targetActionFor(task: ExposureTask, modelRank: number, targetRank: number): TargetAction | null {
  const candidate = task.candidates.find((c) => c.modelRank === modelRank)
  return candidate ? { workerId: candidate.workerId, targetRank } : null
}

function findCandidate(task: ExposureTask, workerId: string): ExposureCandidate {
  const candidate = task.candidates.find((c) => c.workerId === workerId)
  if (!candidate) throw new Error(`policyEvaluation: task ${task.taskId} has no candidate ${workerId}`)
  return candidate
}

/** evaluation/ips.py's `compute_task_ips` — the per-task IPS/SNIPS estimand. */
function computeTaskIPS(task: ExposureTask, rewardKind: RewardKind): TaskIPSEstimate {
  const targetAction = targetActionFor(task, 1, 1)
  if (!targetAction) {
    return {
      taskId: task.taskId, policyId: task.policy.policyId, targetAction: null, supported: false,
      reward: null, propensity: null, weight: null, weightedReward: null, includedInDenominator: false,
    }
  }

  const candidate = findCandidate(task, targetAction.workerId)
  const supported = candidate.exposed && candidate.exposureRank === targetAction.targetRank

  if (!supported) {
    return {
      taskId: task.taskId, policyId: task.policy.policyId, targetAction, supported: false,
      reward: null, propensity: null, weight: null, weightedReward: null, includedInDenominator: true,
    }
  }

  const propensity = candidate.propensity as number
  const interaction = getObservedInteraction(task.taskId, candidate.workerId)
  const reward = extractReward(interaction, rewardKind)
  if (reward === null) {
    return {
      taskId: task.taskId, policyId: task.policy.policyId, targetAction, supported: true,
      reward: null, propensity, weight: null, weightedReward: null, includedInDenominator: false,
    }
  }

  const weight = 1 / propensity
  return {
    taskId: task.taskId, policyId: task.policy.policyId, targetAction, supported: true,
    reward, propensity, weight, weightedReward: reward * weight, includedInDenominator: true,
  }
}

/** evaluation/ips.py's `ips_task_contribution` — null excludes a task
 * from IPS's own denominator entirely (no target action, or supported
 * with an undefined reward); 0 for an unsupported task (still counted).
 * Not used by `computeIPS` itself below (which pools through
 * `snipsTerms`, exactly mirroring `_pool_task_estimates`'s own choice —
 * see its docstring) — exported so Phase 6 (Statistical Inference) can
 * reuse this exact per-task rule the same way evaluation/significance.py
 * reuses the real `ips_task_contribution`, rather than re-deriving it. */
export function ipsTaskContribution(t: TaskIPSEstimate): number | null {
  if (!t.targetAction) return null
  if (t.supported && t.reward === null) return null
  if (!t.supported) return 0
  return t.weightedReward
}

/** evaluation/ips.py's `snips_task_terms` — deliberately different
 * membership from `ipsContribution`: (0, 0) for BOTH the unsupported and
 * the reward-undefined case (SNIPS's denominator is a sum of weights, so
 * adding nothing is exactly equivalent to omitting the task). */
function snipsTerms(t: TaskIPSEstimate): [number, number] | null {
  if (!t.targetAction) return null
  if (t.supported && t.reward !== null) return [t.weightedReward as number, t.weight as number]
  return [0, 0]
}

function pooledTaskContributions(taskEstimates: TaskIPSEstimate[]) {
  const evaluated = taskEstimates.filter((t) => t.targetAction !== null)
  const supported = evaluated.filter((t) => t.supported)
  const rewardUndefinedCount = supported.filter((t) => t.reward === null).length

  const pairs = evaluated.map(snipsTerms).filter((p): p is [number, number] => p !== null)
  const numerator = pairs.reduce((sum, [n]) => sum + n, 0)
  const weights = pairs.map(([, w]) => w).filter((w) => w > 0)
  const totalWeight = pairs.reduce((sum, [, w]) => sum + w, 0)
  const maximumWeight = weights.length ? Math.max(...weights) : NaN
  const sumWSq = weights.reduce((sum, w) => sum + w * w, 0)
  const effectiveSampleSize = weights.length ? safeRate(totalWeight ** 2, sumWSq) : NaN

  return {
    evaluatedCount: evaluated.length,
    supportedCount: supported.length,
    unsupportedCount: evaluated.length - supported.length,
    rewardUndefinedCount,
    numerator,
    totalWeight,
    maximumWeight,
    effectiveSampleSize,
  }
}

function taskEstimatesFor(modelId: RankingModelId, rewardKind: RewardKind): TaskIPSEstimate[] {
  return getRankingTaskList()
    .map((t) => getExposureTask(t.taskId, modelId))
    .filter((t): t is ExposureTask => t !== undefined)
    .map((t) => computeTaskIPS(t, rewardKind))
}

/** evaluation/ips.py's `compute_ips`. */
export function computeIPS(modelId: RankingModelId, rewardKind: RewardKind): IPSEstimate {
  const taskEstimates = taskEstimatesFor(modelId, rewardKind)
  const pooled = pooledTaskContributions(taskEstimates)
  const denominator = pooled.evaluatedCount - pooled.rewardUndefinedCount
  return {
    rewardKind,
    estimate: safeRate(pooled.numerator, denominator),
    numerator: pooled.numerator,
    denominator,
    evaluatedCount: pooled.evaluatedCount,
    supportedCount: pooled.supportedCount,
    unsupportedCount: pooled.unsupportedCount,
    rewardUndefinedCount: pooled.rewardUndefinedCount,
    totalWeight: pooled.totalWeight,
    maximumWeight: pooled.maximumWeight,
    effectiveSampleSize: pooled.effectiveSampleSize,
    taskEstimates,
  }
}

/** evaluation/ips.py's `compute_snips` — identical task_estimates to IPS;
 * only the normalization differs (divide by totalWeight, not a count). */
export function computeSNIPS(modelId: RankingModelId, rewardKind: RewardKind): SNIPSEstimate {
  const taskEstimates = taskEstimatesFor(modelId, rewardKind)
  const pooled = pooledTaskContributions(taskEstimates)
  return {
    rewardKind,
    estimate: safeRate(pooled.numerator, pooled.totalWeight),
    numerator: pooled.numerator,
    totalWeight: pooled.totalWeight,
    evaluatedCount: pooled.evaluatedCount,
    supportedCount: pooled.supportedCount,
    unsupportedCount: pooled.unsupportedCount,
    rewardUndefinedCount: pooled.rewardUndefinedCount,
    maximumWeight: pooled.maximumWeight,
    effectiveSampleSize: pooled.effectiveSampleSize,
    taskEstimates,
  }
}

/** evaluation/dr.py's `compute_task_dr` — BOOKING only (the only reward
 * models/reward_booking.py is fit for). */
function computeTaskDR(task: ExposureTask): TaskDREstimate {
  const targetAction = targetActionFor(task, 1, 1)
  if (!targetAction) {
    return {
      taskId: task.taskId, policyId: task.policy.policyId, targetAction: null, modelReward: null,
      supported: false, propensity: null, observedReward: null, rewardUndefined: false, correction: null,
      contribution: null,
    }
  }

  const candidate = findCandidate(task, targetAction.workerId)
  const modelReward = getRewardModelPrediction(targetAction.workerId)
  if (modelReward === undefined) {
    throw new Error(`policyEvaluation: no reward-model prediction fixture for ${targetAction.workerId}`)
  }

  const supported = candidate.exposed && candidate.exposureRank === targetAction.targetRank
  if (!supported) {
    return {
      taskId: task.taskId, policyId: task.policy.policyId, targetAction, modelReward, supported: false,
      propensity: null, observedReward: null, rewardUndefined: false, correction: null, contribution: modelReward,
    }
  }

  const propensity = candidate.propensity as number
  const interaction = getObservedInteraction(task.taskId, candidate.workerId)
  const observedReward = extractReward(interaction, 'booking')
  if (observedReward === null) {
    return {
      taskId: task.taskId, policyId: task.policy.policyId, targetAction, modelReward, supported: true,
      propensity, observedReward: null, rewardUndefined: true, correction: null, contribution: modelReward,
    }
  }

  const correction = (1 / propensity) * (observedReward - modelReward)
  return {
    taskId: task.taskId, policyId: task.policy.policyId, targetAction, modelReward, supported: true,
    propensity, observedReward, rewardUndefined: false, correction, contribution: modelReward + correction,
  }
}

/** evaluation/dr.py's `compute_dr`. */
export function computeDR(modelId: RankingModelId): DREstimate {
  const tasks = getRankingTaskList()
    .map((t) => getExposureTask(t.taskId, modelId))
    .filter((t): t is ExposureTask => t !== undefined)
  const taskEstimates = tasks.map(computeTaskDR)

  const evaluated = taskEstimates.filter((t) => t.targetAction !== null)
  const supported = evaluated.filter((t) => t.supported)
  const rewardUndefinedCount = evaluated.filter((t) => t.rewardUndefined).length

  const numerator = evaluated.reduce((sum, t) => sum + (t.contribution as number), 0)
  const denominator = evaluated.length

  const weights = supported.filter((t) => !t.rewardUndefined).map((t) => 1 / (t.propensity as number))
  const totalWeight = weights.reduce((sum, w) => sum + w, 0)
  const maximumWeight = weights.length ? Math.max(...weights) : NaN
  const sumWSq = weights.reduce((sum, w) => sum + w * w, 0)
  const effectiveSampleSize = weights.length ? safeRate(totalWeight ** 2, sumWSq) : NaN

  const rewardModelPredictionMean = evaluated.length
    ? evaluated.reduce((sum, t) => sum + (t.modelReward as number), 0) / evaluated.length
    : NaN

  return {
    estimate: safeRate(numerator, denominator),
    numerator,
    denominator,
    evaluatedCount: evaluated.length,
    supportedCount: supported.length,
    unsupportedCount: evaluated.length - supported.length,
    rewardUndefinedCount,
    rewardModelPredictionMean,
    maximumWeight,
    effectiveSampleSize,
    taskEstimates,
  }
}

/** evaluation/policy_evaluation.py's `evaluate_policy`, assembled from the
 * three estimators above — `dr` is null exactly when rewardKind isn't
 * 'booking' (models/reward_booking.py is fit for booking only). */
export function getPolicyEvaluationResult(modelId: RankingModelId, rewardKind: RewardKind): PolicyEvaluationResult {
  const taskList = getRankingTaskList()
  return {
    targetPolicyName: `${modelId.toUpperCase()} — model_top1_at_rank1`,
    rewardKind,
    loggingPolicyIds: ['baseline_v1'],
    taskCount: taskList.length,
    ips: computeIPS(modelId, rewardKind),
    snips: computeSNIPS(modelId, rewardKind),
    dr: rewardKind === 'booking' ? computeDR(modelId) : null,
  }
}
