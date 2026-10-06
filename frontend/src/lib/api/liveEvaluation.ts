import { cachedLive, liveLoad } from './resource'
import type { Resource } from './resource'
import { mapLiveScope, shapeReader } from './liveShape'
import type { Raw } from './liveShape'
import type {
  IPSEstimate,
  LiveEvaluation,
  LiveEvaluationModelId,
  LiveEvaluationPolicy,
  LiveEvaluationTask,
  LiveExposureOverlap,
  LiveObservedFunnel,
  RewardKind,
  SNIPSEstimate,
} from '../types'

/**
 * Live reader for demo/app.py's `GET /api/evaluation?reward=…` — M10 and B0
 * evaluated as deterministic rank-1 target policies (model_top1_at_rank1)
 * over the live world's TEST split by the Python evaluator itself
 * (evaluation.policy_evaluation.evaluate_policy).
 *
 * This module only requests, validates and renames. It contains NO
 * IPS/SNIPS/DR arithmetic: every estimate, weight, count and support flag is
 * the backend's value. The only transformation is null → NaN for numbers the
 * evaluator left undefined (the UI's existing "NaN, never 0" convention).
 * A malformed response fails the Resource; fixture data is never substituted.
 */

export const LIVE_EVALUATION_MODEL_OPTIONS: { value: LiveEvaluationModelId; label: string }[] = [
  { value: 'm10', label: 'M10HistoryLGBMRanker' },
  { value: 'b0', label: 'B0 — Nearest' },
]

const { fail, obj, arr, str, bool, int, num, opt } = shapeReader('GET /api/evaluation')

function mapTask(raw: unknown, path: string, policyId: string): LiveEvaluationTask {
  const t = obj(raw, path)
  const workerId = t.target_worker_id
  if (workerId !== null && typeof workerId !== 'string') fail(`${path}.target_worker_id`, 'a string or null')
  return {
    taskId: str(t, 'task_id', path),
    policyId,
    targetAction: workerId === null ? null : { workerId: workerId as string, targetRank: int(t, 'target_rank', path) },
    supported: bool(t, 'supported', path),
    reward: opt(t, 'reward', path),
    propensity: opt(t, 'propensity', path),
    weight: opt(t, 'weight', path),
    weightedReward: opt(t, 'weighted_reward', path),
    includedInDenominator: bool(t, 'included_in_denominator', path),
    targetExposureRank: opt(t, 'target_exposure_rank', path),
  }
}

function mapCounts(raw: Raw, path: string, rewardKind: RewardKind, tasks: LiveEvaluationTask[]) {
  return {
    rewardKind,
    estimate: num(raw, 'estimate', path),
    numerator: num(raw, 'numerator', path),
    evaluatedCount: int(raw, 'evaluated_count', path),
    supportedCount: int(raw, 'supported_count', path),
    unsupportedCount: int(raw, 'unsupported_count', path),
    rewardUndefinedCount: int(raw, 'reward_undefined_count', path),
    totalWeight: num(raw, 'total_weight', path),
    maximumWeight: num(raw, 'maximum_weight', path),
    effectiveSampleSize: num(raw, 'effective_sample_size', path),
    taskEstimates: tasks,
  }
}

function mapOverlap(raw: unknown, path: string): LiveExposureOverlap {
  const o = obj(raw, path)
  const counts = obj(o.counts, `${path}.counts`)
  const propensity = obj(o.propensity, `${path}.propensity`)
  return {
    candidateCount: int(counts, 'candidate_count', `${path}.counts`),
    modelShownCount: int(counts, 'model_shown_count', `${path}.counts`),
    exposedCount: int(counts, 'exposed_count', `${path}.counts`),
    modelShownAndExposedCount: int(counts, 'model_shown_and_exposed_count', `${path}.counts`),
    exposedButNotModelShownCount: int(counts, 'exposed_but_not_model_shown_count', `${path}.counts`),
    modelShownButUnexposedCount: int(counts, 'model_shown_but_unexposed_count', `${path}.counts`),
    propensityMin: num(propensity, 'propensity_min', `${path}.propensity`),
    propensityMax: num(propensity, 'propensity_max', `${path}.propensity`),
    propensityMean: num(propensity, 'propensity_mean', `${path}.propensity`),
    propensityEffectiveSampleSize: num(propensity, 'effective_sample_size', `${path}.propensity`),
  }
}

function mapPolicy(raw: unknown, modelId: LiveEvaluationModelId, rewardKind: RewardKind, loggingPolicyId: string): LiveEvaluationPolicy {
  const path = `policies.${modelId}`
  const p = obj(raw, path)
  const tasks = arr(p.tasks, `${path}.tasks`).map((t, i) => mapTask(t, `${path}.tasks[${i}]`, loggingPolicyId))
  const ipsRaw = obj(p.ips, `${path}.ips`)
  const snipsRaw = obj(p.snips, `${path}.snips`)
  const ips: IPSEstimate = { ...mapCounts(ipsRaw, `${path}.ips`, rewardKind, tasks), denominator: int(ipsRaw, 'denominator', `${path}.ips`) }
  const snips: SNIPSEstimate = mapCounts(snipsRaw, `${path}.snips`, rewardKind, tasks)
  return { modelId, modelType: str(p, 'model_type', path), ips, snips, exposureOverlap: mapOverlap(p.exposure_overlap, `${path}.exposure_overlap`), tasks }
}

function mapFunnel(raw: unknown): LiveObservedFunnel {
  const f = obj(raw, 'observed_funnel')
  const counts = obj(f.counts, 'observed_funnel.counts')
  const rates = obj(f.rates, 'observed_funnel.rates')
  return {
    taskCount: int(f, 'task_count', 'observed_funnel'),
    exposedCount: int(counts, 'exposed_count', 'observed_funnel.counts'),
    bookedCount: int(counts, 'booked_count', 'observed_funnel.counts'),
    completedCount: int(counts, 'completed_count', 'observed_funnel.counts'),
    completedRatingCount: int(counts, 'completed_rating_count', 'observed_funnel.counts'),
    bookingRateOverExposed: num(rates, 'booking_rate_over_exposed', 'observed_funnel.rates'),
    completionRateOverExposed: num(rates, 'completion_rate_over_exposed', 'observed_funnel.rates'),
    meanRating: num(rates, 'mean_rating', 'observed_funnel.rates'),
  }
}

export function mapLiveEvaluation(raw: unknown, requested: RewardKind): LiveEvaluation {
  const r = obj(raw, 'response')
  const scope = mapLiveScope(r, requested, { fail, obj, arr, str, bool, int, num, opt })
  const policies = obj(r.policies, 'policies')
  const loggingPolicyId = scope.loggingPolicy.policyId

  return {
    ...scope,
    policies: {
      m10: mapPolicy(policies.m10, 'm10', requested, loggingPolicyId),
      b0: mapPolicy(policies.b0, 'b0', requested, loggingPolicyId),
    },
    observedFunnel: mapFunnel(r.observed_funnel),
  }
}

/** GET /api/evaluation?reward=… — one reward kind's live evaluation of M10
 * and B0 over the test split. Failures come back as a failed Resource. */
export function loadLiveEvaluation(reward: RewardKind, signal: AbortSignal): Resource<LiveEvaluation> | Promise<Resource<LiveEvaluation>> {
  const path = `/api/evaluation?reward=${encodeURIComponent(reward)}`
  return cachedLive(`evaluation:${reward}`, signal, (s) =>
    liveLoad<unknown, LiveEvaluation>(path, s, (raw) => {
      const data = mapLiveEvaluation(raw, reward)
      return { data, meta: { worldId: data.worldId, seed: data.worldSeed } }
    }),
  )
}
