import { cachedLive, liveLoad } from './resource'
import type { Resource } from './resource'
import { mapLiveScope, shapeReader } from './liveShape'
import type { Raw } from './liveShape'
import type { LiveInference, LiveInferenceSupport, RewardKind, SignificanceEstimate, SnipsTaskComparisonRow, TaskComparisonRow } from '../types'

/**
 * Live reader for demo/app.py's `GET /api/inference?reward=…` — the paired,
 * task-level bootstrap comparison M10 − B0 of the live rank-1 evaluation,
 * computed by evaluation.significance.compare_ips / compare_snips.
 *
 * Field mapping only: every estimate, interval, SE, contribution, difference
 * and inclusion flag is the backend's. No IPS/SNIPS/bootstrap arithmetic and
 * no negation happen here. The only transformation is null → NaN for
 * significance values the backend left undefined.
 */

const read = shapeReader('GET /api/inference')
const { fail, obj, arr, str, bool, int, num, opt } = read

function mapSignificance(raw: unknown, path: string): SignificanceEstimate {
  const s = obj(raw, path)
  return {
    metricName: str(s, 'metric_name', path),
    estimate: num(s, 'estimate', path),
    standardError: num(s, 'standard_error', path),
    confidenceLevel: int(s, 'confidence_level', path),
    confidenceIntervalLow: num(s, 'confidence_interval_low', path),
    confidenceIntervalHigh: num(s, 'confidence_interval_high', path),
    nTasks: int(s, 'n_tasks', path),
    method: str(s, 'method', path),
    nBootstrap: int(s, 'n_bootstrap', path),
    seed: int(s, 'seed', path),
    excludedTaskCount: int(s, 'excluded_task_count', path),
    nanReplicateCount: int(s, 'nan_replicate_count', path),
  }
}

function mapIpsRow(raw: unknown, path: string): TaskComparisonRow {
  const t = obj(raw, path)
  return {
    taskId: str(t, 'task_id', path),
    aContribution: opt(t, 'a_contribution', path),
    bContribution: opt(t, 'b_contribution', path),
    difference: opt(t, 'difference', path),
    included: bool(t, 'included', path),
    aSupported: bool(t, 'a_supported', path),
    bSupported: bool(t, 'b_supported', path),
    aRewardUndefined: bool(t, 'a_reward_undefined', path),
    bRewardUndefined: bool(t, 'b_reward_undefined', path),
  }
}

function mapSnipsRow(raw: unknown, path: string): SnipsTaskComparisonRow {
  const t = obj(raw, path)
  return {
    taskId: str(t, 'task_id', path),
    aNumerator: opt(t, 'a_numerator', path),
    aWeight: opt(t, 'a_weight', path),
    bNumerator: opt(t, 'b_numerator', path),
    bWeight: opt(t, 'b_weight', path),
    included: bool(t, 'included', path),
    aSupported: bool(t, 'a_supported', path),
    bSupported: bool(t, 'b_supported', path),
  }
}

function mapSupport(raw: unknown, path: string): LiveInferenceSupport {
  const s = obj(raw, path)
  return {
    evaluatedCount: int(s, 'evaluated_count', path),
    supportedCount: int(s, 'supported_count', path),
    unsupportedCount: int(s, 'unsupported_count', path),
    rewardUndefinedCount: int(s, 'reward_undefined_count', path),
    effectiveSampleSize: num(s, 'effective_sample_size', path),
    maximumWeight: num(s, 'maximum_weight', path),
  }
}

function mapMetric<Row>(raw: unknown, path: string, mapRow: (raw: unknown, path: string) => Row) {
  const m: Raw = obj(raw, path)
  return {
    significance: mapSignificance(m.significance, `${path}.significance`),
    tasks: arr(m.tasks, `${path}.tasks`).map((t, i) => mapRow(t, `${path}.tasks[${i}]`)),
  }
}

export function mapLiveInference(raw: unknown, requested: RewardKind): LiveInference {
  const r = obj(raw, 'response')
  const scope = mapLiveScope(r, requested, read)
  const comparison = obj(r.comparison, 'comparison')
  if (comparison.policy_a !== 'm10' || comparison.policy_b !== 'b0') fail('comparison', '{ policy_a: "m10", policy_b: "b0" }')
  if (r.replicates_available !== false) fail('replicates_available', 'false')
  const support = obj(r.support, 'support')
  const metrics = obj(r.metrics, 'metrics')
  return {
    ...scope,
    comparison: { policyA: 'm10', policyB: 'b0' },
    support: { m10: mapSupport(support.m10, 'support.m10'), b0: mapSupport(support.b0, 'support.b0') },
    ips: mapMetric(metrics.ips, 'metrics.ips', mapIpsRow),
    snips: mapMetric(metrics.snips, 'metrics.snips', mapSnipsRow),
    replicatesAvailable: false,
  }
}

/** GET /api/inference?reward=… — one reward kind's live paired comparison
 * M10 − B0. Failures come back as a failed Resource; never fixture data. */
export function loadLiveInference(reward: RewardKind, signal: AbortSignal): Resource<LiveInference> | Promise<Resource<LiveInference>> {
  const path = `/api/inference?reward=${encodeURIComponent(reward)}`
  return cachedLive(`inference:${reward}`, signal, (s) =>
    liveLoad<unknown, LiveInference>(path, s, (raw) => {
      const data = mapLiveInference(raw, reward)
      return { data, meta: { worldId: data.worldId, seed: data.worldSeed } }
    }),
  )
}
