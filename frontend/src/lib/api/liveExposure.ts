import { cachedLive, liveLoad } from './resource'
import type { Resource } from './resource'
import { mapLiveTask } from './live'
import type { RawNestedTask } from './live'
import type {
  BehaviorTask,
  BookingOutcome,
  ExposureTask,
  FunnelDepth,
  LiveExposureCandidate,
  LiveExposureRecord,
} from '../types'

/**
 * Live reader for demo/app.py's `GET /api/exposure/<task_id>` — the demo
 * world's ACTUAL logged baseline_v1 exposure (reconstructed by
 * experiments.run_multi.compute_world_actual_exposure and verified against
 * interactions.parquet server-side) and observed outcomes, beside M10's and
 * B0's rankings of the same W(q).
 *
 * The two selectors below only reshape that record into the existing
 * ExposureTask / BehaviorTask shapes the Exposure and Behavior instruments
 * and pure derivations already take. They never derive exposure from a
 * model's ranking: `modelShown` is the backend's own would-show flag.
 */

export type LiveExposureModelId = 'm10' | 'b0'

/** The {value, label} options every live Exposure/Behavior model control renders. */
export const LIVE_EXPOSURE_MODEL_OPTIONS: { value: LiveExposureModelId; label: string }[] = [
  { value: 'm10', label: 'M10HistoryLGBMRanker' },
  { value: 'b0', label: 'B0 — Nearest' },
]

interface RawExposureCandidate {
  worker_id: string
  m10_rank: number
  m10_score: number
  m10_shown: boolean
  b0_rank: number
  b0_score: number
  b0_shown: boolean
  exposed: boolean
  exposure_rank: number | null
  propensity: number | null
  funnel_depth: number | null
  booking_outcome: string | null
  rating: number | null
}

interface RawExposureResponse {
  task_id: string
  world_id: string
  split_name: string | null
  policy: { policy_id: string; epsilon: number; top_n: number }
  candidate_pool_size: number
  top_n_binds: boolean
  task: RawNestedTask
  candidates: RawExposureCandidate[]
}

function mapCandidate(c: RawExposureCandidate): LiveExposureCandidate {
  return {
    workerId: c.worker_id,
    m10: { rank: c.m10_rank, score: c.m10_score, shown: c.m10_shown },
    b0: { rank: c.b0_rank, score: c.b0_score, shown: c.b0_shown },
    exposed: c.exposed,
    exposureRank: c.exposure_rank,
    propensity: c.propensity,
    interaction:
      c.funnel_depth === null
        ? null
        : { funnelDepth: c.funnel_depth as FunnelDepth, bookingOutcome: c.booking_outcome as BookingOutcome, rating: c.rating },
  }
}

function mapRecord(raw: RawExposureResponse): LiveExposureRecord {
  const task = mapLiveTask(raw.task, raw.candidate_pool_size, raw.split_name)
  return {
    taskId: raw.task_id,
    worldId: raw.world_id,
    split: task.split,
    policy: { policyId: raw.policy.policy_id, epsilon: raw.policy.epsilon, topN: raw.policy.top_n },
    candidatePoolSize: raw.candidate_pool_size,
    topNBinds: raw.top_n_binds,
    task,
    candidates: raw.candidates.map(mapCandidate),
  }
}

/** One live task's logged exposure record — `GET /api/exposure/<task_id>`.
 * Failures come back as a failed Resource; fixture data is never substituted. */
export function loadLiveExposureTask(taskId: string, signal: AbortSignal): Resource<LiveExposureRecord> | Promise<Resource<LiveExposureRecord>> {
  return cachedLive(`exposure:${taskId}`, signal, (s) =>
    liveLoad<RawExposureResponse, LiveExposureRecord>(`/api/exposure/${encodeURIComponent(taskId)}`, s, (raw) => ({
      data: mapRecord(raw),
      meta: { worldId: raw.world_id },
    })),
  )
}

/** The record read through one model's ranking, as an ExposureTask
 * (candidates in that model's rank order). */
export function liveExposureTask(record: LiveExposureRecord, modelId: LiveExposureModelId): ExposureTask {
  return {
    taskId: record.taskId,
    zoneId: record.task.zoneId,
    declaredCategory: record.task.declaredCategory,
    urgency: record.task.urgency,
    budget: record.task.budget,
    modelId,
    policy: record.policy,
    candidates: record.candidates
      .map((c) => ({
        workerId: c.workerId,
        modelScore: c[modelId].score,
        modelRank: c[modelId].rank,
        modelShown: c[modelId].shown,
        exposed: c.exposed,
        exposureRank: c.exposureRank,
        propensity: c.propensity,
      }))
      .sort((a, b) => a.modelRank - b.modelRank),
  }
}

/** The exposed population only, with each worker's observed interaction —
 * the same population liveExposureTask marks exposed, never a second one. */
export function liveBehaviorTask(record: LiveExposureRecord, modelId: LiveExposureModelId): BehaviorTask {
  const exposure = liveExposureTask(record, modelId)
  const interactionByWorker = new Map(record.candidates.map((c) => [c.workerId, c.interaction]))
  return {
    taskId: exposure.taskId,
    zoneId: exposure.zoneId,
    declaredCategory: exposure.declaredCategory,
    urgency: exposure.urgency,
    budget: exposure.budget,
    modelId,
    policy: exposure.policy,
    candidates: exposure.candidates
      .filter((c) => c.exposed && c.exposureRank !== null && c.propensity !== null)
      .map((c) => ({
        workerId: c.workerId,
        modelRank: c.modelRank,
        modelShown: c.modelShown,
        exposureRank: c.exposureRank as number,
        propensity: c.propensity as number,
        interaction: interactionByWorker.get(c.workerId) ?? null,
      }))
      .sort((a, b) => a.exposureRank - b.exposureRank),
  }
}
