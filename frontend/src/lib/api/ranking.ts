import { B1_WEIGHTS, MOCK_RANKING_TASKS } from '../mock-data/ranking'
import { cachedLive, fixtureResource, liveLoad } from './resource'
import type { Resource } from './resource'
import { mapLiveTask, mapLiveWorker } from './live'
import type { RawNestedTask, RawWorker } from './live'
import type { ModelRankResult, ObservableFeatures, RankingCandidate, RankingTask, RankingTaskSummary } from '../types'

/**
 * Data seam for the Ranking stage — see lib/api/README.md.
 *
 * Fixture: the six authored B0/B1 tasks (lib/mock-data/ranking.ts), scored
 * with the exact models/b0_nearest.py and models/b1_weighted.py formulas.
 * Live: demo/app.py's `GET /api/ranking/<task_id>` — real
 * M10HistoryLGBMRanker scores and ranks, with the real B0 baseline computed
 * over the identical feature frame. A live failure is reported as a failed
 * Resource; fixture data is never substituted for it.
 *
 * B1_WEIGHTS is re-exported unchanged: the fixture tab renders B1's exact
 * feature × weight = contribution breakdown from it.
 */
export { B1_WEIGHTS }

const FIXTURE_META = { endpoint: 'lib/mock-data/ranking.ts', note: 'six authored B0/B1 tasks' }

export function getRankingTaskList(): RankingTaskSummary[] {
  return MOCK_RANKING_TASKS.map((task) => ({
    taskId: task.taskId,
    zoneId: task.zoneId,
    declaredCategory: task.declaredCategory,
    urgency: task.urgency,
    budget: task.budget,
    candidateCount: task.candidates.length,
    source: 'fixture',
  }))
}

export function getRankingTask(taskId: string): RankingTask | undefined {
  return MOCK_RANKING_TASKS.find((task) => task.taskId === taskId)
}

export function loadFixtureRankingTaskList(): Resource<RankingTaskSummary[]> {
  return fixtureResource(getRankingTaskList(), FIXTURE_META)
}

export function loadFixtureRankingTask(taskId: string): Resource<RankingTask | undefined> {
  return fixtureResource(getRankingTask(taskId), FIXTURE_META)
}

// ---------------------------------------------------------------------------
// Live backend (demo/app.py)
// ---------------------------------------------------------------------------

interface LiveCandidate {
  worker_id: string
  rank: number
  score: number
  shown: boolean
  baseline_b0_rank: number
  baseline_b0_score: number
  features: {
    distance_ratio: number
    category_match: number | null
    lexical_overlap: number
    years_experience: number
    price_fit: number
    verification_flag: boolean
    smoothed_reputation: number
    completion_rate: number
    contact_booking_conversion: number
  }
  worker: Omit<RawWorker, 'worker_id'>
}

interface LiveRankingResponse {
  task_id: string
  world_id: string
  split_name: string | null
  model_type: string
  feature_set: string
  top_n: number
  candidate_pool_size: number
  task: RawNestedTask
  candidates: LiveCandidate[]
}

function mapLiveRanking(body: LiveRankingResponse): RankingTask {
  const candidates: RankingCandidate[] = body.candidates.map((c) => {
    const features: ObservableFeatures = {
      distanceRatio: c.features.distance_ratio,
      categoryMatch: c.features.category_match,
      lexicalOverlap: c.features.lexical_overlap,
      yearsExperience: c.features.years_experience,
      priceFit: c.features.price_fit,
      verificationFlag: c.features.verification_flag ? 1 : 0,
      smoothedReputation: c.features.smoothed_reputation,
      completionRate: c.features.completion_rate,
      contactBookingConversion: c.features.contact_booking_conversion,
    }
    const b0: ModelRankResult = { score: c.baseline_b0_score, rank: c.baseline_b0_rank }
    const primary: ModelRankResult = { score: c.score, rank: c.rank }
    const worker = mapLiveWorker(c.worker, c.worker_id)
    return {
      workerId: c.worker_id,
      zoneId: worker.zoneId,
      declaredCategory: worker.declaredCategory,
      features,
      b0,
      b1: null,
      primary,
      primaryModelId: 'm10_history_lgbm',
      shown: c.shown,
      worker,
    }
  })
  const liveTask = mapLiveTask(body.task, body.candidate_pool_size, body.split_name)
  return {
    taskId: body.task_id,
    zoneId: liveTask.zoneId,
    declaredCategory: liveTask.declaredCategory,
    urgency: liveTask.urgency,
    budget: liveTask.budget,
    candidates,
    source: 'live',
    topN: body.top_n,
    liveTask,
    worldId: body.world_id,
    featureSet: body.feature_set,
  }
}

/** One live task's full ranking — `GET /api/ranking/<task_id>`. An unknown
 * task (404) and an unreachable backend both come back as a failed
 * Resource carrying the backend's own message. */
export function loadLiveRankingTask(taskId: string, signal: AbortSignal): Resource<RankingTask> | Promise<Resource<RankingTask>> {
  return cachedLive(`ranking:${taskId}`, signal, (s) =>
    liveLoad<LiveRankingResponse, RankingTask>(`/api/ranking/${encodeURIComponent(taskId)}`, s, (body) => ({
      data: mapLiveRanking(body),
      meta: { worldId: body.world_id },
    })),
  )
}
