import { B1_WEIGHTS, MOCK_RANKING_TASKS } from '../mock-data/ranking'
import type { CategoryId, ModelRankResult, ObservableFeatures, RankingCandidate, RankingTask, RankingTaskSummary, Urgency } from '../types'

/**
 * Data seam for Ranking Lab — see lib/api/README.md. Pages call these
 * functions rather than importing lib/mock-data/ranking or `fetch`
 * directly, so this file is the only place that changes when the backend
 * changes. `getRankingTaskList`/`getRankingTask` remain exactly the
 * original synchronous, mock-backed functions (the six authored fixtures,
 * unchanged) — `getLiveRankingTaskList`/`getLiveRankingTask` are the new,
 * ADDITIVE live counterparts (completion-audit Phase 7), backed by
 * `demo/app.py` (started separately, `python demo/app.py`, per the
 * project's own README "Running the project" section). Re-exports
 * B1_WEIGHTS unchanged: the UI needs the exact weights to render the
 * feature × weight = contribution breakdown, and this is the one place
 * both the fixture builder and the page are allowed to import them from.
 */
export { B1_WEIGHTS }

export function getRankingTaskList(): RankingTaskSummary[] {
  return MOCK_RANKING_TASKS.map((task) => ({
    taskId: task.taskId,
    zoneId: task.zoneId,
    declaredCategory: task.declaredCategory,
    urgency: task.urgency,
    budget: task.budget,
    candidateCount: task.candidates.length,
    source: 'mock',
  }))
}

export function getRankingTask(taskId: string): RankingTask | undefined {
  return MOCK_RANKING_TASKS.find((task) => task.taskId === taskId)
}

// ---------------------------------------------------------------------------
// Live backend (demo/app.py) — additive, never touches the mock functions
// above. Every value below is real backend output; nothing here is
// authored or approximated the way lib/mock-data/ranking.ts's fixtures are.
// ---------------------------------------------------------------------------

const DEMO_API_BASE = 'http://localhost:8000'

const URGENCY_BY_LEVEL: Record<number, Urgency> = { 1: 'low', 2: 'standard', 3: 'urgent' }

function toUrgency(level: number): Urgency {
  return URGENCY_BY_LEVEL[level] ?? 'standard'
}

interface LiveTaskSummary {
  task_id: string
  zone_id: string
  declared_category: string | null
  urgency: number
  budget: number | null
  candidate_pool_size: number
}

interface LiveCandidate {
  worker_id: string
  zone_id: string
  declared_category: string | null
  rank: number
  score: number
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
  worker: { zone_id: string; declared_category: string | null }
}

interface LiveRankingResponse {
  task_id: string
  candidate_pool_size: number
  task: { zone_id: string; declared_category: string | null; urgency: number; budget: number | null }
  candidates: LiveCandidate[]
}

/**
 * The live demo world's tasks, as ranking-lab task summaries — `GET
 * /api/tasks` against `demo/app.py`. Rejects (never returns mock data as a
 * silent fallback — "no fixture data silently presented as live data") if
 * the backend is unreachable; callers decide how to surface that.
 */
export async function getLiveRankingTaskList(): Promise<RankingTaskSummary[]> {
  const response = await fetch(`${DEMO_API_BASE}/api/tasks`)
  if (!response.ok) throw new Error(`GET /api/tasks failed: ${response.status}`)
  const body: { tasks: LiveTaskSummary[] } = await response.json()
  return body.tasks.map((task) => ({
    taskId: task.task_id,
    zoneId: task.zone_id,
    declaredCategory: task.declared_category as CategoryId | null,
    urgency: toUrgency(task.urgency),
    budget: task.budget,
    candidateCount: task.candidate_pool_size,
    source: 'live',
  }))
}

/**
 * One live task's full ranking — `GET /api/ranking/{taskId}` against
 * `demo/app.py`. The primary model is `models/m10_history_lgbm_ranker.py`
 * (completion-audit Phase 4's decision); `baseline_b0_*` is the same real,
 * already-existing B0 baseline the demo backend computes over the exact
 * same feature frame, never a fabricated comparison. Returns `undefined`
 * for a 404 (unknown task); rethrows any other failure.
 */
export async function getLiveRankingTask(taskId: string): Promise<RankingTask | undefined> {
  const response = await fetch(`${DEMO_API_BASE}/api/ranking/${encodeURIComponent(taskId)}`)
  if (response.status === 404) return undefined
  if (!response.ok) throw new Error(`GET /api/ranking/${taskId} failed: ${response.status}`)
  const body: LiveRankingResponse = await response.json()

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
    return {
      workerId: c.worker_id,
      zoneId: c.worker.zone_id,
      declaredCategory: c.worker.declared_category as CategoryId | null,
      features,
      b0,
      b1: null,
      primary,
      primaryModelId: 'm10_history_lgbm',
    }
  })

  return {
    taskId: body.task_id,
    zoneId: body.task.zone_id,
    declaredCategory: body.task.declared_category as CategoryId | null,
    urgency: toUrgency(body.task.urgency),
    budget: body.task.budget,
    candidates,
    source: 'live',
  }
}
