import type { CategoryId, ModelRankResult, ObservableFeatures, RankingCandidate, RankingTask, Urgency } from '../types'

/**
 * MOCK DATA for Ranking Lab. Six deterministic tasks, each with a small
 * (6–8 worker) candidate pool — a demonstration-sized slice, not the full
 * W(q) a real generated world would produce (canonical-architecture.md §9
 * candidate pools run to dozens; a readable ladder does not). These task
 * IDs (t_052xx) are deliberately a different range from the t_041xx
 * sample on Overview's WorldReadoutTable — they are not the same task
 * records viewed two ways, which would silently imply two different
 * candidate-pool sizes for one task. This file supplies only what
 * candidate_filter.py's eligibility conditions would leave observable:
 * no hidden state, no suitability, no behavior draws.
 *
 * Below, each candidate is authored as RAW inputs (a plumber's plausible
 * declared years of experience, not a log-transformed number) and then
 * run through `scoreB0`/`scoreB1` — the exact formulas in
 * models/b0_nearest.py and models/b1_weighted.py, reproduced here only so
 * fixture scores/ranks are provably self-consistent instead of hand-typed
 * and possibly wrong. This is fixture-authoring plumbing, not a second
 * implementation of the models: lib/api/ranking.ts is what pages import,
 * and it hands back already-scored, already-ranked candidates — exactly
 * the shape a real ranking endpoint would return.
 */

export const B1_WEIGHTS: Record<
  Exclude<keyof ObservableFeatures, 'completionRate' | 'contactBookingConversion'>,
  number
> = {
  distanceRatio: 1.0,
  categoryMatch: 2.0,
  lexicalOverlap: 1.0,
  yearsExperience: 0.25,
  priceFit: 1.0,
  verificationFlag: 0.25,
  smoothedReputation: 0.5,
}

interface RawCandidate {
  workerId: string
  zoneId: string
  declaredCategory: CategoryId
  distanceRatio: number
  /** null = the task's declared category is missing; every candidate gets
   * the same genuine NaN (§15), never a per-candidate value in that case. */
  categoryMatch: number | null
  lexicalOverlap: number
  /** Raw declared years — log1p is applied below, matching
   * features/point_in_time.py's actual transform (§15 row 4). */
  yearsExperienceRaw: number
  priceFit: number
  verificationFlag: 0 | 1
  smoothedReputation: number
}

interface RawTask {
  taskId: string
  zoneId: string
  declaredCategory: CategoryId | null
  urgency: Urgency
  budget: number | null
  candidates: RawCandidate[]
}

/** models/b0_nearest.py: score = -distance_ratio. */
function scoreB0(f: ObservableFeatures): number {
  return -f.distanceRatio
}

/** models/b1_weighted.py: fixed linear combination of the 7 canonical
 * features, using the SAME sign convention on distance_ratio as B0 (a
 * closer worker still contributes positively) and folding a missing
 * category_match to 0 — never upstream, only inside this scoring step. */
function scoreB1(f: ObservableFeatures): number {
  const categoryMatchFilled = f.categoryMatch ?? 0
  const w = B1_WEIGHTS
  return (
    w.distanceRatio * -f.distanceRatio +
    w.categoryMatch * categoryMatchFilled +
    w.lexicalOverlap * f.lexicalOverlap +
    w.yearsExperience * f.yearsExperience +
    w.priceFit * f.priceFit +
    w.verificationFlag * f.verificationFlag +
    w.smoothedReputation * f.smoothedReputation
  )
}

function rankByScore(scores: number[]): number[] {
  const order = scores.map((score, index) => ({ score, index })).sort((a, b) => b.score - a.score)
  const ranks = new Array<number>(scores.length)
  order.forEach((entry, position) => {
    ranks[entry.index] = position + 1
  })
  return ranks
}

function buildTask(raw: RawTask): RankingTask {
  const features: ObservableFeatures[] = raw.candidates.map((c) => ({
    distanceRatio: c.distanceRatio,
    categoryMatch: c.categoryMatch,
    lexicalOverlap: c.lexicalOverlap,
    yearsExperience: Math.log1p(c.yearsExperienceRaw),
    priceFit: c.priceFit,
    verificationFlag: c.verificationFlag,
    smoothedReputation: c.smoothedReputation,
  }))

  const b0Scores = features.map(scoreB0)
  const b1Scores = features.map(scoreB1)
  const b0Ranks = rankByScore(b0Scores)
  const b1Ranks = rankByScore(b1Scores)

  const candidates: RankingCandidate[] = raw.candidates.map((c, i) => {
    const b0: ModelRankResult = { score: b0Scores[i], rank: b0Ranks[i] }
    const b1: ModelRankResult = { score: b1Scores[i], rank: b1Ranks[i] }
    return {
      workerId: c.workerId,
      zoneId: c.zoneId,
      declaredCategory: c.declaredCategory,
      features: features[i],
      b0,
      b1,
      primary: null,
      primaryModelId: null,
      shown: null,
      worker: null,
    }
  })

  return {
    taskId: raw.taskId,
    zoneId: raw.zoneId,
    declaredCategory: raw.declaredCategory,
    urgency: raw.urgency,
    budget: raw.budget,
    candidates,
    source: 'fixture',
    topN: null,
    liveTask: null,
    worldId: null,
    featureSet: null,
  }
}

const RAW_TASKS: RawTask[] = [
  {
    taskId: 't_05201',
    zoneId: 'hsr_layout',
    declaredCategory: 'plumbing',
    urgency: 'urgent',
    budget: 600,
    candidates: [
      { workerId: 'w_5101', zoneId: 'hsr_layout', declaredCategory: 'plumbing', distanceRatio: 0.08, categoryMatch: 1.0, lexicalOverlap: 0.3, yearsExperienceRaw: 1, priceFit: 1.1, verificationFlag: 0, smoothedReputation: 2.6 },
      { workerId: 'w_5102', zoneId: 'hsr_layout', declaredCategory: 'plumbing', distanceRatio: 0.22, categoryMatch: 1.0, lexicalOverlap: 0.65, yearsExperienceRaw: 7, priceFit: 0.95, verificationFlag: 1, smoothedReputation: 4.3 },
      { workerId: 'w_5103', zoneId: 'hsr_layout', declaredCategory: 'plumbing', distanceRatio: 0.15, categoryMatch: 1.0, lexicalOverlap: 0.4, yearsExperienceRaw: 3, priceFit: 1.0, verificationFlag: 1, smoothedReputation: 3.5 },
      { workerId: 'w_5104', zoneId: 'hsr_layout', declaredCategory: 'carpentry', distanceRatio: 0.35, categoryMatch: 0.5, lexicalOverlap: 0.2, yearsExperienceRaw: 5, priceFit: 0.85, verificationFlag: 1, smoothedReputation: 3.9 },
      { workerId: 'w_5105', zoneId: 'hsr_layout', declaredCategory: 'plumbing', distanceRatio: 0.45, categoryMatch: 1.0, lexicalOverlap: 0.55, yearsExperienceRaw: 9, priceFit: 1.2, verificationFlag: 1, smoothedReputation: 4.6 },
      { workerId: 'w_5106', zoneId: 'hsr_layout', declaredCategory: 'plumbing', distanceRatio: 0.6, categoryMatch: 1.0, lexicalOverlap: 0.1, yearsExperienceRaw: 2, priceFit: 0.7, verificationFlag: 0, smoothedReputation: 2.9 },
      { workerId: 'w_5107', zoneId: 'hsr_layout', declaredCategory: 'plumbing', distanceRatio: 0.5, categoryMatch: 1.0, lexicalOverlap: 0.35, yearsExperienceRaw: 4, priceFit: 1.0, verificationFlag: 1, smoothedReputation: 3.3 },
    ],
  },
  {
    taskId: 't_05202',
    zoneId: 'koramangala',
    declaredCategory: 'electrical',
    urgency: 'standard',
    budget: 480,
    candidates: [
      { workerId: 'w_5201', zoneId: 'koramangala', declaredCategory: 'electrical', distanceRatio: 0.12, categoryMatch: 1.0, lexicalOverlap: 0.5, yearsExperienceRaw: 6, priceFit: 1.0, verificationFlag: 1, smoothedReputation: 4.0 },
      { workerId: 'w_5202', zoneId: 'koramangala', declaredCategory: 'electrical', distanceRatio: 0.3, categoryMatch: 1.0, lexicalOverlap: 0.7, yearsExperienceRaw: 3, priceFit: 0.9, verificationFlag: 1, smoothedReputation: 3.6 },
      { workerId: 'w_5203', zoneId: 'koramangala', declaredCategory: 'electrical', distanceRatio: 0.05, categoryMatch: 1.0, lexicalOverlap: 0.15, yearsExperienceRaw: 1, priceFit: 1.1, verificationFlag: 0, smoothedReputation: 2.4 },
      { workerId: 'w_5204', zoneId: 'koramangala', declaredCategory: 'appliance_repair', distanceRatio: 0.4, categoryMatch: 0.5, lexicalOverlap: 0.25, yearsExperienceRaw: 8, priceFit: 0.8, verificationFlag: 1, smoothedReputation: 4.4 },
      { workerId: 'w_5205', zoneId: 'koramangala', declaredCategory: 'electrical', distanceRatio: 0.22, categoryMatch: 1.0, lexicalOverlap: 0.6, yearsExperienceRaw: 5, priceFit: 1.05, verificationFlag: 1, smoothedReputation: 3.9 },
      { workerId: 'w_5206', zoneId: 'koramangala', declaredCategory: 'electrical', distanceRatio: 0.55, categoryMatch: 1.0, lexicalOverlap: 0.35, yearsExperienceRaw: 2, priceFit: 0.75, verificationFlag: 0, smoothedReputation: 2.8 },
      { workerId: 'w_5207', zoneId: 'koramangala', declaredCategory: 'electrical', distanceRatio: 0.18, categoryMatch: 1.0, lexicalOverlap: 0.45, yearsExperienceRaw: 4, priceFit: 0.95, verificationFlag: 1, smoothedReputation: 3.5 },
    ],
  },
  {
    taskId: 't_05203',
    zoneId: 'indiranagar',
    declaredCategory: 'carpentry',
    urgency: 'low',
    budget: null,
    candidates: [
      { workerId: 'w_5301', zoneId: 'indiranagar', declaredCategory: 'carpentry', distanceRatio: 0.1, categoryMatch: 1.0, lexicalOverlap: 0.4, yearsExperienceRaw: 9, priceFit: 0.95, verificationFlag: 1, smoothedReputation: 4.5 },
      { workerId: 'w_5302', zoneId: 'indiranagar', declaredCategory: 'carpentry', distanceRatio: 0.28, categoryMatch: 1.0, lexicalOverlap: 0.55, yearsExperienceRaw: 4, priceFit: 1.0, verificationFlag: 1, smoothedReputation: 3.7 },
      { workerId: 'w_5303', zoneId: 'indiranagar', declaredCategory: 'painting', distanceRatio: 0.33, categoryMatch: 0.5, lexicalOverlap: 0.2, yearsExperienceRaw: 6, priceFit: 0.85, verificationFlag: 1, smoothedReputation: 3.9 },
      { workerId: 'w_5304', zoneId: 'indiranagar', declaredCategory: 'carpentry', distanceRatio: 0.07, categoryMatch: 1.0, lexicalOverlap: 0.1, yearsExperienceRaw: 1, priceFit: 1.15, verificationFlag: 0, smoothedReputation: 2.5 },
      { workerId: 'w_5305', zoneId: 'indiranagar', declaredCategory: 'carpentry', distanceRatio: 0.47, categoryMatch: 1.0, lexicalOverlap: 0.65, yearsExperienceRaw: 7, priceFit: 0.9, verificationFlag: 1, smoothedReputation: 4.2 },
      { workerId: 'w_5306', zoneId: 'indiranagar', declaredCategory: 'carpentry', distanceRatio: 0.6, categoryMatch: 1.0, lexicalOverlap: 0.3, yearsExperienceRaw: 3, priceFit: 0.8, verificationFlag: 0, smoothedReputation: 3.0 },
      { workerId: 'w_5307', zoneId: 'indiranagar', declaredCategory: 'carpentry', distanceRatio: 0.2, categoryMatch: 1.0, lexicalOverlap: 0.5, yearsExperienceRaw: 5, priceFit: 1.0, verificationFlag: 1, smoothedReputation: 3.6 },
    ],
  },
  {
    taskId: 't_05204',
    zoneId: 'hsr_layout',
    declaredCategory: 'appliance_repair',
    urgency: 'urgent',
    budget: 550,
    candidates: [
      { workerId: 'w_5401', zoneId: 'hsr_layout', declaredCategory: 'appliance_repair', distanceRatio: 0.09, categoryMatch: 1.0, lexicalOverlap: 0.35, yearsExperienceRaw: 3, priceFit: 1.0, verificationFlag: 1, smoothedReputation: 3.8 },
      { workerId: 'w_5402', zoneId: 'hsr_layout', declaredCategory: 'appliance_repair', distanceRatio: 0.25, categoryMatch: 1.0, lexicalOverlap: 0.6, yearsExperienceRaw: 6, priceFit: 0.95, verificationFlag: 1, smoothedReputation: 4.1 },
      { workerId: 'w_5403', zoneId: 'hsr_layout', declaredCategory: 'appliance_repair', distanceRatio: 0.14, categoryMatch: 1.0, lexicalOverlap: 0.2, yearsExperienceRaw: 2, priceFit: 1.1, verificationFlag: 0, smoothedReputation: 2.7 },
      { workerId: 'w_5404', zoneId: 'hsr_layout', declaredCategory: 'electrical', distanceRatio: 0.38, categoryMatch: 0.5, lexicalOverlap: 0.3, yearsExperienceRaw: 5, priceFit: 0.9, verificationFlag: 1, smoothedReputation: 3.5 },
      { workerId: 'w_5405', zoneId: 'hsr_layout', declaredCategory: 'appliance_repair', distanceRatio: 0.52, categoryMatch: 1.0, lexicalOverlap: 0.45, yearsExperienceRaw: 8, priceFit: 0.85, verificationFlag: 1, smoothedReputation: 4.6 },
      { workerId: 'w_5406', zoneId: 'hsr_layout', declaredCategory: 'appliance_repair', distanceRatio: 0.31, categoryMatch: 1.0, lexicalOverlap: 0.55, yearsExperienceRaw: 4, priceFit: 1.0, verificationFlag: 1, smoothedReputation: 3.6 },
      { workerId: 'w_5407', zoneId: 'hsr_layout', declaredCategory: 'appliance_repair', distanceRatio: 0.44, categoryMatch: 1.0, lexicalOverlap: 0.15, yearsExperienceRaw: 1, priceFit: 0.75, verificationFlag: 0, smoothedReputation: 2.3 },
    ],
  },
  {
    taskId: 't_05205',
    zoneId: 'koramangala',
    declaredCategory: 'cleaning',
    urgency: 'standard',
    budget: 320,
    candidates: [
      { workerId: 'w_5501', zoneId: 'koramangala', declaredCategory: 'cleaning', distanceRatio: 0.16, categoryMatch: 1.0, lexicalOverlap: 0.5, yearsExperienceRaw: 2, priceFit: 1.0, verificationFlag: 0, smoothedReputation: 3.2 },
      { workerId: 'w_5502', zoneId: 'koramangala', declaredCategory: 'cleaning', distanceRatio: 0.24, categoryMatch: 1.0, lexicalOverlap: 0.65, yearsExperienceRaw: 3, priceFit: 0.95, verificationFlag: 1, smoothedReputation: 3.9 },
      { workerId: 'w_5503', zoneId: 'koramangala', declaredCategory: 'cleaning', distanceRatio: 0.08, categoryMatch: 1.0, lexicalOverlap: 0.3, yearsExperienceRaw: 1, priceFit: 1.05, verificationFlag: 0, smoothedReputation: 2.6 },
      { workerId: 'w_5504', zoneId: 'koramangala', declaredCategory: 'cleaning', distanceRatio: 0.42, categoryMatch: 1.0, lexicalOverlap: 0.4, yearsExperienceRaw: 5, priceFit: 0.9, verificationFlag: 1, smoothedReputation: 4.0 },
      { workerId: 'w_5505', zoneId: 'koramangala', declaredCategory: 'cleaning', distanceRatio: 0.35, categoryMatch: 1.0, lexicalOverlap: 0.7, yearsExperienceRaw: 4, priceFit: 0.85, verificationFlag: 1, smoothedReputation: 4.3 },
      { workerId: 'w_5506', zoneId: 'koramangala', declaredCategory: 'painting', distanceRatio: 0.5, categoryMatch: 0.5, lexicalOverlap: 0.2, yearsExperienceRaw: 6, priceFit: 0.8, verificationFlag: 1, smoothedReputation: 3.7 },
      { workerId: 'w_5507', zoneId: 'koramangala', declaredCategory: 'cleaning', distanceRatio: 0.29, categoryMatch: 1.0, lexicalOverlap: 0.55, yearsExperienceRaw: 2, priceFit: 1.0, verificationFlag: 0, smoothedReputation: 3.1 },
    ],
  },
  {
    taskId: 't_05206',
    zoneId: 'indiranagar',
    declaredCategory: null,
    urgency: 'standard',
    budget: 400,
    candidates: [
      { workerId: 'w_5601', zoneId: 'indiranagar', declaredCategory: 'carpentry', distanceRatio: 0.11, categoryMatch: null, lexicalOverlap: 0.4, yearsExperienceRaw: 5, priceFit: 1.0, verificationFlag: 1, smoothedReputation: 3.8 },
      { workerId: 'w_5602', zoneId: 'indiranagar', declaredCategory: 'electrical', distanceRatio: 0.19, categoryMatch: null, lexicalOverlap: 0.55, yearsExperienceRaw: 3, priceFit: 0.95, verificationFlag: 1, smoothedReputation: 3.6 },
      { workerId: 'w_5603', zoneId: 'indiranagar', declaredCategory: 'plumbing', distanceRatio: 0.06, categoryMatch: null, lexicalOverlap: 0.2, yearsExperienceRaw: 1, priceFit: 1.1, verificationFlag: 0, smoothedReputation: 2.5 },
      { workerId: 'w_5604', zoneId: 'indiranagar', declaredCategory: 'painting', distanceRatio: 0.33, categoryMatch: null, lexicalOverlap: 0.6, yearsExperienceRaw: 7, priceFit: 0.9, verificationFlag: 1, smoothedReputation: 4.2 },
      { workerId: 'w_5605', zoneId: 'indiranagar', declaredCategory: 'cleaning', distanceRatio: 0.45, categoryMatch: null, lexicalOverlap: 0.35, yearsExperienceRaw: 2, priceFit: 0.85, verificationFlag: 0, smoothedReputation: 2.9 },
      { workerId: 'w_5606', zoneId: 'indiranagar', declaredCategory: 'carpentry', distanceRatio: 0.27, categoryMatch: null, lexicalOverlap: 0.5, yearsExperienceRaw: 4, priceFit: 1.0, verificationFlag: 1, smoothedReputation: 3.7 },
      { workerId: 'w_5607', zoneId: 'indiranagar', declaredCategory: 'appliance_repair', distanceRatio: 0.39, categoryMatch: null, lexicalOverlap: 0.45, yearsExperienceRaw: 6, priceFit: 0.8, verificationFlag: 1, smoothedReputation: 4.0 },
    ],
  },
]

export const MOCK_RANKING_TASKS: RankingTask[] = RAW_TASKS.map(buildTask)
