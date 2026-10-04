import { MOCK_RANKING_TASKS } from './ranking'

/**
 * MOCK DATA for Exposure Observatory — logged exposure records layered on
 * top of the same six Ranking Lab tasks (lib/mock-data/ranking.ts), never
 * a second, disconnected task set. This mirrors the real world: one
 * candidate pool, ranked by whichever model you ask, exposed exactly once
 * by the epsilon-mixture policy regardless of which model you're looking
 * at through.
 *
 * `heuristicRank` and `rankPropensity` below are NOT a second exposure
 * policy — they are this fixture file's construction tool, deliberately
 * reproducing simulator/exposure_policy.py's `deterministic_heuristic_ranking`
 * sort key and `compute_rank_propensity` formula exactly, so every
 * propensity value here is provably the real π(w,r|q), not a hand-typed
 * number that merely looks plausible. lib/api/exposure.ts hands pages the
 * finished, already-computed records — it does not expose this machinery,
 * the same "renderer, not an estimator" boundary Ranking Lab's fixture
 * keeps for B0/B1 scoring.
 *
 * The exposure heuristic's own category-match rule is DELIBERATELY not
 * the same computation as the B1 model feature's category_match: when a
 * task's declared category is null, simulator/exposure_policy.py's
 * `_category_match_score` returns 1.0 for every candidate (a no-op tie),
 * while features/point_in_time.py leaves the B1 *feature* genuinely NaN.
 * Two different, real computations answering two different questions —
 * reproduced faithfully here, not collapsed into one for convenience.
 */

export const EXPOSURE_POLICY = {
  policyId: 'baseline_v1',
  epsilon: 0.2,
  topN: 3,
} as const

interface HeuristicInput {
  workerId: string
  categoryMatch: number | null
  distanceRatio: number
}

/** simulator/exposure_policy.py's `deterministic_heuristic_ranking`: sort
 * by category_match_score descending, distance ascending, worker_id
 * ascending — ranks the FULL pool, never a truncated top-N. */
function heuristicRanks(candidates: HeuristicInput[]): Map<string, number> {
  const scored = candidates.map((c) => ({
    workerId: c.workerId,
    // _category_match_score: a null task category is a no-op tie (1.0
    // for everyone), not "no signal" — distinct from the B1 feature's NaN.
    score: c.categoryMatch ?? 1.0,
    distanceRatio: c.distanceRatio,
  }))
  scored.sort((a, b) => b.score - a.score || a.distanceRatio - b.distanceRatio || a.workerId.localeCompare(b.workerId))
  const ranks = new Map<string, number>()
  scored.forEach((c, i) => ranks.set(c.workerId, i + 1))
  return ranks
}

/** simulator/exposure_policy.py's `compute_rank_propensity`, verbatim:
 * π(w,r|q) = (1-ε)·1[r = heuristic_rank(w,q)] + ε/|W(q)|, always against
 * the FULL pool size, never a top-N-restricted count. */
function rankPropensity(observedRank: number, workerHeuristicRank: number, epsilon: number, poolSize: number): number {
  const indicator = observedRank === workerHeuristicRank ? 1 : 0
  return (1 - epsilon) * indicator + epsilon / poolSize
}

interface ExposureRecord {
  workerId: string
  exposureRank: number
  propensity: number
}

/**
 * `shownOrder`: either 'heuristic' (the deterministic branch — the
 * epsilon-mixture policy's (1-ε) case, shown order = heuristic order) or
 * an explicit worker-ID array (the ε case — a uniformly random permutation
 * of the full pool; this fixture picks one deterministic permutation per
 * task rather than drawing one, since "deterministic fixture data" rules
 * out an actual random draw). Either way this function computes real
 * propensities from the real formula — it never hand-types one.
 */
function buildExposureRecords(
  candidates: HeuristicInput[],
  shownOrder: 'heuristic' | string[],
  epsilon: number,
  topN: number,
): ExposureRecord[] {
  const poolSize = candidates.length
  const ranks = heuristicRanks(candidates)
  const order = shownOrder === 'heuristic' ? [...ranks.entries()].sort((a, b) => a[1] - b[1]).map(([id]) => id) : shownOrder
  return order.slice(0, Math.min(topN, poolSize)).map((workerId, i) => {
    const exposureRank = i + 1
    const heuristicRank = ranks.get(workerId)
    if (heuristicRank === undefined) throw new Error(`exposure fixture: unknown worker ${workerId}`)
    return { workerId, exposureRank, propensity: rankPropensity(exposureRank, heuristicRank, epsilon, poolSize) }
  })
}

/**
 * Per-task shown order. Five tasks take the deterministic ((1-ε)) branch;
 * t_05201 takes the ε (uniformly-random-permutation) branch — included
 * deliberately so the fixture set demonstrates a real "exposure diverged
 * sharply from any heuristic ordering" case, not just the calmer
 * deterministic-branch case every other task shows.
 */
const SHOWN_ORDER: Record<string, 'heuristic' | string[]> = {
  t_05201: ['w_5105', 'w_5106', 'w_5104'],
  t_05202: 'heuristic',
  t_05203: 'heuristic',
  t_05204: 'heuristic',
  t_05205: 'heuristic',
  t_05206: 'heuristic',
}

/** taskId -> workerId -> ExposureRecord, built once at module load. */
export const MOCK_EXPOSURE_RECORDS: Map<string, Map<string, ExposureRecord>> = new Map(
  MOCK_RANKING_TASKS.map((task) => {
    const inputs: HeuristicInput[] = task.candidates.map((c) => ({
      workerId: c.workerId,
      categoryMatch: c.features.categoryMatch,
      distanceRatio: c.features.distanceRatio,
    }))
    const records = buildExposureRecords(inputs, SHOWN_ORDER[task.taskId] ?? 'heuristic', EXPOSURE_POLICY.epsilon, EXPOSURE_POLICY.topN)
    return [task.taskId, new Map(records.map((r) => [r.workerId, r]))]
  }),
)
