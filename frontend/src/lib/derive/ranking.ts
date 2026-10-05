import type { ModelRankResult, RankingCandidate } from '../types'

/** A live candidate: always carries M10's result (lib/api/ranking.ts builds it that way). */
export type LiveRankedCandidate = RankingCandidate & { primary: ModelRankResult }
/** A fixture candidate: always carries B1's result (lib/mock-data/ranking.ts). */
export type FixtureRankedCandidate = RankingCandidate & { b1: ModelRankResult }

export function isLiveRanked(c: RankingCandidate): c is LiveRankedCandidate {
  return c.primary !== null
}

export function isFixtureRanked(c: RankingCandidate): c is FixtureRankedCandidate {
  return c.b1 !== null
}
