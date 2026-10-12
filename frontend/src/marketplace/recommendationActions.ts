import { generateRecommendations, getLatestRecommendations, MarketplaceApiError } from '../lib/api'
import type { MarketplaceRecommendations, MarketplaceServiceRequest } from '../lib/types'
import { isSessionLost } from './access'

/**
 * The customer Marketplace's recommendation reads and writes, kept free of
 * React so they can be tested with a stubbed API:
 *
 * - POST …/recommendations ranks the available workers and stores a NEW,
 *   append-only set; GET returns the latest stored set and never re-ranks.
 * - Refresh (loadStoredSet) reads; it generates only when no set was ever
 *   stored for an OPEN request.
 * - Search again (searchAgain) is the customer's explicit "rank again" for
 *   an empty result: always a POST, and only a genuinely new set counts.
 */

export interface RecommendationApi {
  generate(requestId: string, signal: AbortSignal): Promise<MarketplaceRecommendations>
  getLatest(requestId: string, signal: AbortSignal): Promise<MarketplaceRecommendations>
}

export const recommendationApi: RecommendationApi = { generate: generateRecommendations, getLatest: getLatestRecommendations }

/** POST a new recommendation set. A failed POST may still have stored its
 * set (a dropped or aborted request can commit on the server), so the
 * latest stored set is read before the failure is reported: a set that
 * exists is shown, never generated a second time. Used where no set is on
 * screen yet (a new request, or a Refresh that found none stored). */
export async function generateOnce(api: RecommendationApi, requestId: string, signal: AbortSignal): Promise<MarketplaceRecommendations> {
  try {
    return await api.generate(requestId, signal)
  } catch (error) {
    // A lost session refused the POST before anything was stored, and a
    // read now would be made for whoever is signed in instead: report it.
    if (signal.aborted || isSessionLost(error)) throw error
    try {
      return await api.getLatest(requestId, signal)
    } catch {
      throw error
    }
  }
}

/** Refresh's read: the latest stored set (GET, no re-ranking). Only if none
 * was ever stored and the request is still OPEN is one generated; a closed
 * request with none gives null. */
export async function loadStoredSet(
  api: RecommendationApi,
  requestId: string,
  isOpen: boolean,
  signal: AbortSignal,
): Promise<{ data: MarketplaceRecommendations; generated: boolean } | null> {
  try {
    return { data: await api.getLatest(requestId, signal), generated: false }
  } catch (error) {
    const noneStored = error instanceof MarketplaceApiError && error.code === 'recommendation_not_found'
    if (!noneStored) throw error
    if (!isOpen) return null
    return { data: await generateOnce(api, requestId, signal), generated: true }
  }
}

/** Search again is offered only for an empty stored result of an OPEN
 * request — the one case where ranking again can change what the customer
 * sees (workers may have joined or become available since). */
export function canSearchAgain(request: MarketplaceServiceRequest, shown: MarketplaceRecommendations | null): boolean {
  return request.status === 'OPEN' && shown !== null && shown.request.id === request.id && shown.workers.length === 0
}

export type SearchAgainOutcome =
  | { kind: 'searched'; data: MarketplaceRecommendations }
  /** No new set is shown: the shown result stays. `uncertain` when the
   * backend answered success but its response could not be read or
   * validated — a new set may well be stored, and Refresh status (a GET)
   * will show it. */
  /** `error`: only when the session was lost (access.ts isSessionLost),
   * so the page can re-check the session; absent for every other failure. */
  | { kind: 'failed'; message: string; code: string | null; uncertain: boolean; error?: unknown }

const KEEP = 'Your earlier result is still shown.'

/** POST a fresh set for the shown (empty) result. There is deliberately no
 * GET fallback: after a failed POST the latest stored set could be the old
 * empty one, and showing it would pass a failure off as a new empty result.
 * A response naming the set already shown is not a new search either. */
export async function searchAgain(api: RecommendationApi, shown: MarketplaceRecommendations, signal: AbortSignal): Promise<SearchAgainOutcome> {
  let data: MarketplaceRecommendations
  try {
    data = await api.generate(shown.request.id, signal)
  } catch (error) {
    if (signal.aborted) throw error
    if (succeededUnreadably(error)) {
      // Not retried: the set is probably stored, and a second POST would
      // store another. Refresh reads whatever is latest.
      return {
        kind: 'failed',
        uncertain: true,
        code: null,
        message: `The search may have saved a new result, but its response couldn’t be read. ${KEEP} Use Refresh status to load the latest saved result.`,
      }
    }
    const code = error instanceof MarketplaceApiError ? error.code : null
    return { kind: 'failed', uncertain: false, message: searchAgainError(error), code, ...(isSessionLost(error) ? { error } : {}) }
  }
  if (data.request.id !== shown.request.id || data.recommendationSet.id === shown.recommendationSet.id) {
    return { kind: 'failed', uncertain: false, message: `The marketplace didn’t return a new search. ${KEEP} Try Search again.`, code: null }
  }
  return { kind: 'searched', data }
}

/** The backend answered 2xx, but the body could not be read or validated
 * (the API client keeps the HTTP status for exactly this case). */
function succeededUnreadably(error: unknown): boolean {
  return error instanceof MarketplaceApiError && error.status !== null && error.status >= 200 && error.status < 300
}

function searchAgainError(error: unknown): string {
  if (!(error instanceof MarketplaceApiError)) return `The search failed. ${KEEP} Try Search again.`
  if (error.status === null) return `We couldn’t reach the marketplace. ${KEEP} Check your connection and try Search again.`
  switch (error.code) {
    case 'request_not_open':
      return 'This request is no longer open, so it can’t be searched again.'
    case 'recommender_unavailable':
      return `The recommendation system isn’t ready right now. ${KEEP} Try Search again in a moment.`
    default:
      // Backend messages carry no closing full stop.
      return `${/[.!?]$/.test(error.message) ? error.message : `${error.message}.`} ${KEEP} Try Search again.`
  }
}

/** The result to show after a Search again: the new set only if the search
 * produced one and the result it replaces is still the one on screen. */
export function resultAfterSearch(current: MarketplaceRecommendations, previousResult: MarketplaceRecommendations, outcome: SearchAgainOutcome): MarketplaceRecommendations {
  if (outcome.kind !== 'searched' || current.recommendationSet.id !== previousResult.recommendationSet.id) return current
  return outcome.data
}
