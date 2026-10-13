import { getServiceRequestRating, MarketplaceApiError, RATING_ALREADY_SUBMITTED, REQUEST_NOT_COMPLETED, submitServiceRequestRating } from '../lib/api'
import type { JobRating, RatingSubmission, ServiceRequestRating } from '../lib/types'
import { sessionLost } from './access'

/**
 * Ratings (Marketplace M9): a customer rates their own COMPLETED request
 * once — a 1–5 score and an optional comment, shown to the worker. The
 * backend calls, and every decision the rating panel (CustomerRating.tsx)
 * makes, as plain functions.
 *
 * A rating POST can be stored even when its answer never arrives. So it is
 * NEVER sent again by itself: an unknown outcome is followed by a GET, and
 * only the customer, by pressing a button, ever sends it again — and then
 * exactly the same rating, which the backend answers with the stored one.
 */

/** The calls the panel makes (lib/api in the app, fakes in tests). */
export interface RatingApi {
  get(requestId: string, signal: AbortSignal): Promise<ServiceRequestRating>
  submit(requestId: string, submission: RatingSubmission, signal: AbortSignal): Promise<ServiceRequestRating>
}

export const RATING_API: RatingApi = {
  get: getServiceRequestRating,
  submit: async (requestId, submission, signal) => (await submitServiceRequestRating(requestId, submission, signal)).rating,
}

// ---------------------------------------------------------------------------
// The form: the backend's own rules (marketplace/validation.py)
// ---------------------------------------------------------------------------

export const RATING_SCORES = [1, 2, 3, 4, 5] as const
export const RATING_COMMENT_MAX = 500

/** What each score means, said the same way to the customer and the worker. */
export const SCORE_LABEL: Record<number, string> = {
  1: 'Poor',
  2: 'Fair',
  3: 'Good',
  4: 'Very good',
  5: 'Excellent',
}

/** "4 out of 5 — Very good". */
export function scoreText(score: number): string {
  return `${score} out of 5 — ${SCORE_LABEL[score] ?? ''}`.trim()
}

/** What the customer has entered so far: the comment exactly as typed. */
export interface RatingDraft {
  score: number | null
  comment: string
}

export const EMPTY_DRAFT: RatingDraft = { score: null, comment: '' }

export interface DraftErrors {
  score?: string
  comment?: string
}

/** Characters as the backend counts them (Unicode code points), so an
 * emoji is one, not two. */
export function commentLength(comment: string): number {
  return [...comment.trim()].length
}

/** Text the marketplace can store: no unpaired UTF-16 surrogate. */
function wellFormed(text: string): boolean {
  try {
    encodeURIComponent(text)
    return true
  } catch {
    return false
  }
}

/**
 * The rating to send, or why not. The comment is trimmed — as the backend
 * stores it — and an empty box sends no comment; but a comment of only
 * spaces is refused rather than silently dropped, as the backend refuses
 * it. At most 500 characters after trimming.
 */
export function validateDraft(draft: RatingDraft): { submission: RatingSubmission } | { errors: DraftErrors } {
  const errors: DraftErrors = {}
  const { score } = draft
  if (score === null || !Number.isInteger(score) || score < 1 || score > 5) errors.score = 'Choose a score from 1 to 5.'
  const trimmed = draft.comment.trim()
  if (draft.comment !== '' && trimmed === '') errors.comment = 'A comment can’t be only spaces. Write something, or leave it empty.'
  else if (commentLength(trimmed) > RATING_COMMENT_MAX) errors.comment = `Keep your comment to ${RATING_COMMENT_MAX} characters or fewer.`
  else if (!wellFormed(trimmed)) errors.comment = 'Your comment contains characters that can’t be saved. Please retype it.'
  if (errors.score || errors.comment) return { errors }
  return { submission: { score: score as number, comment: trimmed === '' ? null : trimmed } }
}

/** Whether a stored rating is exactly `submission` (the backend's own
 * test for an identical resend). */
export function sameRating(rating: JobRating, submission: RatingSubmission): boolean {
  return rating.score === submission.score && rating.comment === submission.comment
}

// ---------------------------------------------------------------------------
// The panel's states
// ---------------------------------------------------------------------------

export type RatingPanelState =
  | { step: 'loading' }
  /** The rating couldn't be read: nothing is offered until it is. */
  | { step: 'load-failed'; message: string }
  /** The request can't be rated (not COMPLETED, or not this customer's
   * now); `message` says why when a send was refused. */
  | { step: 'not-ratable'; message: string | null }
  /** A stored rating — final: ratings can't be changed. */
  | { step: 'saved'; rating: JobRating; note: string | null }
  | { step: 'form'; draft: RatingDraft; errors: DraftErrors; notice: string | null }
  /** The POST is in flight. */
  | { step: 'submitting'; draft: RatingDraft; submission: RatingSubmission }
  /** The POST's outcome is unknown: reading the rating back. */
  | { step: 'checking'; draft: RatingDraft; submission: RatingSubmission }
  /** The outcome is still unknown (the read failed too): only a check is offered. */
  | { step: 'unconfirmed'; draft: RatingDraft; submission: RatingSubmission; message: string }
  /** A read confirmed nothing was stored: the customer may send it again, by hand. */
  | { step: 'not-saved'; draft: RatingDraft; submission: RatingSubmission }

/** Fixed wording — never the server's own message, which can echo input. */
export const RATING_TEXT = {
  privacy: 'Your rating and comment are shown to the worker. Don’t include phone numbers, addresses or other personal details.',
  final: 'Ratings can’t be changed once they’re sent.',
  loadFailed: 'We couldn’t check this job’s rating. Check your connection and try again.',
  loadSessionLost: 'Your sign-in may have changed, so this job’s rating isn’t shown. If you’re still signed in, try again.',
  sessionLost: 'Your sign-in may have changed, so your rating wasn’t sent. Check that you’re still signed in, then send it again.',
  checking: 'We didn’t hear back from the marketplace, so we’re checking whether your rating was saved…',
  unconfirmed: 'We couldn’t confirm whether your rating was saved. Nothing will be sent again unless you choose to. Check again when your connection is back.',
  unconfirmedSession: 'We couldn’t confirm whether your rating was saved, because your sign-in may have changed. Check that you’re still signed in, then check again.',
  notSaved: 'Your rating wasn’t saved. You can send the same rating again.',
  alreadyRated: 'This job had already been rated, so your new rating wasn’t saved. Ratings can’t be changed.',
  notCompleted: 'This request can’t be rated: only completed jobs can be. Refresh your list to see its current status.',
  notFound: 'This request isn’t available any more. Refresh your list.',
  refused: (status: number) => `The marketplace didn’t accept this rating (error ${status}). Please check it and try again.`,
} as const

/** The panel's starting state, from the request's own rating. */
export function stateFromRating(read: ServiceRequestRating): RatingPanelState {
  if (read.rating !== null) return { step: 'saved', rating: read.rating, note: null }
  if (read.canRate) return { step: 'form', draft: EMPTY_DRAFT, errors: {}, notice: null }
  return { step: 'not-ratable', message: null }
}

/** Read the request's rating once. Null if aborted. */
export async function loadRating(
  api: Pick<RatingApi, 'get'>,
  session: { verify(): boolean },
  requestId: string,
  signal: AbortSignal,
): Promise<RatingPanelState | null> {
  try {
    const read = await api.get(requestId, signal)
    if (signal.aborted) return null
    return stateFromRating(read)
  } catch (error) {
    if (signal.aborted) return null
    if (sessionLost(error, session)) return { step: 'load-failed', message: RATING_TEXT.loadSessionLost }
    if (error instanceof MarketplaceApiError && error.code === 'service_request_not_found') return { step: 'not-ratable', message: RATING_TEXT.notFound }
    return { step: 'load-failed', message: RATING_TEXT.loadFailed }
  }
}

// ---------------------------------------------------------------------------
// Sending
// ---------------------------------------------------------------------------

export type SubmitOutcome =
  | { kind: 'saved'; rating: JobRating }
  /** The session is gone or someone else's: the backend refused the POST
   * before anything was written. */
  | { kind: 'session-lost' }
  /** A different rating was already stored (409): read it back. */
  | { kind: 'already-rated' }
  /** A definite refusal: nothing was stored. */
  | { kind: 'refused'; message: string; notRatable: boolean }
  /** No usable answer — unreachable, a 5xx, or a 2xx that couldn't be
   * read: the rating may or may not be stored. */
  | { kind: 'unknown' }

/** What a failed POST means. Only an answer the backend definitely gave
 * before writing anything is a refusal; anything else is unknown. */
export function classifySubmitFailure(error: unknown, session: { verify(): boolean }): SubmitOutcome {
  if (!(error instanceof MarketplaceApiError) || error.status === null || error.status >= 500 || error.status < 400) return { kind: 'unknown' }
  if (sessionLost(error, session)) return { kind: 'session-lost' }
  if (error.status === 409 && error.code === RATING_ALREADY_SUBMITTED) return { kind: 'already-rated' }
  if (error.status === 409 && error.code === REQUEST_NOT_COMPLETED) return { kind: 'refused', message: RATING_TEXT.notCompleted, notRatable: true }
  if (error.status === 404) return { kind: 'refused', message: RATING_TEXT.notFound, notRatable: true }
  return { kind: 'refused', message: RATING_TEXT.refused(error.status), notRatable: false }
}

/** Send `submission` exactly once. Null if aborted. Never retries. */
export async function sendRating(
  api: Pick<RatingApi, 'submit'>,
  session: { verify(): boolean },
  requestId: string,
  submission: RatingSubmission,
  signal: AbortSignal,
): Promise<SubmitOutcome | null> {
  try {
    const stored = await api.submit(requestId, submission, signal)
    if (signal.aborted) return null
    // A 2xx always carries the stored rating; anything else is unusable.
    return stored.rating === null ? { kind: 'unknown' } : { kind: 'saved', rating: stored.rating }
  } catch (error) {
    if (signal.aborted) return null
    return classifySubmitFailure(error, session)
  }
}

/** After an unknown outcome (or a 409 for an earlier rating): read the
 * rating back. Null if aborted. Never sends anything. */
export async function confirmRating(
  api: Pick<RatingApi, 'get'>,
  session: { verify(): boolean },
  requestId: string,
  draft: RatingDraft,
  submission: RatingSubmission,
  signal: AbortSignal,
): Promise<RatingPanelState | null> {
  let read: ServiceRequestRating
  try {
    read = await api.get(requestId, signal)
  } catch (error) {
    if (signal.aborted) return null
    const message = sessionLost(error, session) ? RATING_TEXT.unconfirmedSession : RATING_TEXT.unconfirmed
    return { step: 'unconfirmed', draft, submission, message }
  }
  if (signal.aborted) return null
  if (read.rating !== null) {
    return { step: 'saved', rating: read.rating, note: sameRating(read.rating, submission) ? null : RATING_TEXT.alreadyRated }
  }
  if (read.canRate) return { step: 'not-saved', draft, submission }
  return { step: 'not-ratable', message: RATING_TEXT.notCompleted }
}

/**
 * One customer-initiated send, through to what the panel shows: the POST
 * once, and — only if its outcome is unknown, or an earlier rating exists
 * — one GET (with `onChecking` called first, to show it). Null if aborted.
 * A definite refusal returns the form with the draft kept; nothing here
 * ever sends the POST a second time.
 */
export async function runSubmit(
  api: RatingApi,
  session: { verify(): boolean },
  requestId: string,
  draft: RatingDraft,
  submission: RatingSubmission,
  signal: AbortSignal,
  onChecking: (state: RatingPanelState) => void,
): Promise<RatingPanelState | null> {
  const outcome = await sendRating(api, session, requestId, submission, signal)
  if (outcome === null) return null
  switch (outcome.kind) {
    case 'saved':
      return { step: 'saved', rating: outcome.rating, note: null }
    case 'session-lost':
      return { step: 'form', draft, errors: {}, notice: RATING_TEXT.sessionLost }
    case 'refused':
      return outcome.notRatable ? { step: 'not-ratable', message: outcome.message } : { step: 'form', draft, errors: {}, notice: outcome.message }
    case 'already-rated':
    case 'unknown': {
      onChecking({ step: 'checking', draft, submission })
      return confirmRating(api, session, requestId, draft, submission, signal)
    }
  }
}
