import {
  CONTACT_PHONE_CHANGED,
  CONTACT_SHARE_REQUIRED,
  CONTACT_SHARE_UNAVAILABLE,
  CUSTOMER_DETAILS_UNAVAILABLE,
  getServiceRequestAssignment,
  MarketplaceApiError,
} from '../lib/api'
import type { AcceptAnswer, MarketplaceServiceRequest, ServiceRequestAssignment, ServiceRequestStatus, SignedInAccount, WorkerJob } from '../lib/types'
import { customerSessionLost, sessionLost } from './access'
import type { WorkerActions } from './workerInbox'

/**
 * Accepted-job handoff (Marketplace M8): the pure decisions behind the
 * worker's consent to share their contact phone when accepting, the
 * customer's view of the assigned worker, the worker's view of an accepted
 * job's customer, and the worker's job history. No React, so it is
 * unit-tested; the pages only render what these decide.
 *
 * What crosses, and when, is the backend's decision: these only ever show
 * what an authorized endpoint returned for the job on screen, never a
 * phone or name from anywhere else.
 */

// ---------------------------------------------------------------------------
// Accepting, with consent (the worker)
// ---------------------------------------------------------------------------

/** Which way the worker is answering: share their contact phone with the
 * customer, or — only for a job the backend says can't share — accept
 * without sharing. */
export type AcceptChoice = 'share' | 'without-sharing'

export function choiceOf(answer: AcceptAnswer): AcceptChoice {
  return answer.shareContact ? 'share' : 'without-sharing'
}

/** Where one request's accept stands. Each step offers at most ONE answer
 * (offeredAnswer), so what is sent is never picked by anything but the step
 * the worker is looking at — and a "share" answer always names the phone
 * that step showed. */
export type ConsentStep =
  /** Reading the worker's own profile for the phone a consent would share.
   * `phoneChanged`: re-reading it because the backend said the number shown
   * before is no longer the profile's. */
  | { step: 'checking-phone'; phoneChanged: boolean }
  /** The phone couldn't be read: nothing can be consented to, nothing is sent. */
  | { step: 'phone-error'; message: string }
  /** Shows the exact phone; offers only "Accept and share" for that phone. */
  | { step: 'confirm'; phone: string; phoneChanged: boolean }
  /** The backend refused sharing for this job (409 contact_share_unavailable,
   * nothing changed); offers only "Accept without sharing". */
  | { step: 'no-sharing-possible' }
  /** Sent, but the answer never arrived: the accept may or may not have
   * happened. Offers only the SAME answer again — same choice, same phone. */
  | { step: 'outcome-unknown'; answer: AcceptAnswer; message: string }
  | { step: 'submitting'; answer: AcceptAnswer }

/** The one answer a step lets the worker send, or none. */
export function offeredAnswer(step: ConsentStep): AcceptAnswer | null {
  switch (step.step) {
    case 'confirm':
      return { shareContact: true, contactPhone: step.phone }
    case 'no-sharing-possible':
      return { shareContact: false }
    case 'outcome-unknown':
      return step.answer
    default:
      return null
  }
}

/** The one choice a step offers, or none (offeredAnswer's direction). */
export function offeredChoice(step: ConsentStep): AcceptChoice | null {
  const answer = offeredAnswer(step)
  return answer === null ? null : choiceOf(answer)
}

export type AcceptOutcome =
  | { kind: 'accepted'; request: MarketplaceServiceRequest; shared: boolean }
  /** 409 contact_share_unavailable to a "share" accept: nothing changed. */
  | { kind: 'no-sharing-possible' }
  /** 409 contact_share_required: this job needs consent; nothing changed. */
  | { kind: 'consent-required' }
  /** 409 contact_phone_changed: the profile phone is no longer the one
   * shown; nothing changed. A definite refusal — never "unknown". */
  | { kind: 'phone-changed' }
  /** The session is gone or someone else's: re-checked, nothing resent. */
  | { kind: 'session-lost' }
  /** Not this worker's any more, or no longer waiting (404 / another 409). */
  | { kind: 'conflict' }
  /** No usable answer: unreachable, 5xx, or an unreadable response. */
  | { kind: 'unknown'; message: string }
  /** A definite refusal of another kind: nothing changed. */
  | { kind: 'refused'; message: string }

/** Send exactly `answer`, once. Null if `signal` was aborted (the page went
 * away): nothing may be shown. Never retries — not even with the same answer. */
export async function submitAccept(
  actions: Pick<WorkerActions, 'accept'>,
  session: { verify(): boolean },
  requestId: string,
  answer: AcceptAnswer,
  signal: AbortSignal,
): Promise<AcceptOutcome | null> {
  let request: MarketplaceServiceRequest
  try {
    request = await actions.accept(requestId, answer, signal)
  } catch (error) {
    if (signal.aborted) return null
    if (sessionLost(error, session)) return { kind: 'session-lost' }
    return classifyAcceptFailure(error)
  }
  if (signal.aborted) return null
  return { kind: 'accepted', request, shared: answer.shareContact }
}

/** What a failed accept means. Only the backend's own 409s name a consent
 * outcome: contact_share_unavailable ("sharing isn't possible for this
 * job") and contact_phone_changed ("the number shown is out of date");
 * nothing else — a network error, a 5xx, another 409 — ever does. */
export function classifyAcceptFailure(error: unknown): Exclude<AcceptOutcome, { kind: 'accepted' | 'session-lost' }> {
  if (!(error instanceof MarketplaceApiError) || error.status === null || error.status >= 500 || error.status < 400) {
    return { kind: 'unknown', message: UNKNOWN_ACCEPT_MESSAGE }
  }
  if (error.status === 409 && error.code === CONTACT_SHARE_UNAVAILABLE) return { kind: 'no-sharing-possible' }
  if (error.status === 409 && error.code === CONTACT_SHARE_REQUIRED) return { kind: 'consent-required' }
  if (error.status === 409 && error.code === CONTACT_PHONE_CHANGED) return { kind: 'phone-changed' }
  if (error.status === 409 || error.code === 'service_request_not_found') return { kind: 'conflict' }
  return { kind: 'refused', message: `The marketplace didn’t accept this (error ${error.status}). Nothing was changed.` }
}

export const UNKNOWN_ACCEPT_MESSAGE =
  'We couldn’t confirm whether this job was accepted. Check your inbox: if it still says “Waiting for you”, you can try again with the same choice.'

/** The step after an accept that didn't succeed; null closes the consent
 * (the page then explains the outcome).
 *  - The fallback is offered ONLY after the backend said sharing is
 *    unavailable to a "share" accept.
 *  - A changed phone goes back to reading the phone: the worker must see
 *    the new number and agree to it again. Never the fallback, never a resend.
 *  - An unknown outcome keeps the exact answer that was sent. */
export function stepAfterFailure(outcome: Exclude<AcceptOutcome, { kind: 'accepted' }>, sent: AcceptAnswer): ConsentStep | null {
  switch (outcome.kind) {
    case 'no-sharing-possible':
      return sent.shareContact ? { step: 'no-sharing-possible' } : null
    case 'phone-changed':
      return sent.shareContact ? { step: 'checking-phone', phoneChanged: true } : null
    case 'unknown':
      return { step: 'outcome-unknown', answer: sent, message: outcome.message }
    default:
      return null
  }
}

/** Read the phone a consent would share. Null if aborted. */
export async function loadConsentPhone(
  actions: Pick<WorkerActions, 'loadContactPhone'>,
  session: { verify(): boolean },
  signal: AbortSignal,
  phoneChanged = false,
): Promise<ConsentStep | { step: 'session-lost' } | null> {
  try {
    const phone = await actions.loadContactPhone(signal)
    if (signal.aborted) return null
    return { step: 'confirm', phone, phoneChanged }
  } catch (error) {
    if (signal.aborted) return null
    if (sessionLost(error, session)) return { step: 'session-lost' }
    return {
      step: 'phone-error',
      message:
        error instanceof MarketplaceApiError && error.status !== null
          ? `We couldn’t read the contact phone on your profile (error ${error.status}), so this job can’t be accepted yet. Nothing was sent.`
          : 'We couldn’t read the contact phone on your profile, so this job can’t be accepted yet. Nothing was sent. Check your connection and try again.',
    }
  }
}

export const CONSENT_TEXT = {
  question: 'Accept this job and share your contact phone?',
  detail: (phone: string) =>
    `If you accept, this customer will see your profile contact phone, ${phone}, and you’ll see their name, while the job is in progress. If you change your profile contact phone later, they’ll see the new number instead.`,
  phoneNote: 'This is the contact phone on your profile, not necessarily the number you sign in with. To share a different one, change it on your profile first.',
  phoneChanged: 'Your profile contact phone changed since it was shown, so this job wasn’t accepted. Check the number below and confirm again.',
  confirm: 'Accept and share my phone',
  noShareQuestion: 'Contact sharing isn’t available for this job',
  noShareDetail:
    'This request was sent to you before contact sharing existed, so your phone can’t be shared with this customer, and you won’t see their name. Nothing has been accepted yet.',
  noShareConfirm: 'Accept without sharing',
  consentRequired: 'This job can only be accepted together with sharing your contact phone. Nothing was accepted. Open Accept again to see the phone that would be shared.',
  unresolved: 'Your last attempt to accept this job didn’t get an answer, so it may already have gone through.',
  retry: (answer: AcceptAnswer) =>
    answer.shareContact
      ? `Trying again sends the same answer: accept, and share your contact phone ${answer.contactPhone} with this customer.`
      : 'Trying again sends the same answer: accept without sharing contact details.',
} as const

/** A call refused because the session was lost (access.ts sessionLost):
 * the session is being re-checked, and nothing is retried or sent again on
 * its own. Fixed wording, as on the other marketplace pages. */
export const SESSION_LOST_TEXT =
  'Your sign-in may have changed, so this wasn’t done and nothing was sent again. We’re checking who’s signed in — if you’re still signed in, try again.'

// ---------------------------------------------------------------------------
// An accepted job's customer (the worker)
// ---------------------------------------------------------------------------

export type CustomerDetails =
  | { status: 'loading' }
  | { status: 'ready'; name: string }
  /** 409 customer_details_unavailable: e.g. accepted before contact sharing existed. */
  | { status: 'unavailable' }
  /** 404 service_request_not_found: no longer this worker's job. */
  | { status: 'gone' }
  | { status: 'session-lost' }
  | { status: 'error'; message: string }

/** Load one accepted job's customer name. Null if aborted. The name comes
 * from this endpoint's success and nothing else; every failure shows no
 * name at all. Never retried on its own. */
export async function loadCustomerDetails(
  actions: Pick<WorkerActions, 'loadCustomer'>,
  session: { verify(): boolean },
  requestId: string,
  signal: AbortSignal,
): Promise<CustomerDetails | null> {
  try {
    const customer = await actions.loadCustomer(requestId, signal)
    if (signal.aborted) return null
    return { status: 'ready', name: customer.customerName }
  } catch (error) {
    if (signal.aborted) return null
    if (sessionLost(error, session)) return { status: 'session-lost' }
    if (error instanceof MarketplaceApiError && error.status === 409 && error.code === CUSTOMER_DETAILS_UNAVAILABLE) return { status: 'unavailable' }
    if (error instanceof MarketplaceApiError && error.status === 404 && error.code === 'service_request_not_found') return { status: 'gone' }
    return {
      status: 'error',
      message:
        error instanceof MarketplaceApiError && error.status !== null
          ? `The customer’s name couldn’t be loaded (error ${error.status}).`
          : 'The customer’s name couldn’t be loaded. Check your connection.',
    }
  }
}

export const CUSTOMER_DETAILS_TEXT: Record<Exclude<CustomerDetails['status'], 'ready'>, string> = {
  loading: 'Loading the customer’s name…',
  unavailable: 'The customer’s name isn’t shared for this job.',
  gone: 'This job is no longer assigned to you. Refresh your inbox.',
  'session-lost': 'Your sign-in may have changed. We’re checking who’s signed in.',
  error: '',
}

// ---------------------------------------------------------------------------
// The assigned worker (the customer)
// ---------------------------------------------------------------------------

export interface AssignmentCalls {
  load(requestId: string, signal: AbortSignal): Promise<ServiceRequestAssignment>
}

/** The customer's assignment read. The request ID comes from the page's
 * own request; the session decides whose it may be (the backend answers
 * another customer's request exactly like a missing one). */
export function bindAssignment(
  account: SignedInAccount,
  load: (requestId: string, signal: AbortSignal) => Promise<ServiceRequestAssignment> = getServiceRequestAssignment,
): AssignmentCalls {
  if (account.role !== 'customer') throw new Error('Only a signed-in customer reads a request’s assignment.')
  return { load }
}

export type AssignmentState =
  | { status: 'loading' }
  | { status: 'ready'; assignment: ServiceRequestAssignment }
  | { status: 'session-lost' }
  | { status: 'error'; message: string }

/** Load one request's assignment. Null if aborted. */
export async function loadAssignment(
  calls: AssignmentCalls,
  session: { verify(): boolean },
  requestId: string,
  signal: AbortSignal,
): Promise<AssignmentState | null> {
  try {
    const assignment = await calls.load(requestId, signal)
    if (signal.aborted) return null
    return { status: 'ready', assignment }
  } catch (error) {
    if (signal.aborted) return null
    if (customerSessionLost(error, session)) return { status: 'session-lost' }
    return {
      status: 'error',
      message:
        error instanceof MarketplaceApiError && error.status !== null
          ? `The worker’s details couldn’t be loaded (error ${error.status}).`
          : 'The worker’s details couldn’t be loaded. Check your connection.',
    }
  }
}

/** Neutral wording per reason. `contact_not_shared` says only that the
 * details aren't available — never why (it covers more than one reason,
 * on purpose). */
export const CONTACT_UNAVAILABLE_TEXT: Record<NonNullable<ServiceRequestAssignment['contactUnavailableReason']>, string> = {
  no_worker_assigned: 'No worker is assigned to this request.',
  not_accepted: 'Their contact phone will appear here if they accept your request.',
  job_closed: 'This job is closed, so the worker’s contact phone is no longer shown.',
  contact_not_shared: 'The worker’s contact phone isn’t available for this job.',
}

export type AssignmentPresentation =
  | { kind: 'none' }
  | { kind: 'stale' }
  | { kind: 'worker'; worker: NonNullable<ServiceRequestAssignment['worker']>; phone: string | null; note: string | null }
  | { kind: 'no-worker'; note: string }

/** What the customer sees for the request on screen, whose status the page
 * shows as `displayedStatus`. A phone is shown only when this response
 * gave one for an ACCEPTED job and the page shows that job as ACCEPTED
 * too; if the two disagree (the request changed in between), nothing from
 * the response is shown until it is read again. */
export function assignmentPresentation(assignment: ServiceRequestAssignment, displayedStatus: ServiceRequestStatus): AssignmentPresentation {
  if (assignment.status !== displayedStatus) return { kind: 'stale' }
  if (assignment.worker === null) {
    return displayedStatus === 'OPEN' ? { kind: 'none' } : { kind: 'no-worker', note: CONTACT_UNAVAILABLE_TEXT.no_worker_assigned }
  }
  const phone = assignment.status === 'ACCEPTED' && assignment.contactUnavailableReason === null ? assignment.contactPhone : null
  const note = assignment.contactUnavailableReason === null ? null : CONTACT_UNAVAILABLE_TEXT[assignment.contactUnavailableReason]
  return { kind: 'worker', worker: assignment.worker, phone, note }
}

// ---------------------------------------------------------------------------
// Job history (the worker)
// ---------------------------------------------------------------------------

export type JobHistoryState =
  | { status: 'loading' }
  | { status: 'ready'; jobs: WorkerJob[] }
  | { status: 'session-lost' }
  | { status: 'error'; message: string }

/** Load the history once. Null if aborted. */
export async function loadJobHistory(
  actions: Pick<WorkerActions, 'loadJobHistory'>,
  session: { verify(): boolean },
  signal: AbortSignal,
): Promise<JobHistoryState | null> {
  try {
    const history = await actions.loadJobHistory(signal)
    if (signal.aborted) return null
    return { status: 'ready', jobs: history.jobs }
  } catch (error) {
    if (signal.aborted) return null
    if (sessionLost(error, session)) return { status: 'session-lost' }
    return {
      status: 'error',
      message:
        error instanceof MarketplaceApiError && error.status !== null
          ? `Your past jobs couldn’t be loaded (error ${error.status}). Please try again.`
          : 'Your past jobs couldn’t be loaded. Check your connection and try again.',
    }
  }
}

/** How a finished job ended, in the worker's terms. */
export function jobOutcome(job: WorkerJob): { label: string; at: string | null } {
  if (job.status === 'COMPLETED') return { label: 'Completed', at: job.completedAt }
  return { label: job.acceptedAt ? 'Cancelled by the customer after you accepted' : 'Cancelled by the customer before you answered', at: job.cancelledAt }
}
