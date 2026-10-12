import { listCustomerServiceRequests, MarketplaceApiError } from '../lib/api'
import type { CustomerServiceRequests, MarketplaceServiceRequest, ServiceRequestStatus, SignedInAccount } from '../lib/types'
import { sessionLost } from './access'
import { readAccountRecovery, saveCurrentRequest } from './accountRecovery'
import type { AccountRecovery, RecoveryOwner } from './accountRecovery'
import { sessionStore } from './requestRecovery'
import type { RecoveryStorage } from './requestRecovery'

/**
 * The customer's request history (/marketplace/requests): the backend
 * calls, bound to the signed-in customer, and the page's pure decisions.
 *
 * The list is the backend's own (GET …/customers/<id>/service-requests),
 * in its order — newest first — and shows only what that response holds:
 * no worker names, and a request a worker declined is simply OPEN again.
 * The customer ID sent is ALWAYS the session's own customer profile ID;
 * the backend enforces ownership itself.
 *
 * The page never changes a request. "Open" hands one to the Marketplace
 * page through this account's saved-request record
 * (accountRecovery.saveCurrentRequest), whose existing restore, status and
 * cancellation flow stays the only place a request is acted on.
 */

/** The call the history makes (lib/api in the app, fakes in tests). */
export interface CustomerHistoryApi {
  list(customerId: string, signal: AbortSignal): Promise<CustomerServiceRequests>
}

export const CUSTOMER_HISTORY_API: CustomerHistoryApi = { list: listCustomerServiceRequests }

export interface CustomerHistory {
  /** The signed-in customer's own profile ID. */
  readonly customerId: string
  load(signal: AbortSignal): Promise<CustomerServiceRequests>
}

/** The history calls for `account`, which must be a customer. */
export function bindCustomerHistory(account: SignedInAccount, api: CustomerHistoryApi = CUSTOMER_HISTORY_API): CustomerHistory {
  if (account.role !== 'customer') throw new Error('Only a signed-in customer has a request history.')
  const customerId = account.profile.id
  return { customerId, load: (signal) => api.list(customerId, signal) }
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

export type HistoryOutcome =
  | { kind: 'ready'; requests: MarketplaceServiceRequest[] }
  /** The session this page acts for is gone or someone else's: the session
   * is re-checked (sessionLost); nothing of the list is shown. */
  | { kind: 'session-lost' }
  | { kind: 'failed'; message: string }

/** Load the history once. Null if `signal` was aborted (the page went
 * away, or a newer load replaced this one): its answer must not be shown. */
export async function loadHistory(history: CustomerHistory, session: { verify(): boolean }, signal: AbortSignal): Promise<HistoryOutcome | null> {
  let list: CustomerServiceRequests
  try {
    list = await history.load(signal)
  } catch (error) {
    if (signal.aborted) return null
    if (sessionLost(error, session)) return { kind: 'session-lost' }
    return { kind: 'failed', message: historyFailureMessage(error) }
  }
  if (signal.aborted) return null
  return { kind: 'ready', requests: list.serviceRequests }
}

/** Fixed wording: never the server's own message, which can echo input. */
export function historyFailureMessage(error: unknown): string {
  if (error instanceof MarketplaceApiError && error.status !== null) {
    return error.status >= 500
      ? `The marketplace couldn’t load your requests right now (error ${error.status}). Please try again.`
      : `The marketplace couldn’t load your requests (error ${error.status}). Please try again.`
  }
  return 'We couldn’t load your requests. Check your connection and try again.'
}

// ---------------------------------------------------------------------------
// What a request shows
// ---------------------------------------------------------------------------

/** One line on the request's current status, from the record alone: no
 * worker is named, and OPEN means no worker holds it now (whether or not
 * one declined it earlier — the record doesn't say). */
export const STATUS_DETAIL: Record<ServiceRequestStatus, string> = {
  OPEN: 'No worker has this request right now. Open it to choose one.',
  REQUESTED: 'Sent to a worker, who hasn’t accepted it yet.',
  ACCEPTED: 'A worker accepted this request.',
  COMPLETED: 'The worker marked this job as completed.',
  CANCELLED: 'You cancelled this request.',
}

type Timestamp = 'createdAt' | 'requestedAt' | 'acceptedAt' | 'completedAt' | 'cancelledAt'

const TIMELINE: ReadonlyArray<{ field: Timestamp; label: string }> = [
  { field: 'createdAt', label: 'Created' },
  { field: 'requestedAt', label: 'Sent to a worker' },
  { field: 'acceptedAt', label: 'Accepted' },
  { field: 'completedAt', label: 'Completed' },
  { field: 'cancelledAt', label: 'Cancelled' },
]

/** The lifecycle times the record actually holds, in lifecycle order. A
 * cancelled request keeps the times it had before; a declined one has
 * lost its "sent" time (the backend clears it). */
export function requestTimeline(request: MarketplaceServiceRequest): Array<{ label: string; at: string }> {
  return TIMELINE.flatMap(({ field, label }) => {
    const at = request[field]
    return at === null ? [] : [{ label, at }]
  })
}

// ---------------------------------------------------------------------------
// Opening a request on the Marketplace page
// ---------------------------------------------------------------------------

/** Why requests can't be opened from this tab right now, or null.
 * 'pending-first': this account has an unconfirmed (or unreadable)
 * submission here. The Marketplace page resolves it before restoring a
 * saved request, and adopting it replaces the saved request — so opening
 * another one now would be silently overridden. 'storage-unavailable':
 * this tab's records can't be read, and recovery fails closed. */
export type OpenBlock = 'pending-first' | 'storage-unavailable'

export function openBlock(recovery: AccountRecovery): OpenBlock | null {
  if (recovery.storageUnavailable) return 'storage-unavailable'
  if (recovery.pending !== null || recovery.pendingSlotBlocked) return 'pending-first'
  return null
}

export type OpenOutcome =
  | 'opened'
  /** Not in the list this page loaded for this customer: never saved. */
  | 'not-listed'
  | OpenBlock
  /** The saved-request record couldn't be written (refused, or the slot
   * holds something that isn't this account's): nothing was changed. */
  | 'not-saved'

/**
 * Make `requestId` this account's saved current request, so the
 * Marketplace page restores it (a GET, checked against the session's
 * customer, as after any reload). Only a request in `listed` — the list
 * the backend returned for this customer — and only while nothing else in
 * this tab would take its place. Records are re-read here, at the moment
 * of opening; nothing is removed, and no pending submission is touched.
 */
export function openFromHistory(
  owner: RecoveryOwner,
  requestId: string,
  listed: readonly MarketplaceServiceRequest[],
  storage: RecoveryStorage | null = sessionStore(),
): OpenOutcome {
  if (!listed.some((r) => r.id === requestId && r.customerId === owner.customerId)) return 'not-listed'
  const blocked = openBlock(readAccountRecovery(owner, storage))
  if (blocked) return blocked
  return saveCurrentRequest(owner, requestId, storage) ? 'opened' : 'not-saved'
}

/** What the page says when requests can't be opened. Fixed wording. */
export const OPEN_BLOCK_MESSAGE: Record<OpenBlock | 'not-saved' | 'not-listed', string> = {
  'pending-first':
    'A request you sent from this tab hasn’t been confirmed yet. Finish it on the Marketplace page first; until then, requests can’t be opened from here.',
  'storage-unavailable':
    'This tab can’t read or save your request records right now, so requests can’t be opened from here. Allow this site’s storage in your browser, then reload the page.',
  'not-saved': 'This request couldn’t be opened in this tab. Reload the page and try again, or open the Marketplace in a new tab.',
  'not-listed': 'This request isn’t in your list any more. Refresh the list and try again.',
}
