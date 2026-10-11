/**
 * Resolving a pending submission (requestRecovery.ts) — the browser half of
 * idempotent request creation (docs/marketplace.md, "Idempotent creation").
 *
 * A submission is pending from just before its POST until its outcome is
 * known. Until then every attempt re-sends the SAME Idempotency-Key and the
 * SAME stored payload, so the backend converges every attempt — including a
 * delayed original still in transit — on one request. The key is given up
 * only when:
 *   - a request for it is found or created (adopted), or
 *   - the backend definitely rejected the payload (a 400 from its new-key
 *     validation, which writes nothing and rejects any other POST with the
 *     same key and body the same way).
 * A network failure, timeout, abort, 5xx, proxy error, unreadable response,
 * reload or lookup 404 never ends it: a lookup 404 only means "nothing
 * committed yet", so it is followed by the same POST again.
 *
 * A request found under the key that belongs to another customer, or a
 * lookup the backend refuses (403), is an ownership denial: never adopted,
 * never followed by a POST.
 *
 * Everything here is free of React and of real storage/network so the
 * protocol can be tested directly (pendingSubmission.test.ts). Where the
 * submission is stored, and for which account, is accountRecovery.ts.
 */
import { IDEMPOTENCY_KEY_NOT_FOUND, MarketplaceApiError } from '../lib/api'
import type { MarketplaceServiceRequest, NewServiceRequest } from '../lib/types'
import type { PendingRequestPayload } from './requestRecovery'

/** The calls the protocol makes (the real ones are in lib/api/marketplace.ts). */
export interface SubmissionApi {
  lookup(idempotencyKey: string, signal: AbortSignal): Promise<MarketplaceServiceRequest>
  create(input: NewServiceRequest, idempotencyKey: string, signal: AbortSignal): Promise<MarketplaceServiceRequest>
}

/** One logical submission: its key, the customer it was made for and the
 * exact payload. The same shape whatever record version stored it. */
export interface Submission {
  idempotencyKey: string
  customerId: string
  request: PendingRequestPayload
}

/** Where a pending submission was read from: this account's own record
 * ('scoped'), or a LEGACY ownerless record this account adopted because
 * its customer is this account's own ('legacy'; see accountRecovery.ts). */
export type PendingSource = 'scoped' | 'legacy'

/** What this page knows about an unresolved submission. Only ever the
 * signed-in account's own (accountRecovery.ts reads nothing else). */
export type PendingState =
  /** `persisted`: also in sessionStorage, so it survives a reload. */
  | { kind: 'record'; submission: Submission; source: PendingSource; persisted: boolean }
  /** A stored record whose key is usable but whose payload is not: it can
   * be looked up, never re-sent. */
  | { kind: 'orphaned'; idempotencyKey: string; customerId: string; source: PendingSource }

export type Resolution =
  /** `via`: 'created' — this first POST created it; 'retried' — a POST with
   * the stored key returned it; 'lookup' — found by key. `payloadMismatch`:
   * the backend refused the stored payload for this key (409) and the
   * request was then found by key — what is shown is what the backend has. */
  | { kind: 'adopted'; request: MarketplaceServiceRequest; via: 'created' | 'retried' | 'lookup'; payloadMismatch: boolean }
  /** Definite: nothing exists under the key, and nothing ever will. */
  | { kind: 'rejected'; error: MarketplaceApiError }
  /** Unknown, so the pending submission must be kept. 'ambiguous': the
   * attempt's outcome is not known; 'inconsistent': the backend's answer
   * contradicts the stored submission; 'orphaned': the stored payload is
   * unusable and nothing is committed under its key yet; 'not-owned': the
   * request under the key belongs to another customer, or the backend
   * refused to say (403) — an ownership denial, never "missing";
   * 'storage-unavailable': this tab's records could not be read or written,
   * so nothing was sent (accountRecovery.ts). */
  | { kind: 'unresolved'; reason: 'ambiguous' | 'inconsistent' | 'orphaned' | 'not-owned' | 'storage-unavailable'; error: unknown }

/** 400 codes from the backend's new-key validation (marketplace/routes.py
 * create_service_request, step 4). The backend checks the key first, under
 * its write lock: one of these means no request existed for the key, nothing
 * was written, and the same key and body will always be rejected the same
 * way — so the submission is over. 400 `malformed_request` and
 * `invalid_idempotency_key` are NOT here: they come before the key lookup
 * and say nothing about it. */
export const DEFINITE_REJECTION_CODES: readonly string[] = [
  'unknown_field',
  'read_only_field',
  'missing_fields',
  'invalid_field',
  'unknown_customer',
]

export type CreateFailure = 'rejected' | 'committed-unreadable' | 'key-conflict' | 'ambiguous'

/** How to read a failed keyed POST. */
export function classifyCreateFailure(error: unknown): CreateFailure {
  if (!(error instanceof MarketplaceApiError) || error.status === null) return 'ambiguous'
  // The backend answered success but the body was unusable: it exists.
  if (error.status >= 200 && error.status < 300) return 'committed-unreadable'
  if (error.status === 400 && error.code !== null && DEFINITE_REJECTION_CODES.includes(error.code)) return 'rejected'
  if (error.status === 409 && error.code === 'idempotency_key_reused') return 'key-conflict'
  // 5xx, proxy errors (an HTML 502/504 has no code), 400s from before the
  // key lookup, anything unexpected: the outcome is unknown.
  return 'ambiguous'
}

type Lookup =
  | { kind: 'found'; request: MarketplaceServiceRequest }
  | { kind: 'missing' }
  /** 403: the backend will not show this key's request to this caller. */
  | { kind: 'denied'; error: MarketplaceApiError }
  | { kind: 'failed'; error: unknown }

/** How to read a lookup's failure. Only the backend's own 404 code is
 * "not committed yet" — the one answer that may be followed by a POST; a
 * 404 from anywhere else (a proxy, a missing route) is just a failed
 * lookup, and a 403 is a denial. */
export function classifyLookupFailure(error: unknown): 'missing' | 'denied' | 'failed' {
  if (error instanceof MarketplaceApiError && error.status === 404 && error.code === IDEMPOTENCY_KEY_NOT_FOUND) return 'missing'
  if (error instanceof MarketplaceApiError && error.status === 403) return 'denied'
  return 'failed'
}

async function lookUp(api: SubmissionApi, idempotencyKey: string, signal: AbortSignal): Promise<Lookup> {
  try {
    return { kind: 'found', request: await api.lookup(idempotencyKey, signal) }
  } catch (error) {
    const kind = classifyLookupFailure(error)
    if (kind === 'missing') return { kind: 'missing' }
    if (kind === 'denied') return { kind: 'denied', error: error as MarketplaceApiError }
    return { kind: 'failed', error }
  }
}

const notOwned = (error: unknown): Resolution => ({ kind: 'unresolved', reason: 'not-owned', error })

function adoptIfOwned(
  request: MarketplaceServiceRequest,
  customerId: string,
  via: 'created' | 'retried' | 'lookup',
  payloadMismatch = false,
): Resolution {
  if (request.customerId !== customerId) return notOwned(null)
  return { kind: 'adopted', request, via, payloadMismatch }
}

/**
 * Settle a pending submission. With `lookupFirst` (every retry, and every
 * resolution after a reload) the key is looked up first: found → adopted;
 * 404 → the POST is sent again with the same key and stored payload. Without
 * it (the very first send of a brand-new key) the POST goes straight out.
 * Never throws; never invents a new key.
 */
export async function resolvePendingSubmission(
  record: Submission,
  api: SubmissionApi,
  signal: AbortSignal,
  { lookupFirst }: { lookupFirst: boolean },
): Promise<Resolution> {
  if (lookupFirst) {
    const found = await lookUp(api, record.idempotencyKey, signal)
    if (found.kind === 'found') return adoptIfOwned(found.request, record.customerId, 'lookup')
    if (found.kind === 'denied') return notOwned(found.error)
    if (found.kind === 'failed') return { kind: 'unresolved', reason: 'ambiguous', error: found.error }
  }

  let createError: unknown
  try {
    const request = await api.create({ customerId: record.customerId, ...record.request }, record.idempotencyKey, signal)
    return adoptIfOwned(request, record.customerId, lookupFirst ? 'retried' : 'created')
  } catch (error) {
    createError = error
  }
  if (signal.aborted) return { kind: 'unresolved', reason: 'ambiguous', error: createError }

  switch (classifyCreateFailure(createError)) {
    case 'rejected':
      return { kind: 'rejected', error: createError as MarketplaceApiError }
    case 'committed-unreadable': {
      const found = await lookUp(api, record.idempotencyKey, signal)
      if (found.kind === 'found') return adoptIfOwned(found.request, record.customerId, 'lookup')
      if (found.kind === 'denied') return notOwned(found.error)
      return { kind: 'unresolved', reason: 'ambiguous', error: createError }
    }
    case 'key-conflict': {
      // The key exists for a different body than the one stored here. Not a
      // replay: find what the backend actually has under the key.
      const found = await lookUp(api, record.idempotencyKey, signal)
      if (found.kind === 'found') return adoptIfOwned(found.request, record.customerId, 'lookup', true)
      if (found.kind === 'denied') return notOwned(found.error)
      if (found.kind === 'missing') return { kind: 'unresolved', reason: 'inconsistent', error: createError }
      return { kind: 'unresolved', reason: 'ambiguous', error: found.error }
    }
    case 'ambiguous':
      return { kind: 'unresolved', reason: 'ambiguous', error: createError }
  }
}

/** Settle an orphaned submission: its payload is unusable, so it can only be
 * looked up. A 404 leaves it unresolved — the original POST may still
 * arrive — and the page keeps blocking new submissions. */
export async function resolveOrphanedSubmission(
  orphan: { idempotencyKey: string; customerId: string },
  api: SubmissionApi,
  signal: AbortSignal,
): Promise<Resolution> {
  const found = await lookUp(api, orphan.idempotencyKey, signal)
  if (found.kind === 'found') return adoptIfOwned(found.request, orphan.customerId, 'lookup')
  if (found.kind === 'denied') return notOwned(found.error)
  if (found.kind === 'missing') return { kind: 'unresolved', reason: 'orphaned', error: null }
  return { kind: 'unresolved', reason: 'ambiguous', error: found.error }
}

/** What the Submit button does: while any submission is unresolved it
 * resolves that one — whatever the form now says — and only with none
 * pending may a new submission (with a new key) start. */
export function submitAction(pending: PendingState | null): 'new-submission' | 'resolve-pending' | 'check-orphan' {
  if (pending === null) return 'new-submission'
  return pending.kind === 'record' ? 'resolve-pending' : 'check-orphan'
}
