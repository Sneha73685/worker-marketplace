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
 * Everything here is free of React and of real storage/network so the
 * protocol can be tested directly (pendingSubmission.test.ts).
 */
import { IDEMPOTENCY_KEY_NOT_FOUND, MarketplaceApiError } from '../lib/api'
import type { MarketplaceServiceRequest, NewServiceRequest } from '../lib/types'
import { clearPendingSubmission, writeRecoveryRecord } from './requestRecovery'
import type { PendingSubmission, RecoveryStorage } from './requestRecovery'

/** The calls the protocol makes (the real ones are in lib/api/marketplace.ts). */
export interface SubmissionApi {
  lookup(idempotencyKey: string, signal: AbortSignal): Promise<MarketplaceServiceRequest>
  create(input: NewServiceRequest, idempotencyKey: string, signal: AbortSignal): Promise<MarketplaceServiceRequest>
}

/** What this page knows about an unresolved submission. */
export type PendingState =
  /** `persisted`: also in sessionStorage, so it survives a reload. */
  | { kind: 'record'; record: PendingSubmission; persisted: boolean }
  /** A stored record whose key is usable but whose payload is not: it can
   * be looked up, never re-sent. */
  | { kind: 'orphaned'; idempotencyKey: string; customerId: string | null }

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
   * unusable and nothing is committed under its key yet. */
  | { kind: 'unresolved'; reason: 'ambiguous' | 'inconsistent' | 'orphaned'; error: unknown }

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

type Lookup = { kind: 'found'; request: MarketplaceServiceRequest } | { kind: 'missing' } | { kind: 'failed'; error: unknown }

async function lookUp(api: SubmissionApi, idempotencyKey: string, signal: AbortSignal): Promise<Lookup> {
  try {
    return { kind: 'found', request: await api.lookup(idempotencyKey, signal) }
  } catch (error) {
    // Only the backend's own 404 code means "not committed yet"; a 404 from
    // anywhere else (a proxy, a missing route) is just a failed lookup.
    if (error instanceof MarketplaceApiError && error.status === 404 && error.code === IDEMPOTENCY_KEY_NOT_FOUND) return { kind: 'missing' }
    return { kind: 'failed', error }
  }
}

function adoptIfOwned(
  request: MarketplaceServiceRequest,
  customerId: string | null,
  via: 'created' | 'retried' | 'lookup',
  payloadMismatch = false,
): Resolution {
  if (customerId !== null && request.customerId !== customerId) {
    return { kind: 'unresolved', reason: 'inconsistent', error: null }
  }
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
  record: PendingSubmission,
  api: SubmissionApi,
  signal: AbortSignal,
  { lookupFirst }: { lookupFirst: boolean },
): Promise<Resolution> {
  if (lookupFirst) {
    const found = await lookUp(api, record.idempotencyKey, signal)
    if (found.kind === 'found') return adoptIfOwned(found.request, record.customerId, 'lookup')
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
      return { kind: 'unresolved', reason: 'ambiguous', error: createError }
    }
    case 'key-conflict': {
      // The key exists for a different body than the one stored here. Not a
      // replay: find what the backend actually has under the key.
      const found = await lookUp(api, record.idempotencyKey, signal)
      if (found.kind === 'found') return adoptIfOwned(found.request, record.customerId, 'lookup', true)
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
  orphan: { idempotencyKey: string; customerId: string | null },
  api: SubmissionApi,
  signal: AbortSignal,
): Promise<Resolution> {
  const found = await lookUp(api, orphan.idempotencyKey, signal)
  if (found.kind === 'found') return adoptIfOwned(found.request, orphan.customerId, 'lookup')
  if (found.kind === 'missing') return { kind: 'unresolved', reason: 'orphaned', error: null }
  return { kind: 'unresolved', reason: 'ambiguous', error: found.error }
}

/** The storage side of a resolution. Adopted: the normal recovery record is
 * written FIRST, and the pending record is removed only if that write
 * succeeded — otherwise it stays, so a reload can still find the request by
 * its key. Rejected: the pending record is removed. Unresolved: nothing
 * changes. */
export function persistResolution(
  resolution: Resolution,
  storage?: RecoveryStorage | null,
): { recoveryWritten: boolean; pendingCleared: boolean } {
  // `storage` undefined: the helpers' default, this tab's sessionStorage.
  if (resolution.kind === 'adopted') {
    const recoveryWritten = writeRecoveryRecord({ customerId: resolution.request.customerId, serviceRequestId: resolution.request.id }, storage)
    if (recoveryWritten) clearPendingSubmission(storage)
    return { recoveryWritten, pendingCleared: recoveryWritten }
  }
  if (resolution.kind === 'rejected') {
    clearPendingSubmission(storage)
    return { recoveryWritten: false, pendingCleared: true }
  }
  return { recoveryWritten: false, pendingCleared: false }
}

/** What the Submit button does: while any submission is unresolved it
 * resolves that one — whatever the form now says — and only with none
 * pending may a new submission (with a new key) start. */
export function submitAction(pending: PendingState | null): 'new-submission' | 'resolve-pending' | 'check-orphan' {
  if (pending === null) return 'new-submission'
  return pending.kind === 'record' ? 'resolve-pending' : 'check-orphan'
}
