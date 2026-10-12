import { MarketplaceApiError } from '../lib/api'
import type { MarketplaceServiceRequest, SignedInAccount } from '../lib/types'
import { resolveOrphanedSubmission, resolvePendingSubmission } from './pendingSubmission'
import type { PendingSource, PendingState, Resolution, Submission, SubmissionApi } from './pendingSubmission'
import {
  hasExactKeys,
  isIdempotencyKey,
  isRecord,
  isUuid,
  newIdempotencyKey,
  parsePendingPayload,
  parsePendingSubmission,
  parseRecoveryRecord,
  PENDING_SUBMISSION_KEY,
  RECOVERY_KEY,
  sessionStore,
} from './requestRecovery'
import type { PendingRequestPayload, RecoveryStorage } from './requestRecovery'

/**
 * Account-scoped recovery: which of this tab's stored records the
 * signed-in customer may use, and every write and removal of them.
 *
 * Each record is version 2, names its owner account and lives under that
 * account's own key (`<key>:<account id>`), so one account's records are
 * never read, replaced or removed while another is signed in — signing out
 * and in as someone else in the same tab leaves them exactly as they were,
 * pending submissions included, until their owner returns.
 *
 * A record is used — looked up, re-sent, restored, shown, acted on — only
 * when its owner account AND its customer are the signed-in account's own.
 * The customer the page acts for always comes from the session
 * (`recoveryOwner`), never from storage: a stored customer ID is only
 * compared with it.
 *
 * LEGACY records (version 1, the unsuffixed keys, written before sign-in
 * existed) have no owner. One is adopted only when its customer is exactly
 * the signed-in customer: it is first copied into this account's own
 * record (scoped before any request is made with it), and the legacy copy
 * is removed only once the backend's answer confirms it (the request is
 * this customer's, or the submission was definitively refused). Any other
 * legacy record stays inert and untouched: never looked up, sent, shown or
 * removed.
 *
 * This binds the browser's records to the signed-in account. It is not
 * authorization: the backend enforces customer ownership itself, and
 * answers another customer's request or key as not found.
 */

export type CustomerAccount = Extract<SignedInAccount, { role: 'customer' }>

/** Who the records are for: both IDs from the signed-in session. */
export interface RecoveryOwner {
  readonly accountId: string
  readonly customerId: string
}

export function recoveryOwner(account: SignedInAccount): RecoveryOwner {
  if (account.role !== 'customer') throw new Error('Only a customer account has customer request records.')
  return { accountId: account.account.id, customerId: account.profile.id }
}

export const scopedPendingKey = (accountId: string) => `${PENDING_SUBMISSION_KEY}:${accountId}`
export const scopedRequestKey = (accountId: string) => `${RECOVERY_KEY}:${accountId}`

export interface ScopedPendingRecord {
  version: 2
  ownerAccountId: string
  idempotencyKey: string
  customerId: string
  request: PendingRequestPayload
}

export interface ScopedRequestRecord {
  version: 2
  ownerAccountId: string
  customerId: string
  serviceRequestId: string
}

/** This account's saved current request. `source` 'legacy': adopted from
 * a legacy record, which is removed once the backend confirms it. */
export interface SavedRequest {
  serviceRequestId: string
  source: PendingSource
}

// ---------------------------------------------------------------------------
// Guarded storage access
// ---------------------------------------------------------------------------

/** One storage slot as read: genuinely empty, holding a value (still to
 * be parsed: valid, malformed or conflicting), or not readable at all. A
 * failed read is never "empty". */
export type SlotRead = { status: 'empty' } | { status: 'present'; raw: string } | { status: 'failed' }

export function readSlot(storage: RecoveryStorage, key: string): SlotRead {
  try {
    const raw = storage.getItem(key)
    return raw === null ? { status: 'empty' } : { status: 'present', raw }
  } catch {
    return { status: 'failed' }
  }
}

function write(storage: RecoveryStorage, key: string, value: string): boolean {
  try {
    storage.setItem(key, value)
    return true
  } catch {
    return false
  }
}

function remove(storage: RecoveryStorage, key: string): void {
  try {
    storage.removeItem(key)
  } catch {
    // unavailable storage: nothing to remove
  }
}

function parseJson(raw: string): unknown {
  try {
    return JSON.parse(raw)
  } catch {
    return undefined
  }
}

// ---------------------------------------------------------------------------
// Parsing, for one owner. Pure.
// ---------------------------------------------------------------------------

export type ScopedPendingRead =
  | { kind: 'none' }
  | { kind: 'record'; submission: Submission }
  /** This account's record, with a usable key but an unusable payload:
   * it can be looked up, never re-sent. */
  | { kind: 'orphaned'; idempotencyKey: string }
  /** Something this account cannot show is its own (unreadable, or another
   * owner or customer): never used, replaced or removed. */
  | { kind: 'foreign' }

export function parseScopedPending(raw: string | null, owner: RecoveryOwner): ScopedPendingRead {
  if (raw === null) return { kind: 'none' }
  const value = parseJson(raw)
  if (!isRecord(value)) return { kind: 'foreign' }
  if (value.version !== 2 || value.ownerAccountId !== owner.accountId || value.customerId !== owner.customerId || !isIdempotencyKey(value.idempotencyKey)) {
    return { kind: 'foreign' }
  }
  const request = parsePendingPayload(value.request)
  if (request === null || !hasExactKeys(value, 'customerId,idempotencyKey,ownerAccountId,request,version')) {
    return { kind: 'orphaned', idempotencyKey: value.idempotencyKey }
  }
  return { kind: 'record', submission: { idempotencyKey: value.idempotencyKey, customerId: owner.customerId, request } }
}

export type ScopedRequestRead = { kind: 'none' } | { kind: 'record'; serviceRequestId: string } | { kind: 'foreign' }

export function parseScopedRequest(raw: string | null, owner: RecoveryOwner): ScopedRequestRead {
  if (raw === null) return { kind: 'none' }
  const value = parseJson(raw)
  if (
    !isRecord(value) ||
    !hasExactKeys(value, 'customerId,ownerAccountId,serviceRequestId,version') ||
    value.version !== 2 ||
    value.ownerAccountId !== owner.accountId ||
    value.customerId !== owner.customerId ||
    !isUuid(value.serviceRequestId)
  ) {
    return { kind: 'foreign' }
  }
  return { kind: 'record', serviceRequestId: value.serviceRequestId }
}

type LegacyPending = { kind: 'none' } | { kind: 'record'; submission: Submission } | { kind: 'orphaned'; idempotencyKey: string } | { kind: 'unlinked' }

/** A legacy pending record, as far as this owner may use it: only one
 * whose customer is exactly this owner's customer. */
export function legacyPendingFor(raw: string | null, owner: RecoveryOwner): LegacyPending {
  const legacy = parsePendingSubmission(raw)
  if (legacy.kind === 'none') return { kind: 'none' }
  if (legacy.kind === 'record' && legacy.record.customerId === owner.customerId) {
    const { idempotencyKey, customerId, request } = legacy.record
    return { kind: 'record', submission: { idempotencyKey, customerId, request } }
  }
  if (legacy.kind === 'orphaned' && legacy.customerId === owner.customerId) return { kind: 'orphaned', idempotencyKey: legacy.idempotencyKey }
  return { kind: 'unlinked' }
}

type LegacyRequest = { kind: 'none' } | { kind: 'record'; serviceRequestId: string } | { kind: 'unlinked' }

export function legacyRequestFor(raw: string | null, owner: RecoveryOwner): LegacyRequest {
  const legacy = parseRecoveryRecord(raw)
  if (legacy.kind === 'none') return { kind: 'none' }
  if (legacy.kind === 'record' && legacy.record.customerId === owner.customerId) return { kind: 'record', serviceRequestId: legacy.record.serviceRequestId }
  return { kind: 'unlinked' }
}

type KeyHolder = { kind: 'none' | 'unlinked' | 'foreign' } | { kind: 'record'; submission: Submission } | { kind: 'orphaned'; idempotencyKey: string }

/** The Idempotency-Key a parsed pending record holds, if any. */
function keyOf(p: KeyHolder): string | null {
  if (p.kind === 'record') return p.submission.idempotencyKey
  if (p.kind === 'orphaned') return p.idempotencyKey
  return null
}

// ---------------------------------------------------------------------------
// Reading what this account may use
// ---------------------------------------------------------------------------

export interface AccountRecovery {
  /** This account's unresolved submission, if any. */
  pending: PendingState | null
  /** This account's saved current request, if any. */
  current: SavedRequest | null
  /** This account's own pending slot holds something unreadable: new
   * submissions wait rather than overwrite it. */
  pendingSlotBlocked: boolean
  /** This tab also holds records that can't be shown to be this account's.
   * They are left untouched and never used; at most a neutral notice. */
  unlinked: boolean
  /** This tab's records could not be read (storage refused, or is not
   * available at all). Fail closed: nothing is known, so nothing may be
   * sent, looked up, restored, written or removed on the assumption that
   * the slots are empty. */
  storageUnavailable: boolean
}

export const NO_RECOVERY: AccountRecovery = { pending: null, current: null, pendingSlotBlocked: false, unlinked: false, storageUnavailable: false }

const UNREADABLE: AccountRecovery = { ...NO_RECOVERY, storageUnavailable: true }

const rawOf = (slot: Exclude<SlotRead, { status: 'failed' }>): string | null => (slot.status === 'present' ? slot.raw : null)

/** What this tab holds for `owner`. Reads only: nothing is written or
 * removed, so merely opening the page never changes anyone's records. If
 * ANY of the slots this account's recovery depends on (its own two, and
 * the two legacy ones it might adopt) can't be read, the result is
 * `storageUnavailable` and holds nothing else. */
export function readAccountRecovery(owner: RecoveryOwner, storage: RecoveryStorage | null = sessionStore()): AccountRecovery {
  if (!storage) return UNREADABLE
  const slots = [
    readSlot(storage, scopedPendingKey(owner.accountId)),
    readSlot(storage, PENDING_SUBMISSION_KEY),
    readSlot(storage, scopedRequestKey(owner.accountId)),
    readSlot(storage, RECOVERY_KEY),
  ] as const
  const [scopedSlot, legacySlot, requestSlot, legacyRequestSlot] = slots
  if (scopedSlot.status === 'failed' || legacySlot.status === 'failed' || requestSlot.status === 'failed' || legacyRequestSlot.status === 'failed') {
    return UNREADABLE
  }
  const result: AccountRecovery = { ...NO_RECOVERY }

  const scoped = parseScopedPending(rawOf(scopedSlot), owner)
  const legacy = legacyPendingFor(rawOf(legacySlot), owner)
  if (legacy.kind === 'unlinked') result.unlinked = true
  if (scoped.kind === 'foreign') {
    result.pendingSlotBlocked = true
  } else if (scoped.kind !== 'none') {
    // An adopted legacy record that was already copied here keeps its
    // 'legacy' source, so the legacy copy is still removed once resolved.
    const source: PendingSource = legacy.kind !== 'none' && legacy.kind !== 'unlinked' && keyOf(legacy) === keyOf(scoped) ? 'legacy' : 'scoped'
    result.pending =
      scoped.kind === 'record'
        ? { kind: 'record', submission: scoped.submission, source, persisted: true }
        : { kind: 'orphaned', idempotencyKey: scoped.idempotencyKey, customerId: owner.customerId, source }
  } else if (legacy.kind === 'record') {
    result.pending = { kind: 'record', submission: legacy.submission, source: 'legacy', persisted: false }
  } else if (legacy.kind === 'orphaned') {
    result.pending = { kind: 'orphaned', idempotencyKey: legacy.idempotencyKey, customerId: owner.customerId, source: 'legacy' }
  }

  const scopedRequest = parseScopedRequest(rawOf(requestSlot), owner)
  const legacyRequest = legacyRequestFor(rawOf(legacyRequestSlot), owner)
  if (legacyRequest.kind === 'unlinked') result.unlinked = true
  if (scopedRequest.kind === 'foreign') {
    result.unlinked = true
  } else if (scopedRequest.kind === 'record') {
    const source: PendingSource = legacyRequest.kind === 'record' && legacyRequest.serviceRequestId === scopedRequest.serviceRequestId ? 'legacy' : 'scoped'
    result.current = { serviceRequestId: scopedRequest.serviceRequestId, source }
  } else if (legacyRequest.kind === 'record') {
    result.current = { serviceRequestId: legacyRequest.serviceRequestId, source: 'legacy' }
  }
  return result
}

// ---------------------------------------------------------------------------
// Writing and removing — only this account's own records, and only the
// record each call names (compare, then remove).
// ---------------------------------------------------------------------------

/** How storing a pending record went. Only 'saved' means it is stored:
 * 'conflict' — the slot holds another submission or something not this
 * account's (left as it is); 'unavailable' — the slot could not be read or
 * written (nothing is assumed about it). */
export type SaveResult = 'saved' | 'conflict' | 'unavailable'

/** Store `submission` as this account's pending record. Never overwrites
 * another submission or anything not this account's, and never writes
 * into a slot it could not read. */
export function savePending(owner: RecoveryOwner, submission: Submission, storage: RecoveryStorage | null = sessionStore()): SaveResult {
  if (submission.customerId !== owner.customerId) return 'conflict'
  if (!storage) return 'unavailable'
  const key = scopedPendingKey(owner.accountId)
  const existing = readSlot(storage, key)
  if (existing.status === 'failed') return 'unavailable'
  if (existing.status === 'present') {
    const current = parseScopedPending(existing.raw, owner)
    if (current.kind === 'foreign' || keyOf(current) !== submission.idempotencyKey) return 'conflict'
  }
  const record: ScopedPendingRecord = {
    version: 2,
    ownerAccountId: owner.accountId,
    idempotencyKey: submission.idempotencyKey,
    customerId: owner.customerId,
    request: submission.request,
  }
  const raw = JSON.stringify(record)
  if (parseScopedPending(raw, owner).kind !== 'record') return 'conflict'
  return write(storage, key, raw) ? 'saved' : 'unavailable'
}

/** Remove this account's pending record for `idempotencyKey` — and, for
 * an adopted legacy one, the legacy record too — each only if it still
 * holds that very submission. */
export function releasePending(
  owner: RecoveryOwner,
  pending: { idempotencyKey: string; source: PendingSource },
  storage: RecoveryStorage | null = sessionStore(),
): void {
  if (!storage) return
  // A slot that can't be read is never removed: compare, then remove.
  const key = scopedPendingKey(owner.accountId)
  const scopedSlot = readSlot(storage, key)
  if (scopedSlot.status === 'present') {
    const scoped = parseScopedPending(scopedSlot.raw, owner)
    if (scoped.kind !== 'foreign' && keyOf(scoped) === pending.idempotencyKey) remove(storage, key)
  }
  if (pending.source === 'legacy') {
    const legacySlot = readSlot(storage, PENDING_SUBMISSION_KEY)
    if (legacySlot.status === 'present') {
      const legacy = legacyPendingFor(legacySlot.raw, owner)
      if (legacy.kind !== 'unlinked' && keyOf(legacy) === pending.idempotencyKey) remove(storage, PENDING_SUBMISSION_KEY)
    }
  }
}

/** Undo the copy made when adopting a legacy pending record: the legacy
 * record itself stays as it was. */
function detachLegacyCopy(owner: RecoveryOwner, idempotencyKey: string, storage: RecoveryStorage | null): void {
  releasePending(owner, { idempotencyKey, source: 'scoped' }, storage)
}

/** Store `serviceRequestId` as this account's current request (replacing
 * this account's previous one). Refused if the slot holds a record that is
 * not this account's. */
export function saveCurrentRequest(owner: RecoveryOwner, serviceRequestId: string, storage: RecoveryStorage | null = sessionStore()): boolean {
  if (!storage || !isUuid(serviceRequestId)) return false
  const key = scopedRequestKey(owner.accountId)
  const existing = readSlot(storage, key)
  if (existing.status === 'failed') return false
  if (existing.status === 'present' && parseScopedRequest(existing.raw, owner).kind === 'foreign') return false
  const record: ScopedRequestRecord = { version: 2, ownerAccountId: owner.accountId, customerId: owner.customerId, serviceRequestId }
  return write(storage, key, JSON.stringify(record))
}

/** Remove the current-request records naming `serviceRequestId`, each
 * only if it still does: this account's own (`scoped`), and/or the legacy
 * record if it is this customer's (`legacy`). */
export function releaseCurrentRequest(
  owner: RecoveryOwner,
  serviceRequestId: string,
  which: { scoped: boolean; legacy: boolean },
  storage: RecoveryStorage | null = sessionStore(),
): void {
  if (!storage) return
  const key = scopedRequestKey(owner.accountId)
  const scopedSlot: SlotRead = which.scoped ? readSlot(storage, key) : { status: 'empty' }
  if (scopedSlot.status === 'present') {
    const scoped = parseScopedRequest(scopedSlot.raw, owner)
    if (scoped.kind === 'record' && scoped.serviceRequestId === serviceRequestId) remove(storage, key)
  }
  if (which.legacy) {
    const legacySlot = readSlot(storage, RECOVERY_KEY)
    if (legacySlot.status === 'present') {
      const legacy = legacyRequestFor(legacySlot.raw, owner)
      if (legacy.kind === 'record' && legacy.serviceRequestId === serviceRequestId) remove(storage, RECOVERY_KEY)
    }
  }
}

// ---------------------------------------------------------------------------
// The customer page's operations on its records
// ---------------------------------------------------------------------------

/** Begin a NEW logical submission for `owner`: a fresh Idempotency-Key,
 * the customer from the session, stored as this account's record BEFORE
 * any request is sent. Only with nothing pending (submitAction). If it
 * can't be stored, it is not started at all — nothing is sent, so a reload
 * can never lose track of a request that was sent — and the key is
 * simply never used. */
export function startSubmission(
  owner: RecoveryOwner,
  request: PendingRequestPayload,
  storage: RecoveryStorage | null = sessionStore(),
  key: string = newIdempotencyKey(),
): { ok: true; pending: PendingState } | { ok: false; reason: Exclude<SaveResult, 'saved'> } {
  const submission: Submission = { idempotencyKey: key, customerId: owner.customerId, request }
  const saved = savePending(owner, submission, storage)
  if (saved !== 'saved') return { ok: false, reason: saved }
  return { ok: true, pending: { kind: 'record', submission, source: 'scoped', persisted: true } }
}

export interface Settled {
  resolution: Resolution
  /** What is still pending afterwards (null once the outcome is known, or
   * once an adopted legacy record turned out not to be this customer's). */
  pending: PendingState | null
  /** Adopted: whether the request was stored as this account's current request. */
  recoveryWritten: boolean
}

function pendingCustomer(pending: PendingState): string {
  return pending.kind === 'record' ? pending.submission.customerId : pending.customerId
}

function pendingKey(pending: PendingState): string {
  return pending.kind === 'record' ? pending.submission.idempotencyKey : pending.idempotencyKey
}

/**
 * Settle `owner`'s pending submission with its own key and stored payload
 * (pendingSubmission.ts), then update this account's records:
 *   - adopted: the request becomes this account's current request, and
 *     only once that is stored is the pending record removed;
 *   - rejected: the pending record is removed;
 *   - not owned: an adopted legacy record goes back to being inert (its
 *     copy here is removed, the legacy record untouched); this account's
 *     own record is kept;
 *   - otherwise unresolved: nothing changes — same key, same payload next time.
 * A pending record whose customer is not `owner`'s is never sent. Null if
 * aborted (the page went away): everything stays as it was.
 */
export async function settleOwnedPending(
  owner: RecoveryOwner,
  pending: PendingState,
  api: SubmissionApi,
  signal: AbortSignal,
  { lookupFirst }: { lookupFirst: boolean },
  storage: RecoveryStorage | null = sessionStore(),
): Promise<Settled | null> {
  if (pendingCustomer(pending) !== owner.customerId) {
    return { resolution: { kind: 'unresolved', reason: 'not-owned', error: null }, pending: null, recoveryWritten: false }
  }
  let current = pending
  // An adopted legacy submission is scoped to this account before any
  // request is made with it (an orphan's payload can't be stored; it is
  // only ever looked up). If that copy can't be stored, nothing is sent:
  // the legacy record stays exactly as it was and this stays pending,
  // same key, for when storage works again.
  if (current.kind === 'record' && current.source === 'legacy' && !current.persisted) {
    if (savePending(owner, current.submission, storage) !== 'saved') {
      return { resolution: { kind: 'unresolved', reason: 'storage-unavailable', error: null }, pending: current, recoveryWritten: false }
    }
    current = { ...current, persisted: true }
  }

  const resolution =
    current.kind === 'record'
      ? await resolvePendingSubmission({ ...current.submission, customerId: owner.customerId }, api, signal, { lookupFirst })
      : await resolveOrphanedSubmission({ idempotencyKey: current.idempotencyKey, customerId: owner.customerId }, api, signal)
  if (signal.aborted) return null

  const release = { idempotencyKey: pendingKey(current), source: current.source }
  switch (resolution.kind) {
    case 'adopted': {
      const recoveryWritten = saveCurrentRequest(owner, resolution.request.id, storage)
      if (recoveryWritten) releasePending(owner, release, storage)
      return { resolution, pending: null, recoveryWritten }
    }
    case 'rejected':
      releasePending(owner, release, storage)
      return { resolution, pending: null, recoveryWritten: false }
    case 'unresolved':
      if (resolution.reason === 'not-owned' && current.source === 'legacy') {
        detachLegacyCopy(owner, release.idempotencyKey, storage)
        return { resolution, pending: null, recoveryWritten: false }
      }
      return { resolution, pending: current, recoveryWritten: false }
  }
}

/** What restoring a saved request needs: the one read, and — before a
 * 404 may release the record — a fresh check that the record's owner is
 * still the account the browser's shared session belongs to (true only
 * when confirmed; SessionController.confirmAccount in the app). */
export interface RestoreApi {
  getRequest(requestId: string, signal: AbortSignal): Promise<MarketplaceServiceRequest>
  confirmOwner(signal: AbortSignal): Promise<boolean>
}

export type RestoreOutcome =
  | { kind: 'restored'; request: MarketplaceServiceRequest }
  /** Gone, or not this customer's — established only by the backend's own
   * 404 `service_request_not_found` (which a foreign request also gets) or
   * by a returned request of another customer: never shown. This
   * account's record is released; a legacy record stays untouched. */
  | { kind: 'lost' }
  /** Not known right now (offline, server error): every record is kept. */
  | { kind: 'failed'; error: unknown }
  /** An adopted legacy record could not be scoped to this account (storage
   * refused): nothing was requested, the legacy record is untouched. */
  | { kind: 'storage-unavailable' }

/**
 * Restore `owner`'s saved request with a GET only. An adopted legacy
 * record is scoped to this account first. The request is returned — and
 * so may be shown — only once the backend says it is this customer's.
 * Null if aborted.
 */
export async function restoreOwnedRequest(
  owner: RecoveryOwner,
  saved: SavedRequest,
  api: RestoreApi,
  signal: AbortSignal,
  storage: RecoveryStorage | null = sessionStore(),
): Promise<RestoreOutcome | null> {
  // An adopted legacy record is scoped to this account before the lookup;
  // if that can't be stored, no lookup is made.
  if (saved.source === 'legacy' && !saveCurrentRequest(owner, saved.serviceRequestId, storage)) return { kind: 'storage-unavailable' }
  const lost = (): RestoreOutcome => {
    releaseCurrentRequest(owner, saved.serviceRequestId, { scoped: true, legacy: false }, storage)
    return { kind: 'lost' }
  }
  let request: MarketplaceServiceRequest
  try {
    request = await api.getRequest(saved.serviceRequestId, signal)
  } catch (error) {
    if (signal.aborted) return null
    // Only the endpoint's own "no such request for you" releases the record.
    // Every 403 it can return (wrong_role, loopback_only) is about the caller
    // or the transport, not the request, and a lost session, 5xx or network
    // failure says nothing about it either: kept, to retry.
    if (error instanceof MarketplaceApiError && error.status === 404 && error.code === 'service_request_not_found') {
      // That 404 is about whoever the session cookie — shared by every tab
      // — belongs to now. Release only once a fresh check confirms that is
      // still this record's owner; anyone else, or no answer: kept. The
      // GET is not retried, and a check that fails is "not confirmed".
      const confirmed = await api.confirmOwner(signal).catch(() => false)
      if (signal.aborted) return null
      return confirmed ? lost() : { kind: 'failed', error }
    }
    return { kind: 'failed', error }
  }
  if (signal.aborted) return null
  if (request.customerId !== owner.customerId) return lost()
  // Confirmed this customer's: an adopted legacy record has done its job
  // once this account's own copy holds it.
  if (saved.source === 'legacy') releaseCurrentRequest(owner, saved.serviceRequestId, { scoped: false, legacy: true }, storage)
  return { kind: 'restored', request }
}
