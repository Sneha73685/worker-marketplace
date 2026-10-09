import type { ServiceRequestUrgency } from '../lib/types'

/**
 * Same-tab recovery of the customer's current service request across page
 * reloads (sessionStorage: this tab only, gone when it closes). The record
 * holds two backend IDs and nothing else — no name, phone, description,
 * worker or recommendation data; the page always restores from the
 * backend. It is development-stage convenience, not authentication: anyone
 * holding the IDs can read the request through the unauthenticated API.
 * (The pending-submission record below, for a request not yet confirmed,
 * does hold the request's own fields — see there.)
 *
 * Every storage access is guarded: when sessionStorage is unavailable
 * (blocked, private mode, quota) recovery is simply off.
 */

export const RECOVERY_KEY = 'worker-marketplace.current-request'

export interface RecoveryRecord {
  version: 1
  customerId: string
  serviceRequestId: string
}

export type RecoveryRead =
  | { kind: 'none' }
  | { kind: 'record'; record: RecoveryRecord }
  /** Present but not a valid version-1 record. */
  | { kind: 'malformed' }

/** The subset of the Storage API used here (so tests can pass a stub). */
export type RecoveryStorage = Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>

/** Marketplace IDs are UUIDs (marketplace/db.py). */
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

/** Validate a stored value. Pure: no storage access. */
export function parseRecoveryRecord(raw: string | null): RecoveryRead {
  if (raw === null) return { kind: 'none' }
  let value: unknown
  try {
    value = JSON.parse(raw)
  } catch {
    return { kind: 'malformed' }
  }
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return { kind: 'malformed' }
  const r = value as Record<string, unknown>
  const keys = Object.keys(r).sort().join(',')
  if (keys !== 'customerId,serviceRequestId,version' || r.version !== 1) return { kind: 'malformed' }
  if (typeof r.customerId !== 'string' || !UUID.test(r.customerId)) return { kind: 'malformed' }
  if (typeof r.serviceRequestId !== 'string' || !UUID.test(r.serviceRequestId)) return { kind: 'malformed' }
  return { kind: 'record', record: { version: 1, customerId: r.customerId, serviceRequestId: r.serviceRequestId } }
}

/** This tab's sessionStorage, or null if the browser refuses access. */
function sessionStore(): RecoveryStorage | null {
  try {
    return window.sessionStorage
  } catch {
    return null
  }
}

/** Read the record; a malformed one is removed. Unavailable storage reads as 'none'. */
export function readRecoveryRecord(storage: RecoveryStorage | null = sessionStore()): RecoveryRead {
  if (!storage) return { kind: 'none' }
  let raw: string | null
  try {
    raw = storage.getItem(RECOVERY_KEY)
  } catch {
    return { kind: 'none' }
  }
  const read = parseRecoveryRecord(raw)
  if (read.kind === 'malformed') clearRecoveryRecord(storage)
  return read
}

/** Store the current request (replacing any previous one). False if it could not be stored. */
export function writeRecoveryRecord(ids: { customerId: string; serviceRequestId: string }, storage: RecoveryStorage | null = sessionStore()): boolean {
  if (!storage || !UUID.test(ids.customerId) || !UUID.test(ids.serviceRequestId)) return false
  const record: RecoveryRecord = { version: 1, customerId: ids.customerId, serviceRequestId: ids.serviceRequestId }
  try {
    storage.setItem(RECOVERY_KEY, JSON.stringify(record))
    return true
  } catch {
    return false
  }
}

export function clearRecoveryRecord(storage: RecoveryStorage | null = sessionStore()): void {
  try {
    storage?.removeItem(RECOVERY_KEY)
  } catch {
    // unavailable storage: nothing to clear
  }
}

// ---------------------------------------------------------------------------
// Pending submission: a service request this tab has sent (or is about to
// send) whose outcome it does not know yet. It holds the Idempotency-Key and
// the exact payload, so every retry — in this page or after a reload — is
// the SAME logical submission (same key, same body) and the backend creates
// at most one request for it. It is written before the POST and removed
// only once the outcome is known (see pendingSubmission.ts).
//
// Privacy: unlike the recovery record it holds the request's own text — the
// free-text description (which a customer may have typed an address or
// number into), area, service, budget and urgency — plus the two IDs. Never
// the customer's name or phone. It lives in this tab's sessionStorage only,
// is readable by scripts on this origin, and is removed as soon as the
// submission is resolved.
// ---------------------------------------------------------------------------

export const PENDING_SUBMISSION_KEY = 'worker-marketplace.pending-submission'

/** The request fields exactly as sent (validate() in MarketplaceView has
 * already trimmed and converted them). */
export interface PendingRequestPayload {
  description: string
  zoneId: string
  categoryId: string | null
  budget: number | null
  urgency: ServiceRequestUrgency | null
}

export interface PendingSubmission {
  version: 1
  /** Lowercase canonical UUID, the request's Idempotency-Key. */
  idempotencyKey: string
  customerId: string
  request: PendingRequestPayload
}

export type PendingRead =
  | { kind: 'none' }
  | { kind: 'record'; record: PendingSubmission }
  /** Not a valid record, but it names a usable key: a request may exist
   * under it, so it must be resolved by lookup — never discarded. */
  | { kind: 'orphaned'; idempotencyKey: string; customerId: string | null }
  /** Present but unusable, with no key to resolve. */
  | { kind: 'malformed' }
  /** Storage could not be read. */
  | { kind: 'unavailable' }

/** crypto.randomUUID() output: lowercase, version 4. */
const IDEMPOTENCY_KEY = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/
/** marketplace/validation.py DESCRIPTION_MAX_LENGTH. */
const DESCRIPTION_MAX = 1000
const URGENCIES: readonly ServiceRequestUrgency[] = ['flexible', 'soon', 'urgent']

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function hasExactKeys(r: Record<string, unknown>, keys: string): boolean {
  return Object.keys(r).sort().join(',') === keys
}

function parsePayload(value: unknown): PendingRequestPayload | null {
  if (!isRecord(value) || !hasExactKeys(value, 'budget,categoryId,description,urgency,zoneId')) return null
  const { description, zoneId, categoryId, budget, urgency } = value
  if (typeof description !== 'string' || !description || description !== description.trim() || description.length > DESCRIPTION_MAX) return null
  if (typeof zoneId !== 'string' || !zoneId) return null
  if (categoryId !== null && (typeof categoryId !== 'string' || !categoryId)) return null
  if (budget !== null && (typeof budget !== 'number' || !Number.isSafeInteger(budget) || budget < 0)) return null
  if (urgency !== null && !URGENCIES.includes(urgency as ServiceRequestUrgency)) return null
  return { description, zoneId, categoryId, budget, urgency: urgency as ServiceRequestUrgency | null }
}

/** Validate a stored pending submission. Pure: no storage access. */
export function parsePendingSubmission(raw: string | null): PendingRead {
  if (raw === null) return { kind: 'none' }
  let value: unknown
  try {
    value = JSON.parse(raw)
  } catch {
    return { kind: 'malformed' }
  }
  if (!isRecord(value)) return { kind: 'malformed' }
  const key = typeof value.idempotencyKey === 'string' && IDEMPOTENCY_KEY.test(value.idempotencyKey) ? value.idempotencyKey : null
  const customerId = typeof value.customerId === 'string' && UUID.test(value.customerId) ? value.customerId : null
  if (key === null) return { kind: 'malformed' }
  const request = parsePayload(value.request)
  if (value.version !== 1 || !hasExactKeys(value, 'customerId,idempotencyKey,request,version') || customerId === null || request === null) {
    return { kind: 'orphaned', idempotencyKey: key, customerId }
  }
  return { kind: 'record', record: { version: 1, idempotencyKey: key, customerId, request } }
}

/** Read the pending submission. Only a record with no usable key is
 * removed; an orphaned one is kept until it is resolved. */
export function readPendingSubmission(storage: RecoveryStorage | null = sessionStore()): PendingRead {
  if (!storage) return { kind: 'unavailable' }
  let raw: string | null
  try {
    raw = storage.getItem(PENDING_SUBMISSION_KEY)
  } catch {
    return { kind: 'unavailable' }
  }
  const read = parsePendingSubmission(raw)
  if (read.kind === 'malformed') clearPendingSubmission(storage)
  return read
}

/** Store the pending submission (replacing a resolved one). False — and
 * nothing written — if the record is invalid or storage refuses it. */
export function writePendingSubmission(record: PendingSubmission, storage: RecoveryStorage | null = sessionStore()): boolean {
  const raw = JSON.stringify(record)
  if (!storage || parsePendingSubmission(raw).kind !== 'record') return false
  try {
    storage.setItem(PENDING_SUBMISSION_KEY, raw)
    return true
  } catch {
    return false
  }
}

export function clearPendingSubmission(storage: RecoveryStorage | null = sessionStore()): void {
  try {
    storage?.removeItem(PENDING_SUBMISSION_KEY)
  } catch {
    // unavailable storage: nothing to clear
  }
}

/** A new Idempotency-Key. crypto.randomUUID needs a secure context
 * (https or localhost); elsewhere the same version-4 UUID is built from
 * crypto.getRandomValues. */
export function newIdempotencyKey(): string {
  if (typeof crypto.randomUUID === 'function') return crypto.randomUUID()
  const bytes = crypto.getRandomValues(new Uint8Array(16))
  bytes[6] = (bytes[6] & 0x0f) | 0x40
  bytes[8] = (bytes[8] & 0x3f) | 0x80
  const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('')
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`
}
