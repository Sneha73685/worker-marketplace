import type { ServiceRequestUrgency } from '../lib/types'

/**
 * This tab's stored marketplace records (sessionStorage: this tab only,
 * gone when it closes) — the record FORMATS and their parsing. Where each
 * record lives and who may use it is accountRecovery.ts: every record is
 * scoped to the signed-in account that made it.
 *
 * Two kinds:
 *   - the current request: two backend IDs, nothing else (the page always
 *     restores from the backend);
 *   - a pending submission: a request sent (or about to be) whose outcome
 *     is not known yet — its Idempotency-Key and exact payload.
 *
 * Version 1 records (the unsuffixed keys below) are LEGACY: written before
 * sign-in existed, with no owner. They are only ever parsed here; nothing
 * writes them any more (accountRecovery.ts decides whether one may be
 * adopted). Version 2 records name their owner account and live under a
 * per-account key.
 *
 * Every storage access is guarded. A storage failure is never read as an
 * empty slot: the customer page fails closed (accountRecovery.ts).
 */

/** The LEGACY (version 1, ownerless) current-request key; version 2
 * records use `${RECOVERY_KEY}:<account id>`. */
export const RECOVERY_KEY = 'worker-marketplace.current-request'

/** A LEGACY current-request record: no owner. */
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

/** Validate a stored LEGACY current-request record. Pure: no storage access. */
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
export function sessionStore(): RecoveryStorage | null {
  try {
    return window.sessionStorage
  } catch {
    return null
  }
}

export function isUuid(value: unknown): value is string {
  return typeof value === 'string' && UUID.test(value)
}

// ---------------------------------------------------------------------------
// Pending submission: a service request this tab has sent (or is about to
// send) whose outcome it does not know yet. It holds the Idempotency-Key and
// the exact payload, so every retry — in this page or after a reload — is
// the SAME logical submission (same key, same body) and the backend creates
// at most one request for it. It is written before the POST and removed
// only once the outcome is known (pendingSubmission.ts, accountRecovery.ts).
//
// Privacy: unlike the recovery record it holds the request's own text — the
// free-text description (which a customer may have typed an address or
// number into), area, service, budget and urgency — plus the two IDs. Never
// the customer's name or phone. It lives in this tab's sessionStorage only,
// is readable by scripts on this origin, and is removed as soon as the
// submission is resolved.
// ---------------------------------------------------------------------------

/** The LEGACY (version 1, ownerless) pending-submission key; version 2
 * records use `${PENDING_SUBMISSION_KEY}:<account id>`. */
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

/** A LEGACY pending submission: no owner. */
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

/** crypto.randomUUID() output: lowercase, version 4. */
const IDEMPOTENCY_KEY = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/
/** marketplace/validation.py DESCRIPTION_MAX_LENGTH. */
const DESCRIPTION_MAX = 1000
const URGENCIES: readonly ServiceRequestUrgency[] = ['flexible', 'soon', 'urgent']

export function isIdempotencyKey(value: unknown): value is string {
  return typeof value === 'string' && IDEMPOTENCY_KEY.test(value)
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

export function hasExactKeys(r: Record<string, unknown>, keys: string): boolean {
  return Object.keys(r).sort().join(',') === keys
}

/** A stored payload, exactly as validate() in MarketplaceView produces it; null if not. */
export function parsePendingPayload(value: unknown): PendingRequestPayload | null {
  if (!isRecord(value) || !hasExactKeys(value, 'budget,categoryId,description,urgency,zoneId')) return null
  const { description, zoneId, categoryId, budget, urgency } = value
  if (typeof description !== 'string' || !description || description !== description.trim() || description.length > DESCRIPTION_MAX) return null
  if (typeof zoneId !== 'string' || !zoneId) return null
  if (categoryId !== null && (typeof categoryId !== 'string' || !categoryId)) return null
  if (budget !== null && (typeof budget !== 'number' || !Number.isSafeInteger(budget) || budget < 0)) return null
  if (urgency !== null && !URGENCIES.includes(urgency as ServiceRequestUrgency)) return null
  return { description, zoneId, categoryId, budget, urgency: urgency as ServiceRequestUrgency | null }
}

/** Validate a stored LEGACY pending submission. Pure: no storage access. */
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
  const request = parsePendingPayload(value.request)
  if (value.version !== 1 || !hasExactKeys(value, 'customerId,idempotencyKey,request,version') || customerId === null || request === null) {
    return { kind: 'orphaned', idempotencyKey: key, customerId }
  }
  return { kind: 'record', record: { version: 1, idempotencyKey: key, customerId, request } }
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
