/**
 * Same-tab recovery of the customer's current service request across page
 * reloads (sessionStorage: this tab only, gone when it closes). The record
 * holds two backend IDs and nothing else — no name, phone, description,
 * worker or recommendation data; the page always restores from the
 * backend. It is development-stage convenience, not authentication: anyone
 * holding the IDs can read the request through the unauthenticated API.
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
