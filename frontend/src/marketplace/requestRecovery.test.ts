import { afterEach, describe, expect, it, vi } from 'vitest'
import {
  clearPendingSubmission,
  newIdempotencyKey,
  parsePendingSubmission,
  PENDING_SUBMISSION_KEY,
  readPendingSubmission,
  writePendingSubmission,
} from './requestRecovery'
import type { PendingSubmission, RecoveryStorage } from './requestRecovery'

const KEY = '3f1c2b9a-7d4e-4a1b-9c3d-2e5f6a7b8c9d'
const CUSTOMER = 'a1b2c3d4-e5f6-4789-8abc-def012345678'

function validRecord(overrides: Partial<PendingSubmission> = {}): PendingSubmission {
  return {
    version: 1,
    idempotencyKey: KEY,
    customerId: CUSTOMER,
    request: { description: 'Kitchen tap is leaking', zoneId: 'koramangala', categoryId: 'plumbing', budget: 500, urgency: 'soon' },
    ...overrides,
  }
}

/** A Map-backed Storage stub that can be told to throw. */
function stubStorage(initial: Record<string, string> = {}, fail: { get?: boolean; set?: boolean; remove?: boolean } = {}) {
  const items = new Map(Object.entries(initial))
  const storage: RecoveryStorage = {
    getItem: (key) => {
      if (fail.get) throw new Error('SecurityError')
      return items.get(key) ?? null
    },
    setItem: (key, value) => {
      if (fail.set) throw new Error('QuotaExceededError')
      items.set(key, value)
    },
    removeItem: (key) => {
      if (fail.remove) throw new Error('SecurityError')
      items.delete(key)
    },
  }
  return { storage, items }
}

describe('parsePendingSubmission', () => {
  it('accepts a valid record', () => {
    expect(parsePendingSubmission(JSON.stringify(validRecord()))).toEqual({ kind: 'record', record: validRecord() })
  })

  it('accepts null optional fields', () => {
    const record = validRecord({ request: { description: 'Fan', zoneId: 'jayanagar', categoryId: null, budget: null, urgency: null } })
    expect(parsePendingSubmission(JSON.stringify(record))).toEqual({ kind: 'record', record })
  })

  it('reads a missing value as none', () => {
    expect(parsePendingSubmission(null)).toEqual({ kind: 'none' })
  })

  it.each([
    ['not JSON', '{oops'],
    ['an array', '[]'],
    ['a string', '"x"'],
    ['null', 'null'],
    ['no key', JSON.stringify({ ...validRecord(), idempotencyKey: undefined })],
    ['an uppercase key', JSON.stringify(validRecord({ idempotencyKey: KEY.toUpperCase() }))],
    ['a non-UUID key', JSON.stringify(validRecord({ idempotencyKey: 'abc' }))],
    ['a non-v4 key', JSON.stringify(validRecord({ idempotencyKey: '3f1c2b9a-7d4e-1a1b-9c3d-2e5f6a7b8c9d' }))],
  ])('discards a record with no usable key: %s', (_label, raw) => {
    expect(parsePendingSubmission(raw)).toEqual({ kind: 'malformed' })
  })

  const payload = validRecord().request
  it.each([
    ['wrong version', { ...validRecord(), version: 2 }],
    ['an extra top-level field', { ...validRecord(), phone: '9800000000' }],
    ['a missing customer', { ...validRecord(), customerId: undefined }],
    ['a bad customer id', { ...validRecord(), customerId: 'nope' }],
    ['no payload', { ...validRecord(), request: undefined }],
    ['a payload array', { ...validRecord(), request: [] }],
    ['an extra payload field', { ...validRecord(), request: { ...payload, name: 'Asha' } }],
    ['a missing payload field', { ...validRecord(), request: { ...payload, urgency: undefined } }],
    ['an empty description', { ...validRecord(), request: { ...payload, description: '' } }],
    ['an untrimmed description', { ...validRecord(), request: { ...payload, description: ' tap ' } }],
    ['a too-long description', { ...validRecord(), request: { ...payload, description: 'x'.repeat(1001) } }],
    ['an empty zone', { ...validRecord(), request: { ...payload, zoneId: '' } }],
    ['a numeric category', { ...validRecord(), request: { ...payload, categoryId: 7 } }],
    ['a negative budget', { ...validRecord(), request: { ...payload, budget: -1 } }],
    ['a fractional budget', { ...validRecord(), request: { ...payload, budget: 1.5 } }],
    ['an unsafe budget', { ...validRecord(), request: { ...payload, budget: 2 ** 60 } }],
    ['a string budget', { ...validRecord(), request: { ...payload, budget: '500' } }],
    ['an unknown urgency', { ...validRecord(), request: { ...payload, urgency: 'yesterday' } }],
  ])('keeps the key of a record with an unusable payload: %s', (_label, value) => {
    const read = parsePendingSubmission(JSON.stringify(value))
    expect(read.kind).toBe('orphaned')
    if (read.kind === 'orphaned') expect(read.idempotencyKey).toBe(KEY)
  })
})

describe('readPendingSubmission', () => {
  it('reads a stored record', () => {
    const { storage } = stubStorage({ [PENDING_SUBMISSION_KEY]: JSON.stringify(validRecord()) })
    expect(readPendingSubmission(storage)).toEqual({ kind: 'record', record: validRecord() })
  })

  it('removes a record with no usable key', () => {
    const { storage, items } = stubStorage({ [PENDING_SUBMISSION_KEY]: '{oops' })
    expect(readPendingSubmission(storage)).toEqual({ kind: 'malformed' })
    expect(items.has(PENDING_SUBMISSION_KEY)).toBe(false)
  })

  it('keeps an orphaned record: it must be resolved, not discarded', () => {
    const raw = JSON.stringify({ ...validRecord(), request: { broken: true } })
    const { storage, items } = stubStorage({ [PENDING_SUBMISSION_KEY]: raw })
    expect(readPendingSubmission(storage)).toEqual({ kind: 'orphaned', idempotencyKey: KEY, customerId: CUSTOMER })
    expect(items.get(PENDING_SUBMISSION_KEY)).toBe(raw)
  })

  it('reports unreadable or missing storage as unavailable without throwing', () => {
    expect(readPendingSubmission(stubStorage({}, { get: true }).storage)).toEqual({ kind: 'unavailable' })
    expect(readPendingSubmission(null)).toEqual({ kind: 'unavailable' })
  })
})

describe('writePendingSubmission / clearPendingSubmission', () => {
  it('stores exactly the record — IDs and payload, never name or phone', () => {
    const { storage, items } = stubStorage()
    expect(writePendingSubmission(validRecord(), storage)).toBe(true)
    const stored = JSON.parse(items.get(PENDING_SUBMISSION_KEY)!)
    expect(stored).toEqual(validRecord())
    expect(Object.keys(stored).sort()).toEqual(['customerId', 'idempotencyKey', 'request', 'version'])
    expect(Object.keys(stored.request).sort()).toEqual(['budget', 'categoryId', 'description', 'urgency', 'zoneId'])
  })

  it('refuses to store a record it could not read back', () => {
    const { storage, items } = stubStorage()
    const bad = validRecord({ request: { ...validRecord().request, description: ' untrimmed ' } })
    expect(writePendingSubmission(bad, storage)).toBe(false)
    expect(items.size).toBe(0)
  })

  it('reports a refused write instead of throwing', () => {
    expect(writePendingSubmission(validRecord(), stubStorage({}, { set: true }).storage)).toBe(false)
    expect(writePendingSubmission(validRecord(), null)).toBe(false)
  })

  it('clears, and tolerates storage that refuses', () => {
    const { storage, items } = stubStorage({ [PENDING_SUBMISSION_KEY]: JSON.stringify(validRecord()) })
    clearPendingSubmission(storage)
    expect(items.size).toBe(0)
    expect(() => clearPendingSubmission(stubStorage({}, { remove: true }).storage)).not.toThrow()
    expect(() => clearPendingSubmission(null)).not.toThrow()
  })
})

describe('newIdempotencyKey', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('makes distinct keys a pending record accepts', () => {
    const keys = new Set(Array.from({ length: 50 }, () => newIdempotencyKey()))
    expect(keys.size).toBe(50)
    for (const key of keys) expect(parsePendingSubmission(JSON.stringify(validRecord({ idempotencyKey: key }))).kind).toBe('record')
  })

  it('falls back to getRandomValues outside a secure context', () => {
    const real = globalThis.crypto
    vi.stubGlobal('crypto', { getRandomValues: real.getRandomValues.bind(real) })
    const key = newIdempotencyKey()
    expect(parsePendingSubmission(JSON.stringify(validRecord({ idempotencyKey: key }))).kind).toBe('record')
  })
})
