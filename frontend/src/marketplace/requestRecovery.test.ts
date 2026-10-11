import { afterEach, describe, expect, it, vi } from 'vitest'
import { newIdempotencyKey, parsePendingSubmission, parseRecoveryRecord } from './requestRecovery'
import type { PendingSubmission } from './requestRecovery'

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

describe('parseRecoveryRecord (legacy current request)', () => {
  const REQUEST = '0f0e0d0c-0b0a-4908-8706-050403020100'

  it('reads a version-1 record', () => {
    expect(parseRecoveryRecord(JSON.stringify({ version: 1, customerId: CUSTOMER, serviceRequestId: REQUEST }))).toEqual({
      kind: 'record',
      record: { version: 1, customerId: CUSTOMER, serviceRequestId: REQUEST },
    })
    expect(parseRecoveryRecord(null)).toEqual({ kind: 'none' })
  })

  it.each([
    ['not JSON', '{oops'],
    ['a version-2 record', JSON.stringify({ version: 2, customerId: CUSTOMER, serviceRequestId: REQUEST })],
    ['an extra field', JSON.stringify({ version: 1, customerId: CUSTOMER, serviceRequestId: REQUEST, ownerAccountId: CUSTOMER })],
    ['a non-UUID request', JSON.stringify({ version: 1, customerId: CUSTOMER, serviceRequestId: 'x' })],
  ])('is malformed: %s', (_label, raw) => {
    expect(parseRecoveryRecord(raw)).toEqual({ kind: 'malformed' })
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
