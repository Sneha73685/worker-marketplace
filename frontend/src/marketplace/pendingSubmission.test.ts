import { describe, expect, it, vi } from 'vitest'
import { MarketplaceApiError } from '../lib/api'
import type { MarketplaceServiceRequest, NewServiceRequest } from '../lib/types'
import {
  classifyCreateFailure,
  classifyLookupFailure,
  resolveOrphanedSubmission,
  resolvePendingSubmission,
  submitAction,
} from './pendingSubmission'
import type { PendingState, Submission, SubmissionApi } from './pendingSubmission'

const KEY = '3f1c2b9a-7d4e-4a1b-9c3d-2e5f6a7b8c9d'
const CUSTOMER = 'a1b2c3d4-e5f6-4789-8abc-def012345678'
const REQUEST_ID = '0f0e0d0c-0b0a-4908-8706-050403020100'

const RECORD: Submission = {
  idempotencyKey: KEY,
  customerId: CUSTOMER,
  request: { description: 'Kitchen tap is leaking', zoneId: 'koramangala', categoryId: 'plumbing', budget: 500, urgency: 'soon' },
}

/** Exactly what the POST must carry for RECORD. */
const SENT: NewServiceRequest = { customerId: CUSTOMER, ...RECORD.request }

function serviceRequest(overrides: Partial<MarketplaceServiceRequest> = {}): MarketplaceServiceRequest {
  return {
    id: REQUEST_ID,
    customerId: CUSTOMER,
    description: RECORD.request.description,
    categoryId: RECORD.request.categoryId,
    zoneId: RECORD.request.zoneId,
    budget: RECORD.request.budget,
    urgency: RECORD.request.urgency,
    status: 'OPEN',
    requestedWorkerId: null,
    createdAt: '2026-10-09T10:00:00+00:00',
    requestedAt: null,
    acceptedAt: null,
    completedAt: null,
    cancelledAt: null,
    ...overrides,
  }
}

const notFound = () => new MarketplaceApiError('no request under this key', 404, 'idempotency_key_not_found')
const offline = () => new MarketplaceApiError('We couldn’t reach the marketplace.', null, null)
const serverError = () => new MarketplaceApiError('an unexpected server error occurred', 500, 'internal_error')
const forbidden = () => new MarketplaceApiError('not yours', 403, 'forbidden')
/** Every 403 a lookup or create can actually get, plus unknown ones: none says whose request a key holds. */
const refusals = () => [
  forbidden(),
  new MarketplaceApiError('x', 403, null),
  new MarketplaceApiError('this server only accepts local connections', 403, 'loopback_only'),
  new MarketplaceApiError('cross-origin request refused', 403, 'cross_origin_request'),
  new MarketplaceApiError('this needs a customer account', 403, 'wrong_role'),
]

type Step<T> = T | Error

/** An API whose calls answer from scripted queues, recording every call. */
function scriptedApi(lookups: Step<MarketplaceServiceRequest>[], creates: Step<MarketplaceServiceRequest>[]) {
  const answer = <T,>(queue: Step<T>[], name: string): Promise<T> => {
    const next = queue.shift()
    if (next === undefined) throw new Error(`unexpected ${name} call`)
    return next instanceof Error ? Promise.reject(next) : Promise.resolve(next)
  }
  const api = {
    lookup: vi.fn((_key: string, _signal: AbortSignal) => answer(lookups, 'lookup')),
    create: vi.fn((_input: NewServiceRequest, _key: string, _signal: AbortSignal) => answer(creates, 'create')),
  } satisfies SubmissionApi
  return api
}

const signal = () => new AbortController().signal

describe('classifyCreateFailure', () => {
  it.each([
    ['a network failure', offline(), 'ambiguous'],
    ['a non-API error', new TypeError('Failed to fetch'), 'ambiguous'],
    ['an abort', new DOMException('aborted', 'AbortError'), 'ambiguous'],
    ['a 500', serverError(), 'ambiguous'],
    ['a database lock timeout (500)', new MarketplaceApiError('x', 500, 'internal_error'), 'ambiguous'],
    ['a proxy 502 with an HTML body', new MarketplaceApiError('The marketplace returned an error (502).', 502, null), 'ambiguous'],
    ['a proxy 504', new MarketplaceApiError('x', 504, null), 'ambiguous'],
    ['a 404 from a missing route', new MarketplaceApiError('no such route', 404, 'not_found'), 'ambiguous'],
    ['a 400 malformed_request (before the key lookup)', new MarketplaceApiError('x', 400, 'malformed_request'), 'ambiguous'],
    ['a 400 invalid_idempotency_key (before the key lookup)', new MarketplaceApiError('x', 400, 'invalid_idempotency_key'), 'ambiguous'],
    ['a 400 with no code', new MarketplaceApiError('x', 400, null), 'ambiguous'],
    ['a 201 with an unreadable body', new MarketplaceApiError('not JSON', 201, null), 'committed-unreadable'],
    ['a 200 with an unmappable body', new MarketplaceApiError('bad shape', 200, null), 'committed-unreadable'],
    ['400 invalid_field', new MarketplaceApiError('x', 400, 'invalid_field'), 'rejected'],
    ['400 unknown_customer', new MarketplaceApiError('x', 400, 'unknown_customer'), 'rejected'],
    ['400 unknown_field', new MarketplaceApiError('x', 400, 'unknown_field'), 'rejected'],
    ['400 read_only_field', new MarketplaceApiError('x', 400, 'read_only_field'), 'rejected'],
    ['400 missing_fields', new MarketplaceApiError('x', 400, 'missing_fields'), 'rejected'],
    ['409 idempotency_key_reused', new MarketplaceApiError('x', 409, 'idempotency_key_reused'), 'key-conflict'],
    ['another 409', new MarketplaceApiError('x', 409, 'request_not_open'), 'ambiguous'],
  ])('%s → %s', (_label, error, expected) => {
    expect(classifyCreateFailure(error)).toBe(expected)
  })
})

describe('resolvePendingSubmission', () => {
  it('first send: POSTs the stored key and payload without a lookup', async () => {
    const api = scriptedApi([], [serviceRequest()])
    const resolution = await resolvePendingSubmission(RECORD, api, signal(), { lookupFirst: false })
    expect(resolution).toEqual({ kind: 'adopted', request: serviceRequest(), via: 'created', payloadMismatch: false })
    expect(api.lookup).not.toHaveBeenCalled()
    expect(api.create).toHaveBeenCalledWith(SENT, KEY, expect.anything())
  })

  it('lookup 200 adopts the request without another POST', async () => {
    const api = scriptedApi([serviceRequest()], [])
    const resolution = await resolvePendingSubmission(RECORD, api, signal(), { lookupFirst: true })
    expect(resolution).toMatchObject({ kind: 'adopted', via: 'lookup', request: { id: REQUEST_ID } })
    expect(api.create).not.toHaveBeenCalled()
  })

  it('lookup 404 is followed by a POST with the identical key and payload', async () => {
    const api = scriptedApi([notFound()], [serviceRequest()])
    const resolution = await resolvePendingSubmission(RECORD, api, signal(), { lookupFirst: true })
    expect(resolution).toMatchObject({ kind: 'adopted', via: 'retried' })
    expect(api.create).toHaveBeenCalledTimes(1)
    expect(api.create.mock.calls[0][0]).toEqual(SENT)
    expect(api.create.mock.calls[0][1]).toBe(KEY)
  })

  it('a 404 that is not the backend’s own code is not "not committed"', async () => {
    const api = scriptedApi([new MarketplaceApiError('no such route', 404, 'not_found')], [])
    const resolution = await resolvePendingSubmission(RECORD, api, signal(), { lookupFirst: true })
    expect(resolution).toMatchObject({ kind: 'unresolved', reason: 'ambiguous' })
    expect(api.create).not.toHaveBeenCalled()
  })

  it('a failed lookup leaves it unresolved', async () => {
    const api = scriptedApi([offline()], [])
    expect(await resolvePendingSubmission(RECORD, api, signal(), { lookupFirst: true })).toMatchObject({ kind: 'unresolved', reason: 'ambiguous' })
  })

  it.each([
    ['network failure', offline()],
    ['500', serverError()],
    ['proxy 502', new MarketplaceApiError('x', 502, null)],
    ['400 before the key lookup', new MarketplaceApiError('x', 400, 'malformed_request')],
  ])('lookup 404 then an ambiguous POST (%s) stays unresolved', async (_label, error) => {
    const api = scriptedApi([notFound()], [error])
    expect(await resolvePendingSubmission(RECORD, api, signal(), { lookupFirst: true })).toEqual({ kind: 'unresolved', reason: 'ambiguous', error })
  })

  it('a success with an unreadable body is resolved through the lookup', async () => {
    const api = scriptedApi([serviceRequest()], [new MarketplaceApiError('not JSON', 201, null)])
    const resolution = await resolvePendingSubmission(RECORD, api, signal(), { lookupFirst: false })
    expect(resolution).toMatchObject({ kind: 'adopted', via: 'lookup' })
    expect(api.lookup).toHaveBeenCalledWith(KEY, expect.anything())
  })

  it('a success with an unreadable body stays unresolved if the lookup cannot confirm it', async () => {
    const api = scriptedApi([offline()], [new MarketplaceApiError('not JSON', 201, null)])
    expect(await resolvePendingSubmission(RECORD, api, signal(), { lookupFirst: false })).toMatchObject({ kind: 'unresolved', reason: 'ambiguous' })
  })

  it('a deterministic 400 is a definite rejection', async () => {
    const error = new MarketplaceApiError('zone_id is not a zone', 400, 'invalid_field')
    const api = scriptedApi([notFound()], [error])
    expect(await resolvePendingSubmission(RECORD, api, signal(), { lookupFirst: true })).toEqual({ kind: 'rejected', error })
  })

  it('409 key reuse is never a replay: the request found by key is adopted and flagged', async () => {
    const backendCopy = serviceRequest({ description: 'something else' })
    const api = scriptedApi([backendCopy], [new MarketplaceApiError('x', 409, 'idempotency_key_reused')])
    const resolution = await resolvePendingSubmission(RECORD, api, signal(), { lookupFirst: false })
    expect(resolution).toEqual({ kind: 'adopted', request: backendCopy, via: 'lookup', payloadMismatch: true })
  })

  it('409 key reuse with nothing found by key is inconsistent', async () => {
    const api = scriptedApi([notFound()], [new MarketplaceApiError('x', 409, 'idempotency_key_reused')])
    expect(await resolvePendingSubmission(RECORD, api, signal(), { lookupFirst: false })).toMatchObject({ kind: 'unresolved', reason: 'inconsistent' })
  })

  it('a request owned by another customer is not adopted, and no POST follows', async () => {
    const api = scriptedApi([serviceRequest({ customerId: 'ffffffff-ffff-4fff-8fff-ffffffffffff' })], [])
    expect(await resolvePendingSubmission(RECORD, api, signal(), { lookupFirst: true })).toMatchObject({ kind: 'unresolved', reason: 'not-owned' })
    expect(api.create).not.toHaveBeenCalled()
  })

  it('a POST answered with another customer’s request is not adopted', async () => {
    const api = scriptedApi([], [serviceRequest({ customerId: 'ffffffff-ffff-4fff-8fff-ffffffffffff' })])
    expect(await resolvePendingSubmission(RECORD, api, signal(), { lookupFirst: false })).toMatchObject({ kind: 'unresolved', reason: 'not-owned' })
  })

  it('a refused lookup (any 403) is not an ownership denial: unknown, kept, never "missing", never followed by a POST', async () => {
    for (const refusal of refusals()) {
      const api = scriptedApi([refusal], [])
      expect(await resolvePendingSubmission(RECORD, api, signal(), { lookupFirst: true })).toEqual({ kind: 'unresolved', reason: 'ambiguous', error: refusal })
      expect(api.create).not.toHaveBeenCalled()
    }
  })

  it('a refused lookup after an unreadable success or a key conflict stays unknown, with no second POST', async () => {
    for (const refusal of refusals()) {
      const unreadable = scriptedApi([refusal], [new MarketplaceApiError('x', 201, null)])
      expect(await resolvePendingSubmission(RECORD, unreadable, signal(), { lookupFirst: false })).toMatchObject({ kind: 'unresolved', reason: 'ambiguous' })
      const conflict = scriptedApi([refusal], [new MarketplaceApiError('x', 409, 'idempotency_key_reused')])
      expect(await resolvePendingSubmission(RECORD, conflict, signal(), { lookupFirst: false })).toEqual({ kind: 'unresolved', reason: 'ambiguous', error: refusal })
      expect(unreadable.create).toHaveBeenCalledTimes(1)
      expect(conflict.create).toHaveBeenCalledTimes(1)
    }
  })

  it('an aborted POST is unresolved, even if the error looks definite', async () => {
    const controller = new AbortController()
    const api = scriptedApi([], [])
    api.create.mockImplementation(() => {
      controller.abort()
      return Promise.reject(new MarketplaceApiError('x', 400, 'invalid_field'))
    })
    expect(await resolvePendingSubmission(RECORD, api, controller.signal, { lookupFirst: false })).toMatchObject({ kind: 'unresolved' })
  })
})

describe('resolveOrphanedSubmission', () => {
  it('adopts the request found by key', async () => {
    const api = scriptedApi([serviceRequest()], [])
    expect(await resolveOrphanedSubmission({ idempotencyKey: KEY, customerId: CUSTOMER }, api, signal())).toMatchObject({ kind: 'adopted', via: 'lookup' })
  })

  it('a refused lookup (any 403) stays unknown and never POSTs', async () => {
    for (const refusal of refusals()) {
      const api = scriptedApi([refusal], [])
      expect(await resolveOrphanedSubmission({ idempotencyKey: KEY, customerId: CUSTOMER }, api, signal())).toEqual({ kind: 'unresolved', reason: 'ambiguous', error: refusal })
      expect(api.create).not.toHaveBeenCalled()
    }
  })

  it('a request of another customer found by key is still an ownership denial, never POSTed', async () => {
    const api = scriptedApi([serviceRequest({ customerId: 'ffffffff-ffff-4fff-8fff-ffffffffffff' })], [])
    expect(await resolveOrphanedSubmission({ idempotencyKey: KEY, customerId: CUSTOMER }, api, signal())).toMatchObject({ reason: 'not-owned' })
    expect(api.create).not.toHaveBeenCalled()
  })

  it('stays unresolved on a 404 and never POSTs', async () => {
    const api = scriptedApi([notFound()], [])
    expect(await resolveOrphanedSubmission({ idempotencyKey: KEY, customerId: CUSTOMER }, api, signal())).toEqual({
      kind: 'unresolved',
      reason: 'orphaned',
      error: null,
    })
    expect(api.create).not.toHaveBeenCalled()
  })
})

describe('submitAction — when a new key may be made', () => {
  const record: PendingState = { kind: 'record', submission: RECORD, source: 'scoped', persisted: true }

  it('only with nothing pending', () => {
    expect(submitAction(null)).toBe('new-submission')
    expect(submitAction(record)).toBe('resolve-pending')
    expect(submitAction({ kind: 'record', submission: RECORD, source: 'legacy', persisted: false })).toBe('resolve-pending')
    expect(submitAction({ kind: 'orphaned', idempotencyKey: KEY, customerId: CUSTOMER, source: 'scoped' })).toBe('check-orphan')
  })
})

describe('classifyLookupFailure — only the backend’s own 404 may lead to a POST', () => {
  it('reads each answer', () => {
    expect(classifyLookupFailure(notFound())).toBe('missing')
    expect(classifyLookupFailure(new MarketplaceApiError('x', 404, 'not_found'))).toBe('failed')
    expect(classifyLookupFailure(new MarketplaceApiError('x', 404, null))).toBe('failed')
    for (const refusal of refusals()) expect(classifyLookupFailure(refusal)).toBe('failed')
    expect(classifyLookupFailure(offline())).toBe('failed')
    expect(classifyLookupFailure(serverError())).toBe('failed')
    expect(classifyLookupFailure(new Error('x'))).toBe('failed')
  })
})
